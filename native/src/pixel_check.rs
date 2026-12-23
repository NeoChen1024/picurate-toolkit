//! Rust implementation of `picurate.dedupe.pixel_check`: connected-component scheduled,
//! byte-budgeted LRU-cached lossy-compression vs local/global-edit pixel comparison.
//!
//! Matches Pillow's mid-grey `(128, 128, 128)` alpha compositing, `Resampling.BOX` reduction to
//! `<= WORK_EDGE` (`1024`), Gwosdek 3-pass extended box `GaussianBlur(1.5)` with symmetric boundary
//! reflection, per-pixel `max_c |a - b|`, and `16x16` stride-8 integral-image window peak and mean.

use crate::image::{AlphaPolicy, RgbImage, decode_image_with_policy, resize_u8_rgb_box};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::fs;

pub const WORK_EDGE: usize = 1024;
pub const WINDOW: usize = 16;
pub const ASPECT_TOLERANCE: f64 = 0.01;

pub const IDENTICAL_PEAK: f64 = 0.5;
pub const MAX_PEAK: f64 = 12.0;
pub const MAX_MEAN: f64 = 3.0;
pub const MAX_PEAK_TO_MEAN: f64 = 20.0;

/// Exact 11-tap separable 1-D kernel of Pillow's 3-pass Gwosdek extended box filter for
/// `GaussianBlur(radius = 1.5)` (`l = 3, r = 1, alpha = 1/26`), scaled to `Q16` (`sum = 65536`).
/// Verified against `PIL.ImageFilter.GaussianBlur(1.5)` to `<= 1-2/255` across interior and edges.
const GWOSDEK_SIGMA_1_5_Q16: [u32; 11] = [
    10, 270, 2779, 7529, 14038, 16284, 14038, 7529, 2779, 270, 10,
];
const KERNEL_RADIUS: isize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelStatus {
    Same,
    Different,
    Aspect,
    /// Rust could not decode one of the files (for example truncated JPEG or exotic format);
    /// caller should fall back to Pillow for this pair.
    Fallback,
    /// I/O error reading the file from disk (for example `ENOENT` or `EACCES`).
    Error,
}

impl PixelStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::Different => "different",
            Self::Aspect => "aspect",
            Self::Fallback => "fallback",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RustPixelVerdict {
    pub status: PixelStatus,
    pub peak: Option<f64>,
    pub mean: Option<f64>,
    pub message: String,
}

impl RustPixelVerdict {
    pub fn measured(peak: f64, mean: f64) -> Self {
        let status = if compression_only(peak, mean) {
            PixelStatus::Same
        } else {
            PixelStatus::Different
        };
        Self {
            status,
            peak: Some(peak),
            mean: Some(mean),
            message: String::new(),
        }
    }
}

#[inline]
pub fn compression_only(peak: f64, mean: f64) -> bool {
    peak <= IDENTICAL_PEAK
        || (peak <= MAX_PEAK && mean <= MAX_MEAN && peak <= MAX_PEAK_TO_MEAN * mean)
}

#[inline]
fn symmetric_index(mut idx: isize, len: usize) -> usize {
    let n = len as isize;
    if n <= 1 {
        return 0;
    }
    while idx < 0 || idx >= n {
        if idx < 0 {
            idx = -idx - 1;
        }
        if idx >= n {
            idx = 2 * n - idx - 1;
        }
    }
    idx as usize
}

/// Apply Pillow-matching `GaussianBlur(1.5)` to an `RgbImage`.
pub fn gaussian_blur_1_5(image: &RgbImage) -> RgbImage {
    let w = image.width;
    let h = image.height;
    let src = &image.rgb;
    let mut mid = vec![0u8; w * h * 3];

    // Horizontal pass with symmetric reflection (`mode="symmetric"`).
    for y in 0..h {
        let row_off = y * w * 3;
        let src_row = &src[row_off..row_off + w * 3];
        let dst_row = &mut mid[row_off..row_off + w * 3];
        if w > (2 * KERNEL_RADIUS as usize) {
            for x in 0..(KERNEL_RADIUS as usize) {
                let mut acc = [32768u32; 3];
                for (k, &weight) in GWOSDEK_SIGMA_1_5_Q16.iter().enumerate() {
                    let sx = symmetric_index(x as isize + k as isize - KERNEL_RADIUS, w) * 3;
                    acc[0] += src_row[sx] as u32 * weight;
                    acc[1] += src_row[sx + 1] as u32 * weight;
                    acc[2] += src_row[sx + 2] as u32 * weight;
                }
                let d = x * 3;
                dst_row[d] = (acc[0] >> 16) as u8;
                dst_row[d + 1] = (acc[1] >> 16) as u8;
                dst_row[d + 2] = (acc[2] >> 16) as u8;
            }
            for x in (KERNEL_RADIUS as usize)..(w - KERNEL_RADIUS as usize) {
                let mut acc0 = 32768u32;
                let mut acc1 = 32768u32;
                let mut acc2 = 32768u32;
                let base = (x - KERNEL_RADIUS as usize) * 3;
                for k in 0..11 {
                    let weight = GWOSDEK_SIGMA_1_5_Q16[k];
                    let sx = base + k * 3;
                    acc0 += src_row[sx] as u32 * weight;
                    acc1 += src_row[sx + 1] as u32 * weight;
                    acc2 += src_row[sx + 2] as u32 * weight;
                }
                let d = x * 3;
                dst_row[d] = (acc0 >> 16) as u8;
                dst_row[d + 1] = (acc1 >> 16) as u8;
                dst_row[d + 2] = (acc2 >> 16) as u8;
            }
            for x in (w - KERNEL_RADIUS as usize)..w {
                let mut acc = [32768u32; 3];
                for (k, &weight) in GWOSDEK_SIGMA_1_5_Q16.iter().enumerate() {
                    let sx = symmetric_index(x as isize + k as isize - KERNEL_RADIUS, w) * 3;
                    acc[0] += src_row[sx] as u32 * weight;
                    acc[1] += src_row[sx + 1] as u32 * weight;
                    acc[2] += src_row[sx + 2] as u32 * weight;
                }
                let d = x * 3;
                dst_row[d] = (acc[0] >> 16) as u8;
                dst_row[d + 1] = (acc[1] >> 16) as u8;
                dst_row[d + 2] = (acc[2] >> 16) as u8;
            }
        } else {
            for x in 0..w {
                let mut acc = [32768u32; 3];
                for (k, &weight) in GWOSDEK_SIGMA_1_5_Q16.iter().enumerate() {
                    let sx = symmetric_index(x as isize + k as isize - KERNEL_RADIUS, w) * 3;
                    acc[0] += src_row[sx] as u32 * weight;
                    acc[1] += src_row[sx + 1] as u32 * weight;
                    acc[2] += src_row[sx + 2] as u32 * weight;
                }
                let d = x * 3;
                dst_row[d] = (acc[0] >> 16) as u8;
                dst_row[d + 1] = (acc[1] >> 16) as u8;
                dst_row[d + 2] = (acc[2] >> 16) as u8;
            }
        }
    }

    // Vertical pass with symmetric reflection (`mode="symmetric"`).
    let row_bytes = w * 3;
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
        let mut rows: [&[u8]; 11] = [&[]; 11];
        for (k, slot) in rows.iter_mut().enumerate() {
            let sy = symmetric_index(y as isize + k as isize - KERNEL_RADIUS, h);
            *slot = &mid[sy * row_bytes..(sy + 1) * row_bytes];
        }
        for i in 0..row_bytes {
            let mut acc = 32768u32;
            for k in 0..11 {
                acc += rows[k][i] as u32 * GWOSDEK_SIGMA_1_5_Q16[k];
            }
            dst_row[i] = (acc >> 16) as u8;
        }
    }

    RgbImage {
        width: w,
        height: h,
        rgb: out,
    }
}

#[inline]
fn round_ties_even(x: f64) -> usize {
    // Match Python 3 `round(int * float)`: round half to even.
    let f = x.floor();
    let diff = x - f;
    let rounded = if diff < 0.5 {
        f
    } else if diff > 0.5 {
        f + 1.0
    } else if (f as u64).is_multiple_of(2) {
        f
    } else {
        f + 1.0
    };
    (rounded as usize).max(1)
}

pub fn compare_rgb_images(a: &RgbImage, b: &RgbImage) -> RustPixelVerdict {
    let ratio_a = a.width as f64 / a.height as f64;
    let ratio_b = b.width as f64 / b.height as f64;
    if ((ratio_a / ratio_b) - 1.0).abs() > ASPECT_TOLERANCE {
        return RustPixelVerdict {
            status: PixelStatus::Aspect,
            peak: None,
            mean: None,
            message: format!("{}x{} vs {}x{}", a.width, a.height, b.width, b.height),
        };
    }

    let small = if a.width * a.height <= b.width * b.height {
        a
    } else {
        b
    };
    let max_side = small.width.max(small.height) as f64;
    let scale = (WORK_EDGE as f64 / max_side).min(1.0);
    let out_w = round_ties_even(small.width as f64 * scale);
    let out_h = round_ties_even(small.height as f64 * scale);

    let Ok(ra) = resize_u8_rgb_box(a, out_w, out_h) else {
        return RustPixelVerdict {
            status: PixelStatus::Fallback,
            peak: None,
            mean: None,
            message: "box resize failed".to_owned(),
        };
    };
    let Ok(rb) = resize_u8_rgb_box(b, out_w, out_h) else {
        return RustPixelVerdict {
            status: PixelStatus::Fallback,
            peak: None,
            mean: None,
            message: "box resize failed".to_owned(),
        };
    };
    let pa = gaussian_blur_1_5(&ra);
    let pb = gaussian_blur_1_5(&rb);

    let n_pixels = out_w * out_h;
    let mut diff = vec![0u8; n_pixels];
    let mut total_sum = 0u64;
    for ((px_a, px_b), dst) in pa
        .rgb
        .chunks_exact(3)
        .zip(pb.rgb.chunks_exact(3))
        .zip(diff.iter_mut())
    {
        let d0 = px_a[0].abs_diff(px_b[0]);
        let d1 = px_a[1].abs_diff(px_b[1]);
        let d2 = px_a[2].abs_diff(px_b[2]);
        let m = d0.max(d1).max(d2);
        *dst = m;
        total_sum += m as u64;
    }
    let mean = total_sum as f64 / n_pixels as f64;

    let peak = if out_h < WINDOW || out_w < WINDOW {
        mean
    } else {
        let stride_ii = out_w + 1;
        let mut ii = vec![0u64; (out_h + 1) * stride_ii];
        for y in 0..out_h {
            let mut row_sum = 0u64;
            let src_row = &diff[y * out_w..(y + 1) * out_w];
            let prev_ii = y * stride_ii;
            let cur_ii = (y + 1) * stride_ii;
            for x in 0..out_w {
                row_sum += src_row[x] as u64;
                ii[cur_ii + x + 1] = ii[prev_ii + x + 1] + row_sum;
            }
        }
        let step = (WINDOW / 2).max(1);
        let mut max_win_sum = 0u64;
        let mut y = 0usize;
        while y <= out_h - WINDOW {
            let top_row = y * stride_ii;
            let bot_row = (y + WINDOW) * stride_ii;
            let mut x = 0usize;
            while x <= out_w - WINDOW {
                let win_sum = ii[bot_row + x + WINDOW] + ii[top_row + x]
                    - ii[top_row + x + WINDOW]
                    - ii[bot_row + x];
                if win_sum > max_win_sum {
                    max_win_sum = win_sum;
                }
                x += step;
            }
            y += step;
        }
        max_win_sum as f64 / (WINDOW * WINDOW) as f64
    };

    RustPixelVerdict::measured(peak, mean)
}

enum CachedEntry {
    Image(RgbImage),
    IoError(String),
    DecodeFallback(String),
}

impl CachedEntry {
    fn byte_size(&self) -> usize {
        match self {
            Self::Image(img) => img.rgb.len(),
            Self::IoError(_) | Self::DecodeFallback(_) => 0,
        }
    }
}

struct WorkerImageCache {
    budget: usize,
    used: usize,
    entries: HashMap<usize, CachedEntry>,
    lru: VecDeque<usize>,
}

impl WorkerImageCache {
    fn new(budget: usize) -> Self {
        Self {
            budget: budget.max(1),
            used: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    fn touch_lru(&mut self, key: usize) {
        if let Some(pos) = self.lru.iter().position(|&k| k == key) {
            self.lru.remove(pos);
        }
        self.lru.push_back(key);
    }

    fn ensure_loaded(&mut self, key: usize, path: &str, pinned: Option<usize>) {
        if self.entries.contains_key(&key) {
            self.touch_lru(key);
            return;
        }
        let entry = match fs::read(path) {
            Ok(bytes) => {
                match decode_image_with_policy(&bytes, usize::MAX, AlphaPolicy::CompositeGrey128) {
                    Ok(decoded) => CachedEntry::Image(decoded.image),
                    Err(err) => CachedEntry::DecodeFallback(err.to_string()),
                }
            }
            Err(err) => CachedEntry::IoError(format!("{path}: {err}")),
        };
        self.used += entry.byte_size();
        self.entries.insert(key, entry);
        self.lru.push_back(key);
        self.evict(key, pinned);
    }

    fn evict(&mut self, keep_a: usize, keep_b: Option<usize>) {
        if self.used <= self.budget {
            return;
        }
        let mut idx = 0usize;
        while self.used > self.budget && idx < self.lru.len() {
            let candidate = self.lru[idx];
            if candidate == keep_a || Some(candidate) == keep_b {
                idx += 1;
                continue;
            }
            self.lru.remove(idx);
            if let Some(removed) = self.entries.remove(&candidate) {
                self.used = self.used.saturating_sub(removed.byte_size());
            }
        }
    }
}

fn check_component(
    paths: &[String],
    pairs: &[(usize, usize, usize)],
    budget: usize,
) -> Vec<(usize, RustPixelVerdict)> {
    let mut cache = WorkerImageCache::new(budget);
    let mut out = Vec::with_capacity(pairs.len());
    for &(orig_idx, a, b) in pairs {
        cache.ensure_loaded(a, &paths[a], None);
        cache.ensure_loaded(b, &paths[b], Some(a));
        let va = cache.entries.get(&a).expect("entry a cached");
        let vb = cache.entries.get(&b).expect("entry b cached");
        let verdict = match (va, vb) {
            (CachedEntry::IoError(msg), _) | (_, CachedEntry::IoError(msg)) => RustPixelVerdict {
                status: PixelStatus::Error,
                peak: None,
                mean: None,
                message: msg.clone(),
            },
            (CachedEntry::DecodeFallback(msg), _) | (_, CachedEntry::DecodeFallback(msg)) => {
                RustPixelVerdict {
                    status: PixelStatus::Fallback,
                    peak: None,
                    mean: None,
                    message: msg.clone(),
                }
            }
            (CachedEntry::Image(ia), CachedEntry::Image(ib)) => compare_rgb_images(ia, ib),
        };
        out.push((orig_idx, verdict));
    }
    out
}

/// Compare `pairs` of filesystem paths in parallel across `workers` threads with a total
/// decoded-pixel cache cap of `buffer_bytes`, invoking `on_component_done(pair_count)` after each
/// connected component completes.
pub fn check_pixel_pairs_parallel<F>(
    pairs: &[(String, String)],
    workers: usize,
    buffer_bytes: usize,
    mut on_component_done: F,
) -> Vec<RustPixelVerdict>
where
    F: FnMut(usize) + Send,
{
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut ids: HashMap<&str, usize> = HashMap::new();
    let mut names: Vec<&str> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();

    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    // Populate Union-Find over unique paths.
    let mut indexed = Vec::with_capacity(pairs.len());
    for (k, (a, b)) in pairs.iter().enumerate() {
        let ia = if let Some(&id) = ids.get(a.as_str()) {
            id
        } else {
            let id = parent.len();
            ids.insert(a.as_str(), id);
            names.push(a.as_str());
            parent.push(id);
            id
        };
        let ib = if let Some(&id) = ids.get(b.as_str()) {
            id
        } else {
            let id = parent.len();
            ids.insert(b.as_str(), id);
            names.push(b.as_str());
            parent.push(id);
            id
        };
        let ra = find(&mut parent, ia);
        let rb = find(&mut parent, ib);
        parent[ra] = rb;
        indexed.push((k, ia, ib));
    }

    let mut components: HashMap<usize, Vec<(usize, usize, usize)>> = HashMap::new();
    for (k, ia, ib) in indexed {
        let root = find(&mut parent, ia);
        components.entry(root).or_default().push((k, ia, ib));
    }

    let mut tasks: Vec<(Vec<String>, Vec<(usize, usize, usize)>)> =
        Vec::with_capacity(components.len());
    for edges in components.into_values() {
        let mut local: HashMap<usize, usize> = HashMap::new();
        let mut task_paths: Vec<String> = Vec::new();
        let mut task_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(edges.len());
        for (k, a, b) in edges {
            let la = *local.entry(a).or_insert_with(|| {
                let idx = task_paths.len();
                task_paths.push(names[a].to_owned());
                idx
            });
            let lb = *local.entry(b).or_insert_with(|| {
                let idx = task_paths.len();
                task_paths.push(names[b].to_owned());
                idx
            });
            task_pairs.push((k, la, lb));
        }
        task_pairs.sort_unstable_by_key(|&(_, a, b)| (a.min(b), a.max(b)));
        tasks.push((task_paths, task_pairs));
    }
    tasks.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

    let mut results: Vec<Option<RustPixelVerdict>> = vec![None; pairs.len()];
    let eff_workers = workers.max(1).min(tasks.len());
    if eff_workers <= 1 {
        for (task_paths, task_pairs) in &tasks {
            let count = task_pairs.len();
            for (k, verdict) in check_component(task_paths, task_pairs, buffer_bytes.max(1)) {
                results[k] = Some(verdict);
            }
            on_component_done(count);
        }
    } else {
        let budget = (buffer_bytes / eff_workers).max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(eff_workers)
            .thread_name(|i| format!("picurate-px-{i}"))
            .build();
        match pool {
            Ok(pool) => {
                let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, RustPixelVerdict)>>();
                std::thread::scope(|scope| {
                    let tasks_ref = &tasks;
                    scope.spawn(move || {
                        pool.install(|| {
                            tasks_ref.par_iter().for_each_with(tx, |sender, (p, q)| {
                                let out = check_component(p, q, budget);
                                let _ = sender.send(out);
                            });
                        });
                    });
                    for component_out in rx {
                        let count = component_out.len();
                        for (k, verdict) in component_out {
                            results[k] = Some(verdict);
                        }
                        on_component_done(count);
                    }
                });
            }
            Err(_) => {
                for (task_paths, task_pairs) in &tasks {
                    let count = task_pairs.len();
                    for (k, verdict) in check_component(task_paths, task_pairs, budget) {
                        results[k] = Some(verdict);
                    }
                    on_component_done(count);
                }
            }
        }
    }

    results
        .into_iter()
        .map(|opt| opt.expect("every pair receives a verdict"))
        .collect()
}
