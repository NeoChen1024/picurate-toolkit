//! Rust implementation of `picurate.dedupe.pixel_check`: connected-component scheduled,
//! byte-budgeted LRU-cached lossy-compression vs local/global-edit pixel comparison.
//!
//! Matches Pillow's mid-grey `(128, 128, 128)` alpha compositing, `Resampling.BOX` reduction to
//! `<= WORK_EDGE` (`1024`), Pillow `BoxBlur.c` 3-pass horizontal + 3-pass vertical extended box
//! `GaussianBlur(1.5)` with edge clamping and per-pass `u8` rounding, per-pixel `max_c |a - b|`,
//! and `16x16` stride-8 integral-image window peak and mean.

use crate::image::{
    AlphaPolicy, BATCH_MAX_IMAGE_PIXELS, RgbImage, decode_image_with_policy, resize_u8_rgb_box,
};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};

pub const WORK_EDGE: usize = 1024;
pub const WINDOW: usize = 16;
pub const ASPECT_TOLERANCE: f64 = 0.01;

pub const IDENTICAL_PEAK: f64 = 0.5;
pub const MAX_PEAK: f64 = 12.0;
pub const MAX_MEAN: f64 = 3.0;
pub const MAX_PEAK_TO_MEAN: f64 = 20.0;

// Exact Q24 fixed-point weights of Pillow `libImaging/BoxBlur.c` for `GaussianBlur(1.5)`:
// `passes = 3`, `sigma2 = 2.25 / 3 = 0.75`, `l = 1`, `a = 1/26`, `radius = 27/26`:
// `ww = round((1 << 24) / (2 * radius + 1)) = 5_452_595`, `fw = ((1 << 24) - 3 * ww) / 2 = 209_715`.
const BOX_BLUR_WW: u32 = 5_452_595;
const BOX_BLUR_FW: u32 = 209_715;
const BOX_BLUR_BIAS: u32 = 1 << 23;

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
fn clamp_index(idx: isize, len: usize) -> usize {
    if idx <= 0 {
        0
    } else if (idx as usize) >= len {
        len - 1
    } else {
        idx as usize
    }
}

fn box_blur_1_5_pass_h(src: &[u8], dst: &mut [u8], w: usize, h: usize) {
    let row_bytes = w * 3;
    for y in 0..h {
        let src_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        if w > 4 {
            for x in 0..2 {
                let xm2 = clamp_index(x as isize - 2, w) * 3;
                let xm1 = clamp_index(x as isize - 1, w) * 3;
                let x0 = x * 3;
                let xp1 = (x + 1) * 3;
                let xp2 = (x + 2) * 3;
                for c in 0..3 {
                    let core =
                        src_row[xm1 + c] as u32 + src_row[x0 + c] as u32 + src_row[xp1 + c] as u32;
                    let flanks = src_row[xm2 + c] as u32 + src_row[xp2 + c] as u32;
                    dst_row[x0 + c] =
                        ((core * BOX_BLUR_WW + flanks * BOX_BLUR_FW + BOX_BLUR_BIAS) >> 24) as u8;
                }
            }
            for x in 2..(w - 2) {
                let base = (x - 2) * 3;
                let d = x * 3;
                for c in 0..3 {
                    let core = src_row[base + 3 + c] as u32
                        + src_row[base + 6 + c] as u32
                        + src_row[base + 9 + c] as u32;
                    let flanks = src_row[base + c] as u32 + src_row[base + 12 + c] as u32;
                    dst_row[d + c] =
                        ((core * BOX_BLUR_WW + flanks * BOX_BLUR_FW + BOX_BLUR_BIAS) >> 24) as u8;
                }
            }
            for x in (w - 2)..w {
                let xm2 = (x - 2) * 3;
                let xm1 = (x - 1) * 3;
                let x0 = x * 3;
                let xp1 = clamp_index(x as isize + 1, w) * 3;
                let xp2 = clamp_index(x as isize + 2, w) * 3;
                for c in 0..3 {
                    let core =
                        src_row[xm1 + c] as u32 + src_row[x0 + c] as u32 + src_row[xp1 + c] as u32;
                    let flanks = src_row[xm2 + c] as u32 + src_row[xp2 + c] as u32;
                    dst_row[x0 + c] =
                        ((core * BOX_BLUR_WW + flanks * BOX_BLUR_FW + BOX_BLUR_BIAS) >> 24) as u8;
                }
            }
        } else {
            for x in 0..w {
                let xm2 = clamp_index(x as isize - 2, w) * 3;
                let xm1 = clamp_index(x as isize - 1, w) * 3;
                let x0 = x * 3;
                let xp1 = clamp_index(x as isize + 1, w) * 3;
                let xp2 = clamp_index(x as isize + 2, w) * 3;
                for c in 0..3 {
                    let core =
                        src_row[xm1 + c] as u32 + src_row[x0 + c] as u32 + src_row[xp1 + c] as u32;
                    let flanks = src_row[xm2 + c] as u32 + src_row[xp2 + c] as u32;
                    dst_row[x0 + c] =
                        ((core * BOX_BLUR_WW + flanks * BOX_BLUR_FW + BOX_BLUR_BIAS) >> 24) as u8;
                }
            }
        }
    }
}

fn box_blur_1_5_pass_v(src: &[u8], dst: &mut [u8], w: usize, h: usize) {
    let row_bytes = w * 3;
    for y in 0..h {
        let ym2 = clamp_index(y as isize - 2, h);
        let ym1 = clamp_index(y as isize - 1, h);
        let yp1 = clamp_index(y as isize + 1, h);
        let yp2 = clamp_index(y as isize + 2, h);
        let r_m2 = &src[ym2 * row_bytes..(ym2 + 1) * row_bytes];
        let r_m1 = &src[ym1 * row_bytes..(ym1 + 1) * row_bytes];
        let r_0 = &src[y * row_bytes..(y + 1) * row_bytes];
        let r_p1 = &src[yp1 * row_bytes..(yp1 + 1) * row_bytes];
        let r_p2 = &src[yp2 * row_bytes..(yp2 + 1) * row_bytes];
        let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        for i in 0..row_bytes {
            let core = r_m1[i] as u32 + r_0[i] as u32 + r_p1[i] as u32;
            let flanks = r_m2[i] as u32 + r_p2[i] as u32;
            dst_row[i] = ((core * BOX_BLUR_WW + flanks * BOX_BLUR_FW + BOX_BLUR_BIAS) >> 24) as u8;
        }
    }
}

/// Apply bit-identical Pillow `ImageFilter.GaussianBlur(1.5)` to an `RgbImage`
/// (three horizontal extended-box passes followed by three vertical extended-box passes).
pub fn gaussian_blur_1_5(image: &RgbImage) -> RgbImage {
    let w = image.width;
    let h = image.height;
    let len = w * h * 3;
    if len == 0 {
        return image.clone();
    }
    let mut buf_a = vec![0u8; len];
    let mut buf_b = vec![0u8; len];

    // 3 horizontal passes: image.rgb -> buf_a -> buf_b -> buf_a
    box_blur_1_5_pass_h(&image.rgb, &mut buf_a, w, h);
    box_blur_1_5_pass_h(&buf_a, &mut buf_b, w, h);
    box_blur_1_5_pass_h(&buf_b, &mut buf_a, w, h);

    // 3 vertical passes: buf_a -> buf_b -> buf_a -> buf_b
    box_blur_1_5_pass_v(&buf_a, &mut buf_b, w, h);
    box_blur_1_5_pass_v(&buf_b, &mut buf_a, w, h);
    box_blur_1_5_pass_v(&buf_a, &mut buf_b, w, h);

    RgbImage {
        width: w,
        height: h,
        rgb: buf_b,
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
            Ok(bytes) => match decode_image_with_policy(
                &bytes,
                BATCH_MAX_IMAGE_PIXELS,
                AlphaPolicy::CompositeGrey128,
            ) {
                Ok(decoded) => CachedEntry::Image(decoded.image),
                Err(err) => CachedEntry::DecodeFallback(err.to_string()),
            },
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

const PROGRESS_FLUSH_PAIRS: usize = 8;

fn check_component(
    paths: &[String],
    pairs: &[(usize, usize, usize)],
    budget: usize,
    cancel: &AtomicBool,
    mut emit_chunk: impl FnMut(Vec<(usize, RustPixelVerdict)>),
) {
    let mut cache = WorkerImageCache::new(budget);
    let mut out = Vec::with_capacity(pairs.len().min(PROGRESS_FLUSH_PAIRS));
    for &(orig_idx, a, b) in pairs {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        cache.ensure_loaded(a, &paths[a], None);
        if cancel.load(Ordering::Relaxed) {
            break;
        }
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
        if out.len() >= PROGRESS_FLUSH_PAIRS {
            emit_chunk(std::mem::replace(
                &mut out,
                Vec::with_capacity(PROGRESS_FLUSH_PAIRS),
            ));
        }
    }
    if !out.is_empty() {
        emit_chunk(out);
    }
}

/// Compare `pairs` of filesystem paths in parallel across `workers` threads with a total
/// decoded-pixel cache cap of `buffer_bytes`, invoking `on_progress(done_delta)` periodically
/// (`done_delta == 0` on 50 ms signal-check ticks, `> 0` as chunks finish) and aborting promptly
/// when `cancel` is set.
pub fn check_pixel_pairs_parallel<F>(
    pairs: &[(String, String)],
    workers: usize,
    buffer_bytes: usize,
    cancel: &AtomicBool,
    mut on_progress: F,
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
    let budget = (buffer_bytes / eff_workers).max(1);
    let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, RustPixelVerdict)>>();
    let poll_tick = std::time::Duration::from_millis(50);

    std::thread::scope(|scope| {
        let tasks_ref = &tasks;
        scope.spawn(move || {
            if eff_workers <= 1 {
                for (task_paths, task_pairs) in tasks_ref {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    check_component(task_paths, task_pairs, budget, cancel, |chunk| {
                        let _ = tx.send(chunk);
                    });
                }
            } else {
                match rayon::ThreadPoolBuilder::new()
                    .num_threads(eff_workers)
                    .thread_name(|i| format!("picurate-px-{i}"))
                    .build()
                {
                    Ok(pool) => {
                        pool.install(|| {
                            tasks_ref.par_iter().for_each_with(tx, |sender, (p, q)| {
                                if cancel.load(Ordering::Relaxed) {
                                    return;
                                }
                                check_component(p, q, budget, cancel, |chunk| {
                                    let _ = sender.send(chunk);
                                });
                            });
                        });
                    }
                    Err(_) => {
                        for (task_paths, task_pairs) in tasks_ref {
                            if cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            check_component(task_paths, task_pairs, budget, cancel, |chunk| {
                                let _ = tx.send(chunk);
                            });
                        }
                    }
                }
            }
        });

        loop {
            match rx.recv_timeout(poll_tick) {
                Ok(chunk) => {
                    let count = chunk.len();
                    for (k, verdict) in chunk {
                        results[k] = Some(verdict);
                    }
                    if count > 0 {
                        on_progress(count);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    on_progress(0);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    results
        .into_iter()
        .map(|opt| {
            opt.unwrap_or(RustPixelVerdict {
                status: PixelStatus::Error,
                peak: None,
                mean: None,
                message: "cancelled".to_owned(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 128;

    /// A flat grey picture and a copy with `delta` added inside `x0..x1` by `y0..y1`.
    fn flat_pair(x0: usize, x1: usize, y0: usize, y1: usize, delta: u8) -> (RgbImage, RgbImage) {
        let a = RgbImage {
            width: SIDE,
            height: SIDE,
            rgb: vec![100; SIDE * SIDE * 3],
        };
        let mut b = a.clone();
        for y in y0..y1 {
            for x in x0..x1 {
                for c in 0..3 {
                    b.rgb[(y * SIDE + x) * 3 + c] += delta;
                }
            }
        }
        (a, b)
    }

    fn measure(x0: usize, x1: usize, y0: usize, y1: usize, delta: u8) -> (PixelStatus, f64, f64) {
        let (a, b) = flat_pair(x0, x1, y0, y1, delta);
        let verdict = compare_rgb_images(&a, &b);
        (verdict.status, verdict.peak.unwrap(), verdict.mean.unwrap())
    }

    // The expected peak and mean values are the results of the Pillow reference
    // (`picurate.dedupe.pixel_check.compare_images`) for the same pictures. Each pair of cases
    // sits on the two sides of one limit and passes every other limit.
    #[test]
    fn verdicts_change_exactly_at_each_limit() {
        use PixelStatus::{Different, Same};
        let pixels = (SIDE * SIDE) as f64;

        // Mean limit 3: the whole picture is shifted, so peak and mean are equal.
        assert_eq!(measure(0, SIDE, 0, SIDE, 3), (Same, 3.0, 3.0));
        assert_eq!(measure(0, SIDE, 0, SIDE, 4), (Different, 4.0, 4.0));

        // Peak limit 12: a strip keeps the mean below 3 and the peak below 20 times the mean.
        assert_eq!(measure(0, 28, 0, SIDE, 12), (Same, 12.0, 2.625));
        assert_eq!(measure(0, 28, 0, SIDE, 13), (Different, 13.0, 2.84375));

        // Peak-to-mean limit 20: the same peak over a smaller area.
        assert_eq!(measure(0, 40, 0, 40, 10), (Same, 10.0, 16000.0 / pixels));
        assert_eq!(
            measure(0, 24, 0, 24, 10),
            (Different, 10.0, 5760.0 / pixels)
        );

        // Identical-peak limit 0.5: a dot fails the ratio rule and passes only below this limit.
        assert_eq!(
            measure(63, 65, 63, 65, 30),
            (Same, 108.0 / 256.0, 108.0 / pixels)
        );
        assert_eq!(
            measure(63, 65, 63, 65, 32),
            (Different, 132.0 / 256.0, 132.0 / pixels)
        );
    }

    #[test]
    fn aspect_ratio_beyond_one_percent_is_not_measured() {
        let flat = |width: usize, height: usize| RgbImage {
            width,
            height,
            rgb: vec![100; width * height * 3],
        };
        // 400x201 against 400x200 differs by 0.5 %, 400x203 by 1.5 %.
        let within = compare_rgb_images(&flat(400, 200), &flat(400, 201));
        assert_eq!((within.status, within.peak), (PixelStatus::Same, Some(0.0)));
        let beyond = compare_rgb_images(&flat(400, 200), &flat(400, 203));
        assert_eq!((beyond.status, beyond.peak), (PixelStatus::Aspect, None));
    }

    fn missing_file_pairs(count: usize) -> Vec<(String, String)> {
        let dir = std::env::temp_dir().join("picurate-pixel-check-missing");
        (0..count)
            .map(|i| {
                let name = |side: &str| {
                    dir.join(format!("{side}{i}.png"))
                        .to_str()
                        .unwrap()
                        .to_owned()
                };
                (name("a"), name("b"))
            })
            .collect()
    }

    #[test]
    fn a_set_cancel_flag_stops_a_component_after_the_current_chunk() {
        let pair_count = PROGRESS_FLUSH_PAIRS * 3;
        let paths: Vec<String> = missing_file_pairs(pair_count + 1)
            .into_iter()
            .map(|(a, _)| a)
            .collect();
        let pairs: Vec<(usize, usize, usize)> = (0..pair_count).map(|k| (k, k, k + 1)).collect();
        let cancel = AtomicBool::new(false);
        let mut emitted = 0usize;
        check_component(&paths, &pairs, 1 << 20, &cancel, |chunk| {
            emitted += chunk.len();
            cancel.store(true, Ordering::Relaxed);
        });
        assert_eq!(emitted, PROGRESS_FLUSH_PAIRS);
    }

    #[test]
    fn a_cancelled_run_reports_every_pair_as_cancelled() {
        let pairs = missing_file_pairs(5);
        for workers in [1, 2] {
            let cancel = AtomicBool::new(true);
            let mut done = 0usize;
            let verdicts =
                check_pixel_pairs_parallel(&pairs, workers, 1 << 20, &cancel, |n| done += n);
            assert_eq!(done, 0, "{workers} workers");
            assert_eq!(verdicts.len(), pairs.len());
            for verdict in &verdicts {
                assert_eq!(verdict.status, PixelStatus::Error);
                assert_eq!(verdict.message, "cancelled", "{workers} workers");
            }
        }
    }
}
