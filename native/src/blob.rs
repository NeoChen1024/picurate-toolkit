use crate::error::{Error, Result};
use crate::ops::{Int8LinearWeight, LinearWeight, avx512_vnni_supported, pack_weight_panels};
use memmap2::Mmap;
use serde::Deserialize;
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Mutex;

const MAGIC: &[u8; 8] = b"PICRCPU1";
const HEADER_SIZE: usize = 80;
const VERSION: u32 = 2;

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AttachmentEntry {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlobMetadata {
    pub format: u32,
    pub model: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub config: serde_json::Value,
    #[serde(default)]
    pub extra: serde_json::Value,
}

pub struct TensorRef<'a> {
    pub data: &'a [f32],
    pub shape: &'a [usize],
}

#[cfg(target_os = "linux")]
struct HugeRam {
    ptr: *mut u8,
    used_len: usize,
    mapped_len: usize,
    hugepage_advised: bool,
}

#[cfg(target_os = "linux")]
impl HugeRam {
    fn new(used_len: usize) -> Result<Self> {
        const HUGE_ALIGN: usize = 2 * 1024 * 1024;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if page_size > 0 {
            page_size as usize
        } else {
            4096
        };
        let mapped_len = if used_len == 0 {
            page_size
        } else {
            used_len
                .checked_add(page_size - 1)
                .map(|value| value / page_size * page_size)
                .ok_or_else(|| Error::new("RAM blob length overflows page alignment"))?
        };
        let total_len = mapped_len
            .checked_add(HUGE_ALIGN)
            .ok_or_else(|| Error::new("RAM blob length overflows anonymous mapping"))?;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(Error::new(format!(
                "mmap aligned RAM blob: {}",
                std::io::Error::last_os_error()
            )));
        }
        let raw_addr = raw as usize;
        let aligned_addr = (raw_addr + HUGE_ALIGN - 1) & !(HUGE_ALIGN - 1);
        let prefix = aligned_addr - raw_addr;
        if prefix > 0 && unsafe { libc::munmap(raw, prefix) } != 0 {
            let error = std::io::Error::last_os_error();
            unsafe {
                libc::munmap(raw, total_len);
            }
            return Err(Error::new(format!("trim aligned RAM blob prefix: {error}")));
        }
        let suffix_start = aligned_addr + mapped_len;
        let total_end = raw_addr + total_len;
        if suffix_start < total_end
            && unsafe { libc::munmap(suffix_start as *mut libc::c_void, total_end - suffix_start) }
                != 0
        {
            let error = std::io::Error::last_os_error();
            unsafe {
                libc::munmap(aligned_addr as *mut libc::c_void, total_len - prefix);
            }
            return Err(Error::new(format!("trim aligned RAM blob suffix: {error}")));
        }
        let ptr = aligned_addr as *mut u8;
        let hugepage_advised =
            unsafe { libc::madvise(ptr as *mut libc::c_void, mapped_len, libc::MADV_HUGEPAGE) }
                == 0;
        // Populate before the file read so the first request never takes page faults. Older kernels
        // without MADV_POPULATE_WRITE fall back to touching one byte per page.
        if unsafe {
            libc::madvise(
                ptr as *mut libc::c_void,
                mapped_len,
                libc::MADV_POPULATE_WRITE,
            )
        } != 0
        {
            let mut offset = 0usize;
            while offset < mapped_len {
                unsafe {
                    ptr.add(offset).write_volatile(0);
                }
                offset += page_size;
            }
        }
        Ok(Self {
            ptr,
            used_len,
            mapped_len,
            hugepage_advised,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: the mapping is immutable after loading and lives for `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.used_len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self` is uniquely borrowed and the mapping covers `used_len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.used_len) }
    }

    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

#[cfg(target_os = "linux")]
impl Drop for HugeRam {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.mapped_len);
        }
    }
}

enum RamStorage {
    #[cfg(target_os = "linux")]
    Huge(HugeRam),
    #[cfg(not(target_os = "linux"))]
    Vec(Vec<u8>),
}

struct RamBytes(UnsafeCell<RamStorage>);

// SAFETY: bytes are immutable after construction except for guarded, one-time in-place weight repacking
// during model construction (`linear_exact`); readers only obtain slices after the write completes.
unsafe impl Send for RamBytes {}
unsafe impl Sync for RamBytes {}

impl RamBytes {
    fn new(storage: RamStorage) -> Self {
        Self(UnsafeCell::new(storage))
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `linear_exact` is the only writer and mutates disjoint bytes under `repacked`.
        unsafe {
            match &*self.0.get() {
                #[cfg(target_os = "linux")]
                RamStorage::Huge(huge) => huge.as_slice(),
                #[cfg(not(target_os = "linux"))]
                RamStorage::Vec(bytes) => bytes.as_slice(),
            }
        }
    }

    fn as_mut_ptr(&self) -> *mut u8 {
        // SAFETY: the backing allocation is owned by this cell and never reallocated after construction.
        unsafe {
            match &*self.0.get() {
                #[cfg(target_os = "linux")]
                RamStorage::Huge(huge) => huge.as_mut_ptr(),
                #[cfg(not(target_os = "linux"))]
                RamStorage::Vec(bytes) => bytes.as_ptr() as *mut u8,
            }
        }
    }
}

enum BlobBacking {
    Mmap(Mmap),
    Ram(RamBytes),
}

struct ParsedBlob {
    metadata: BlobMetadata,
    entries: Vec<TensorEntry>,
    index: HashMap<String, usize>,
    attachments: Vec<AttachmentEntry>,
    attachment_index: HashMap<String, usize>,
    data_offset: u64,
}

/// Model artifact: fixed header, JSON metadata, tensor directory, attachment directory and aligned data.
/// Version 2 stores weights and raw attachments (such as `tokenizer.json`) in one self-contained file.
/// `open` maps it read-only (row-major weights); `load_ram` reads it into memory and repacks linear
/// weights in place once when models request them.
pub struct Blob {
    backing: BlobBacking,
    metadata: BlobMetadata,
    entries: Vec<TensorEntry>,
    index: HashMap<String, usize>,
    attachments: Vec<AttachmentEntry>,
    attachment_index: HashMap<String, usize>,
    data_offset: u64,
    packed_mode: bool,
    repacked: Mutex<Vec<bool>>,
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("header bounds"))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("header bounds"))
}

fn slice_bounds(len: usize, offset: u64, size: u64, label: &str) -> Result<(usize, usize)> {
    let start = usize::try_from(offset)
        .map_err(|_| Error::new(format!("{label} offset overflows usize")))?;
    let length =
        usize::try_from(size).map_err(|_| Error::new(format!("{label} size overflows usize")))?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| Error::new(format!("{label} range overflows usize")))?;
    if end > len {
        return Err(Error::new(format!(
            "{label} range {start}..{end} exceeds file length {len}"
        )));
    }
    Ok((start, end))
}

fn parse_blob(bytes: &[u8], label: &str) -> Result<ParsedBlob> {
    if bytes.len() < HEADER_SIZE {
        return Err(Error::new(format!(
            "{label}: file is too small for a blob header"
        )));
    }
    if &bytes[..8] != MAGIC {
        return Err(Error::new(format!("{label}: bad blob magic")));
    }
    let version = read_u32(bytes, 8);
    if version != VERSION {
        return Err(Error::new(format!(
            "unsupported blob version {version}; expected {VERSION} (regenerate with native/tools/pack_model.py)"
        )));
    }
    let meta_offset = read_u64(bytes, 16);
    let meta_len = read_u64(bytes, 24);
    let dir_offset = read_u64(bytes, 32);
    let dir_len = read_u64(bytes, 40);
    let attachment_dir_offset = read_u64(bytes, 48);
    let attachment_dir_len = read_u64(bytes, 56);
    let data_offset = read_u64(bytes, 64);
    let file_size = read_u64(bytes, 72);
    if meta_offset < HEADER_SIZE as u64 {
        return Err(Error::new("metadata overlaps the blob header"));
    }
    let (meta_start, meta_end) = slice_bounds(bytes.len(), meta_offset, meta_len, "metadata")?;
    let (dir_start, dir_end) = slice_bounds(bytes.len(), dir_offset, dir_len, "tensor directory")?;
    let (attachment_start, attachment_end) = slice_bounds(
        bytes.len(),
        attachment_dir_offset,
        attachment_dir_len,
        "attachment directory",
    )?;
    if u64::try_from(bytes.len()).ok() != Some(file_size) {
        return Err(Error::new(format!(
            "blob file size mismatch: header says {file_size}, file has {}",
            bytes.len()
        )));
    }
    let directories_end = dir_end.max(attachment_end) as u64;
    if data_offset % 64 != 0 || data_offset < directories_end {
        return Err(Error::new(
            "blob data offset must be 64-byte aligned and after the directories",
        ));
    }

    let metadata: BlobMetadata = serde_json::from_slice(&bytes[meta_start..meta_end])?;
    if metadata.format != 1 {
        return Err(Error::new(format!(
            "unsupported blob metadata format {}",
            metadata.format
        )));
    }

    let entries: Vec<TensorEntry> = serde_json::from_slice(&bytes[dir_start..dir_end])?;
    let mut index = HashMap::with_capacity(entries.len());
    for (position, entry) in entries.iter().enumerate() {
        let element_bytes = match entry.dtype.as_str() {
            "f32" => 4u64,
            "i8" => 1u64,
            other => {
                return Err(Error::new(format!(
                    "tensor {}: unsupported dtype {} (supported: f32, i8)",
                    entry.name, other
                )));
            }
        };
        if entry.offset % element_bytes != 0 {
            return Err(Error::new(format!(
                "tensor {}: offset is not {}-byte aligned",
                entry.name, element_bytes
            )));
        }
        let elements = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| Error::new(format!("tensor {}: shape overflows", entry.name)))?;
        let expected = u64::try_from(elements)
            .ok()
            .and_then(|count| count.checked_mul(element_bytes))
            .ok_or_else(|| Error::new(format!("tensor {}: byte size overflows", entry.name)))?;
        if entry.bytes != expected {
            return Err(Error::new(format!(
                "tensor {}: directory bytes {} != shape-derived {}",
                entry.name, entry.bytes, expected
            )));
        }
        let absolute = data_offset
            .checked_add(entry.offset)
            .ok_or_else(|| Error::new(format!("tensor {}: offset overflows", entry.name)))?;
        slice_bounds(bytes.len(), absolute, entry.bytes, &entry.name)?;
        if index.insert(entry.name.clone(), position).is_some() {
            return Err(Error::new(format!("duplicate tensor name {}", entry.name)));
        }
    }

    let attachments: Vec<AttachmentEntry> =
        serde_json::from_slice(&bytes[attachment_start..attachment_end])?;
    let mut attachment_index = HashMap::with_capacity(attachments.len());
    for (position, entry) in attachments.iter().enumerate() {
        if entry.name.is_empty() {
            return Err(Error::new("attachment has an empty name"));
        }
        if entry.offset % 64 != 0 {
            return Err(Error::new(format!(
                "attachment {}: offset is not 64-byte aligned",
                entry.name
            )));
        }
        let absolute = data_offset
            .checked_add(entry.offset)
            .ok_or_else(|| Error::new(format!("attachment {}: offset overflows", entry.name)))?;
        slice_bounds(bytes.len(), absolute, entry.bytes, &entry.name)?;
        if attachment_index
            .insert(entry.name.clone(), position)
            .is_some()
        {
            return Err(Error::new(format!(
                "duplicate attachment name {}",
                entry.name
            )));
        }
    }

    Ok(ParsedBlob {
        metadata,
        entries,
        index,
        attachments,
        attachment_index,
        data_offset,
    })
}

impl Blob {
    fn from_parsed(backing: BlobBacking, packed_mode: bool, parsed: ParsedBlob) -> Self {
        let repacked = vec![false; parsed.entries.len()];
        Self {
            backing,
            metadata: parsed.metadata,
            entries: parsed.entries,
            index: parsed.index,
            attachments: parsed.attachments,
            attachment_index: parsed.attachment_index,
            data_offset: parsed.data_offset,
            packed_mode,
            repacked: Mutex::new(repacked),
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let parsed = parse_blob(&mmap[..], &path.display().to_string())?;
        Ok(Self::from_parsed(BlobBacking::Mmap(mmap), false, parsed))
    }

    /// Read the entire blob into owned RAM. On Linux this uses a 2 MiB-aligned anonymous mapping
    /// with `MADV_HUGEPAGE` and eager population before buffered file I/O. Linear weights are
    /// repacked in place when first requested through [`Blob::linear_exact`].
    pub fn load_ram(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let len =
            usize::try_from(file_len).map_err(|_| Error::new("RAM blob length overflows usize"))?;
        #[cfg(target_os = "linux")]
        let storage = {
            let mut huge = HugeRam::new(len)?;
            file.read_exact(huge.as_mut_slice())?;
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
            if std::env::var_os("PICURATE_CPU_MEMORY_REPORT").is_some() {
                eprintln!(
                    "ram blob {}: {} bytes, 2MiB-aligned anonymous mapping, MADV_HUGEPAGE advised={}",
                    path.display(),
                    len,
                    huge.hugepage_advised
                );
            }
            RamStorage::Huge(huge)
        };
        #[cfg(not(target_os = "linux"))]
        let storage = {
            let mut bytes = vec![0u8; len];
            file.read_exact(&mut bytes)?;
            RamStorage::Vec(bytes)
        };
        let storage = RamBytes::new(storage);
        let parsed = parse_blob(storage.as_slice(), &path.display().to_string())?;
        Ok(Self::from_parsed(BlobBacking::Ram(storage), true, parsed))
    }

    fn bytes(&self) -> &[u8] {
        match &self.backing {
            BlobBacking::Mmap(mmap) => &mmap[..],
            BlobBacking::Ram(ram) => ram.as_slice(),
        }
    }

    fn data_ptr(&self) -> *mut u8 {
        match &self.backing {
            BlobBacking::Mmap(_) => std::ptr::null_mut(),
            BlobBacking::Ram(ram) => ram.as_mut_ptr(),
        }
    }

    pub fn metadata(&self) -> &BlobMetadata {
        &self.metadata
    }

    /// Whether this blob was packed with W8A8 linear weights.
    pub fn is_w8a8_quantized(&self) -> bool {
        self.metadata
            .extra
            .get("quantization")
            .is_some_and(|value| !value.is_null())
    }

    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    pub fn tensor(&self, name: &str) -> Result<TensorRef<'_>> {
        let position = self
            .index
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(format!("missing tensor {name:?} in blob")))?;
        let entry = &self.entries[position];
        if entry.dtype != "f32" {
            return Err(Error::new(format!(
                "tensor {name}: dtype {} is not f32",
                entry.dtype
            )));
        }
        let start = usize::try_from(self.data_offset + entry.offset)
            .map_err(|_| Error::new(format!("tensor {name}: offset overflows usize")))?;
        let end = start + entry.bytes as usize;
        let raw = &self.bytes()[start..end];
        let data = bytemuck::try_cast_slice::<u8, f32>(raw)
            .map_err(|error| Error::new(format!("tensor {name}: invalid f32 slice: {error}")))?;
        Ok(TensorRef {
            data,
            shape: &entry.shape,
        })
    }

    fn tensor_bytes_exact(
        &self,
        name: &str,
        expected_shape: &[usize],
        expected_dtype: &str,
    ) -> Result<&[u8]> {
        let position = self
            .index
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(format!("missing tensor {name:?} in blob")))?;
        let entry = &self.entries[position];
        if entry.dtype != expected_dtype || entry.shape != expected_shape {
            return Err(Error::new(format!(
                "tensor {name}: dtype/shape {}/{:?} does not match expected {expected_dtype}/{:?}",
                entry.dtype, entry.shape, expected_shape
            )));
        }
        let start = usize::try_from(self.data_offset + entry.offset)
            .map_err(|_| Error::new(format!("tensor {name}: offset overflows usize")))?;
        let end = start + entry.bytes as usize;
        Ok(&self.bytes()[start..end])
    }

    pub fn i8_exact(&self, name: &str, expected_shape: &[usize]) -> Result<&[i8]> {
        let raw = self.tensor_bytes_exact(name, expected_shape, "i8")?;
        bytemuck::try_cast_slice::<u8, i8>(raw)
            .map_err(|error| Error::new(format!("tensor {name}: invalid i8 slice: {error}")))
    }

    pub fn tensor_exact(&self, name: &str, expected_shape: &[usize]) -> Result<&[f32]> {
        let tensor = self.tensor(name)?;
        if tensor.shape != expected_shape {
            return Err(Error::new(format!(
                "tensor {name}: shape {:?} does not match expected {expected_shape:?}",
                tensor.shape
            )));
        }
        Ok(tensor.data)
    }

    fn repack_linear(&self, position: usize, out_dim: usize, in_dim: usize) -> Result<()> {
        let entry = &self.entries[position];
        let start = usize::try_from(self.data_offset + entry.offset)
            .map_err(|_| Error::new(format!("tensor {}: offset overflows usize", entry.name)))?;
        let len = out_dim * in_dim;
        let ptr = unsafe { self.data_ptr().add(start) } as *mut f32;
        let mut packed = vec![0.0f32; len];
        unsafe {
            let source = std::slice::from_raw_parts(ptr, len);
            pack_weight_panels(source, out_dim, in_dim, &mut packed);
            std::ptr::copy_nonoverlapping(packed.as_ptr(), ptr, len);
        }
        Ok(())
    }

    /// Validate a linear weight tensor and return it in the blob's runtime layout. In `load_ram`
    /// blobs, 2-D weights whose output dimension is a multiple of 16 are repacked in place once;
    /// mmap blobs keep row-major weights.
    pub fn linear_exact(&self, name: &str, expected_shape: &[usize]) -> Result<LinearWeight<'_>> {
        let quant_name = format!("{name}.int8_packed");
        if self.index.contains_key(&quant_name) {
            if !avx512_vnni_supported() {
                return Err(Error::new(format!(
                    "INT8 tensor {name} requires AVX512 VNNI support"
                )));
            }
            if expected_shape.len() != 2
                || expected_shape[0] % 16 != 0
                || expected_shape[1] % 4 != 0
            {
                return Err(Error::new(format!(
                    "INT8 tensor {name}: shape {expected_shape:?} must have out%16==0 and in%4==0"
                )));
            }
            let out_dim = expected_shape[0];
            let in_dim = expected_shape[1];
            let packed = self.i8_exact(&quant_name, expected_shape)?;
            let scales = self.tensor_exact(&format!("{name}.weight_scale"), &[out_dim])?;
            let colsums = self.tensor_exact(&format!("{name}.weight_colsum"), &[out_dim])?;
            let smooth_inv = self.tensor_exact(&format!("{name}.smooth_inv"), &[in_dim])?;
            return Ok(LinearWeight::Int8Vnni(Int8LinearWeight {
                packed,
                scales,
                colsums,
                smooth_inv,
                out_dim,
                in_dim,
            }));
        }
        let position = self
            .index
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(format!("missing tensor {name:?} in blob")))?;
        let entry = &self.entries[position];
        if entry.shape != expected_shape {
            return Err(Error::new(format!(
                "tensor {name}: shape {:?} does not match expected {expected_shape:?}",
                entry.shape
            )));
        }
        let data = self.tensor_exact(name, expected_shape)?;
        if !self.packed_mode || expected_shape.len() != 2 || expected_shape[0] % 16 != 0 {
            return Ok(LinearWeight::RowMajor(data));
        }
        let out_dim = expected_shape[0];
        let in_dim = expected_shape[1];
        {
            let mut flags = self
                .repacked
                .lock()
                .map_err(|_| Error::new("blob repack lock poisoned"))?;
            if !flags[position] {
                self.repack_linear(position, out_dim, in_dim)?;
                flags[position] = true;
            }
        }
        let start = usize::try_from(self.data_offset + entry.offset)
            .map_err(|_| Error::new(format!("tensor {name}: offset overflows usize")))?;
        let end = start + entry.bytes as usize;
        let raw = &self.bytes()[start..end];
        let data = bytemuck::try_cast_slice::<u8, f32>(raw)
            .map_err(|error| Error::new(format!("tensor {name}: invalid f32 slice: {error}")))?;
        Ok(LinearWeight::PackedPanels16(data))
    }

    /// Raw bytes of a named attachment (for example `tokenizer.json`).
    pub fn attachment(&self, name: &str) -> Result<&[u8]> {
        let position = self
            .attachment_index
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(format!("missing attachment {name:?} in blob")))?;
        let entry = &self.attachments[position];
        let start = usize::try_from(self.data_offset + entry.offset)
            .map_err(|_| Error::new(format!("attachment {name}: offset overflows usize")))?;
        let length = usize::try_from(entry.bytes)
            .map_err(|_| Error::new(format!("attachment {name}: size overflows usize")))?;
        Ok(&self.bytes()[start..start + length])
    }
}
