//! 2 MiB-aligned anonymous RAM buffer with Linux Transparent HugePage advice.

use crate::error::{Error, Result};
use std::fs::File;
use std::io::Read;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::Path;

#[cfg(target_os = "linux")]
pub struct HugeBuffer {
    ptr: *mut u8,
    used_len: usize,
    mapped_len: usize,
    hugepage_advised: bool,
}

#[cfg(target_os = "linux")]
// SAFETY: `HugeBuffer` owns its anonymous `mmap` exclusively and exposes only `&[u8]` once constructed.
unsafe impl Send for HugeBuffer {}
#[cfg(target_os = "linux")]
unsafe impl Sync for HugeBuffer {}

#[cfg(target_os = "linux")]
impl HugeBuffer {
    fn allocate(used_len: usize) -> Result<Self> {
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
                .ok_or_else(|| Error::new("RAM buffer length overflows page alignment"))?
        };
        let total_len = mapped_len
            .checked_add(HUGE_ALIGN)
            .ok_or_else(|| Error::new("RAM buffer length overflows anonymous mapping"))?;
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
                "mmap aligned RAM buffer: {}",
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
            return Err(Error::new(format!(
                "trim aligned RAM buffer prefix: {error}"
            )));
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
            return Err(Error::new(format!(
                "trim aligned RAM buffer suffix: {error}"
            )));
        }
        let ptr = aligned_addr as *mut u8;
        let hugepage_advised =
            unsafe { libc::madvise(ptr as *mut libc::c_void, mapped_len, libc::MADV_HUGEPAGE) }
                == 0;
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

    pub fn read_file(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let len = usize::try_from(file_len)
            .map_err(|_| Error::new("RAM buffer length overflows usize"))?;
        let buffer = Self::allocate(len)?;
        // SAFETY: `buffer` is uniquely owned here and `ptr..ptr+used_len` is valid writable memory.
        let slice = unsafe { std::slice::from_raw_parts_mut(buffer.ptr, buffer.used_len) };
        file.read_exact(slice)?;
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        if std::env::var_os("PICURATE_CPU_MEMORY_REPORT").is_some() {
            eprintln!(
                "ram weights {}: {} bytes, 2MiB-aligned anonymous mapping, MADV_HUGEPAGE advised={}",
                path.display(),
                len,
                buffer.hugepage_advised
            );
        }
        Ok(buffer)
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: memory is immutable after `read_file` and valid for `self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.used_len) }
    }
}

#[cfg(target_os = "linux")]
impl Drop for HugeBuffer {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.mapped_len);
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub struct HugeBuffer(Vec<u8>);

#[cfg(not(target_os = "linux"))]
impl HugeBuffer {
    pub fn read_file(path: &Path) -> Result<Self> {
        Ok(Self(std::fs::read(path)?))
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}
