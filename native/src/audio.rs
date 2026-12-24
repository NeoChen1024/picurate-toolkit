//! Pure-Rust audio decoding (`symphonia`), sinc resampling (`rubato`), and Gemma 4 / EmbeddingGemma 2
//! USM Log-Mel feature extraction (`realfft`).

use crate::error::{Error, Result};
use realfft::RealFftPlanner;
use rubato::{
    FftFixedIn, Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType,
    WindowFunction, calculate_cutoff,
};
use std::fmt;
use std::io::Cursor;
use std::sync::OnceLock;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const GEMMA_AUDIO_SAMPLE_RATE: u32 = 16_000;
pub const DEFAULT_MAX_AUDIO_SECONDS: f32 = 30.0;
pub const GEMMA_AUDIO_PAD_MULTIPLE: usize = 128;
pub const MIN_AUDIO_SAMPLE_RATE: u32 = 1_000;
pub const MAX_AUDIO_SAMPLE_RATE: u32 = 768_000;
const MAX_PCM_AMPLITUDE: f32 = 1.0e6;
const MAX_INITIAL_PCM_RESERVE_SAMPLES: usize = 4 * 1024 * 1024;

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected decoder panic".to_owned()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AudioFrontendConfig {
    pub sampling_rate: u32,
    pub feature_size: usize,
    pub fft_length: usize,
    pub frame_length: usize,
    pub hop_length: usize,
    pub min_frequency: f64,
    pub max_frequency: f64,
    pub mel_floor: f64,
    pub pad_to_multiple_of: usize,
}

impl Default for AudioFrontendConfig {
    fn default() -> Self {
        Self {
            sampling_rate: GEMMA_AUDIO_SAMPLE_RATE,
            feature_size: 128,
            fft_length: 512,
            frame_length: 320,
            hop_length: 160,
            min_frequency: 0.0,
            max_frequency: 8000.0,
            mel_floor: 0.001,
            pad_to_multiple_of: GEMMA_AUDIO_PAD_MULTIPLE,
        }
    }
}

/// Compact Stage-1 preprocessed audio features (`[num_mel_frames, feature_size]` Log-Mel + mask).
///
/// At the 30-second default cap (`480,000` samples at 16 kHz), `num_mel_frames == 2,999`, so this
/// struct occupies ~1.47 MiB instead of unbounded multi-channel high-sample-rate PCM buffers.
#[derive(Debug, Clone)]
pub struct GemmaPreprocessedAudio {
    pub input_features: Vec<f32>,
    pub input_features_mask: Vec<u8>,
    pub num_mel_frames: usize,
    pub feature_size: usize,
    pub num_subsampled_frames: usize,
    pub num_soft_tokens: usize,
}

impl GemmaPreprocessedAudio {
    pub fn byte_footprint(&self) -> usize {
        self.input_features
            .len()
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_add(self.input_features_mask.len())
            .saturating_add(64)
    }
}

#[derive(Debug)]
pub enum AudioDecodeError {
    TooLong { seconds: f32, max_seconds: f32 },
    Invalid(String),
}

impl fmt::Display for AudioDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLong {
                seconds,
                max_seconds,
            } => write!(
                f,
                "audio duration ({seconds:.2}s) exceeds server limit ({max_seconds:.2}s)"
            ),
            Self::Invalid(msg) => f.write_str(msg),
        }
    }
}

impl From<AudioDecodeError> for Error {
    fn from(err: AudioDecodeError) -> Self {
        match &err {
            AudioDecodeError::TooLong { .. } => Error::too_large(err.to_string()),
            AudioDecodeError::Invalid(_) => Error::invalid_input(err.to_string()),
        }
    }
}

struct MelTables {
    window: Vec<f32>,
    /// Row-major `[feature_size, num_freq_bins]` non-zero `(bin_idx, weight_f64)` spans for fast dot products.
    filters: Vec<(usize, Vec<f64>)>,
    num_freq_bins: usize,
    feature_size: usize,
}

fn hertz_to_mel_htk(freq: f64) -> f64 {
    2595.0 * (1.0 + freq / 700.0).log10()
}

fn mel_to_hertz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

fn build_mel_tables(cfg: &AudioFrontendConfig) -> Result<MelTables> {
    if cfg.sampling_rate == 0
        || cfg.feature_size == 0
        || cfg.frame_length == 0
        || cfg.hop_length == 0
        || cfg.fft_length < cfg.frame_length
        || !cfg.fft_length.is_power_of_two()
    {
        return Err(Error::new("invalid Gemma audio frontend geometry"));
    }
    if cfg.min_frequency < 0.0 || cfg.min_frequency > cfg.max_frequency {
        return Err(Error::new("invalid Gemma audio frequency range"));
    }

    // Periodic Hann window: `0.5 - 0.5 * cos(2 * pi * n / frame_length)` in f64, cast to f32
    // (matches `transformers.audio_utils.window_function(frame_length, "hann", periodic=True)`).
    let mut window = Vec::with_capacity(cfg.frame_length);
    let two_pi = 2.0 * std::f64::consts::PI;
    let denom = cfg.frame_length as f64;
    for n in 0..cfg.frame_length {
        let w = 0.5 - 0.5 * (two_pi * (n as f64) / denom).cos();
        window.push(w as f32);
    }

    // HTK triangular Mel filterbank in Hz space (`norm = None`, `triangularize_in_mel_space = False`),
    // matching `transformers.audio_utils.mel_filter_bank(..., mel_scale="htk", dtype=np.float64)`.
    let num_freq_bins = cfg.fft_length / 2 + 1;
    let mel_min = hertz_to_mel_htk(cfg.min_frequency);
    let mel_max = hertz_to_mel_htk(cfg.max_frequency);
    let n_pts = cfg.feature_size + 2;
    let mut filter_freqs = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let frac = (i as f64) / ((n_pts - 1) as f64);
        let mel = mel_min + (mel_max - mel_min) * frac;
        filter_freqs.push(mel_to_hertz_htk(mel));
    }

    let nyquist = (cfg.sampling_rate / 2) as f64;
    let mut fft_freqs = Vec::with_capacity(num_freq_bins);
    for b in 0..num_freq_bins {
        let frac = (b as f64) / ((num_freq_bins - 1) as f64);
        fft_freqs.push(nyquist * frac);
    }

    let mut filters = Vec::with_capacity(cfg.feature_size);
    for m in 0..cfg.feature_size {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let d_left = f_center - f_left;
        let d_right = f_right - f_center;
        let mut start_bin: Option<usize> = None;
        let mut weights = Vec::new();
        for (b, &ff) in fft_freqs.iter().enumerate() {
            let down = (ff - f_left) / d_left;
            let up = (f_right - ff) / d_right;
            let val = 0.0_f64.max(down.min(up));
            if val > 0.0 {
                if start_bin.is_none() {
                    start_bin = Some(b);
                }
                weights.push(val);
            } else if start_bin.is_some() {
                break;
            }
        }
        filters.push((start_bin.unwrap_or(0), weights));
    }

    Ok(MelTables {
        window,
        filters,
        num_freq_bins,
        feature_size: cfg.feature_size,
    })
}

fn default_mel_tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        build_mel_tables(&AudioFrontendConfig::default()).expect("valid default Gemma Mel tables")
    })
}

fn is_default_frontend(cfg: &AudioFrontendConfig) -> bool {
    let def = AudioFrontendConfig::default();
    cfg.sampling_rate == def.sampling_rate
        && cfg.feature_size == def.feature_size
        && cfg.fft_length == def.fft_length
        && cfg.frame_length == def.frame_length
        && cfg.hop_length == def.hop_length
        && cfg.min_frequency.to_bits() == def.min_frequency.to_bits()
        && cfg.max_frequency.to_bits() == def.max_frequency.to_bits()
}

/// Compute subsampled Conformer sequence length and valid soft-token count after the two
/// stride-2 `Gemma4AudioSubSampleConvProjection` stages (`mask = mask[::2]` twice).
pub fn subsampled_audio_lengths(mel_mask: &[u8]) -> (usize, usize) {
    if mel_mask.is_empty() {
        return (0, 0);
    }
    let t1 = (mel_mask.len() - 1) / 2 + 1;
    let t2 = (t1 - 1) / 2 + 1;
    let valid = mel_mask
        .iter()
        .step_by(4)
        .take(t2)
        .filter(|&&v| v != 0)
        .count();
    (t2, valid)
}

fn normalize_format_hint(raw: &str) -> Option<&str> {
    let trimmed = raw.trim().trim_start_matches('.');
    if trimmed.is_empty() {
        return None;
    }
    // Strip MIME prefix if a caller passed e.g. `audio/flac` or `audio/mpeg`.
    let sub = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let clean = sub.split(';').next().unwrap_or(sub).trim();
    match clean {
        "mpeg" | "mpga" => Some("mp3"),
        "x-wav" | "wave" => Some("wav"),
        "x-flac" => Some("flac"),
        "x-m4a" | "mp4" => Some("m4a"),
        "x-aiff" => Some("aiff"),
        other if !other.is_empty() => Some(other),
        _ => None,
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

fn drive_resampler<R: Resampler<f32>>(
    resampler: &mut R,
    samples: &[f32],
    expected_len: usize,
) -> Result<Vec<f32>> {
    let delay = resampler.output_delay();
    let mut raw_out = Vec::with_capacity(expected_len + delay + resampler.output_frames_max());
    let mut pos = 0usize;
    while pos < samples.len() {
        let need = resampler.input_frames_next();
        if pos + need <= samples.len() {
            let block = resampler
                .process(&[&samples[pos..pos + need]], None)
                .map_err(|err| Error::new(format!("audio resample failed: {err}")))?;
            raw_out.extend_from_slice(&block[0]);
            pos += need;
        } else {
            let block = resampler
                .process_partial(Some(&[&samples[pos..]]), None)
                .map_err(|err| Error::new(format!("audio tail resample failed: {err}")))?;
            raw_out.extend_from_slice(&block[0]);
            pos = samples.len();
        }
    }
    for _ in 0..8 {
        if raw_out.len() >= delay + expected_len {
            break;
        }
        let block = resampler
            .process_partial::<&[f32]>(None, None)
            .map_err(|err| Error::new(format!("audio flush resample failed: {err}")))?;
        if block[0].is_empty() {
            break;
        }
        raw_out.extend_from_slice(&block[0]);
    }

    let mut trimmed = Vec::with_capacity(expected_len);
    if raw_out.len() > delay {
        let available = &raw_out[delay..];
        let take = available.len().min(expected_len);
        trimmed.extend_from_slice(&available[..take]);
    }
    if trimmed.len() < expected_len {
        trimmed.resize(expected_len, 0.0);
    }
    Ok(trimmed)
}

fn resample_mono_rubato(samples: &[f32], src_rate: u32, dst_rate: u32) -> Result<Vec<f32>> {
    if src_rate == dst_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let ratio = (dst_rate as f64) / (src_rate as f64);
    let expected_u128 = (samples.len() as u128)
        .saturating_mul(dst_rate as u128)
        .div_ceil(src_rate as u128);
    let expected_len = usize::try_from(expected_u128)
        .map_err(|_| Error::invalid_input("resampled audio length overflow"))?;
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    let chunk_size = samples.len().clamp(256, 2048);
    let g = gcd_u32(src_rate, dst_rate);
    let min_in = (src_rate / g) as usize;
    let min_out = (dst_rate / g) as usize;
    if min_in <= 2048 && min_out <= 2048 {
        // Choose an even power-of-two multiple of `min_in` so `fft_size_in` and `fft_size_out`
        // are both even (exact integer `fft_size_out / 2` group delay, zero 0.5-sample shift,
        // and fast radix-2 FFT factors).
        let mult = 2 * (512usize.div_ceil(2 * min_in)).next_power_of_two();
        let fft_chunk_in = mult * min_in;
        let mut fft_resampler =
            FftFixedIn::<f32>::new(src_rate as usize, dst_rate as usize, fft_chunk_in, 1, 1)
                .map_err(|err| {
                    Error::new(format!(
                        "build FFT audio resampler ({src_rate} -> {dst_rate} Hz): {err}"
                    ))
                })?;
        return drive_resampler(&mut fft_resampler, samples, expected_len);
    }

    let window = WindowFunction::BlackmanHarris2;
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: calculate_cutoff(256, window),
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 256,
        window,
    };
    let mut sinc_resampler =
        SincFixedIn::<f32>::new(ratio, 1.0, params, chunk_size, 1).map_err(|err| {
            Error::new(format!(
                "build sinc audio resampler ({src_rate} -> {dst_rate} Hz): {err}"
            ))
        })?;
    drive_resampler(&mut sinc_resampler, samples, expected_len)
}

/// Decode compressed or PCM audio bytes (`WAV`, `FLAC`, `MP3`, `OGG/Vorbis`, `M4A/AAC`, `AIFF`)
/// into 16 kHz mono `f32` waveform samples without external C/FFmpeg dependencies.
///
/// - When `src_rate == 16_000`, mono samples pass through bit-exact without resampling.
/// - Multi-channel audio is downmixed to mono via channel arithmetic mean before resampling.
/// - When `reject_over_limit == true`, packet decoding aborts early with [`AudioDecodeError::TooLong`]
///   as soon as the decoded frame count exceeds `max_seconds`.
/// - When `reject_over_limit == false`, audio longer than `max_seconds` is truncated at `max_seconds`
///   (matching `Gemma4AudioFeatureExtractor(max_length=..., truncation=True)`).
pub fn decode_audio_mono_16k_owned(
    bytes: Vec<u8>,
    format_hint: Option<&str>,
    max_seconds: f32,
    reject_over_limit: bool,
) -> std::result::Result<Vec<f32>, AudioDecodeError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_audio_mono_16k_inner(bytes, format_hint, max_seconds, reject_over_limit)
    }))
    .unwrap_or_else(|payload| {
        Err(AudioDecodeError::Invalid(format!(
            "malformed audio stream triggered decoder panic: {}",
            panic_payload_message(payload)
        )))
    })
}

fn validate_sample_rate(rate: u32) -> std::result::Result<(), AudioDecodeError> {
    if !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&rate) {
        return Err(AudioDecodeError::Invalid(format!(
            "unsupported audio sample rate {rate} Hz (supported range: {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE} Hz)"
        )));
    }
    Ok(())
}

fn decode_audio_mono_16k_inner(
    bytes: Vec<u8>,
    format_hint: Option<&str>,
    max_seconds: f32,
    reject_over_limit: bool,
) -> std::result::Result<Vec<f32>, AudioDecodeError> {
    if bytes.is_empty() {
        return Err(AudioDecodeError::Invalid("audio data is empty".to_owned()));
    }
    if !max_seconds.is_finite() || max_seconds <= 0.0 {
        return Err(AudioDecodeError::Invalid(
            "max_audio_seconds must be positive and finite".to_owned(),
        ));
    }
    let encoded_len = bytes.len();

    let mut hint = Hint::new();
    if let Some(ext) = format_hint.and_then(normalize_format_hint) {
        hint.with_extension(ext);
    }

    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|err| {
            AudioDecodeError::Invalid(format!("unsupported or corrupt audio container: {err}"))
        })?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| AudioDecodeError::Invalid("no supported audio track found".to_owned()))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    if let Some(sr) = codec_params.sample_rate {
        validate_sample_rate(sr)?;
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|err| AudioDecodeError::Invalid(format!("unsupported audio codec: {err}")))?;

    let mut stream_rate: Option<u32> = codec_params.sample_rate;
    let mut max_src_frames: Option<usize> =
        stream_rate.map(|sr| ((max_seconds as f64) * (sr as f64)).round() as usize);

    // Pre-check container frame count only when rejecting over-limit streams AND n_frames is known;
    // wait to verify via actual decoded packets as well because container headers can be approximate.
    let mut mono_src: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => {
                return Err(AudioDecodeError::Invalid(format!(
                    "audio packet read failed: {err}"
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::IoError(io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => {
                return Err(AudioDecodeError::Invalid(format!(
                    "audio packet decode failed: {err}"
                )));
            }
        };

        let spec = *decoded.spec();
        validate_sample_rate(spec.rate)?;
        match stream_rate {
            None => {
                stream_rate = Some(spec.rate);
                max_src_frames = Some(((max_seconds as f64) * (spec.rate as f64)).round() as usize);
            }
            Some(prev) if prev != spec.rate => {
                return Err(AudioDecodeError::Invalid(format!(
                    "variable sample rate mid-stream ({prev} -> {} Hz) is not supported",
                    spec.rate
                )));
            }
            Some(_) => {}
        }

        let channels = spec.channels.count();
        if channels == 0 {
            return Err(AudioDecodeError::Invalid(
                "decoded audio has 0 channels".to_owned(),
            ));
        }
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }

        let limit = max_src_frames.expect("sample rate initialized");
        if mono_src.is_empty() {
            // Bound initial reservation by encoded payload size and a small fixed ceiling so
            // forged container headers (`n_frames`, `sample_rate`) cannot trigger multi-GiB reserves.
            let reserve_cap = limit
                .min((spec.rate as usize).saturating_mul(4))
                .min(encoded_len.saturating_mul(2))
                .min(MAX_INITIAL_PCM_RESERVE_SAMPLES);
            let reserve = codec_params
                .n_frames
                .map_or(reserve_cap, |n| (n as usize).min(reserve_cap));
            mono_src.reserve(reserve);
        }

        if reject_over_limit && mono_src.len().saturating_add(frames) > limit {
            let est_secs = (mono_src.len().saturating_add(frames) as f64 / spec.rate as f64) as f32;
            return Err(AudioDecodeError::TooLong {
                seconds: est_secs,
                max_seconds,
            });
        }

        let cap = decoded.capacity();
        if sample_buf.as_ref().is_none_or(|b| b.capacity() < cap) {
            sample_buf = Some(SampleBuffer::<f32>::new(cap as u64, spec));
        }
        let sbuf = sample_buf.as_mut().expect("sample buffer allocated");
        sbuf.copy_interleaved_ref(decoded);
        let interleaved = sbuf.samples();
        debug_assert_eq!(interleaved.len(), frames * channels);

        let take_frames = if reject_over_limit {
            frames
        } else {
            frames.min(limit.saturating_sub(mono_src.len()))
        };

        if channels == 1 {
            let slice = &interleaved[..take_frames];
            if slice
                .iter()
                .any(|v| !v.is_finite() || v.abs() > MAX_PCM_AMPLITUDE)
            {
                return Err(AudioDecodeError::Invalid(
                    "decoded audio contains non-finite or out-of-range PCM samples".to_owned(),
                ));
            }
            mono_src.extend_from_slice(slice);
        } else {
            let inv_ch = 1.0 / (channels as f64);
            for frame in interleaved[..take_frames * channels].chunks_exact(channels) {
                let mut sum = 0.0f64;
                for &s in frame {
                    if !s.is_finite() || s.abs() > MAX_PCM_AMPLITUDE {
                        return Err(AudioDecodeError::Invalid(
                            "decoded audio contains non-finite or out-of-range PCM samples"
                                .to_owned(),
                        ));
                    }
                    sum += s as f64;
                }
                let downmixed = (sum * inv_ch) as f32;
                if !downmixed.is_finite() {
                    return Err(AudioDecodeError::Invalid(
                        "decoded audio contains non-finite downmixed PCM samples".to_owned(),
                    ));
                }
                mono_src.push(downmixed);
            }
        }

        if !reject_over_limit && mono_src.len() >= limit {
            break;
        }
    }

    if mono_src.is_empty() {
        return Err(AudioDecodeError::Invalid(
            "audio stream contains no decodable samples".to_owned(),
        ));
    }
    let src_rate = stream_rate.ok_or_else(|| {
        AudioDecodeError::Invalid("audio stream did not report a sample rate".to_owned())
    })?;

    let mut mono_16k = if src_rate == GEMMA_AUDIO_SAMPLE_RATE {
        mono_src
    } else {
        resample_mono_rubato(&mono_src, src_rate, GEMMA_AUDIO_SAMPLE_RATE)
            .map_err(|err| AudioDecodeError::Invalid(err.to_string()))?
    };

    // Source packet frame count already enforced `reject_over_limit` against `max_src_frames`;
    // trim any 1-sample `div_ceil` boundary tail to `max_16k`.
    let max_16k = ((max_seconds as f64) * (GEMMA_AUDIO_SAMPLE_RATE as f64)).round() as usize;
    if mono_16k.len() > max_16k {
        mono_16k.truncate(max_16k);
    }
    Ok(mono_16k)
}

pub fn decode_audio_mono_16k(
    bytes: &[u8],
    format_hint: Option<&str>,
    max_seconds: f32,
    reject_over_limit: bool,
) -> std::result::Result<Vec<f32>, AudioDecodeError> {
    decode_audio_mono_16k_owned(bytes.to_vec(), format_hint, max_seconds, reject_over_limit)
}

/// Extract Gemma 4 / EmbeddingGemma 2 Log-Mel spectrogram and frame validity mask from 16 kHz mono `f32` PCM.
///
/// Matches `transformers.models.gemma4.feature_extraction_gemma4.Gemma4AudioFeatureExtractor`:
/// - Right-pads to `pad_to_multiple_of` (`128`),
/// - Prepends `pad_left = frame_length / 2` (`160`) semicausal zeros,
/// - Unfolds windows of `frame_length + 1` (`321`) with step `hop_length` (`160`) and slices `..320`,
/// - Applies periodic Hann window + 512-point RFFT (`complex64` magnitude) + `f64` HTK `[257, 128]` Mel filterbank,
/// - Computes `ln(mel + mel_floor)` -> `f32`, masks frames where `m * hop + frame_length >= real_len + pad_left`,
///   and zeros out masked Mel rows.
pub fn extract_gemma_log_mel(
    samples_16k: &[f32],
    cfg: &AudioFrontendConfig,
) -> Result<GemmaPreprocessedAudio> {
    if samples_16k.is_empty() {
        return Err(Error::invalid_input("audio waveform is empty"));
    }
    if samples_16k
        .iter()
        .any(|v| !v.is_finite() || v.abs() > MAX_PCM_AMPLITUDE)
    {
        return Err(Error::invalid_input(
            "audio waveform contains non-finite or out-of-range samples",
        ));
    }
    let owned_tables;
    let tables = if is_default_frontend(cfg) {
        default_mel_tables()
    } else {
        owned_tables = build_mel_tables(cfg)?;
        &owned_tables
    };

    let real_len = samples_16k.len();
    let pad_mult = cfg.pad_to_multiple_of.max(1);
    let padded_len = real_len.next_multiple_of(pad_mult);
    let pad_left = cfg.frame_length / 2;
    let total_wave_len = pad_left + padded_len;
    let frame_size_for_unfold = cfg.frame_length + 1;
    if total_wave_len < frame_size_for_unfold {
        return Err(Error::invalid_input(
            "audio clip is too short to form a single STFT frame",
        ));
    }
    let num_mel_frames = (total_wave_len - frame_size_for_unfold) / cfg.hop_length + 1;
    let feat_dim = tables.feature_size;

    // Run the 512-point RFFT in `f64` to match NumPy pocketfft's `f64` butterfly accumulation,
    // then round magnitudes through `f32` (`np.abs(complex64)`) before the `f64` Mel filterbank dot product.
    let mut planner = RealFftPlanner::<f64>::new();
    let rfft = planner.plan_fft_forward(cfg.fft_length);
    let mut fft_in = rfft.make_input_vec();
    let mut spectrum = rfft.make_output_vec();
    let mut scratch = rfft.make_scratch_vec();
    let mut mags = vec![0.0f64; tables.num_freq_bins];

    let mut input_features = vec![0.0f32; num_mel_frames * feat_dim];
    let mut input_features_mask = vec![0u8; num_mel_frames];

    let valid_limit = pad_left + real_len;
    for m in 0..num_mel_frames {
        let start = m * cfg.hop_length;
        let frame_end = start + frame_size_for_unfold - 1;
        let is_valid = frame_end >= pad_left && frame_end < valid_limit;
        if !is_valid {
            // Invalid frames have `input_features_mask[m] == 0` and their Mel row is multiplied by 0.
            continue;
        }
        input_features_mask[m] = 1;

        for k in 0..cfg.frame_length {
            let pos = start + k;
            let sample = if pos >= pad_left && pos < valid_limit {
                samples_16k[pos - pad_left]
            } else {
                0.0
            };
            fft_in[k] = (sample * tables.window[k]) as f64;
        }
        fft_in[cfg.frame_length..cfg.fft_length].fill(0.0);

        rfft.process_with_scratch(&mut fft_in, &mut spectrum, &mut scratch)
            .map_err(|err| Error::new(format!("audio 512-point RFFT failed: {err}")))?;

        for (dst, c) in mags.iter_mut().zip(spectrum.iter()) {
            let re = c.re as f32;
            let im = c.im as f32;
            let mag_f32 = (re * re + im * im).sqrt();
            *dst = mag_f32 as f64;
        }

        let out_row = &mut input_features[m * feat_dim..(m + 1) * feat_dim];
        for (col, (start_bin, weights)) in tables.filters.iter().enumerate() {
            let mut sum = 0.0f64;
            for (offset, &w) in weights.iter().enumerate() {
                sum += mags[start_bin + offset] * w;
            }
            out_row[col] = (sum + cfg.mel_floor).ln() as f32;
        }
    }

    let (num_subsampled_frames, num_soft_tokens) = subsampled_audio_lengths(&input_features_mask);
    if num_soft_tokens == 0 {
        return Err(Error::invalid_input(
            "audio clip is too short (< 161 samples at 16 kHz) to produce any audio token",
        ));
    }
    if input_features.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid_input(
            "extracted audio Log-Mel features contain non-finite values",
        ));
    }

    Ok(GemmaPreprocessedAudio {
        input_features,
        input_features_mask,
        num_mel_frames,
        feature_size: feat_dim,
        num_subsampled_frames,
        num_soft_tokens,
    })
}

/// Full Stage-1 audio pipeline: decode -> mono downmix -> 16 kHz resample -> Log-Mel spectrogram.
pub fn preprocess_gemma_audio_owned(
    bytes: Vec<u8>,
    format_hint: Option<&str>,
    max_seconds: f32,
    reject_over_limit: bool,
    cfg: &AudioFrontendConfig,
) -> std::result::Result<GemmaPreprocessedAudio, AudioDecodeError> {
    let mono_16k = decode_audio_mono_16k_owned(bytes, format_hint, max_seconds, reject_over_limit)?;
    extract_gemma_log_mel(&mono_16k, cfg).map_err(|err| AudioDecodeError::Invalid(err.to_string()))
}

pub fn preprocess_gemma_audio(
    bytes: &[u8],
    format_hint: Option<&str>,
    max_seconds: f32,
    reject_over_limit: bool,
    cfg: &AudioFrontendConfig,
) -> std::result::Result<GemmaPreprocessedAudio, AudioDecodeError> {
    preprocess_gemma_audio_owned(
        bytes.to_vec(),
        format_hint,
        max_seconds,
        reject_over_limit,
        cfg,
    )
}
