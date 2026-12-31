use sonora_aec3::block::Block;
use sonora_aec3::block_processor::BlockProcessor;
use sonora_aec3::common::BLOCK_SIZE;
use sonora_aec3::config::EchoCanceller3Config;
use std::ffi::c_void;
use std::slice;

const FLOAT_TO_S16: f32 = 32768.0;
const S16_TO_FLOAT: f32 = 1.0 / 32768.0;

struct SkydiveAEC3State {
    sample_rate_hz: usize,
    config: EchoCanceller3Config,
    processor: BlockProcessor,
    render_block: Block,
    capture_block: Block,
    linear_block: Block,
}

impl SkydiveAEC3State {
    fn new(sample_rate_hz: usize) -> Self {
        let mut config = EchoCanceller3Config::default();
        config.filter.export_linear_aec_output = true;
        config.validate();
        let processor = BlockProcessor::new(&config, sample_rate_hz, 1, 1);
        let render_block = Block::new(1, 1);
        let capture_block = Block::new(1, 1);
        let linear_block = Block::new(1, 1);
        Self {
            sample_rate_hz,
            config,
            processor,
            render_block,
            capture_block,
            linear_block,
        }
    }

    fn reset(&mut self) {
        self.processor = BlockProcessor::new(&self.config, self.sample_rate_hz, 1, 1);
        self.render_block.view_mut(0, 0).fill(0.0);
        self.capture_block.view_mut(0, 0).fill(0.0);
        self.linear_block.view_mut(0, 0).fill(0.0);
    }
}

/// Allocates a new single-channel `sonora-aec3` dual-output `BlockProcessor` handle.
/// Returns null if `sample_rate_hz` is unsupported (currently expects 16_000 Hz mono).
#[no_mangle]
pub extern "C" fn skydive_aec3_create(sample_rate_hz: u32) -> *mut c_void {
    if sample_rate_hz != 16_000 {
        return std::ptr::null_mut();
    }
    let state = Box::new(SkydiveAEC3State::new(sample_rate_hz as usize));
    Box::into_raw(state) as *mut c_void
}

/// Resets internal adaptive filters and delay estimator inside an existing handle.
/// Safe to call with a null pointer.
#[no_mangle]
pub unsafe extern "C" fn skydive_aec3_reset(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let state = &mut *(handle as *mut SkydiveAEC3State);
    state.reset();
}

/// Frees a handle previously returned by `skydive_aec3_create`.
/// Safe to call with a null pointer.
#[no_mangle]
pub unsafe extern "C" fn skydive_aec3_destroy(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let _ = Box::from_raw(handle as *mut SkydiveAEC3State);
}

/// Processes `sample_count` mono 16 kHz `f32` samples (normalized `[-1.0, 1.0]`) in
/// 64-sample (`4 ms`) AEC3 blocks, writing BOTH:
/// - `out_full`: nonlinear-suppressed AEC3 output (for utterance-level VAD gating)
/// - `out_linear`: pure linear echo-subtracted output (for un-chopped STT input)
///
/// Any trailing `< 64` samples should be buffered by the caller to maintain exact
/// 1-to-1 sample alignment. Returns the number of samples processed, or `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn skydive_aec3_process(
    handle: *mut c_void,
    mic: *const f32,
    farend: *const f32,
    sample_count: usize,
    out_full: *mut f32,
    out_linear: *mut f32,
    out_erle_db: *mut f64,
    out_delay_ms: *mut i32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    if sample_count == 0 {
        if !out_erle_db.is_null() {
            *out_erle_db = 0.0;
        }
        if !out_delay_ms.is_null() {
            *out_delay_ms = 0;
        }
        return 0;
    }
    if mic.is_null() || farend.is_null() || out_full.is_null() || out_linear.is_null() {
        return -1;
    }
    if sample_count % BLOCK_SIZE != 0 {
        return -1;
    }

    let state = &mut *(handle as *mut SkydiveAEC3State);
    let mic_slice = slice::from_raw_parts(mic, sample_count);
    let ref_slice = slice::from_raw_parts(farend, sample_count);
    let full_slice = slice::from_raw_parts_mut(out_full, sample_count);
    let linear_slice = slice::from_raw_parts_mut(out_linear, sample_count);

    let mut offset = 0usize;
    while offset + BLOCK_SIZE <= sample_count {
        {
            let r = state.render_block.view_mut(0, 0);
            let c = state.capture_block.view_mut(0, 0);
            let l = state.linear_block.view_mut(0, 0);
            for i in 0..BLOCK_SIZE {
                let rv = ref_slice[offset + i];
                let mv = mic_slice[offset + i];
                r[i] = if rv.is_finite() { rv.clamp(-1.0, 1.0) * FLOAT_TO_S16 } else { 0.0 };
                c[i] = if mv.is_finite() { mv.clamp(-1.0, 1.0) * FLOAT_TO_S16 } else { 0.0 };
                l[i] = 0.0;
            }
        }

        state.processor.buffer_render(&state.render_block);
        state
            .processor
            .process_capture(false, false, Some(&mut state.linear_block), &mut state.capture_block);

        let c_out = state.capture_block.view(0, 0);
        let l_out = state.linear_block.view(0, 0);
        for i in 0..BLOCK_SIZE {
            let fv = c_out[i] * S16_TO_FLOAT;
            let lv = l_out[i] * S16_TO_FLOAT;
            full_slice[offset + i] = if fv.is_finite() { fv.clamp(-1.0, 1.0) } else { 0.0 };
            linear_slice[offset + i] = if lv.is_finite() { lv.clamp(-1.0, 1.0) } else { 0.0 };
        }
        offset += BLOCK_SIZE;
    }

    let metrics = state.processor.get_metrics();
    if !out_erle_db.is_null() {
        *out_erle_db = if metrics.echo_return_loss_enhancement.is_finite() {
            metrics.echo_return_loss_enhancement
        } else {
            0.0
        };
    }
    if !out_delay_ms.is_null() {
        *out_delay_ms = metrics.delay_ms;
    }

    sample_count as i32
}
