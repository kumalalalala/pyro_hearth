use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuKernelKind {
    Avx2Fma3Fp64,
    ScalarFallback,
}

impl CpuKernelKind {
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Self::Avx2Fma3Fp64;
            }
        }
        Self::ScalarFallback
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Avx2Fma3Fp64 => "FP64 AVX2+FMA3 + L1/DDR Multi-Port",
            Self::ScalarFallback => "Scalar FP64 FMA",
        }
    }
}

pub struct CpuBurner {
    running: Arc<AtomicBool>,
    intensity_pct: Arc<AtomicU8>,
    low_priority_mode: Arc<AtomicBool>,
    active_threads: Arc<AtomicU8>,
    flops_accum: Arc<AtomicU64>,
    mem_bytes_accum: Arc<AtomicU64>,
    total_logical_cores: usize,
    kernel_kind: CpuKernelKind,
    handles: Vec<JoinHandle<()>>,
    last_sample_time: Instant,
    last_flops: u64,
    last_mem_bytes: u64,
    pub current_gflops: f64,
    pub current_mem_gbs: f64,
}

impl CpuBurner {
    pub fn new() -> Self {
        let total_logical_cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            running: Arc::new(AtomicBool::new(false)),
            intensity_pct: Arc::new(AtomicU8::new(100)),
            low_priority_mode: Arc::new(AtomicBool::new(false)),
            active_threads: Arc::new(AtomicU8::new(0)),
            flops_accum: Arc::new(AtomicU64::new(0)),
            mem_bytes_accum: Arc::new(AtomicU64::new(0)),
            total_logical_cores,
            kernel_kind: CpuKernelKind::detect(),
            handles: Vec::new(),
            last_sample_time: Instant::now(),
            last_flops: 0,
            last_mem_bytes: 0,
            current_gflops: 0.0,
            current_mem_gbs: 0.0,
        }
    }

    pub fn total_logical_cores(&self) -> usize {
        self.total_logical_cores
    }

    pub fn kernel_kind(&self) -> CpuKernelKind {
        self.kernel_kind
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn set_intensity(&self, pct: u8) {
        self.intensity_pct.store(pct.clamp(10, 100), Ordering::Relaxed);
    }

    pub fn set_low_priority(&self, low: bool) {
        self.low_priority_mode.store(low, Ordering::Relaxed);
    }

    pub fn active_worker_count(&self) -> usize {
        self.active_threads.load(Ordering::Relaxed) as usize
    }

    pub fn start(&mut self, thread_count: usize, intensity_pct: u8, low_priority: bool) {
        self.stop();
        let count = thread_count.clamp(1, self.total_logical_cores);
        self.intensity_pct
            .store(intensity_pct.clamp(10, 100), Ordering::Relaxed);
        self.low_priority_mode.store(low_priority, Ordering::Relaxed);
        self.running.store(true, Ordering::SeqCst);
        self.flops_accum.store(0, Ordering::Relaxed);
        self.mem_bytes_accum.store(0, Ordering::Relaxed);
        self.last_flops = 0;
        self.last_mem_bytes = 0;
        self.last_sample_time = Instant::now();

        let kernel = self.kernel_kind;
        for tid in 0..count {
            let running = Arc::clone(&self.running);
            let intensity = Arc::clone(&self.intensity_pct);
            let low_prio = Arc::clone(&self.low_priority_mode);
            let active = Arc::clone(&self.active_threads);
            let flops_accum = Arc::clone(&self.flops_accum);
            let mem_accum = Arc::clone(&self.mem_bytes_accum);

            let handle = thread::Builder::new()
                .name(format!("pyro-cpu-v2-{tid}"))
                .spawn(move || {
                    let mut cur_low = low_prio.load(Ordering::Relaxed);
                    apply_worker_priority(cur_low);
                    active.fetch_add(1, Ordering::Relaxed);

                    // 32 KB L1d hot scratchpad (4096 f64s) -> fits in L1d cache for 2 load + 1 store/cycle
                    let mut l1_buf = vec![1.000_001_f64 + (tid as f64) * 0.0013; 4096];
                    // 16 MB DRAM buffer per thread -> defeats L3 cache, hammers IMC + DDR!
                    const DRAM_LEN: usize = 2 * 1024 * 1024; // 16 MB of f64
                    let mut dram_buf = vec![0.731_921_f64 + (tid as f64) * 0.0007; DRAM_LEN];
                    let mut dram_idx: usize = (tid * 16384) & (DRAM_LEN - 1);

                    while running.load(Ordering::Relaxed) {
                        let want_low = low_prio.load(Ordering::Relaxed);
                        if want_low != cur_low {
                            cur_low = want_low;
                            apply_worker_priority(cur_low);
                        }

                        let pct = intensity.load(Ordering::Relaxed);
                        let chunk_start = if pct < 100 { Some(Instant::now()) } else { None };

                        let (flops, mem_bytes) = match kernel {
                            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                            CpuKernelKind::Avx2Fma3Fp64 => unsafe {
                                burn_avx2_fp64_multiport_chunk(
                                    tid as u32,
                                    &mut l1_buf,
                                    &mut dram_buf,
                                    &mut dram_idx,
                                )
                            },
                            _ => burn_scalar_fp64_chunk(tid as u32, &mut dram_buf, &mut dram_idx),
                        };

                        flops_accum.fetch_add(flops, Ordering::Relaxed);
                        mem_accum.fetch_add(mem_bytes, Ordering::Relaxed);

                        if let Some(t0) = chunk_start {
                            let busy_us = t0.elapsed().as_micros() as u64;
                            let sleep_us = busy_us
                                .saturating_mul((100 - pct) as u64)
                                / (pct.max(1) as u64);
                            if sleep_us > 50 {
                                thread::sleep(Duration::from_micros(sleep_us.min(50_000)));
                            }
                        }
                    }

                    active.fetch_sub(1, Ordering::Relaxed);
                })
                .expect("failed to spawn CPU burner worker");

            self.handles.push(handle);
        }
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        self.current_gflops = 0.0;
        self.current_mem_gbs = 0.0;
    }

    pub fn sample_throughput(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_sample_time).as_secs_f64();
        if dt < 0.15 {
            return;
        }
        let flops = self.flops_accum.load(Ordering::Relaxed);
        let mem = self.mem_bytes_accum.load(Ordering::Relaxed);
        if self.is_running() {
            let df = flops.saturating_sub(self.last_flops) as f64;
            let dm = mem.saturating_sub(self.last_mem_bytes) as f64;
            self.current_gflops = df / (dt * 1e9);
            self.current_mem_gbs = dm / (dt * 1e9);
        } else {
            self.current_gflops = 0.0;
            self.current_mem_gbs = 0.0;
        }
        self.last_flops = flops;
        self.last_mem_bytes = mem;
        self.last_sample_time = now;
    }
}

impl Drop for CpuBurner {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Raises the GUI/main thread priority so Stop button & animations stay 100% instant
/// even when CPU burner workers run at NORMAL priority for rock-solid 100.0% utilization.
#[cfg(windows)]
pub fn boost_gui_thread_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

#[cfg(not(windows))]
pub fn boost_gui_thread_priority() {}

#[cfg(windows)]
fn apply_worker_priority(low_priority: bool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let prio = if low_priority {
        THREAD_PRIORITY_BELOW_NORMAL
    } else {
        THREAD_PRIORITY_NORMAL
    };
    unsafe {
        SetThreadPriority(GetCurrentThread(), prio);
    }
}

#[cfg(not(windows))]
fn apply_worker_priority(_low_priority: bool) {}

/// Prime95-Small-FFTs-class Power Virus Kernel:
/// - Uses 64-bit Double Precision AVX2 FMA3 (`vfmadd231pd`) to exercise the FULL 53x53-bit
///   multiplier array across both 256-bit FMA execution ports (Port 0 + Port 1) with high-Hamming-distance
///   sign/exponent/mantissa toggling (`-sqrt(2)` / `-1/sqrt(2)` paired contraction).
/// - Simultaneously fires L1d loads & stores inside the inner loop (Port 2 + Port 3 + Port 4/7/8)
///   AND SIMD INT32/64 ALU to light up 5+ execution ports per clock cycle.
/// - Streams 128 KB contiguous slices per chunk across a 16 MB per-thread buffer
///   to keep the L3 ring bus, Integrated Memory Controller (IMC), and DDR DIMMs hot too.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn burn_avx2_fp64_multiport_chunk(
    seed: u32,
    l1_buf: &mut [f64],
    dram_buf: &mut [f64],
    dram_idx: &mut usize,
) -> (u64, u64) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let s = 0.5_f64 + (seed as f64) * 0.017_319;
    // Exact inverse pair (-sqrt(2) * -1/sqrt(2) = +1.0) flips sign, exponent, AND all 52 mantissa bits!
    let mul_up = _mm256_set1_pd(-1.414_213_562_373_095_1_f64);
    let mul_dn = _mm256_set1_pd(-0.707_106_781_186_547_6_f64);
    let bias_a = _mm256_set1_pd(0.137_295_318_421_907_3_f64);
    let bias_b = _mm256_set1_pd(-0.097_082_441_738_219_5_f64);

    let mut v0 = _mm256_set_pd(s, -s - 0.13, s + 0.27, -s - 0.41);
    let mut v1 = _mm256_set_pd(-0.314_159, 0.871_234, -0.531_892, 0.291_743);
    let mut v2 = _mm256_set_pd(0.618_033, -0.732_050, 0.414_213, -0.271_828);
    let mut v3 = _mm256_set_pd(-0.523_598, 0.145_678, -0.819_152, 0.274_912);
    let mut v4 = _mm256_set_pd(0.866_025, -0.577_350, 0.314_159, -0.912_345);
    let mut v5 = _mm256_set_pd(-0.695_123, 0.761_594, -0.348_912, 0.927_295);
    let mut v6 = _mm256_set_pd(0.414_213 + s * 0.07, -0.271_828, 0.866_025, -0.577_350);
    let mut v7 = _mm256_set_pd(-0.145_678, 0.523_598 - s * 0.05, -0.912_345, 0.314_159);
    let mut v8 = _mm256_set_pd(0.732_050, -0.618_033, 0.291_743, -0.871_234);
    let mut v9 = _mm256_set_pd(-0.414_213, 0.531_892, -0.274_912, 0.819_152);
    let mut v10 = _mm256_set_pd(0.577_350, -0.866_025, 0.927_295, -0.348_912);
    let mut v11 = _mm256_set_pd(-0.761_594, 0.695_123, -0.137_295, 0.471_239);

    let mut i0 = _mm256_set1_epi64x((seed as i64) ^ 0x55AA_55AA_55AA_55AA_u64 as i64);
    let ic = _mm256_set1_epi64x(0x27D4_EB2F_1656_67C5_u64 as i64);
    let flip = _mm256_set1_epi64x(0xAAAA_5555_AAAA_5555_u64 as i64);

    let l1_ptr = l1_buf.as_mut_ptr();
    let l1_mask = (l1_buf.len() - 1) & !3;

    // 12288 iterations * 24 FP64 FMAs * 8 FLOPs/FMA = 2,359,296 FP64 FLOPs/chunk (~2 ms)
    // Plus 2 L1d 256-bit loads + 1 L1d 256-bit store every iteration = ~1.18 MB L1 traffic/chunk
    const ITERS: usize = 12288;
    for iter in 0..ITERS {
        let l1_off = (iter.wrapping_mul(8)) & l1_mask;
        let (m0, m1) = unsafe {
            (
                _mm256_loadu_pd(l1_ptr.add(l1_off)),
                _mm256_loadu_pd(l1_ptr.add((l1_off + 4) & l1_mask)),
            )
        };

        // Wave 1: 12 independent FP64 FMA3 (Port 0 + Port 1 100% saturated, 53x53-bit multipliers!)
        v0 = _mm256_fmadd_pd(v0, mul_up, bias_a);
        v1 = _mm256_fmadd_pd(v1, mul_up, bias_b);
        v2 = _mm256_fmadd_pd(v2, mul_up, bias_a);
        v3 = _mm256_fmadd_pd(v3, mul_up, bias_b);
        v4 = _mm256_fmadd_pd(v4, mul_up, bias_a);
        v5 = _mm256_fmadd_pd(v5, mul_up, bias_b);
        v6 = _mm256_fmadd_pd(v6, mul_up, bias_a);
        v7 = _mm256_fmadd_pd(v7, mul_up, bias_b);
        v8 = _mm256_fmadd_pd(v8, mul_up, bias_a);
        v9 = _mm256_fmadd_pd(v9, mul_up, bias_b);
        v10 = _mm256_fmadd_pd(v10, mul_up, bias_a);
        v11 = _mm256_fmadd_pd(v11, mul_up, bias_b);

        // Interleaved 256-bit integer XOR/ADD (lights up vector integer ALU)
        i0 = _mm256_xor_si256(_mm256_add_epi64(i0, ic), flip);

        // Wave 2: Inverse-scale contraction + L1d store (Port 4/7/8 active alongside Port 0+1!)
        v0 = _mm256_fmadd_pd(v0, mul_dn, bias_b);
        v1 = _mm256_fmadd_pd(v1, mul_dn, bias_a);
        v2 = _mm256_fmadd_pd(v2, mul_dn, bias_b);
        v3 = _mm256_fmadd_pd(v3, mul_dn, bias_a);
        v4 = _mm256_fmadd_pd(v4, mul_dn, bias_b);
        v5 = _mm256_fmadd_pd(v5, mul_dn, bias_a);
        v6 = _mm256_fmadd_pd(v6, mul_dn, bias_b);
        v7 = _mm256_fmadd_pd(v7, mul_dn, bias_a);
        v8 = _mm256_fmadd_pd(v8, mul_dn, bias_b);
        v9 = _mm256_fmadd_pd(v9, mul_dn, bias_a);
        v10 = _mm256_fmadd_pd(v10, mul_dn, bias_b);
        v11 = _mm256_fmadd_pd(v11, mul_dn, bias_a);

        // Keep L1d writeback hot while keeping values bounded
        let l1_out = _mm256_fmadd_pd(m0, mul_dn, _mm256_mul_pd(m1, bias_a));
        unsafe {
            _mm256_storeu_pd(l1_ptr.add(l1_off), l1_out);
        }
    }

    // Heavy contiguous DRAM / IMC streaming burst: 4096 * 32B read + 32B write = 256 KB per chunk!
    // Across all active threads this pushes high real IMC/DDR traffic to heat RAM & motherboard VRM!
    let sum_vec = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(v0, v3), _mm256_add_pd(v6, v9)),
        _mm256_add_pd(_mm256_add_pd(v1, v5), _mm256_add_pd(v8, v11)),
    );
    let d_mask = (dram_buf.len() - 1) & !3;
    let mut idx = *dram_idx;
    let d_ptr = dram_buf.as_mut_ptr();
    const DRAM_VECS: usize = 4096;
    for _ in 0..DRAM_VECS {
        let off = idx & d_mask;
        unsafe {
            let cur = _mm256_loadu_pd(d_ptr.add(off));
            let next = _mm256_fmadd_pd(cur, mul_dn, sum_vec);
            _mm256_storeu_pd(d_ptr.add(off), next);
        }
        idx = idx.wrapping_add(4);
    }
    *dram_idx = idx;

    let mut sink = [0.0_f64; 4];
    let mut isink = [0_i64; 4];
    unsafe {
        _mm256_storeu_pd(sink.as_mut_ptr(), sum_vec);
        _mm256_storeu_si256(isink.as_mut_ptr() as *mut __m256i, i0);
    }
    black_box((sink[0], isink[0]));

    // 25 FP64 FMAs/iter * 8 FLOPs + 1 mul * 4 FLOPs = 204 FLOPs/iter
    let flops = (ITERS as u64) * 204 + (DRAM_VECS as u64) * 8;
    // Real DRAM bytes transferred (32B load + 32B store per vec)
    let dram_bytes = (DRAM_VECS as u64) * 64;
    (flops, dram_bytes)
}

fn burn_scalar_fp64_chunk(seed: u32, dram_buf: &mut [f64], dram_idx: &mut usize) -> (u64, u64) {
    let mut a0 = 0.5_f64 + (seed as f64) * 0.01;
    let mut a1 = -0.4_f64;
    let mut a2 = 0.7_f64;
    let mut a3 = -0.6_f64;
    let mut a4 = 0.3_f64;
    let mut a5 = -0.8_f64;
    let mut a6 = 0.2_f64;
    let mut a7 = -0.5_f64;
    let up = -1.414_213_562_373_095_1_f64;
    let dn = -0.707_106_781_186_547_6_f64;
    let c = 0.137_295_3_f64;

    const ITERS: u64 = 16_384;
    for _ in 0..ITERS {
        a0 = a0.mul_add(up, c);
        a1 = a1.mul_add(up, -c);
        a2 = a2.mul_add(up, c);
        a3 = a3.mul_add(up, -c);
        a4 = a4.mul_add(up, c);
        a5 = a5.mul_add(up, -c);
        a6 = a6.mul_add(up, c);
        a7 = a7.mul_add(up, -c);

        a0 = a0.mul_add(dn, -c);
        a1 = a1.mul_add(dn, c);
        a2 = a2.mul_add(dn, -c);
        a3 = a3.mul_add(dn, c);
        a4 = a4.mul_add(dn, -c);
        a5 = a5.mul_add(dn, c);
        a6 = a6.mul_add(dn, -c);
        a7 = a7.mul_add(dn, c);
    }

    let mask = dram_buf.len() - 1;
    let mut idx = *dram_idx;
    let val = a0 + a3 + a5 + a7;
    for _ in 0..8192 {
        let i = idx & mask;
        dram_buf[i] = dram_buf[i].mul_add(dn, val);
        idx = idx.wrapping_add(1);
    }
    *dram_idx = idx;
    black_box(val);

    (ITERS * 16 * 2, 8192 * 16)
}
