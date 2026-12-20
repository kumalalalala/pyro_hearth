use bytemuck::{Pod, Zeroable};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// ============================================================================
/// SHADER 1: FurMark-Class Offscreen Graphics Power Virus (4x MSAA + TMUs + ROPs)
/// ============================================================================
/// Saturates ALL fixed-function graphics hardware that compute-only shaders leave cold:
/// - Rasterizer + 4x MSAA sample shading
/// - Texture Mapping Units (bilinear texture fetches across noise textures)
/// - ROPs via alpha-blended Rgba16Float 4x MSAA write-back
/// - Interleaved high-Hamming-distance FP32 FMA + SFU (sin/cos) + INT32 ALU
const GRAPHICS_THERMAL_WGSL: &str = r#"
struct GfxParams {
    iters: u32,
    frame_seed: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: GfxParams;
@group(0) @binding(1) var noise_tex_a: texture_2d<f32>;
@group(0) @binding(2) var noise_tex_b: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering [-1, 1] x [-1, 1] with zero vertex buffer overhead
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let phase = f32(params.frame_seed & 1023u) * 0.00314159;
    let mul_up = vec4<f32>(-1.4142135, -1.4142135, -1.4142135, -1.4142135);
    let mul_dn = vec4<f32>(-0.70710677, -0.70710677, -0.70710677, -0.70710677);
    let bias_a = vec4<f32>(0.171923, -0.191831, 0.218273, -0.131947);
    let bias_b = vec4<f32>(-0.121567, 0.135645, -0.154342, 0.093301);

    var uv_a = in.uv + vec2<f32>(phase, -phase * 0.73);
    var uv_b = in.uv.yx + vec2<f32>(-phase * 0.61, phase * 1.19);

    var a0 = textureSample(noise_tex_a, lin_sampler, uv_a);
    var a1 = textureSample(noise_tex_b, lin_sampler, uv_b);
    var a2 = a0 * -0.73 + bias_a;
    var a3 = a1 * 0.89 + bias_b;
    var a4 = vec4<f32>(in.uv.x, -in.uv.y, phase, 0.618);
    var a5 = vec4<f32>(-0.414, 0.732, -in.uv.x, in.uv.y);

    let n = params.iters;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let fi = f32(i) * 0.0371;
        // 2x L2-hot TMU bilinear fetches per iter (512x512 textures fit in L2 cache -> TMUs fire without stalling shader cores!)
        let t0 = textureSample(noise_tex_a, lin_sampler, fract(uv_a + vec2<f32>(fi, a0.x * 0.11)));
        let t1 = textureSample(noise_tex_b, lin_sampler, fract(uv_b + vec2<f32>(a1.y * 0.13, -fi)));

        // Dense 24x high-Hamming-distance vec4 FMA waves + SFU (saturates CUDA cores + TMUs simultaneously!)
        a0 = fma(a0, mul_up, t0 * 0.35 + bias_a);
        a1 = fma(a1, mul_up, t1 * 0.35 + bias_b);
        a2 = fma(a2, mul_up, a0 * 0.25 + bias_a);
        a3 = fma(a3, mul_up, a1 * 0.25 + bias_b);
        a4 = fma(a4, mul_up, bias_a);
        a5 = fma(a5, mul_up, bias_b);

        let sfu = vec4<f32>(sin(a4.x), cos(a4.y), sin(a5.z), cos(a5.w));

        a0 = fma(a0, mul_dn, bias_b);
        a1 = fma(a1, mul_dn, bias_a);
        a2 = fma(a2, mul_dn, bias_b);
        a3 = fma(a3, mul_dn, bias_a);
        a4 = fma(a4, mul_dn, sfu * 0.25);
        a5 = fma(a5, mul_dn, sfu * -0.25);

        // Wave 2 (12 more vec4 FMAs -> keeps shader cores saturated alongside active TMUs & ROPs!)
        a0 = fma(a0, mul_up, bias_a);
        a1 = fma(a1, mul_up, bias_b);
        a2 = fma(a2, mul_up, bias_a);
        a3 = fma(a3, mul_up, bias_b);
        a4 = fma(a4, mul_up, bias_a);
        a5 = fma(a5, mul_up, bias_b);

        a0 = fma(a0, mul_dn, bias_b);
        a1 = fma(a1, mul_dn, bias_a);
        a2 = fma(a2, mul_dn, bias_b);
        a3 = fma(a3, mul_dn, bias_a);
        a4 = fma(a4, mul_dn, bias_b);
        a5 = fma(a5, mul_dn, bias_a);

        uv_a = fract(uv_a + vec2<f32>(0.0137, 0.0293));
        uv_b = fract(uv_b + vec2<f32>(0.0311, 0.0179));
    }

    let col = abs((a0 + a1 + a2 + a3 + a4 + a5) * 0.1666);
    // Non-zero translucent alpha forces ROPs to perform full read-modify-write blending!
    return vec4<f32>(col.rgb, 0.5);
}
"#;

/// ============================================================================
/// SHADER 2: High-Bandwidth VRAM Memory Bus + FP32/INT32 Compute Furnace
/// ============================================================================
/// Streams coalesced 128-bit reads & writes across TWO 256 MB storage buffers (512 MB total)
/// to defeat GPU L2 cache and drive VRAM memory controller utilization high!
const COMPUTE_VRAM_THERMAL_WGSL: &str = r#"
struct ComputeParams {
    iters: u32,
    seed: u32,
    buf_mask: u32,
    stride: u32,
};

@group(0) @binding(0) var<uniform> params: ComputeParams;
@group(0) @binding(1) var<storage, read_write> vram_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vram_b: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mul_up = vec4<f32>(-1.4142135, -1.4142135, -1.4142135, -1.4142135);
    let mul_dn = vec4<f32>(-0.70710677, -0.70710677, -0.70710677, -0.70710677);
    let bias_a = vec4<f32>(0.171923, -0.191831, 0.218273, -0.131947);
    let bias_b = vec4<f32>(-0.121567, 0.135645, -0.154342, 0.093301);

    let start_off = (idx + params.seed * 65536u) & params.buf_mask;
    var a0 = vram_a[start_off] * 0.25 + bias_a;
    var a1 = vram_b[start_off] * 0.25 + bias_b;
    var a2 = vec4<f32>(0.618, -0.732, 0.414, -0.271);
    var a3 = vec4<f32>(-0.866, 0.577, -0.314, 0.912);
    var a4 = vec4<f32>(0.217, -0.638, 0.914, -0.356);
    var a5 = vec4<f32>(-0.482, 0.779, -0.543, 0.819);
    var a6 = vec4<f32>(0.761, -0.348, 0.927, -0.183);
    var a7 = vec4<f32>(-0.274, 0.695, -0.423, 0.145);
    var iu0: u32 = idx ^ (params.seed * 0x9E3779B9u) ^ 0x55AA55AAu;
    var iu1: u32 = (idx * 0x85EBCA6Bu) ^ 0xAA55AA55u;

    let n = params.iters;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        // 32x high-Hamming-distance vec4 FMA = 256 FLOPs/iter + dual INT32 ALU (zero stall!)
        a0 = fma(a0, mul_up, bias_a);
        a1 = fma(a1, mul_up, bias_b);
        a2 = fma(a2, mul_up, bias_a);
        a3 = fma(a3, mul_up, bias_b);
        a4 = fma(a4, mul_up, bias_a);
        a5 = fma(a5, mul_up, bias_b);
        a6 = fma(a6, mul_up, bias_a);
        a7 = fma(a7, mul_up, bias_b);

        iu0 = (iu0 * 1664525u + 1013904223u) ^ 0xAAAA5555u;
        iu1 = (iu1 * 22695477u + 1u) ^ (iu0 ^ 0x5555AAAAu);

        a0 = fma(a0, mul_dn, bias_b);
        a1 = fma(a1, mul_dn, bias_a);
        a2 = fma(a2, mul_dn, bias_b);
        a3 = fma(a3, mul_dn, bias_a);
        a4 = fma(a4, mul_dn, bias_b);
        a5 = fma(a5, mul_dn, bias_a);
        a6 = fma(a6, mul_dn, bias_b);
        a7 = fma(a7, mul_dn, bias_a);

        a0 = fma(a0, mul_up, bias_b);
        a1 = fma(a1, mul_up, bias_a);
        a2 = fma(a2, mul_up, bias_b);
        a3 = fma(a3, mul_up, bias_a);
        a4 = fma(a4, mul_up, bias_b);
        a5 = fma(a5, mul_up, bias_a);
        a6 = fma(a6, mul_up, bias_b);
        a7 = fma(a7, mul_up, bias_a);

        a0 = fma(a0, mul_dn, bias_a);
        a1 = fma(a1, mul_dn, bias_b);
        a2 = fma(a2, mul_dn, bias_a);
        a3 = fma(a3, mul_dn, bias_b);
        a4 = fma(a4, mul_dn, bias_a);
        a5 = fma(a5, mul_dn, bias_b);
        a6 = fma(a6, mul_dn, bias_a);
        a7 = fma(a7, mul_dn, bias_b);

        // Coalesced dual-buffer VRAM streaming pulse every 4 iterations:
        // Keeps VRAM busy without starving FP32 shader cores!
        if ((i & 3u) == 3u) {
            let off_r = (idx + ((i >> 2u) * params.stride)) & params.buf_mask;
            let off_w = (off_r + 131072u) & params.buf_mask;
            let va = vram_a[off_r];
            let vb = vram_b[off_r];
            a0 = fma(a0, vec4<f32>(0.5), va * 0.25);
            a1 = fma(a1, vec4<f32>(0.5), vb * 0.25);
            vram_b[off_w] = (a0 + a4 + a6) * 0.25;
            vram_a[off_w] = (a1 + a5 + a7) * 0.25;
        }
    }
    let tail = (idx + params.seed * 1021u) & params.buf_mask;
    vram_a[tail] = (a0 + a2 + a4 + a6) * 0.25 + vec4<f32>(f32((iu0 ^ iu1) & 255u) * 0.0001);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GfxParams {
    iters: u32,
    frame_seed: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComputeParams {
    iters: u32,
    seed: u32,
    buf_mask: u32,
    stride: u32,
}

#[derive(Clone, Debug)]
pub struct GpuBurnerInfo {
    pub available: bool,
    pub adapter_name: String,
    pub backend_name: String,
    pub vram_footprint_mb: usize,
    pub pipeline_desc: String,
    pub error: Option<String>,
}

impl Default for GpuBurnerInfo {
    fn default() -> Self {
        Self {
            available: false,
            adapter_name: "Đang dò tìm GPU...".to_string(),
            backend_name: "-".to_string(),
            vram_footprint_mb: 0,
            pipeline_desc: "-".to_string(),
            error: None,
        }
    }
}

pub struct GpuBurner {
    running: Arc<AtomicBool>,
    intensity_pct: Arc<AtomicU8>,
    shutdown: Arc<AtomicBool>,
    info: Arc<Mutex<GpuBurnerInfo>>,
    flops_accum: Arc<AtomicU64>,
    last_dispatch_ms_x10: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    last_sample_time: Instant,
    last_flops: u64,
    pub current_tflops: f64,
}

impl GpuBurner {
    pub fn new() -> Self {
        let running = Arc::new(AtomicBool::new(false));
        let intensity_pct = Arc::new(AtomicU8::new(100));
        let shutdown = Arc::new(AtomicBool::new(false));
        let info = Arc::new(Mutex::new(GpuBurnerInfo::default()));
        let flops_accum = Arc::new(AtomicU64::new(0));
        let last_dispatch_ms_x10 = Arc::new(AtomicU64::new(0));

        let r_clone = Arc::clone(&running);
        let i_clone = Arc::clone(&intensity_pct);
        let s_clone = Arc::clone(&shutdown);
        let info_clone = Arc::clone(&info);
        let flops_clone = Arc::clone(&flops_accum);
        let ms_clone = Arc::clone(&last_dispatch_ms_x10);

        let worker = thread::Builder::new()
            .name("pyro-gpu-v2-engine".to_string())
            .spawn(move || {
                gpu_worker_loop(
                    r_clone,
                    i_clone,
                    s_clone,
                    info_clone,
                    flops_clone,
                    ms_clone,
                );
            })
            .expect("failed to spawn GPU burner thread");

        Self {
            running,
            intensity_pct,
            shutdown,
            info,
            flops_accum,
            last_dispatch_ms_x10,
            worker: Some(worker),
            last_sample_time: Instant::now(),
            last_flops: 0,
            current_tflops: 0.0,
        }
    }

    pub fn info(&self) -> GpuBurnerInfo {
        self.info.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn start(&mut self, intensity_pct: u8) {
        self.intensity_pct
            .store(intensity_pct.clamp(10, 100), Ordering::Relaxed);
        self.running.store(true, Ordering::SeqCst);
        self.last_sample_time = Instant::now();
        self.last_flops = self.flops_accum.load(Ordering::Relaxed);
    }

    pub fn set_intensity(&self, intensity_pct: u8) {
        self.intensity_pct
            .store(intensity_pct.clamp(10, 100), Ordering::Relaxed);
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        self.current_tflops = 0.0;
    }

    pub fn last_dispatch_ms(&self) -> f64 {
        (self.last_dispatch_ms_x10.load(Ordering::Relaxed) as f64) / 10.0
    }

    pub fn sample_throughput(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_sample_time).as_secs_f64();
        if dt < 0.15 {
            return;
        }
        let flops = self.flops_accum.load(Ordering::Relaxed);
        if self.is_running() {
            let df = flops.saturating_sub(self.last_flops) as f64;
            self.current_tflops = df / (dt * 1e12);
        } else {
            self.current_tflops = 0.0;
        }
        self.last_flops = flops;
        self.last_sample_time = now;
    }
}

impl Drop for GpuBurner {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn init_wgpu_device() -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(desc);

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("Không tìm thấy GPU hỗ trợ Vulkan/DX12: {e}"))?;

    let adapter_info = adapter.get_info();
    let adapter_limits = adapter.limits();

    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = adapter_limits
        .max_storage_buffer_binding_size
        .min(256 * 1024 * 1024);
    limits.max_buffer_size = adapter_limits.max_buffer_size.min(256 * 1024 * 1024);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("PyroHearth v2 Thermal GPU"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("Không thể khởi tạo GPU device: {e}"))?;

    Ok((device, queue, adapter_info))
}

fn create_noise_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u32,
    seed: u32,
    label: &str,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    // High-entropy PRNG pixel payload (maximizes TMU filter + L1/L2 texture cache bit toggles)
    let mut pixels = vec![0_u8; (size * size * 4) as usize];
    let mut x = seed ^ 0x9E37_79B9;
    for chunk in pixels.chunks_exact_mut(4) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        chunk[0] = (x & 0xFF) as u8;
        chunk[1] = ((x >> 8) & 0xFF) as u8;
        chunk[2] = ((x >> 16) & 0xFF) as u8;
        chunk[3] = 255;
    }

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size * 4),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
    );

    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn gpu_worker_loop(
    running: Arc<AtomicBool>,
    intensity_pct: Arc<AtomicU8>,
    shutdown: Arc<AtomicBool>,
    info: Arc<Mutex<GpuBurnerInfo>>,
    flops_accum: Arc<AtomicU64>,
    last_dispatch_ms_x10: Arc<AtomicU64>,
) {
    let (device, queue, adapter_info) = match init_wgpu_device() {
        Ok(v) => v,
        Err(err) => {
            if let Ok(mut g) = info.lock() {
                g.available = false;
                g.adapter_name = "Không khả dụng".to_string();
                g.error = Some(err);
            }
            return;
        }
    };

    // --- 1. Graphics Power-Virus Resources (2048x2048 Rgba16Float 4x MSAA + 2x 512x512 L2-hot Noise Textures) ---
    // 512x512 RGBA8 = 1 MB each (2 MB total -> fits in L2 cache so TMUs fire at full rate without stalling!)
    const RT_SIZE: u32 = 2048;
    const MSAA_SAMPLES: u32 = 4;
    const NOISE_SIZE: u32 = 512;

    let rt_msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Thermal 4x MSAA Rgba16F Target"),
        size: wgpu::Extent3d {
            width: RT_SIZE,
            height: RT_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let rt_msaa_view = rt_msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let rt_resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Thermal Resolve Target"),
        size: wgpu::Extent3d {
            width: RT_SIZE,
            height: RT_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let rt_resolve_view = rt_resolve_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let noise_view_a = create_noise_texture(&device, &queue, NOISE_SIZE, 0x1234_5678, "NoiseTexA");
    let noise_view_b = create_noise_texture(&device, &queue, NOISE_SIZE, 0x9ABC_DEF1, "NoiseTexB");

    let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Thermal Linear Sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });

    let gfx_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("PyroHearth Graphics Power Virus"),
        source: wgpu::ShaderSource::Wgsl(GRAPHICS_THERMAL_WGSL.into()),
    });

    let gfx_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GfxParams"),
        size: std::mem::size_of::<GfxParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let gfx_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Gfx BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let gfx_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Gfx Pipeline Layout"),
        bind_group_layouts: &[Some(&gfx_bgl)],
        immediate_size: 0,
    });

    let gfx_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Thermal 4x MSAA Pipeline"),
        layout: Some(&gfx_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &gfx_shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &gfx_shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });

    let gfx_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Gfx BG"),
        layout: &gfx_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: gfx_params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&noise_view_a),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&noise_view_b),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&lin_sampler),
            },
        ],
    });

    // --- 2. Dual-Buffer 512 MB VRAM Compute Furnace Resources ---
    let max_binding = device.limits().max_storage_buffer_binding_size as u64;
    let single_buf_bytes: u64 = if max_binding >= 256 * 1024 * 1024 {
        256 * 1024 * 1024
    } else {
        128 * 1024 * 1024
    };
    let num_vec4 = (single_buf_bytes / 16) as u32;
    let buf_mask = num_vec4 - 1;

    let vram_a = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("VRAM Stream Buffer A"),
        size: single_buf_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let vram_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("VRAM Stream Buffer B"),
        size: single_buf_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let compute_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ComputeParams"),
        size: std::mem::size_of::<ComputeParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("PyroHearth VRAM Compute Kernel"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_VRAM_THERMAL_WGSL.into()),
    });

    let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Compute BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Compute PL"),
        bind_group_layouts: &[Some(&compute_bgl)],
        immediate_size: 0,
    });

    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("VRAM Compute Pipeline"),
        layout: Some(&compute_pl),
        module: &compute_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Compute BG"),
        layout: &compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: compute_params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: vram_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: vram_b.as_entire_binding(),
            },
        ],
    });

    // Total VRAM footprint: 2x storage (512 MB) + 4x MSAA 2048^2 RGBA16F (128 MB) + resolve (32 MB) + 2x 512^2 noise (2 MB)
    let total_vram_mb = ((single_buf_bytes * 2) / (1024 * 1024)) as usize + 162;

    if let Ok(mut g) = info.lock() {
        g.available = true;
        g.adapter_name = adapter_info.name.clone();
        g.backend_name = format!("{:?}", adapter_info.backend);
        g.vram_footprint_mb = total_vram_mb;
        g.pipeline_desc = "4x MSAA TMU+ROP + 512MB VRAM Compute".to_string();
        g.error = None;
    }

    // 4096 workgroups * 256 threads = 1,048,576 threads hammering 512 MB VRAM + FP32 FMA
    const WORKGROUPS: u32 = 4096;
    const COMPUTE_THREADS: u64 = (WORKGROUPS as u64) * 256;
    const COMPUTE_FLOPS_PER_ITER: u64 = 256; // 32 vec4 FMA * 8 FLOPs
    // 2048x2048 = 4,194,304 fragments * 4 blended layers = 16.77M fragment invocations per render pass
    const GFX_LAYERS: u32 = 4;
    const GFX_FRAGMENTS: u64 = (RT_SIZE as u64) * (RT_SIZE as u64) * (GFX_LAYERS as u64);
    const GFX_FLOPS_PER_ITER: u64 = 192; // 24 vec4 FMA * 8 FLOPs

    // Auto-tuned iteration scale (keeps combined Graphics+Compute frame right around ~35 ms)
    let mut gfx_iters: u32 = 12;
    let mut compute_iters: u32 = 48;
    let mut seed: u32 = 1;
    let mut in_flight: VecDeque<(wgpu::SubmissionIndex, Instant, u64)> = VecDeque::new();

    while !shutdown.load(Ordering::Relaxed) {
        if !running.load(Ordering::Relaxed) {
            if !in_flight.is_empty() {
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(Duration::from_secs(2)),
                });
                in_flight.clear();
            }
            last_dispatch_ms_x10.store(0, Ordering::Relaxed);
            thread::sleep(Duration::from_millis(25));
            continue;
        }

        let pct = intensity_pct.load(Ordering::Relaxed);
        let gp = GfxParams {
            iters: gfx_iters,
            frame_seed: seed,
            _pad0: 0,
            _pad1: 0,
        };
        let cp = ComputeParams {
            iters: compute_iters,
            seed,
            buf_mask,
            stride: 262_144, // 4 MB stride per iter -> guaranteed L2 miss, direct VRAM burst!
        };
        seed = seed.wrapping_add(1);

        queue.write_buffer(&gfx_params_buf, 0, bytemuck::bytes_of(&gp));
        queue.write_buffer(&compute_params_buf, 0, bytemuck::bytes_of(&cp));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("PyroHearth Dual-Domain Encoder"),
        });

        // PASS 1: 4x MSAA Offscreen Graphics Pass (lights up Rasterizer + TMUs + ROPs + Shader Cores + VRAM)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Thermal 4x MSAA Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rt_msaa_view,
                    depth_slice: None,
                    resolve_target: Some(&rt_resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.2,
                            b: 0.3,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&gfx_pipeline);
            rpass.set_bind_group(0, &gfx_bg, &[]);
            for _ in 0..GFX_LAYERS {
                rpass.draw(0..3, 0..1);
            }
        }

        // PASS 2: 512 MB Coalesced VRAM Bandwidth + FMA Compute Pass
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Thermal VRAM Compute Pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&compute_pipeline);
            cpass.set_bind_group(0, &compute_bg, &[]);
            cpass.dispatch_workgroups(WORKGROUPS, 1, 1);
        }

        let frame_flops = GFX_FRAGMENTS
            .saturating_mul(gfx_iters as u64)
            .saturating_mul(GFX_FLOPS_PER_ITER)
            .saturating_add(
                COMPUTE_THREADS
                    .saturating_mul(compute_iters as u64)
                    .saturating_mul(COMPUTE_FLOPS_PER_ITER),
            );

        let submit_time = Instant::now();
        let sub_idx = queue.submit(Some(encoder.finish()));
        in_flight.push_back((sub_idx, submit_time, frame_flops));

        let max_in_flight = if pct >= 100 { 3 } else { 1 };
        if in_flight.len() >= max_in_flight {
            if let Some((oldest_idx, t0, done_flops)) = in_flight.pop_front() {
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: Some(oldest_idx),
                    timeout: Some(Duration::from_secs(5)),
                });
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let single_ms = elapsed_ms / (max_in_flight as f64);
                last_dispatch_ms_x10.store((single_ms * 10.0) as u64, Ordering::Relaxed);
                flops_accum.fetch_add(done_flops, Ordering::Relaxed);

                // Auto-tune toward ~35 ms/frame (safe vs 2000ms Windows TDR, zero queue stall!)
                if single_ms < 22.0 {
                    gfx_iters = ((gfx_iters as f64) * 1.25).min(96.0) as u32;
                    compute_iters = ((compute_iters as f64) * 1.25).min(256.0) as u32;
                } else if single_ms > 55.0 {
                    gfx_iters = ((gfx_iters as f64) * 0.78).max(4.0) as u32;
                    compute_iters = ((compute_iters as f64) * 0.78).max(8.0) as u32;
                }

                if pct < 100 {
                    let sleep_ms = single_ms * ((100 - pct) as f64) / (pct.max(1) as f64);
                    if sleep_ms >= 1.0 {
                        thread::sleep(Duration::from_millis((sleep_ms as u64).min(200)));
                    }
                }
            }
        }
    }

    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(Duration::from_secs(2)),
    });
}
