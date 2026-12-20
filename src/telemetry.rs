use libloading::{Library, Symbol};
use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct TelemetrySnapshot {
    pub cpu_name: String,
    pub cpu_usage_pct: f32,
    pub ram_used_gb: f32,
    pub ram_total_gb: f32,

    pub nvml_available: bool,
    pub gpu_name: String,
    pub gpu_temp_c: Option<u32>,
    pub gpu_power_w: Option<f32>,
    pub gpu_power_limit_w: Option<f32>,
    pub gpu_util_pct: Option<u32>,
    pub gpu_mem_util_pct: Option<u32>,
    pub gpu_fan_pct: Option<u32>,
    pub gpu_clock_mhz: Option<u32>,
    pub gpu_mem_clock_mhz: Option<u32>,
    pub gpu_power_capped: bool,
    pub gpu_thermal_throttled: bool,

    /// Measured GPU watts + calibrated estimate for CPU FP64 AVX2+IMC + platform VRM/RAM.
    pub est_cpu_power_w: f32,
    pub est_total_heat_w: f32,
    pub est_total_btu_hr: f32,
    pub peak_gpu_temp_c: u32,
    pub peak_gpu_power_w: f32,
    pub peak_total_heat_w: f32,
    pub total_energy_kj: f64,

    pub history_temp: VecDeque<f32>,
    pub history_watts: VecDeque<f32>,
    pub history_cpu: VecDeque<f32>,
    pub history_vram: VecDeque<f32>,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            cpu_name: read_cpu_name(),
            cpu_usage_pct: 0.0,
            ram_used_gb: 0.0,
            ram_total_gb: 0.0,
            nvml_available: false,
            gpu_name: String::new(),
            gpu_temp_c: None,
            gpu_power_w: None,
            gpu_power_limit_w: None,
            gpu_util_pct: None,
            gpu_mem_util_pct: None,
            gpu_fan_pct: None,
            gpu_clock_mhz: None,
            gpu_mem_clock_mhz: None,
            gpu_power_capped: false,
            gpu_thermal_throttled: false,
            est_cpu_power_w: 15.0,
            est_total_heat_w: 15.0,
            est_total_btu_hr: 51.2,
            peak_gpu_temp_c: 0,
            peak_gpu_power_w: 0.0,
            peak_total_heat_w: 0.0,
            total_energy_kj: 0.0,
            history_temp: VecDeque::with_capacity(240),
            history_watts: VecDeque::with_capacity(240),
            history_cpu: VecDeque::with_capacity(240),
            history_vram: VecDeque::with_capacity(240),
        }
    }
}

pub struct TelemetryMonitor {
    state: Arc<Mutex<TelemetrySnapshot>>,
    shutdown: Arc<AtomicBool>,
    burner_active: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl TelemetryMonitor {
    pub fn new() -> Self {
        let state = Arc::new(Mutex::new(TelemetrySnapshot::default()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let burner_active = Arc::new(AtomicBool::new(false));

        let st_clone = Arc::clone(&state);
        let sd_clone = Arc::clone(&shutdown);
        let ba_clone = Arc::clone(&burner_active);

        let worker = thread::Builder::new()
            .name("pyro-telemetry-v2".to_string())
            .spawn(move || {
                telemetry_loop(st_clone, sd_clone, ba_clone);
            })
            .expect("failed to spawn telemetry thread");

        Self {
            state,
            shutdown,
            burner_active,
            worker: Some(worker),
        }
    }

    pub fn set_burner_active(&self, active: bool) {
        self.burner_active.store(active, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.state.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn reset_energy_and_peaks(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.total_energy_kj = 0.0;
            g.peak_gpu_temp_c = g.gpu_temp_c.unwrap_or(0);
            g.peak_gpu_power_w = g.gpu_power_w.unwrap_or(0.0);
            g.peak_total_heat_w = g.est_total_heat_w;
        }
    }
}

impl Drop for TelemetryMonitor {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Dynamic NVIDIA NVML FFI (reads C:\Windows\System32\nvml.dll directly)
// ============================================================================
#[repr(C)]
#[derive(Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type NvmlDevice = *mut c_void;
const NVML_SUCCESS: c_int = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_CLOCK_GRAPHICS: c_uint = 0;
const NVML_CLOCK_MEM: c_uint = 2;

// NVML Clocks Event / Throttle Reason bitmasks
const NVML_CLOCKS_EVENT_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;
const NVML_CLOCKS_EVENT_HW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0040;
const NVML_CLOCKS_EVENT_SW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0020;

struct NvmlHandle {
    _lib: Library,
    device: NvmlDevice,
    name: String,
    power_limit_w: Option<f32>,
    fn_shutdown: unsafe extern "C" fn() -> c_int,
    fn_get_temp: unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int,
    fn_get_power: unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int,
    fn_get_util: unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int,
    fn_get_fan: Option<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int>,
    fn_get_clock: Option<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int>,
    fn_get_throttle: Option<unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> c_int>,
}

impl NvmlHandle {
    fn try_open() -> Option<Self> {
        let candidates = [
            "nvml.dll",
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ];
        let mut lib_opt = None;
        for path in candidates {
            if let Ok(lib) = unsafe { Library::new(path) } {
                lib_opt = Some(lib);
                break;
            }
        }
        let lib = lib_opt?;

        unsafe {
            let init: Symbol<unsafe extern "C" fn() -> c_int> = lib
                .get(b"nvmlInit_v2\0")
                .or_else(|_| lib.get(b"nvmlInit\0"))
                .ok()?;
            if init() != NVML_SUCCESS {
                return None;
            }

            let shutdown: unsafe extern "C" fn() -> c_int =
                *lib.get::<unsafe extern "C" fn() -> c_int>(b"nvmlShutdown\0").ok()?;
            let get_by_idx: Symbol<unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int> = lib
                .get(b"nvmlDeviceGetHandleByIndex_v2\0")
                .or_else(|_| lib.get(b"nvmlDeviceGetHandleByIndex\0"))
                .ok()?;
            let mut device: NvmlDevice = std::ptr::null_mut();
            if get_by_idx(0, &mut device) != NVML_SUCCESS || device.is_null() {
                shutdown();
                return None;
            }

            let name = if let Ok(get_name) = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int>(
                    b"nvmlDeviceGetName\0",
                ) {
                let mut buf = [0_u8; 96];
                if get_name(device, buf.as_mut_ptr() as *mut c_char, buf.len() as c_uint)
                    == NVML_SUCCESS
                {
                    CStr::from_ptr(buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "NVIDIA GPU".to_string()
                }
            } else {
                "NVIDIA GPU".to_string()
            };

            let power_limit_w = if let Ok(get_lim) = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int>(
                    b"nvmlDeviceGetEnforcedPowerLimit\0",
                )
                .or_else(|_| {
                    lib.get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int>(
                        b"nvmlDeviceGetPowerManagementLimit\0",
                    )
                }) {
                let mut mw: c_uint = 0;
                if get_lim(device, &mut mw) == NVML_SUCCESS {
                    Some(mw as f32 / 1000.0)
                } else {
                    None
                }
            } else {
                None
            };

            let fn_get_temp = *lib
                .get::<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int>(
                    b"nvmlDeviceGetTemperature\0",
                )
                .ok()?;
            let fn_get_power = *lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int>(
                    b"nvmlDeviceGetPowerUsage\0",
                )
                .ok()?;
            let fn_get_util = *lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int>(
                    b"nvmlDeviceGetUtilizationRates\0",
                )
                .ok()?;
            let fn_get_fan = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int>(
                    b"nvmlDeviceGetFanSpeed\0",
                )
                .ok()
                .map(|s| *s);
            let fn_get_clock = lib
                .get::<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int>(
                    b"nvmlDeviceGetClockInfo\0",
                )
                .ok()
                .map(|s| *s);
            let fn_get_throttle = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> c_int>(
                    b"nvmlDeviceGetCurrentClocksEventReasons\0",
                )
                .or_else(|_| {
                    lib.get::<unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> c_int>(
                        b"nvmlDeviceGetCurrentClocksThrottleReasons\0",
                    )
                })
                .ok()
                .map(|s| *s);

            Some(Self {
                _lib: lib,
                device,
                name,
                power_limit_w,
                fn_shutdown: shutdown,
                fn_get_temp,
                fn_get_power,
                fn_get_util,
                fn_get_fan,
                fn_get_clock,
                fn_get_throttle,
            })
        }
    }

    fn poll(&self) -> NvmlReading {
        let mut r = NvmlReading::default();
        unsafe {
            let mut temp = 0_u32;
            if (self.fn_get_temp)(self.device, NVML_TEMPERATURE_GPU, &mut temp) == NVML_SUCCESS {
                r.temp_c = Some(temp);
            }
            let mut mw = 0_u32;
            if (self.fn_get_power)(self.device, &mut mw) == NVML_SUCCESS {
                r.power_w = Some(mw as f32 / 1000.0);
            }
            let mut util = NvmlUtilization::default();
            if (self.fn_get_util)(self.device, &mut util) == NVML_SUCCESS {
                r.gpu_util = Some(util.gpu);
                r.mem_util = Some(util.memory);
            }
            if let Some(f) = self.fn_get_fan {
                let mut fan = 0_u32;
                if f(self.device, &mut fan) == NVML_SUCCESS {
                    r.fan_pct = Some(fan);
                }
            }
            if let Some(f) = self.fn_get_clock {
                let mut clk = 0_u32;
                if f(self.device, NVML_CLOCK_GRAPHICS, &mut clk) == NVML_SUCCESS {
                    r.core_mhz = Some(clk);
                }
                let mut mclk = 0_u32;
                if f(self.device, NVML_CLOCK_MEM, &mut mclk) == NVML_SUCCESS {
                    r.mem_mhz = Some(mclk);
                }
            }
            if let Some(f) = self.fn_get_throttle {
                let mut mask: c_ulonglong = 0;
                if f(self.device, &mut mask) == NVML_SUCCESS {
                    let bits = mask as u64;
                    r.power_capped = (bits & NVML_CLOCKS_EVENT_SW_POWER_CAP) != 0;
                    r.thermal_throttled = (bits
                        & (NVML_CLOCKS_EVENT_HW_THERMAL_SLOWDOWN
                            | NVML_CLOCKS_EVENT_SW_THERMAL_SLOWDOWN))
                        != 0;
                }
            }
        }
        r
    }
}

impl Drop for NvmlHandle {
    fn drop(&mut self) {
        unsafe {
            (self.fn_shutdown)();
        }
    }
}

#[derive(Default)]
struct NvmlReading {
    temp_c: Option<u32>,
    power_w: Option<f32>,
    gpu_util: Option<u32>,
    mem_util: Option<u32>,
    fan_pct: Option<u32>,
    core_mhz: Option<u32>,
    mem_mhz: Option<u32>,
    power_capped: bool,
    thermal_throttled: bool,
}

// ============================================================================
// Windows Native CPU & RAM Sampling
// ============================================================================
#[cfg(windows)]
fn read_system_times() -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;

    fn ft_to_u64(ft: FILETIME) -> u64 {
        ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
    }

    let mut idle = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let mut kernel = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let mut user = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    if ok != 0 {
        Some((ft_to_u64(idle), ft_to_u64(kernel), ft_to_u64(user)))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn read_system_times() -> Option<(u64, u64, u64)> {
    None
}

#[cfg(windows)]
fn read_ram_gb() -> (f32, f32) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        let total = status.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0);
        let avail = status.ullAvailPhys as f64 / (1024.0 * 1024.0 * 1024.0);
        ((total - avail).max(0.0) as f32, total as f32)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(not(windows))]
fn read_ram_gb() -> (f32, f32) {
    (0.0, 0.0)
}

#[cfg(windows)]
fn read_cpu_name() -> String {
    use windows_sys::Win32::System::Registry::{
        HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExA,
        RegQueryValueExA,
    };
    let subkey = b"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0";
    let value = b"ProcessorNameString\0";
    let mut hkey: HKEY = std::ptr::null_mut();
    let status = unsafe {
        RegOpenKeyExA(
            HKEY_LOCAL_MACHINE,
            subkey.as_ptr(),
            0,
            KEY_READ,
            &mut hkey,
        )
    };
    if status != 0 {
        return "x86_64 CPU".to_string();
    }
    let mut buf = [0_u8; 256];
    let mut len = buf.len() as u32;
    let mut vtype: REG_VALUE_TYPE = 0;
    let q = unsafe {
        RegQueryValueExA(
            hkey,
            value.as_ptr(),
            std::ptr::null_mut(),
            &mut vtype,
            buf.as_mut_ptr(),
            &mut len,
        )
    };
    unsafe {
        RegCloseKey(hkey);
    }
    if q == 0 && len > 0 {
        let slice = &buf[..(len as usize).min(buf.len())];
        let s = String::from_utf8_lossy(slice)
            .trim_end_matches('\0')
            .trim()
            .to_string();
        if !s.is_empty() {
            return s;
        }
    }
    "x86_64 CPU".to_string()
}

#[cfg(not(windows))]
fn read_cpu_name() -> String {
    "CPU".to_string()
}

fn telemetry_loop(
    state: Arc<Mutex<TelemetrySnapshot>>,
    shutdown: Arc<AtomicBool>,
    burner_active: Arc<AtomicBool>,
) {
    let nvml = NvmlHandle::try_open();
    if let Ok(mut g) = state.lock() {
        if let Some(ref n) = nvml {
            g.nvml_available = true;
            g.gpu_name = n.name.clone();
            g.gpu_power_limit_w = n.power_limit_w;
        }
    }

    // Keep a 4-sample (~750ms) rolling raw GetSystemTimes window to eliminate
    // Windows 15.6ms clock-tick quantization aliasing (sawtooth 86% <-> 100%)
    let mut time_ring: VecDeque<(u64, u64, u64)> = VecDeque::with_capacity(4);
    if let Some(t) = read_system_times() {
        time_ring.push_back(t);
    }
    let mut last_tick = Instant::now();

    while !shutdown.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(250));
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f64();
        last_tick = now;

        let cur_times = read_system_times();
        let cpu_pct = match (time_ring.front().copied(), cur_times) {
            (Some((pi, pk, pu)), Some((ci, ck, cu))) => {
                let d_idle = ci.saturating_sub(pi);
                let d_kernel = ck.saturating_sub(pk);
                let d_user = cu.saturating_sub(pu);
                let d_total = d_kernel.saturating_add(d_user);
                if d_total > 0 {
                    let busy = d_total.saturating_sub(d_idle);
                    ((busy as f64 / d_total as f64) * 100.0).clamp(0.0, 100.0) as f32
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        if let Some(t) = cur_times {
            if time_ring.len() >= 3 {
                time_ring.pop_front();
            }
            time_ring.push_back(t);
        }

        let (ram_used, ram_total) = read_ram_gb();
        let nvml_r = nvml.as_ref().map(|n| n.poll());

        // Conservative estimate for CPU FP64 AVX2+IMC (~15W idle -> ~90W sustained PL1/PL2)
        let est_cpu_w = 15.0 + (cpu_pct / 100.0) * 75.0;
        let gpu_w = nvml_r.as_ref().and_then(|r| r.power_w).unwrap_or(0.0);
        // Platform + PSU/VRM + DDR + fans thermal dissipation
        let platform_w = 25.0 + if burner_active.load(Ordering::Relaxed) { 25.0 } else { 0.0 };
        let total_w = gpu_w + est_cpu_w + platform_w;
        let btu_hr = total_w * 3.412_14;

        if let Ok(mut g) = state.lock() {
            g.cpu_usage_pct = cpu_pct;
            g.ram_used_gb = ram_used;
            g.ram_total_gb = ram_total;

            if let Some(r) = nvml_r {
                g.gpu_temp_c = r.temp_c;
                g.gpu_power_w = r.power_w;
                g.gpu_util_pct = r.gpu_util;
                g.gpu_mem_util_pct = r.mem_util;
                g.gpu_fan_pct = r.fan_pct;
                g.gpu_clock_mhz = r.core_mhz;
                g.gpu_mem_clock_mhz = r.mem_mhz;
                g.gpu_power_capped = r.power_capped;
                g.gpu_thermal_throttled = r.thermal_throttled;
                if let Some(t) = r.temp_c {
                    if t > g.peak_gpu_temp_c {
                        g.peak_gpu_temp_c = t;
                    }
                }
                if let Some(pw) = r.power_w {
                    if pw > g.peak_gpu_power_w {
                        g.peak_gpu_power_w = pw;
                    }
                }
            }

            g.est_cpu_power_w = est_cpu_w;
            g.est_total_heat_w = total_w;
            g.est_total_btu_hr = btu_hr;
            if total_w > g.peak_total_heat_w {
                g.peak_total_heat_w = total_w;
            }
            if burner_active.load(Ordering::Relaxed) {
                g.total_energy_kj += (total_w as f64) * dt / 1000.0;
            }

            let temp_val = g.gpu_temp_c.unwrap_or(0) as f32;
            let vram_val = g.gpu_mem_util_pct.unwrap_or(0) as f32;
            push_ring(&mut g.history_temp, temp_val, 240);
            push_ring(&mut g.history_watts, total_w, 240);
            push_ring(&mut g.history_cpu, cpu_pct, 240);
            push_ring(&mut g.history_vram, vram_val, 240);
        }
    }
}

fn push_ring(q: &mut VecDeque<f32>, val: f32, cap: usize) {
    if q.len() >= cap {
        q.pop_front();
    }
    q.push_back(val);
}
