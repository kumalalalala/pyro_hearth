mod cpu_burner;
mod gpu_burner;
mod telemetry;
mod ui;

use crate::cpu_burner::CpuBurner;
use crate::gpu_burner::GpuBurner;
use crate::telemetry::TelemetryMonitor;
use crate::ui::PyroHearthApp;
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();

    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let secs: u64 = args
            .get(pos + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(6)
            .clamp(1, 60);
        run_headless_bench(secs);
        return Ok(());
    }

    let auto_start = args.iter().any(|a| a == "--auto-start");

    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("PyroHearth v2 — Lò Sưởi PC Siêu Tỏa Nhiệt")
            .with_inner_size([920.0, 790.0])
            .with_min_inner_size([780.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "PyroHearth v2",
        native_options,
        Box::new(move |cc| Ok(Box::new(PyroHearthApp::new(cc, auto_start)))),
    )?;
    Ok(())
}

/// Deterministic headless thermal verification mode (`--bench <seconds>`).
fn run_headless_bench(seconds: u64) {
    let mut cpu = CpuBurner::new();
    let mut gpu = GpuBurner::new();
    let telemetry = TelemetryMonitor::new();

    let init_deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < init_deadline {
        let ginfo = gpu.info();
        if ginfo.available || ginfo.error.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(350));

    let ginfo = gpu.info();
    let baseline = telemetry.snapshot();
    println!("=== PYROHEARTH v2 REAL-TEST THERMAL BENCHMARK ({seconds}s) ===");
    println!(
        "CPU: {} ({} threads, kernel: {})",
        baseline.cpu_name,
        cpu.total_logical_cores(),
        cpu.kernel_kind().label()
    );
    println!(
        "GPU: {} | Backend: {} | Pipeline: {} | VRAM Alloc: {} MB | NVML: {}",
        ginfo.adapter_name,
        ginfo.backend_name,
        ginfo.pipeline_desc,
        ginfo.vram_footprint_mb,
        baseline.nvml_available
    );
    println!(
        "Baseline: CPU={:.1}% | GPU_Temp={}°C | GPU_Pwr={:.1}W/{:.0}W | Core={}% | VRAM={}%",
        baseline.cpu_usage_pct,
        baseline.gpu_temp_c.unwrap_or(0),
        baseline.gpu_power_w.unwrap_or(0.0),
        baseline.gpu_power_limit_w.unwrap_or(0.0),
        baseline.gpu_util_pct.unwrap_or(0),
        baseline.gpu_mem_util_pct.unwrap_or(0),
    );

    telemetry.set_burner_active(true);
    cpu.start(cpu.total_logical_cores(), 100, false);
    gpu.start(100);

    let t0 = Instant::now();
    for sec in 1..=seconds {
        std::thread::sleep(Duration::from_secs(1));
        cpu.sample_throughput();
        gpu.sample_throughput();
        let s = telemetry.snapshot();
        println!(
            "[{sec:2}s/{seconds}s] CPU={:5.1}% ({:5.1} GFLOP/s FP64, {:4.1} GB/s RAM) | GPU={:3}% / VRAM={:2}% ({:5.2} TFLOP/s, {:.1}ms) | Temp={}°C | GPU_Pwr={:5.1}W | PowerCap={} | EstTot={:5.1}W",
            s.cpu_usage_pct,
            cpu.current_gflops,
            cpu.current_mem_gbs,
            s.gpu_util_pct.unwrap_or(0),
            s.gpu_mem_util_pct.unwrap_or(0),
            gpu.current_tflops,
            gpu.last_dispatch_ms(),
            s.gpu_temp_c.unwrap_or(0),
            s.gpu_power_w.unwrap_or(0.0),
            if s.gpu_power_capped { "ACTIVE" } else { "no" },
            s.est_total_heat_w,
        );
    }

    cpu.stop();
    gpu.stop();
    telemetry.set_burner_active(false);
    let elapsed = t0.elapsed().as_secs_f64();
    let final_snap = telemetry.snapshot();
    println!(
        "Stopped cleanly in {:.2}s. Peak GPU_Pwr={:.1}W | Peak GPU_Temp={}°C | Peak Est_Total={:.1}W | Energy={:.2} kJ",
        elapsed,
        final_snap.peak_gpu_power_w,
        final_snap.peak_gpu_temp_c,
        final_snap.peak_total_heat_w,
        final_snap.total_energy_kj
    );
}
