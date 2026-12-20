use crate::cpu_burner::{CpuBurner, boost_gui_thread_priority};
use crate::gpu_burner::GpuBurner;
use crate::telemetry::{TelemetryMonitor, TelemetrySnapshot};
use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText,
    Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BurnMode {
    MaxAll,
    GpuOnly,
    CpuOnly,
}

impl BurnMode {
    fn label(self) -> &'static str {
        match self {
            Self::MaxAll => "MAX TỔNG LỰC (CPU FP64 + GPU MSAA/ROPs + VRAM)",
            Self::GpuOnly => "CHỈ GPU (4x MSAA + TMU + ROP + 512MB VRAM)",
            Self::CpuOnly => "CHỈ CPU (FP64 AVX2+FMA3 + L1/DDR)",
        }
    }
}

/// Real cellular-advection procedural volumetric fire simulator (blackbody color ramp).
/// Renders a smooth bilinearly-upscaled 180x48 fire texture (<0.05 ms/frame) with zero circle artifacts!
struct FireSimulator {
    w: usize,
    h: usize,
    heat_grid: Vec<f32>,
    next_grid: Vec<f32>,
    rng: u64,
    texture: Option<TextureHandle>,
}

impl FireSimulator {
    fn new() -> Self {
        let w = 180;
        let h = 48;
        Self {
            w,
            h,
            heat_grid: vec![0.0; w * h],
            next_grid: vec![0.0; w * h],
            rng: 0x9E37_79B9_7F4A_7C15,
            texture: None,
        }
    }

    #[inline]
    fn rand_f32(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        ((self.rng >> 40) as f32) / 16_777_216.0
    }

    fn step_and_upload(&mut self, ctx: &egui::Context, power_norm: f32, heating: bool) -> egui::TextureId {
        let w = self.w;
        let h = self.h;

        // Fuel the bottom ember row proportional to real measured wattage
        let base_intensity = if heating {
            0.72 + 0.28 * power_norm
        } else {
            0.12 + 0.14 * power_norm
        };

        for x in 0..w {
            let fx = x as f32 / (w as f32);
            let center_bias = 1.0 - ((fx - 0.5).abs() * 1.4).powf(1.6) * 0.45;
            let flicker = 0.55 + 0.45 * self.rand_f32();
            let hotspot = if heating && self.rand_f32() > 0.72 { 0.28 } else { 0.0 };
            self.heat_grid[(h - 1) * w + x] =
                ((base_intensity * center_bias * flicker) + hotspot).clamp(0.0, 1.0);
        }

        // Upward buoyancy advection + turbulent lateral curl + radiative cooling
        let cooling_base = if heating {
            0.017 - 0.005 * power_norm
        } else {
            0.052
        };

        for y in 0..(h - 1) {
            let row = y * w;
            let below = (y + 1) * w;
            let below2 = (y + 2).min(h - 1) * w;
            for x in 0..w {
                let xl = x.saturating_sub(1);
                let xr = (x + 1).min(w - 1);
                let drift = self.rand_f32();
                let src_x = if drift < 0.28 {
                    xl
                } else if drift > 0.72 {
                    xr
                } else {
                    x
                };

                let avg = (self.heat_grid[below + src_x] * 2.1
                    + self.heat_grid[below + xl] * 0.7
                    + self.heat_grid[below + xr] * 0.7
                    + self.heat_grid[below2 + x] * 0.5)
                    / 4.0;

                let cool = cooling_base * (0.45 + 1.15 * self.rand_f32());
                self.next_grid[row + x] = (avg - cool).max(0.0);
            }
        }
        // Copy bottom row into next_grid and swap
        self.next_grid[(h - 1) * w..].copy_from_slice(&self.heat_grid[(h - 1) * w..]);
        std::mem::swap(&mut self.heat_grid, &mut self.next_grid);

        // Blackbody thermal palette: deep obsidian -> dark crimson -> glowing ember -> molten orange -> white-gold
        let mut pixels = vec![Color32::TRANSPARENT; w * h];
        for (i, &v) in self.heat_grid.iter().enumerate() {
            pixels[i] = blackbody_color(v, heating);
        }

        let image = ColorImage::new([w, h], pixels);

        let handle = self.texture.get_or_insert_with(|| {
            ctx.load_texture("pyro_fire_sim", image.clone(), TextureOptions::LINEAR)
        });
        handle.set(image, TextureOptions::LINEAR);
        handle.id()
    }
}

#[inline]
fn blackbody_color(v: f32, heating: bool) -> Color32 {
    let t = v.clamp(0.0, 1.0);
    if t < 0.04 {
        return if heating {
            Color32::from_rgb(20, 11, 10)
        } else {
            Color32::from_rgb(17, 17, 22)
        };
    }
    let (r, g, b) = if t < 0.30 {
        let k = (t - 0.04) / 0.26;
        (20.0 + k * 145.0, 11.0 + k * 16.0, 10.0 + k * 2.0)
    } else if t < 0.62 {
        let k = (t - 0.30) / 0.32;
        (165.0 + k * 85.0, 27.0 + k * 95.0, 12.0 + k * 6.0)
    } else if t < 0.86 {
        let k = (t - 0.62) / 0.24;
        (250.0 + k * 5.0, 122.0 + k * 98.0, 18.0 + k * 62.0)
    } else {
        let k = (t - 0.86) / 0.14;
        (255.0, 220.0 + k * 32.0, 80.0 + k * 145.0)
    };
    Color32::from_rgb(r as u8, g as u8, b as u8)
}

pub struct PyroHearthApp {
    cpu: CpuBurner,
    gpu: GpuBurner,
    telemetry: TelemetryMonitor,
    fire_sim: FireSimulator,

    heating: bool,
    mode: BurnMode,
    intensity_pct: u8,
    cpu_threads: usize,
    low_priority_cpu: bool,

    safety_guard_enabled: bool,
    safety_cutoff_c: u32,
    safety_throttled: bool,

    burn_started_at: Option<Instant>,
    total_burn_elapsed: Duration,
    start_time: Instant,
}

impl PyroHearthApp {
    pub fn new(cc: &eframe::CreationContext<'_>, auto_start: bool) -> Self {
        boost_gui_thread_priority();
        install_vietnamese_fonts(&cc.egui_ctx);
        apply_forge_theme(&cc.egui_ctx);

        let cpu = CpuBurner::new();
        let cpu_threads = cpu.total_logical_cores();
        let gpu = GpuBurner::new();
        let telemetry = TelemetryMonitor::new();

        let mut app = Self {
            cpu,
            gpu,
            telemetry,
            fire_sim: FireSimulator::new(),
            heating: false,
            mode: BurnMode::MaxAll,
            intensity_pct: 100,
            cpu_threads,
            low_priority_cpu: false, // NORMAL workers + ABOVE_NORMAL GUI -> flat 100% CPU, zero UI lag!
            safety_guard_enabled: true,
            safety_cutoff_c: 88,
            safety_throttled: false,
            burn_started_at: None,
            total_burn_elapsed: Duration::ZERO,
            start_time: Instant::now(),
        };

        if auto_start {
            app.ignite();
        }
        app
    }

    fn ignite(&mut self) {
        self.heating = true;
        self.safety_throttled = false;
        self.burn_started_at = Some(Instant::now());
        self.telemetry.set_burner_active(true);
        self.sync_engines();
    }

    fn extinguish(&mut self) {
        if let Some(t0) = self.burn_started_at.take() {
            self.total_burn_elapsed += t0.elapsed();
        }
        self.heating = false;
        self.safety_throttled = false;
        self.telemetry.set_burner_active(false);
        self.cpu.stop();
        self.gpu.stop();
    }

    fn sync_engines(&mut self) {
        if !self.heating {
            self.cpu.stop();
            self.gpu.stop();
            return;
        }

        let want_cpu = matches!(self.mode, BurnMode::MaxAll | BurnMode::CpuOnly);
        let want_gpu =
            matches!(self.mode, BurnMode::MaxAll | BurnMode::GpuOnly) && !self.safety_throttled;

        if want_cpu {
            if !self.cpu.is_running() || self.cpu.active_worker_count() != self.cpu_threads {
                self.cpu
                    .start(self.cpu_threads, self.intensity_pct, self.low_priority_cpu);
            } else {
                self.cpu.set_intensity(self.intensity_pct);
                self.cpu.set_low_priority(self.low_priority_cpu);
            }
        } else if self.cpu.is_running() {
            self.cpu.stop();
        }

        if want_gpu {
            if !self.gpu.is_running() {
                self.gpu.start(self.intensity_pct);
            } else {
                self.gpu.set_intensity(self.intensity_pct);
            }
        } else if self.gpu.is_running() {
            self.gpu.stop();
        }
    }

    fn check_thermal_guard(&mut self, snap: &TelemetrySnapshot) {
        if !self.heating || !self.safety_guard_enabled {
            if self.safety_throttled {
                self.safety_throttled = false;
                self.sync_engines();
            }
            return;
        }

        if let Some(temp) = snap.gpu_temp_c {
            if !self.safety_throttled && temp >= self.safety_cutoff_c {
                self.safety_throttled = true;
                self.gpu.stop();
            } else if self.safety_throttled && temp <= self.safety_cutoff_c.saturating_sub(5) {
                self.safety_throttled = false;
                self.sync_engines();
            }
        }
    }

    fn current_elapsed(&self) -> Duration {
        self.total_burn_elapsed
            + self
                .burn_started_at
                .map(|t| t.elapsed())
                .unwrap_or(Duration::ZERO)
    }
}

impl eframe::App for PyroHearthApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        ctx.request_repaint_after(if self.heating {
            Duration::from_millis(33)
        } else {
            Duration::from_millis(100)
        });

        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) && self.heating {
            self.extinguish();
        } else if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            if self.heating {
                self.extinguish();
            } else {
                self.ignite();
            }
        }

        self.cpu.sample_throughput();
        self.gpu.sample_throughput();
        let snap = self.telemetry.snapshot();
        let gpu_info = self.gpu.info();
        self.check_thermal_guard(&snap);

        let bg_color = Color32::from_rgb(13, 12, 15);
        egui::CentralPanel::default()
            .frame(Frame::new().fill(bg_color).inner_margin(Margin::same(16)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.draw_header(ui, &snap);
                    ui.add_space(10.0);
                    self.draw_furnace_hero(ui, &ctx, &snap);
                    ui.add_space(12.0);
                    self.draw_kpi_grid(ui, &snap, &gpu_info);
                    ui.add_space(12.0);
                    self.draw_thermal_chart(ui, &snap);
                    ui.add_space(12.0);
                    self.draw_controls(ui, &snap, &gpu_info);
                });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.extinguish();
    }
}

impl PyroHearthApp {
    fn draw_header(&self, ui: &mut egui::Ui, snap: &TelemetrySnapshot) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("PYROHEARTH v2")
                            .size(22.0)
                            .strong()
                            .color(Color32::from_rgb(255, 138, 43)),
                    );
                    ui.label(
                        RichText::new("LÒ SƯỞI PC SIÊU TỎA NHIỆT — POWER VIRUS EDITION")
                            .size(12.5)
                            .color(Color32::from_rgb(185, 175, 170)),
                    );
                });
                ui.label(
                    RichText::new(format!(
                        "Rust Native • {} ({} luồng) • {}",
                        self.cpu.kernel_kind().label(),
                        self.cpu.total_logical_cores(),
                        if snap.gpu_name.is_empty() {
                            "wgpu Dual-Domain"
                        } else {
                            &snap.gpu_name
                        }
                    ))
                    .size(11.5)
                    .color(Color32::from_rgb(135, 130, 135)),
                );
            });

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (badge_text, badge_bg, badge_fg) = if !self.heating {
                    (
                        "ĐANG NGHỈ — NGUỘI",
                        Color32::from_rgb(35, 36, 44),
                        Color32::from_rgb(165, 172, 185),
                    )
                } else if self.safety_throttled {
                    (
                        "BẢO VỆ NHIỆT — TẠM HẠ GPU",
                        Color32::from_rgb(95, 58, 12),
                        Color32::from_rgb(255, 208, 102),
                    )
                } else if snap.gpu_power_capped {
                    (
                        "CHẠM TRẦN TDP — MAX NHIỆT",
                        Color32::from_rgb(168, 32, 14),
                        Color32::from_rgb(255, 232, 140),
                    )
                } else {
                    (
                        "ĐANG ĐỐT LÒ MAX NHIỆT",
                        Color32::from_rgb(138, 28, 16),
                        Color32::from_rgb(255, 214, 153),
                    )
                };

                Frame::new()
                    .fill(badge_bg)
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(12, 6))
                    .stroke(Stroke::new(1.0, badge_fg.gamma_multiply(0.45)))
                    .show(ui, |ui| {
                        ui.label(RichText::new(badge_text).size(12.0).strong().color(badge_fg));
                    });
            });
        });
    }

    fn draw_furnace_hero(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        snap: &TelemetrySnapshot,
    ) {
        let avail_w = ui.available_width();
        let hero_h = 192.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, hero_h), Sense::hover());

        let power_limit = snap.gpu_power_limit_w.unwrap_or(250.0).max(100.0);
        let power_norm = (snap.gpu_power_w.unwrap_or(0.0) / power_limit).clamp(0.0, 1.0);
        let tex_id = self.fire_sim.step_and_upload(ctx, power_norm, self.heating);
        let t = self.start_time.elapsed().as_secs_f32();

        let painter = ui.painter_at(rect);

        // Draw bilinear-filtered real cellular fire texture filling the chamber
        let inner_rect = rect.shrink(1.5);
        painter.image(
            tex_id,
            inner_rect,
            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        // Crisp rising incandescent sparks on top of volumetric fire
        if self.heating {
            for s in 0..28 {
                let sf = s as f32;
                let cycle = (t * (0.48 + (sf * 0.23).sin().abs() * 0.72) + sf * 0.29) % 1.0;
                let sx = inner_rect.left()
                    + (((sf * 73.13).sin() * 0.5 + 0.5) * inner_rect.width())
                    + (t * 2.8 + sf * 1.3).sin() * 16.0;
                let sy = inner_rect.bottom() - 10.0 - cycle * (inner_rect.height() - 18.0);
                let alpha = ((1.0 - cycle).powf(0.8) * 235.0) as u8;
                painter.circle_filled(
                    Pos2::new(
                        sx.clamp(inner_rect.left() + 6.0, inner_rect.right() - 6.0),
                        sy,
                    ),
                    1.4 + (1.0 - cycle) * 2.0,
                    Color32::from_rgba_unmultiplied(255, 224, 130, alpha),
                );
            }
        }

        // Rounded outer frame border
        let border_col = if self.heating {
            if snap.gpu_power_capped {
                Color32::from_rgb(255, 160, 48)
            } else {
                Color32::from_rgb(255, 108, 30)
            }
        } else {
            Color32::from_rgb(54, 52, 62)
        };
        painter.rect_stroke(
            rect,
            CornerRadius::same(14),
            Stroke::new(1.8, border_col),
            StrokeKind::Inside,
        );

        // Central One-Click Power Button
        let btn_w = (avail_w * 0.54).clamp(300.0, 470.0);
        let btn_h = 64.0;
        let btn_rect = Rect::from_center_size(
            Pos2::new(rect.center().x, rect.center().y - 12.0),
            Vec2::new(btn_w, btn_h),
        );

        let resp = ui.interact(
            btn_rect,
            ui.scope_id().with("main_ignite_btn"),
            Sense::click(),
        );
        let hovered = resp.hovered();

        let (btn_bg, btn_stroke, btn_title, btn_sub) = if self.heating {
            (
                if hovered {
                    Color32::from_rgba_unmultiplied(212, 36, 26, 240)
                } else {
                    Color32::from_rgba_unmultiplied(178, 24, 18, 232)
                },
                Color32::from_rgb(255, 182, 135),
                "TẮT LÒ SƯỞI NGAY  (STOP)",
                "Nhấn nút hoặc phím SPACE / ESC để ngắt tải tức thì (<50ms)",
            )
        } else {
            (
                if hovered {
                    Color32::from_rgba_unmultiplied(245, 108, 22, 245)
                } else {
                    Color32::from_rgba_unmultiplied(216, 82, 14, 238)
                },
                Color32::from_rgb(255, 226, 156),
                "BẬT LÒ SƯỞI — MAX NHIỆT (1 CLICK)",
                "Đốt sát trần TDP: GPU 4x MSAA+ROPs+VRAM + CPU FP64 AVX2",
            )
        };

        painter.rect_filled(
            btn_rect.expand(if hovered { 5.0 } else { 3.0 }),
            CornerRadius::same(16),
            Color32::from_rgba_unmultiplied(0, 0, 0, 110),
        );
        painter.rect(
            btn_rect,
            CornerRadius::same(13),
            btn_bg,
            Stroke::new(2.0, btn_stroke),
            StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(btn_rect.center().x, btn_rect.center().y - 9.0),
            Align2::CENTER_CENTER,
            btn_title,
            FontId::proportional(17.5),
            Color32::WHITE,
        );
        painter.text(
            Pos2::new(btn_rect.center().x, btn_rect.center().y + 14.0),
            Align2::CENTER_CENTER,
            btn_sub,
            FontId::proportional(11.0),
            Color32::from_rgb(255, 240, 224),
        );

        // High-contrast translucent telemetry strip along bottom of hearth
        let elapsed = self.current_elapsed().as_secs();
        let cap_label = if snap.gpu_power_capped {
            "POWER CAP: MAX"
        } else {
            "POWER CAP: -"
        };
        let footer_text = format!(
            "Tổng nhiệt: ~{:.0} W ({:.0} BTU/h)   •   Đỉnh GPU: {:.1} W   •   Đỉnh hệ thống: {:.0} W   •   {}   •   Đã phát: {:.1} kJ   •   {:02}:{:02}",
            snap.est_total_heat_w,
            snap.est_total_btu_hr,
            snap.peak_gpu_power_w,
            snap.peak_total_heat_w,
            cap_label,
            snap.total_energy_kj,
            elapsed / 60,
            elapsed % 60
        );
        let footer_strip = Rect::from_min_max(
            Pos2::new(rect.left() + 12.0, rect.bottom() - 34.0),
            Pos2::new(rect.right() - 12.0, rect.bottom() - 9.0),
        );
        painter.rect_filled(
            footer_strip,
            CornerRadius::same(8),
            Color32::from_rgba_unmultiplied(10, 9, 13, 212),
        );
        painter.text(
            footer_strip.center(),
            Align2::CENTER_CENTER,
            footer_text,
            FontId::proportional(12.0),
            Color32::from_rgb(255, 238, 210),
        );

        if resp.clicked() {
            if self.heating {
                self.extinguish();
            } else {
                self.ignite();
            }
        }
    }

    fn draw_kpi_grid(
        &self,
        ui: &mut egui::Ui,
        snap: &TelemetrySnapshot,
        gpu_info: &crate::gpu_burner::GpuBurnerInfo,
    ) {
        ui.columns(4, |cols| {
            // Card 1: GPU Temperature & Fan
            let temp_str = snap
                .gpu_temp_c
                .map(|t| format!("{t} °C"))
                .unwrap_or_else(|| "N/A".to_string());
            let temp_col = match snap.gpu_temp_c.unwrap_or(0) {
                0..=55 => Color32::from_rgb(120, 215, 255),
                56..=74 => Color32::from_rgb(255, 196, 77),
                75..=84 => Color32::from_rgb(255, 118, 45),
                _ => Color32::from_rgb(255, 72, 72),
            };
            let fan_sub = format!(
                "Đỉnh: {}°C • Quạt: {}",
                snap.peak_gpu_temp_c,
                snap.gpu_fan_pct
                    .map(|f| format!("{f}%"))
                    .unwrap_or_else(|| "-".to_string())
            );
            draw_metric_card(&mut cols[0], "NHIỆT ĐỘ GPU", &temp_str, &fan_sub, temp_col);

            // Card 2: GPU Power (Exact NVML Watts + Power Cap status)
            let pwr_str = snap
                .gpu_power_w
                .map(|w| format!("{w:.1} W"))
                .unwrap_or_else(|| "N/A".to_string());
            let pwr_col = if snap.gpu_power_capped {
                Color32::from_rgb(255, 92, 54)
            } else {
                Color32::from_rgb(255, 158, 56)
            };
            let pwr_sub = match (snap.gpu_power_limit_w, snap.gpu_clock_mhz) {
                (Some(lim), Some(clk)) => {
                    let pct = (snap.gpu_power_w.unwrap_or(0.0) / lim * 100.0).min(105.0);
                    if snap.gpu_power_capped {
                        format!("{pct:.0}% TDP ({lim:.0}W) • POWER CAP")
                    } else {
                        format!("{pct:.0}% TDP ({lim:.0}W) • {clk} MHz")
                    }
                }
                (Some(lim), None) => format!("Giới hạn TDP: {lim:.0} W"),
                _ => format!("Backend: {}", gpu_info.backend_name),
            };
            draw_metric_card(
                &mut cols[1],
                "CÔNG SUẤT GPU (ĐO THỰC)",
                &pwr_str,
                &pwr_sub,
                pwr_col,
            );

            // Card 3: GPU Core + VRAM Memory Bus Utilization
            let gpu_u = snap.gpu_util_pct.unwrap_or(0);
            let mem_u = snap.gpu_mem_util_pct.unwrap_or(0);
            let gpu_pct_str = format!("{gpu_u}%  /  {mem_u}%");
            let gpu_sub = if self.gpu.is_running() {
                format!(
                    "Core / VRAM • {:.1} TFLOP/s • {} MB",
                    self.gpu.current_tflops, gpu_info.vram_footprint_mb
                )
            } else {
                format!(
                    "Core / VRAM Bus • {} MB VRAM alloc",
                    gpu_info.vram_footprint_mb
                )
            };
            draw_metric_card(
                &mut cols[2],
                "TẢI GPU CORE / VRAM",
                &gpu_pct_str,
                &gpu_sub,
                Color32::from_rgb(255, 114, 92),
            );

            // Card 4: CPU FP64 AVX2+FMA3 + DDR Bandwidth
            let cpu_str = format!("{:.0}%", snap.cpu_usage_pct);
            let cpu_sub = if self.cpu.is_running() {
                format!(
                    "{:.0} GFLOP/s FP64 • {:.1} GB/s RAM",
                    self.cpu.current_gflops, self.cpu.current_mem_gbs
                )
            } else {
                format!(
                    "RAM: {:.1}/{:.0} GB • ~{:.0}W CPU",
                    snap.ram_used_gb, snap.ram_total_gb, snap.est_cpu_power_w
                )
            };
            draw_metric_card(
                &mut cols[3],
                "TẢI CPU (FP64 AVX2+IMC)",
                &cpu_str,
                &cpu_sub,
                Color32::from_rgb(130, 198, 255),
            );
        });
    }

    fn draw_thermal_chart(&self, ui: &mut egui::Ui, snap: &TelemetrySnapshot) {
        Frame::new()
            .fill(Color32::from_rgb(20, 19, 25))
            .corner_radius(CornerRadius::same(12))
            .stroke(Stroke::new(1.0, Color32::from_rgb(44, 42, 52)))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("BIỂU ĐỒ NHIỆT ĐỘ, CÔNG SUẤT & BĂNG THÔNG (60 GIÂY)")
                            .size(11.5)
                            .strong()
                            .color(Color32::from_rgb(190, 185, 185)),
                    );
                    if self.safety_guard_enabled {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(format!("[Ngưỡng cắt: {}°C]", self.safety_cutoff_c))
                                .size(11.0)
                                .color(Color32::from_rgb(255, 120, 110)),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("■ CPU %")
                                .size(11.0)
                                .color(Color32::from_rgb(110, 185, 255)),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("■ VRAM %")
                                .size(11.0)
                                .color(Color32::from_rgb(195, 130, 255)),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("■ Công suất (W)")
                                .size(11.0)
                                .color(Color32::from_rgb(255, 178, 62)),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("■ Nhiệt độ GPU (°C)")
                                .size(11.0)
                                .color(Color32::from_rgb(255, 86, 64)),
                        );
                    });
                });
                ui.add_space(6.0);

                let chart_w = ui.available_width();
                let chart_h = 98.0;
                let (rect, _) = ui.allocate_exact_size(Vec2::new(chart_w, chart_h), Sense::hover());
                let painter = ui.painter_at(rect);

                painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(14, 13, 18));

                for step in 1..4 {
                    let y = rect.top() + rect.height() * (step as f32 / 4.0);
                    painter.line_segment(
                        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                        Stroke::new(1.0, Color32::from_rgb(30, 29, 38)),
                    );
                }

                // Clean cutoff reference line (no text overlapping the blue CPU line!)
                if self.safety_guard_enabled {
                    let norm = ((self.safety_cutoff_c as f32 - 20.0) / 80.0).clamp(0.0, 1.0);
                    let y = rect.bottom() - norm * (rect.height() - 4.0) - 2.0;
                    painter.line_segment(
                        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 80, 80, 105)),
                    );
                }

                draw_sparkline(
                    &painter,
                    rect,
                    &snap.history_vram,
                    0.0,
                    100.0,
                    Color32::from_rgb(195, 130, 255),
                    1.5,
                );
                draw_sparkline(
                    &painter,
                    rect,
                    &snap.history_cpu,
                    0.0,
                    100.0,
                    Color32::from_rgb(100, 178, 255),
                    1.5,
                );
                draw_sparkline(
                    &painter,
                    rect,
                    &snap.history_watts,
                    0.0,
                    500.0,
                    Color32::from_rgb(255, 178, 62),
                    2.0,
                );
                draw_sparkline(
                    &painter,
                    rect,
                    &snap.history_temp,
                    20.0,
                    100.0,
                    Color32::from_rgb(255, 82, 58),
                    2.2,
                );
            });
    }

    fn draw_controls(
        &mut self,
        ui: &mut egui::Ui,
        snap: &TelemetrySnapshot,
        gpu_info: &crate::gpu_burner::GpuBurnerInfo,
    ) {
        let mut settings_changed = false;

        ui.columns(2, |cols| {
            // Left panel: Burn Profile & Intensity
            Frame::new()
                .fill(Color32::from_rgb(20, 19, 25))
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::new(1.0, Color32::from_rgb(44, 42, 52)))
                .inner_margin(Margin::same(12))
                .show(&mut cols[0], |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("CHẾ ĐỘ ĐỐT & CÔNG SUẤT")
                            .size(12.0)
                            .strong()
                            .color(Color32::from_rgb(255, 152, 74)),
                    );
                    ui.add_space(6.0);

                    for mode in [BurnMode::MaxAll, BurnMode::GpuOnly, BurnMode::CpuOnly] {
                        if ui
                            .radio_value(&mut self.mode, mode, mode.label())
                            .changed()
                        {
                            settings_changed = true;
                        }
                    }

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label("Cường độ đốt:");
                        let mut pct = self.intensity_pct as u32;
                        if ui
                            .add(egui::Slider::new(&mut pct, 10..=100).suffix("%"))
                            .changed()
                        {
                            self.intensity_pct = pct as u8;
                            settings_changed = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Số luồng CPU:");
                        let max_t = self.cpu.total_logical_cores();
                        if ui
                            .add(egui::Slider::new(&mut self.cpu_threads, 1..=max_t))
                            .changed()
                        {
                            settings_changed = true;
                        }
                    });

                    if ui
                        .checkbox(
                            &mut self.low_priority_cpu,
                            "Chế độ nền mượt (nhường CPU cho ứng dụng khác khi làm việc)",
                        )
                        .changed()
                    {
                        settings_changed = true;
                    }
                });

            // Right panel: Thermal Safety Guard & Hardware Diagnostics
            Frame::new()
                .fill(Color32::from_rgb(20, 19, 25))
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::new(1.0, Color32::from_rgb(44, 42, 52)))
                .inner_margin(Margin::same(12))
                .show(&mut cols[1], |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("BẢO VỆ QUÁ NHIỆT & PHẦN CỨNG")
                            .size(12.0)
                            .strong()
                            .color(Color32::from_rgb(130, 210, 160)),
                    );
                    ui.add_space(6.0);

                    if ui
                        .checkbox(
                            &mut self.safety_guard_enabled,
                            "Tự động hạ tải GPU khi chạm ngưỡng an toàn",
                        )
                        .changed()
                    {
                        settings_changed = true;
                    }

                    ui.horizontal(|ui| {
                        ui.label("Ngưỡng nhiệt GPU:");
                        ui.add_enabled(
                            self.safety_guard_enabled,
                            egui::Slider::new(&mut self.safety_cutoff_c, 70..=95).suffix(" °C"),
                        );
                    });

                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!("CPU: {}", snap.cpu_name))
                            .size(11.0)
                            .color(Color32::from_rgb(160, 158, 168)),
                    );
                    let gpu_status = if gpu_info.available {
                        format!(
                            "GPU: {} ({} • {} • {:.1}ms/frame)",
                            gpu_info.adapter_name,
                            gpu_info.backend_name,
                            gpu_info.pipeline_desc,
                            self.gpu.last_dispatch_ms(),
                        )
                    } else if let Some(ref e) = gpu_info.error {
                        format!("GPU lỗi: {e}")
                    } else {
                        "GPU: Đang khởi tạo...".to_string()
                    };
                    ui.label(
                        RichText::new(gpu_status)
                            .size(11.0)
                            .color(Color32::from_rgb(160, 158, 168)),
                    );

                    ui.add_space(8.0);
                    // Compact non-stretched action row
                    ui.horizontal(|ui| {
                        if ui.button("Đặt lại bộ đếm kJ / Đỉnh").clicked() {
                            self.total_burn_elapsed = Duration::ZERO;
                            if self.heating {
                                self.burn_started_at = Some(Instant::now());
                            }
                            self.telemetry.reset_energy_and_peaks();
                        }
                    });
                });
        });

        if settings_changed && self.heating {
            self.sync_engines();
        }
    }
}

fn draw_metric_card(
    ui: &mut egui::Ui,
    title: &str,
    value: &str,
    subtitle: &str,
    accent: Color32,
) {
    Frame::new()
        .fill(Color32::from_rgb(20, 19, 25))
        .corner_radius(CornerRadius::same(11))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 42, 52)))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(title)
                        .size(10.0)
                        .strong()
                        .color(Color32::from_rgb(148, 144, 154)),
                );
                ui.add_space(3.0);
                ui.label(RichText::new(value).size(23.0).strong().color(accent));
                ui.add_space(2.0);
                ui.label(
                    RichText::new(subtitle)
                        .size(10.5)
                        .color(Color32::from_rgb(162, 158, 166)),
                );
            });
        });
}

fn draw_sparkline(
    painter: &egui::Painter,
    rect: Rect,
    data: &std::collections::VecDeque<f32>,
    min_v: f32,
    max_v: f32,
    color: Color32,
    width: f32,
) {
    if data.len() < 2 {
        return;
    }
    let span = (max_v - min_v).max(1.0);
    let n = data.len();
    let dx = rect.width() / ((n - 1) as f32);
    let points: Vec<Pos2> = data
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let norm = ((v - min_v) / span).clamp(0.0, 1.0);
            Pos2::new(
                rect.left() + (i as f32) * dx,
                rect.bottom() - norm * (rect.height() - 4.0) - 2.0,
            )
        })
        .collect();
    painter.add(egui::Shape::line(points, Stroke::new(width, color)));
}

fn install_vietnamese_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();

    let segoe_paths = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ];
    for p in segoe_paths {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert(
                "viet_sans".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "viet_sans".to_owned());
            break;
        }
    }

    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\consola.ttf") {
        fonts.font_data.insert(
            "viet_mono".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .insert(0, "viet_mono".to_owned());
    }

    ctx.set_fonts(fonts);
}

fn apply_forge_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(13, 12, 15);
    visuals.window_fill = Color32::from_rgb(18, 17, 22);
    visuals.widgets.active.bg_fill = Color32::from_rgb(230, 96, 24);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(56, 38, 32);
    visuals.selection.bg_fill = Color32::from_rgb(224, 92, 22);
    ctx.set_visuals(visuals);
}
