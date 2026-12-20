# PyroHearth v2 — Lò Sưởi PC Tỏa Nhiệt (Rust Native)

Ứng dụng tạo tải nhiệt tối đa cho PC viết thuần bằng **Rust** (`eframe` + `wgpu` + AVX2/FMA3 + `nvml.dll`), kích hoạt đồng thời CPU, RAM và GPU chỉ bằng **1 cú nhấn chuột** cùng cơ chế tự động ngắt bảo vệ quá nhiệt.

## Tính năng chính
* **GPU Dual-Domain (`src/gpu_burner.rs`)**:
  * **Pass 1 (Graphics 4× MSAA)**: Render 4 lớp alpha-blending `2048×2048 Rgba16Float` lấy mẫu texture liên tục để kích hoạt đồng thời Rasterizer, TMU, ROP và nhân đồ họa.
  * **Pass 2 (512 MB VRAM + FMA Compute)**: Luồng đọc/ghi song song 2 bộ đệm storage `256 MB` xen kẽ 32 phép `vec4<f32> fma` và INT32 ALU.
  * **Chống TDR Windows**: Hàng đợi 3 tầng tự điều chỉnh nhịp khung hình (~35–45 ms) giữ GPU chạm sát trần TDP mà không treo driver.
* **CPU FP64 AVX2 + FMA3 (`src/cpu_burner.rs`)**:
  * Dùng `_mm256_fmadd_pd` kết hợp truy cập L1d và bộ đệm DRAM 16 MB/luồng để làm nóng đều CPU, IMC và RAM.
  * Ưu tiên luồng giao diện (`ABOVE_NORMAL`) giúp nút **STOP** và phím `Space` / `Esc` phản hồi tức thì `<50ms`.
* **Giám sát thời gian thực & Bảo vệ nhiệt (`src/telemetry.rs`, `src/ui.rs`)**:
  * Đọc trực tiếp `nvml.dll` (nhiệt độ °C, công suất thực Watt, trạng thái Power Cap, tải Core/VRAM %, quạt, xung nhịp) và `GetSystemTimes`.
  * Mô phỏng ngọn lửa đối lưu vật lý theo công suất Watt thực tế, hỗ trợ tùy chỉnh cường độ, số luồng CPU và ngưỡng tự hạ tải GPU (70–95 °C).

## Cách sử dụng (Windows 10/11 x64)
1. Tải bản nén Portable từ mục **Releases** (`PyroHearth-windows-x64.zip`) và giải nén.
2. Chạy **`pyro_hearth.exe`** (hoặc `start_heater.bat`).

```powershell
# Mở và đốt lò ngay lập tức
.\pyro_hearth.exe --auto-start

# Kiểm thử tải nhiệt không cần giao diện (ví dụ 6 giây)
.\pyro_hearth.exe --bench 6
```

## Biên dịch từ mã nguồn
```powershell
cargo build --release --locked
```
