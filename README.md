# NPU INT8 trên FPGA DE10-Standard

Bộ tăng tốc mạng nơ-ron (NPU) tự thiết kế bằng SystemVerilog, chạy trong FPGA của chip Cyclone V SoC trên board Terasic DE10-Standard. ARM Cortex-A9 trên cùng chip chạy Linux và TensorFlow Lite. Các lớp nặng của model được giao cho NPU qua một delegate, còn các lớp khác vẫn chạy trên CPU.

Dự án chạy 3 model TFLite INT8 có sẵn, không huấn luyện lại và không sửa model. Kết quả NPU giống từng byte với kernel reference INT8 của TFLite 2.18.1. So sánh với chính CPU ARM của board (`demo/demo_output.txt`):

| Model | CPU (ms) | NPU (ms) | Nhanh hơn | Thông lượng lô 16 |
|---|---|---|---|---|
| person_detect | 3,41 | 2,94 | 1,16× | 1,36× |
| MobileNetV2 | 121,84 | 48,34 | 2,52× | 2,73× |
| YOLOv3-tiny | 1093,89 | 165,73 | 6,60× | 8,06× |

CPU dùng 2 lõi, TFLite XNNPACK QS8 2 luồng (cấu hình CPU nhanh nhất đo được). NPU có 256 MAC, chạy 100 MHz. Số là trung vị của 100 lần chạy.

---

## 1. Kiến trúc

![Sơ đồ hệ thống](docs/hinh/he_thong.png)

**Phần cứng**
- ARM ghi lệnh điều khiển vào thanh ghi của NPU qua cầu HPS→FPGA, địa chỉ `0xFF200000`.
- NPU tự đọc và ghi DDR qua cầu FPGA→HPS, gồm 2 cổng Avalon 128 bit. Vùng nhớ dùng chung là 256 MB từ `0x30000000`.
- Bên trong NPU (`rtl/`):

| Khối | Việc |
|---|---|
| `npu_top` | thanh ghi điều khiển, hàng đợi lệnh, giải mã lệnh |
| `npu_rd`, `npu_wr` | DMA đọc và ghi DDR |
| `npu_compute` + `npu_mac_array` | mảng 16×16 = 256 phép nhân-cộng INT8 mỗi chu kỳ |
| `npu_ppu` | đổi kết quả INT32 về INT8 (nhân hệ số, cộng zero-point, kẹp, bảng tra) |
| `npu_ram_sdp` | SRAM trên chip cho đầu vào, trọng số, tham số, tổng tích lũy, đầu ra; mỗi loại 2 bank để vừa nạp vừa tính |

![Sơ đồ khối RTL](docs/hinh/so_do_rtl.png)

**Phần mềm**

```
model .tflite
  │  compiler/   đọc model, đặt tensor trong DDR, chia mỗi lớp thành các lát vừa SRAM,
  │              sinh chuỗi lệnh 64 byte cho NPU (DMA_LD, CONV, DMA_ST, ...)
  ▼
chuỗi lệnh + ảnh DDR
  │  runtime/    trên board: ghi vào DDR, ra lệnh cho NPU chạy, chờ xong;
  │              delegate TFLite giao lớp NPU làm được cho NPU, lớp còn lại cho CPU
  ▼
kết quả trong TFLite như khi chạy CPU bình thường
```

Bộ lệnh của NPU được định nghĩa ở **một chỗ duy nhất** là `isa/npu_isa.def`. Từ file này, `make gen` sinh ra cả header C++ (cho compiler, npusim, runtime) lẫn SystemVerilog (cho RTL), nên phần mềm và phần cứng luôn hiểu lệnh giống nhau.

**Chuỗi kiểm chứng:** mỗi tầng so **từng byte** với tầng trước, nên khi sai biết ngay sai ở đâu.

```
TFLite reference ─► golden/ ─► compiler + npusim/ ─► rtl/ (Verilator) ─► board
                   test-golden   test-npusim          test-rtl           make demo
```

- **golden/**: các phép NPU làm (conv, depthwise, maxpool, add, bảng tra), viết bằng C++ và gọi đúng các hàm làm tròn của TFLite. Đây là đáp án chuẩn của từng lớp.
- **npusim/**: phần mềm mô phỏng NPU ở mức lệnh. Nó chạy đúng chuỗi lệnh compiler sinh ra, nên kiểm được compiler mà không cần phần cứng. Nó cũng là mốc để so RTL và board, vì sau mỗi đoạn lệnh toàn bộ DDR phải giống npusim.

Chi tiết: kiến trúc, bộ lệnh, thanh ghi ở [baocao/phu_luc_dac_ta.md](baocao/phu_luc_dac_ta.md); số đo ở [baocao/so_lieu_chi_tiet.md](baocao/so_lieu_chi_tiet.md).

---

## 2. Clone về và chạy

**Cần có:**
- Windows 10/11 với WSL Ubuntu 24.04, RAM từ 16 GB.
- Quartus Prime Lite 18.1 (có Cyclone V, ModelSim, driver USB-Blaster II) cài ở `D:\intelFPGA_lite\18.1`.
- Board DE10-Standard, thẻ SD có image Linux Console của Terasic, cáp UART mini-USB và cáp USB-Blaster.

```bash
# 1. Gói trong WSL
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git make curl verilator \
     gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf g++-mingw-w64-x86-64 \
     graphviz gtkwave librsvg2-bin pandoc

# 2. Mã nguồn: để trong ổ của WSL, không để trên /mnt/d
git clone <url> ~/NPU_DATN && cd ~/NPU_DATN

# 3. Tải TFLite + 3 model, build mọi thứ, chạy kiểm chứng trên PC (khoảng 33 phút)
make all
```

`make all` thành công khi dòng cuối là `[all] xong`.

```bash
# 4. Thiết kế FPGA (.sof), khoảng 18 phút. Chỉ cần khi chưa có .sof hoặc đã sửa RTL.
#    Cần thư mục third_party/terasic_ghrd/ chép từ System CD DE10-Standard (không có trong git).
make soc

# 5. Cắm board, bật nguồn, chờ khoảng 30 s rồi chạy thử
make demo-fast
```

Thành công khi thấy `npu_demo PASS` và `top-1 identical`. Nếu board không ở cổng COM12 thì thêm `UART_PORT=COMx` vào mọi lệnh board.

Hướng dẫn từng bước, thời gian từng lệnh và cách xử lý sự cố: [docs/tong_hop.md](docs/tong_hop.md).

---

## 3. Chạy test NPU (không cần board)

| Lệnh | Kiểm cái gì | Thời gian | Đạt khi thấy |
|---|---|---|---|
| `make test-golden` | golden = kernel reference TFLite (vector ngẫu nhiên + 3 model) | 55,68 s | `PASS` |
| `make test-npusim` | compiler + npusim = golden, 3 model × 3 đầu vào, 10 ca lỗi cố ý | 42,35 s | `npusim PASS` |
| `make test-rtl` | RTL (Verilator) = npusim, so toàn bộ DDR sau mỗi đoạn lệnh, có DDR chậm và dừng ngẫu nhiên | 113,61 s | `rtl PASS` |
| `make test-ppu` | một lane PPU = hàm làm tròn của TFLite, 302.198 ca | 7,08 s | `PASS` |
| `make rtl-lint` | Verilator `-Wall` trên RTL | 0,90 s | không có `%Warning`/`%Error` |
| `make wave` | mô phỏng một lớp CONV, ghi sóng FST để xem bằng GTKWave (`make wave-view`) | 24,06 s | `PASS` |
| `make wave-modelsim` | cùng testbench chạy trong ModelSim | 11,02 s | `tb_npu PASS` |

Cả bốn test đầu tự lấy model trong `models/MODELS.list`. Thời gian đo khi thư viện đã build sẵn.

**Test trên board:**

| Lệnh | Kiểm cái gì |
|---|---|
| `make board-fpga` | nạp FPGA, đọc ID NPU (`npu_probe PASS`) |
| `make board-npu` | DDR do NPU tạo trên board = npusim, đo băng thông DMA |
| `make hang-test` | ép NPU quá hạn chờ rồi kiểm phục hồi |
| `make eval-ops`, `make eval-images` | từng tensor và đầu ra trên ảnh thật so với TFLite reference |

---

## 4. Demo

| Lệnh | Làm gì | Thời gian |
|---|---|---|
| `make demo` | cả 3 model: CPU rồi NPU, 100 lần đo, thông lượng lô 16, rồi phân loại một ảnh thật | khoảng 4 phút 15 giây |
| `make demo-fast` | chỉ MobileNetV2, 20 lần đo | 45–49 s |
| `make demo-image IMG='D:\anh\meo.jpg'` | phân loại một ảnh của bạn bằng MobileNetV2, so top-5 CPU và NPU | 24–27 s |

Mỗi lệnh tự đăng nhập board qua UART, chép file còn thiếu (so sha256), nạp FPGA qua JTAG rồi chạy. Kết quả `make demo` (trích `demo/demo_output.txt`):

```
model              CPU ms     NPU ms  speedup     match  CPU img/s  NPU img/s    thr x
person_detect        3.41       2.94    1.16x       yes     298.62     407.42    1.36x
MobileNetV2        121.84      48.34    2.52x       yes       8.27      22.58    2.73x
YOLOv3-tiny       1093.89     165.73    6.60x       yes       0.88       7.10    8.06x
KET LUAN: NPU nhanh hon CPU 1.16 lan (person_detect) den 6.60 lan (YOLOv3-tiny) ve do tre, ...
npu_demo PASS

rank CPU (XNNPACK 2 threads)                 prob   NPU (delegate)                          prob
1    military uniform                      33.98%   military uniform                      33.20%
2    suit                                  14.45%   suit                                  12.89%
time per image (median of 20, first 3 dropped): CPU 121.82 ms, NPU 48.35 ms, speedup 2.52x
top-1 identical on CPU and NPU: military uniform
```

- `match yes`: đầu ra của NPU giống từng byte với kernel reference TFLite trên CPU.
- "NPU ms" đã gồm thời gian ARM chép dữ liệu vào ra và các lớp chạy trên CPU.
- Không có board thì mở `demo/demo_output.txt`. Đây là bản ghi trước bằng `make demo-record`, dòng đầu có ngày giờ ghi.

---

## 5. Đổi hoặc thêm model

**Model phải thỏa:**
- Full-integer INT8: đầu vào, đầu ra và mọi tensor đều INT8. Model float hay uint8 kiểu cũ không chạy được.
- Trọng số lượng tử theo từng kênh, zero-point bằng 0. Đây là chuẩn của TFLite khi lượng tử INT8.
- Có đúng một subgraph.

**Lớp nào chạy trên NPU:** Conv2D, DepthwiseConv2D, MaxPool2D, Add, LeakyReLU, ResizeNearestNeighbor và Concatenation. Danh sách nằm ở `ModelCompiler::npu_op` trong `compiler/compiler.cc`. Các lớp khác (Softmax, FullyConnected, AveragePool, Reshape…) vẫn chạy trên CPU bằng kernel của TFLite, nên model vẫn chạy đúng, chỉ phần đó không được tăng tốc.

**Nếu model chỉ dùng các lớp trên thì không phải sửa RTL hay compiler.** Các bước:

1. Thêm một dòng `ten_model.tflite <url tải>` vào `models/MODELS.list`, hoặc chép file vào `models/`.
2. `make models-sha` để ghi sha256, rồi `make models` để tải và kiểm.
3. `make test-npusim test-rtl` kiểm model mới trên PC, vì hai test này đọc `MODELS.list`.
4. Chạy trên board: `make demo DEMO_MODELS="ten_model"` (tên không có `.tflite`, có thể ghi nhiều model cách nhau dấu cách).

**Muốn `demo-image` dùng model phân loại khác:**
- Biến `MBV2` trong `Makefile` (dòng 399) chọn model.
- `DEMO_LABELS` (dòng 389) chọn file nhãn.
- Xử lý ảnh nằm trong `bench/npu_classify.cc`. Kích thước đầu vào lấy từ model, nhưng ảnh RGB được đưa về khoảng [-1, 1] theo kiểu MobileNet. Model cần cách chuẩn hóa khác thì sửa ở đây.

**Model có lớp NPU chưa làm mà muốn tăng tốc lớp đó**, phải sửa theo thứ tự:
1. `compiler/tfl_model.cc`: đọc op mới.
2. `golden/`: viết phép tính tham chiếu, rồi chạy `make test-golden`.
3. `compiler/compiler.cc`: thêm vào `npu_op` và sinh lệnh cho op mới.
4. `npusim/`: mô phỏng lệnh mới.
5. Nếu bộ lệnh hiện có không diễn tả được op đó: sửa `isa/npu_isa.def` và `rtl/`, chạy `make test-rtl`, rồi `make soc` để biên dịch lại FPGA.

Chưa thử model nào ngoài 3 model trên.

---

## 6. Thư mục

| Thư mục | Nội dung |
|---|---|
| `isa/` | `npu_isa.def`: định nghĩa bộ lệnh, nguồn duy nhất cho cả C++ lẫn RTL |
| `rtl/` | SystemVerilog của NPU |
| `golden/` | phép tính tham chiếu C++ và test so với TFLite |
| `compiler/` | đọc `.tflite`, chia lát, sinh lệnh; `runner` chạy lệnh trên npusim, RTL hoặc board |
| `npusim/` | mô phỏng NPU ở mức lệnh |
| `tb/` | testbench: RTL qua Verilator, ModelSim, test PPU |
| `runtime/` | chạy trên board: điều khiển NPU qua `/dev/mem`, delegate TFLite |
| `bench/` | chương trình ARM trên board: demo, đo tốc độ, đo độ đúng |
| `tools/` | công cụ PC: `uartctl` (.exe Windows, điều khiển board qua cổng COM), sinh header bộ lệnh, vẽ biểu đồ, đọc báo cáo Quartus |
| `quartus/` | script Platform Designer gắn NPU vào hệ thống ARM của Terasic, ràng buộc timing |
| `models/` | danh sách và sha256 của model (file `.tflite` tải bằng `make models`) |
| `third_party/` | phiên bản TFLite cần tải; `terasic_ghrd/` chép tay từ System CD |
| `demo/` | `demo_output.txt`: kết quả demo ghi sẵn |
| `docs/` | `tong_hop.md` (hướng dẫn đầy đủ), `hinh/` (hình, biểu đồ) |
| `baocao/` | đặc tả, số liệu chi tiết, nhật ký, sổ tay bảo vệ; `make report` ghép thành file Word |
| `Makefile` | mọi lệnh: build, test, nạp board, demo, đo, báo cáo |

Log gốc của các số đo nằm ở `../logs/`, cạnh thư mục dự án, không có trong git. Muốn đổi chỗ thì chạy `make ... LOGS=<đường dẫn>`.
