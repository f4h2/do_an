
## Cài đặt môi trường

Script sử dụng môi trường conda **gnss_env**.

### 0. Tạo môi trường conda (lần đầu)

```bash
# Tạo env Python 3.10
conda create -n gnss_env python=3.10 -y
conda activate gnss_env

# Thư viện Python cơ bản
pip install numpy matplotlib scipy flask pyzmq

# BladeRF Python binding (cần libbladeRF hệ thống trước)
pip install bladerf

# SoapySDR (HackRF) — tùy chọn nếu dùng HackRF
pip install SoapySDR
```

Driver hệ thống (Ubuntu/Debian):

```bash
# BladeRF
sudo add-apt-repository ppa:nuandllc/bladerf
sudo apt update
sudo apt install bladerf libbladerf-dev

# HackRF + Soapy module (nếu dùng HackRF)
sudo apt install hackrf libhackrf-dev soapysdr-tools soapysdr-module-hackrf
```

Quyền USB (một lần):

```bash
sudo usermod -aG plugdev $USER
# logout / login lại
```

### 1. Kích hoạt môi trường

```bash
conda activate gnss_env
```

### 2. Cài thư viện Python cần thiết

```bash
pip install bladerf numpy matplotlib scipy flask
```

### 3. Kiểm tra BladeRF nhận diện được

```bash
bladeRF-cli -p
# Kết quả mong muốn:
#   [USB] Serial: xxxx  FW: x.x.x  FPGA: x.x.x
```




```bash
#python phat_thu_bladerf_gui.py --freq_hz 433e6 \
#    --tx_prn_start 11 --tx_prn_end 20 \
#    --prn1_start 11  --prn1_end 20 \
#    --prn2_start 21  --prn2_end 30
```

```PHát tín hiệu
python phat_tin_hieu_bladerf.py --prn_start 20 --prn_end 25 --freq_hz 433e6 --serial 6ed84115bdca40800254de285ec1d898

python phat_tin_hieu_bladerf_2.py --prn_start 21 --prn_end 30 --freq_hz 433e6 --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed

# python thu_tin_hieu_bladerf_gui_copy2.py --prn1_start 11 --prn1_end 20 --prn2_start 21 --prn2_end 30 --freq_hz 433e6 --serial 6ed84115bdca40800254de285ec1d898
```


## Web Newton — `web_newton_server.py`

```bash
conda activate gnss_env
pip install flask
```

``` THu tín hiệu
cd python_code/bladerf_antenna_test
conda activate gnss_env

python web_newton_server.py \
    --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed \
    --freq_hz 433e6 \
    --tx_prn_ranges 11:15,16:20,26:30
```

Mở trình duyệt:

```
http://127.0.0.1:5000
```

burst hiệu ứng near/far trong gnss

---

# Chế độ BURST (thu/phát theo cụm) + Mode lưu tín hiệu thu

Phần này mô tả **đầy đủ** những gì được thêm so với bản `*_24_08_2026`.

Gồm 3 file:

| File | Vai trò |
|------|---------|
| `phat_tin_hieu_bladerf_burst.py` | TX — phát tín hiệu GNSS **theo burst** (bật `burst_ms`, tắt `gap_ms`) |
| `web_newton_server_burst.py` | RX — bản `web_newton_server_24_08_2026.py` + **lớp tách burst** + **mode lưu** |
| `web_newton_server_24_08_2026.py` | RX liên tục — được bổ sung thêm **mode lưu tín hiệu thu** |

Ý tưởng: mô phỏng hiệu ứng near/far trong GNSS bằng cách cho từng TX phát
thành cụm ngắn, phía RX chỉ xử lý tương quan + định vị Newton trên phần có
tín hiệu, đồng thời có thể **ghi lại luồng IQ thu được** để phát lại/phân tích
offline.

---

## 1. TX burst — `phat_tin_hieu_bladerf_burst.py`

Mỗi chu kỳ phát = `[BURST bật burst_ms]` + `[GAP tắt gap_ms]`. Trong GAP vẫn
bơm mẫu 0 xuống BladeRF để giữ luồng TX (không underrun), nhưng RF không có
năng lượng nên phía RX tách được từng burst bằng ngưỡng năng lượng.

Cấu trúc tín hiệu **bên trong 1 burst** giữ nguyên bản `_24_08_2026`
(C/A code nhiều PRN, sóng mang baseband `ft`, biên độ `amplitude`, tổng hợp
theo khối rồi ép SC16_Q11).

### Tham số thêm so với bản phát liên tục

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `--burst_ms` | `20.0` | Độ dài 1 burst (ms) — thay cho `--time_s` của bản cũ |
| `--gap_ms` | `80.0` | Khoảng lặng giữa 2 burst (ms). `0` = phát liên tục (RX không tách được burst) |
| `--num_bursts` | `0` | Số burst cần phát. `0` = lặp vô hạn (Ctrl+C để dừng) |

Các tham số còn lại giống bản cũ: `--freq_hz --fs --Rc --ft --tau
--prn_start --prn_end --amplitude --tx_gain --serial --save_file
--chunk_samples`.

Khi có `--save_file`: ghi `max(num_bursts, 1)` chu kỳ `[burst + gap]` ra file
`complex64` rồi thoát (không phát RF).

### Ví dụ

```bash
cd python_code/bladerf_antenna_test
conda activate gnss_env

# Phát vô hạn: burst 20 ms, nghỉ 80 ms (duty 20%), PRN 11–20
python phat_tin_hieu_bladerf_burst.py \
    --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed \
    --freq_hz 433e6 --prn_start 11 --prn_end 15 \
    --burst_ms 20 --gap_ms 80 --num_bursts 0
    
python phat_tin_hieu_bladerf_14_09_2026.py \
    --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed \
    --freq_hz 433e6 --prn_start 11 --prn_end 15 

# Chỉ phát 100 burst rồi dừng
python phat_tin_hieu_bladerf_burst.py --serial <SER> --freq_hz 433e6 \
    --burst_ms 20 --gap_ms 80 --num_bursts 100

# Không có BladeRF: xuất 50 chu kỳ [burst+gap] ra file complex64
python phat_tin_hieu_bladerf_burst.py --save_file burst_tx.c64 \
    --prn_start 11 --prn_end 20 --burst_ms 20 --gap_ms 80 --num_bursts 50
```

---

## 2. RX burst — `web_newton_server_burst.py`

Giữ nguyên toàn bộ web UI / API / luồng calibration Δm + Newton positioning
của `web_newton_server_24_08_2026.py`. Thêm **lớp tách burst** đứng trước
`processing_loop`:

1. **Gate năng lượng**: mỗi chunk IQ tính công suất trung bình, so với nền
   nhiễu (EMA học từ các chunk im lặng). Vượt `--burst_thresh_db` so với nền
   → "đang trong burst"; tụt xuống dưới `(thresh − --burst_hyst_db)` → "hết
   burst" (có trễ để chống rung ở rìa burst). `BURST_WARMUP_CHUNKS = 40`
   chunk đầu (~200 ms) chỉ dùng học nền nhiễu, chưa báo burst.
2. **Chỉ tương quan + Newton cho chunk NẰM TRONG burst**. Chunk trong khoảng
   lặng bị bỏ qua (chỉ cập nhật cache trạng thái).
3. `--burst_accum on` (mặc định): cộng dồn **không kết hợp pha** `|corr|` của
   mọi chunk trong 1 burst; đến sườn xuống mới chốt `tau`/`peak` và chạy
   Newton **1 lần cho cả burst** → tích phân dài, giảm nhiễu. `off` → xử lý
   từng chunk như bản liên tục.
4. `--burst_detect off` → hành vi **hệt** `web_newton_server_24_08_2026.py`.
5. Mỗi burst được chốt sẽ in ra console:
   `[BURST #k] P=… floor=… nacc=… tau=[…] peak=[…]`.

### Tham số thêm

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `--burst_detect` | `on` | `on`/`off` — bật lớp tách burst |
| `--burst_thresh_db` | `6.0` | Ngưỡng công suất chunk trên nền nhiễu (dB) để coi là đang trong burst |
| `--burst_hyst_db` | `3.0` | Độ trễ nhả burst (dB) — chống rung ở rìa burst |
| `--burst_accum` | `on` | `on`/`off` — cộng dồn `|corr|` cả burst rồi mới chốt tau + Newton |
| `--noise_alpha` | `0.05` | Hệ số EMA cập nhật nền nhiễu từ các chunk KHÔNG có burst |

### `/api/status` — khoá mới

```json
"burst": {
  "detect":  true,
  "active":  true,          // chunk gần nhất có nằm trong burst không
  "count":   57,            // số burst đã chốt kết quả
  "power_db": -41.2,        // công suất chunk gần nhất (dB)
  "floor_db": -52.8         // nền nhiễu ước lượng (dB)
}
```

(Template `calibration.html` / `positioning.html` cũ bỏ qua khoá này, không
ảnh hưởng gì.)

### Ví dụ

```bash
python web_newton_server_burst.py \
    --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed \
    --freq_hz 433e6 \
    --tx_prn_ranges 11:15,16:20,26:30 \
    --burst_thresh_db 6 --burst_accum on
```

python web_newton_server_14_09_2026.py \
  --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed \
  --freq_hz 433e6 \
  --tx_prn_ranges 11:15,16:20,26:30

Nếu `gap_ms` quá nhỏ hoặc biên độ TX yếu so với nhiễu RX thì gate không tách
được burst → dùng `--burst_detect off` để quay về xử lý mọi chunk.

---

## 3. Mode lưu tín hiệu thu (`Recorder`)

Thêm cho **cả** `web_newton_server_24_08_2026.py` **và**
`web_newton_server_burst.py`. Ghi luồng IQ thu được ra file để phát lại
(`--file`) hoặc phân tích offline. Chỉ `processing_loop` ghi file; `Recorder`
có lock riêng để endpoint `/api/record` stop an toàn từ thread Flask. File
được `flush()` định kỳ (mỗi ~16 chunk) và đăng ký `atexit` nên vẫn đóng gọn
khi nhấn Ctrl+C.

### 3.1. Bật bằng tham số dòng lệnh

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `--record_file` | `""` | Đường dẫn file ghi. Rỗng = không ghi |
| `--record_fmt` | `complex64` | `complex64` (np.complex64 thô) hoặc `sc16` (int16 I/Q xen kẽ, thang ±2047) |
| `--record_seconds` | `0.0` | Giới hạn thời lượng ghi (giây). `0` = ghi đến khi dừng server / Ctrl+C |
| `--record_bursts_only` | `off` | **Chỉ có ở bản burst.** `on` = chỉ ghi chunk NẰM TRONG burst (bỏ khoảng lặng) để tiết kiệm dung lượng |

Ví dụ:

```bash
# Bản liên tục: ghi 30 giây tín hiệu thu ra complex64
python web_newton_server_24_08_2026.py --serial <SER> --freq_hz 433e6 \
    --tx_prn_ranges 11:15,16:20,26:30 \
    --record_file rx_capture.c64 --record_seconds 30

# Bản burst: chỉ ghi phần burst, định dạng sc16
python web_newton_server_burst.py --serial <SER> --freq_hz 433e6 \
    --tx_prn_ranges 11:15,16:20,26:30 \
    --record_file rx_burst.sc16 --record_fmt sc16 --record_bursts_only on
```

### 3.2. Nút bật/tắt trên web UI

Cả 2 trang (`/` hiệu chuẩn và `/positioning`) có panel **"Ghi tín hiệu thu từ
các TX về file"**:

- Ô **File** (mặc định `rx_capture.c64`), **Định dạng** (`complex64`/`sc16`),
  **Giới hạn (giây)** (`0` = không giới hạn), ô tick **Chỉ ghi burst**
  (chỉ tác dụng khi chạy `web_newton_server_burst.py`).
- Nút **● Bắt đầu ghi** → gọi `POST /api/record {action:"start", ...}`; đang
  ghi thì nút đổi thành **■ Dừng ghi** (màu vàng) và các ô nhập bị khoá.
- Dòng trạng thái bên dưới cập nhật mỗi 300 ms từ `/api/status`:
  `● Đang ghi · <path> · <fmt> · <n> mẫu (<giây>s, ~<MB> MB)`; đạt giới hạn
  giây thì tự dừng, hiển thị `■ Đã dừng`.

### 3.3. Bật/tắt bằng API — `POST /api/record`

```
POST /api/record
Content-Type: application/json

{
  "action": "start" | "stop" | "status",
  "path": "rx_capture.c64",      // action=start; mặc định giữ path cũ hoặc "rx_capture.c64"
  "fmt": "complex64" | "sc16",   // action=start
  "seconds": 0,                  // action=start; 0 = không giới hạn
  "bursts_only": false           // action=start; chỉ có tác dụng ở bản burst
}
```

Trả về (và cũng nằm trong `/api/status` dưới khoá `"record"`):

```json
"record": {
  "enabled": true,
  "path": "rx_capture.c64",
  "fmt": "complex64",
  "bursts_only": false,
  "samples": 12000000,      // số mẫu IQ đã ghi
  "seconds": 6.0,           // = samples / fs
  "done": false             // true khi đã đạt record_seconds hoặc đã stop
}
```

Ví dụ bằng `curl`:

```bash
# Bắt đầu ghi
curl -s -XPOST http://127.0.0.1:5000/api/record \
    -H 'Content-Type: application/json' \
    -d '{"action":"start","path":"cap.c64","fmt":"complex64","seconds":20}'

# Xem tiến độ
curl -s -XPOST http://127.0.0.1:5000/api/record -d '{"action":"status"}'

# Dừng ghi
curl -s -XPOST http://127.0.0.1:5000/api/record -d '{"action":"stop"}'
```

### 3.4. Phát lại file đã ghi

File ghi ra dùng lại được ngay với `--file` của **bất kỳ** RX server nào:

```bash
# complex64
python web_newton_server_burst.py --file rx_capture.c64 --input_fmt complex64 \
    --tx_prn_ranges 11:15,16:20,26:30

# sc16
python web_newton_server_24_08_2026.py --file rx_burst.sc16 --input_fmt sc16 \
    --tx_prn_ranges 11:15,16:20,26:30
```

### 3.5. Lưu ý dung lượng

Tốc độ ghi ≈ `fs × 8 B/s` (complex64) hoặc `fs × 4 B/s` (sc16):

| fs | complex64 | sc16 |
|----|-----------|------|
| 2 MHz | ~16 MB/s (~960 MB/phút) | ~8 MB/s (~480 MB/phút) |

Với bản burst, `--record_bursts_only on` giảm dung lượng theo đúng duty cycle
(vd burst 20 ms / gap 80 ms → còn ~20%). Nên đặt `--record_seconds` khi chạy
lâu.


 python phat_tin_hieu_bladerf_14_09_2026.py --freq_hz 433e6 --prn_start 11 --prn_end 15 



# Mỗi TX (cùng số PRN)
python phat_tin_hieu_bladerf_14_10_2026.py --freq_hz 433e6 --prn_start 11 --prn_end 15 --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed

python phat_tin_hieu_bladerf_14_10_2026.py --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed --freq_hz 433e6 --prn_start 11 --prn_end 15 --tx_gain 73

# Máy thu
python web_newton_server_14_10_2026.py --freq_hz 433e6 --tx_prn_ranges 11:15,16:20,26:30 --coh_ms 20 --noncoh_n 10 --doppler_search_hz 1000

python web_newton_server_14_10_2026.py --freq_hz 433e6 --tx_prn_ranges 11:15,16:20,26:30 --coh_ms 20 --noncoh_n 10 --doppler_search_hz 1000 --rx_gain 20


python web_newton_server_14_10_2026.py --serial 9d1755063f78cde4c2960ba35600ceb5 --freq_hz 433e6 --tx_prn_ranges 11:15,16:20,26:30 --coh_ms 20 --noncoh_n 10 --rx_gain 60 --doppler_search_hz 500