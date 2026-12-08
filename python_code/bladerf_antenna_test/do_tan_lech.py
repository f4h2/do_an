"""
do_tan_lech.py — Đo tần lệch sóng mang TX↔RX từ file IQ đã ghi.

Nguyên lý: tín hiệu BPSK x(n) = c(n)·e^{j2π·ft·n/fs}, c = ±1
  -> x²(n) = e^{j2π·2ft·n/fs}  (mã biến mất) -> vạch phổ tại 2·ft.
Mỗi TX đang phát cho 1 vạch riêng. Không phụ thuộc PRN.

Ghi file bằng server:
  python web_newton_server_14_10_2026.py --freq_hz 433e6 --tx_prn_ranges 11:15,16:20,26:30 \
      --rx_gain 20 --record_file rx.c64 --record_seconds 3
Rồi:
  python do_tan_lech.py rx.c64                 # complex64 (mặc định của --record_fmt)
  python do_tan_lech.py rx.sc16 --fmt sc16
"""
import argparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--fmt", choices=["complex64", "sc16"], default="complex64")
    p.add_argument("--fs", type=float, default=2e6)
    p.add_argument("--seconds", type=float, default=2.0, help="Số giây dùng để phân tích.")
    p.add_argument("--max_hz", type=float, default=20000.0, help="Chỉ tìm |ft| <= max_hz.")
    p.add_argument("--top", type=int, default=5)
    a = p.parse_args()

    n = int(a.seconds * a.fs)
    if a.fmt == "complex64":
        x = np.fromfile(a.file, dtype=np.complex64, count=n)
    else:
        raw = np.fromfile(a.file, dtype=np.int16, count=2 * n).astype(np.float32)
        x = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    n = x.size
    if n < a.fs * 0.1:
        raise SystemExit(f"File quá ngắn ({n} mẫu).")

    x = x - x.mean()                      # bỏ DC (rò LO)
    y = x * x                             # bình phương -> vạch tại 2·ft
    spec = np.abs(np.fft.fftshift(np.fft.fft(y * np.hanning(n)))) ** 2
    f2 = np.fft.fftshift(np.fft.fftfreq(n, 1 / a.fs))  # tần của x² = 2·ft
    ft = f2 / 2

    m = np.abs(ft) <= a.max_hz
    s, ftm = spec[m], ft[m]
    noise = np.median(s)
    res = a.fs / n / 2
    print(f"[INFO] {n} mẫu ({n/a.fs:.2f}s), độ phân giải ft = {res:.2f} Hz, tìm trong ±{a.max_hz:.0f} Hz")

    # chọn các đỉnh lớn nhất, cách nhau ít nhất 20 Hz
    order = np.argsort(s)[::-1]
    picked = []
    for i in order:
        if all(abs(ftm[i] - ftm[j]) > 20 for j in picked):
            picked.append(i)
        if len(picked) >= a.top:
            break
    for k, i in enumerate(picked, 1):
        snr = 10 * np.log10(s[i] / noise)
        flag = "  <- có vẻ là TX" if snr > 25 else ""
        print(f"  #{k}: ft = {ftm[i]:+9.1f} Hz   ({snr:5.1f} dB trên nền){flag}")
    print("Dùng giá trị ft đó cho RX: --ft <ft>  (hoặc nới --doppler_search_hz cho bao trùm).")
    print("Lưu ý: dấu ft có thể ngược tuỳ quy ước mix; nếu --ft X không ra thì thử --ft -X.")


if __name__ == "__main__":
    main()
