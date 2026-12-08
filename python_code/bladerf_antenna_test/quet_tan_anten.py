"""
quet_tan_anten.py — Quét tần số để tìm tần anten hoạt động tốt nhất,
và (tuỳ chọn) ước lượng tổng độ lợi 2 anten.

Nguyên lý: bladeRF TX phát 1 tone (sóng sin) lệch +tone_hz so với tâm.
bladeRF RX đo công suất tone đó (dBFS) ở từng tần số f_start..f_stop.
Đường cong P(f) = đáp ứng của [TX + anten TX + kênh truyền + anten RX + RX].
Đỉnh đường cong = tần số cặp anten làm việc tốt nhất.

────────────────────────────────────────────────────────────────────
1) Tìm tần số tốt nhất (qua không khí, anten cách nhau ~2–3 m):
   python quet_tan_anten.py --tx_serial 9d17... --rx_serial a0e5... \
       --f_start 300e6 --f_stop 1000e6 --f_step 10e6 --csv air.csv

2) Ước lượng độ lợi (phương pháp 2 anten), 2 lần đo CÙNG gain:
   a) Mốc qua cáp: nối TX → bộ suy hao (vd 40 dB) → RX bằng cáp, KHÔNG anten
      python quet_tan_anten.py ... --csv cable.csv
   b) Qua không khí, anten cách nhau d mét:
      python quet_tan_anten.py ... --csv air.csv --ref_csv cable.csv \
          --atten_db 40 --dist_m 3
   -> G_tx + G_rx (dBi) = P_air − (P_cable + atten) + FSPL(d, f)
   Nếu 2 anten giống nhau: mỗi anten ≈ một nửa.
   !! KHÔNG nối cáp TX→RX trực tiếp không có suy hao: có thể hỏng RX.
────────────────────────────────────────────────────────────────────
bladeRF x40 (bladeRF 1): 300 MHz – 3.8 GHz.
"""
import argparse
import csv
import threading
import time

import numpy as np
from bladerf import _bladerf

C = 299_792_458.0


def tone_buffer(fs: float, tone_hz: float, amp: float, n: int) -> np.ndarray:
    """Tone phức, n mẫu, n là bội chu kỳ tone để nối vòng không nhảy pha."""
    t = np.arange(n) / fs
    x = amp * np.exp(2j * np.pi * tone_hz * t)
    buf = np.empty(2 * n, dtype=np.int16)
    buf[0::2] = np.round(x.real).astype(np.int16)
    buf[1::2] = np.round(x.imag).astype(np.int16)
    return buf


def open_dev(serial: str, ch, fs: float, bw: float, f: float, gain: int, label: str):
    b = _bladerf.BladeRF(f"*:serial={serial}")
    b.set_sample_rate(ch, fs)
    b.set_bandwidth(ch, bw)
    b.set_frequency(ch, int(f))
    b.set_gain(ch, gain)
    try:
        g = b.get_gain(ch)
    except Exception:
        g = "?"
    print(f"[{label}] {b.get_board_name()} serial={serial[:8]}…  gain yêu cầu={gain} thực tế={g} dB")
    return b


def measure(rx, ch, n: int, fs: float, tone_hz: float, search_hz: float):
    """Đọc n mẫu, trả (P_tone dBFS, nền nhiễu dBFS/bin, clip %)."""
    buf = np.zeros(2 * n, dtype=np.int16)
    rx.sync_rx(buf, n)
    i = buf[0::2].astype(np.float32)
    q = buf[1::2].astype(np.float32)
    clip = 100.0 * np.mean((np.abs(i) >= 2040) | (np.abs(q) >= 2040))
    x = (i + 1j * q) / 2048.0
    x -= x.mean()
    w = np.hanning(n)
    X = np.fft.fftshift(np.fft.fft(x * w)) / w.sum()
    P = np.abs(X) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    m = np.abs(f - tone_hz) <= search_hz
    k = np.argmax(np.where(m, P, 0))
    p_tone = P[max(k - 2, 0): k + 3].sum()          # gom năng lượng rò cửa sổ
    noise = np.median(P[np.abs(f) > 50e3])          # bỏ vùng quanh DC
    return 10 * np.log10(p_tone + 1e-20), 10 * np.log10(noise + 1e-20), clip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tx_serial", required=True)
    p.add_argument("--rx_serial", required=True)
    p.add_argument("--f_start", type=float, default=300e6)
    p.add_argument("--f_stop", type=float, default=1000e6)
    p.add_argument("--f_step", type=float, default=10e6)
    p.add_argument("--fs", type=float, default=2e6)
    p.add_argument("--bw", type=float, default=1.5e6)
    p.add_argument("--tone_hz", type=float, default=200e3, help="Lệch tone khỏi tâm (tránh DC/rò LO).")
    p.add_argument("--amp", type=float, default=1000.0, help="Biên độ tone (0–2047).")
    p.add_argument("--tx_gain", type=int, default=30)
    p.add_argument("--rx_gain", type=int, default=30)
    p.add_argument("--n", type=int, default=65536, help="Số mẫu đo mỗi tần.")
    p.add_argument("--settle_ms", type=float, default=30.0)
    p.add_argument("--csv", default="")
    p.add_argument("--ref_csv", default="", help="CSV đo qua cáp (mốc) để ước lượng độ lợi.")
    p.add_argument("--atten_db", type=float, default=0.0, help="Suy hao dùng khi đo mốc qua cáp.")
    p.add_argument("--dist_m", type=float, default=0.0, help="Khoảng cách 2 anten khi đo qua không khí.")
    a = p.parse_args()

    freqs = np.arange(a.f_start, a.f_stop + a.f_step / 2, a.f_step)
    tx_ch, rx_ch = _bladerf.CHANNEL_TX(0), _bladerf.CHANNEL_RX(0)
    tx = open_dev(a.tx_serial, tx_ch, a.fs, a.bw, freqs[0], a.tx_gain, "TX")
    rx = open_dev(a.rx_serial, rx_ch, a.fs, a.bw, freqs[0], a.rx_gain, "RX")

    tx.sync_config(layout=_bladerf.ChannelLayout.TX_X1, fmt=_bladerf.Format.SC16_Q11,
                   num_buffers=16, buffer_size=8192, num_transfers=8, stream_timeout=3500)
    rx.sync_config(layout=_bladerf.ChannelLayout.RX_X1, fmt=_bladerf.Format.SC16_Q11,
                   num_buffers=16, buffer_size=8192, num_transfers=8, stream_timeout=3500)

    period = int(round(a.fs / a.tone_hz))
    n_tx = period * max(1, 20000 // period)
    tbuf = tone_buffer(a.fs, a.tone_hz, a.amp, n_tx)
    stop = threading.Event()

    def tx_loop():
        while not stop.is_set():
            tx.sync_tx(tbuf, n_tx)

    tx.enable_module(tx_ch, True)
    rx.enable_module(rx_ch, True)
    th = threading.Thread(target=tx_loop, daemon=True)
    th.start()

    flush = np.zeros(2 * 16 * 8192, dtype=np.int16)   # bỏ mẫu cũ trong bộ đệm RX
    rows = []
    print(f"\n{'f (MHz)':>9} {'P_tone dBFS':>12} {'SNR dB':>8} {'clip%':>6}")
    try:
        for f in freqs:
            tx.set_frequency(tx_ch, int(f))
            rx.set_frequency(rx_ch, int(f))
            time.sleep(a.settle_ms / 1000)
            rx.sync_rx(flush, len(flush) // 2)
            pt, nf, clip = measure(rx, rx_ch, a.n, a.fs, a.tone_hz, 20e3)
            snr = pt - nf
            bar = "█" * max(0, int((snr) / 2))
            warn = "  [!] clip -> giảm gain" if clip > 0.5 else ""
            print(f"{f/1e6:9.1f} {pt:12.1f} {snr:8.1f} {clip:6.2f}  {bar}{warn}")
            rows.append((f, pt, snr, clip))
    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C")
    finally:
        stop.set()
        th.join(timeout=2)
        tx.enable_module(tx_ch, False)
        rx.enable_module(rx_ch, False)
        tx.close()
        rx.close()

    if not rows:
        return
    best = max(rows, key=lambda r: r[1])
    print(f"\n[KẾT QUẢ] Tín hiệu mạnh nhất tại {best[0]/1e6:.1f} MHz: {best[1]:.1f} dBFS (SNR {best[2]:.1f} dB)")
    if any(r[3] > 0.5 for r in rows):
        print("[!] Có tần bị clip: kết quả ở các tần đó bị nén, hãy giảm --tx_gain/--rx_gain rồi đo lại.")

    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["f_hz", "p_tone_dbfs", "snr_db", "clip_pct"])
            w.writerows(rows)
        print(f"[CSV] đã lưu {a.csv}")

    if a.ref_csv and a.dist_m > 0:
        ref = {}
        with open(a.ref_csv) as fh:
            for r in csv.DictReader(fh):
                ref[round(float(r["f_hz"]))] = float(r["p_tone_dbfs"])
        print(f"\n[ĐỘ LỢI] d={a.dist_m} m, suy hao mốc={a.atten_db} dB")
        print(f"{'f (MHz)':>9} {'FSPL dB':>8} {'G_tx+G_rx dBi':>14} {'mỗi anten (nếu giống)':>22}")
        for f, pt, _, _ in rows:
            pc = ref.get(round(f))
            if pc is None:
                continue
            fspl = 20 * np.log10(4 * np.pi * a.dist_m * f / C)
            gsum = pt - (pc + a.atten_db) + fspl
            print(f"{f/1e6:9.1f} {fspl:8.1f} {gsum:14.1f} {gsum/2:22.1f}")
        lam = C / best[0]
        print(f"Lưu ý: cần d ≥ ~{max(2*lam, 1.0):.1f} m (vùng xa), đo nơi thoáng; trong phòng sai số ±3 dB do phản xạ.")


if __name__ == "__main__":
    main()
