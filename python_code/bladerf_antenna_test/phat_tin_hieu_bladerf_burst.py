"""
phat_tin_hieu_bladerf_burst.py
==============================
Phiên bản BURST của phat_tin_hieu_bladerf_24_08_2026.py.

Khác biệt so với bản phát liên tục:
  - Không phát liên tục. Mỗi chu kỳ = [BURST bật burst_ms] + [GAP tắt gap_ms].
  - Trong GAP vẫn bơm mẫu 0 xuống BladeRF để giữ luồng TX (tránh underrun),
    nhưng RF không có năng lượng -> phía RX tách được từng burst bằng ngưỡng
    năng lượng (xem web_newton_server_burst.py).
  - --num_bursts N : phát đúng N burst rồi dừng. N = 0 -> lặp vô hạn (Ctrl+C).
  - --save_file    : ghi complex64 gồm max(N, 1) chu kỳ [burst + gap] rồi thoát.

Cấu trúc tín hiệu bên trong 1 burst giữ nguyên bản 24_08_2026: C/A code nhiều
PRN, sóng mang baseband ft, biên độ amplitude, tổng hợp theo khối rồi ép
SC16_Q11.

Ví dụ:
  python phat_tin_hieu_bladerf_burst.py --serial <SER> --freq_hz 433e6 \\
      --prn_start 11 --prn_end 20 --burst_ms 20 --gap_ms 80 --num_bursts 0
"""

import argparse
import os
import sys
import time

import numpy as np

# --- Import gnss_utils từ thư mục cha ---
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gnss_utils import generateCAcode

try:
    from bladerf import _bladerf
    HAS_BLADERF = True
except ImportError:
    HAS_BLADERF = False
    print("[WARN] Không tìm thấy module bladerf. Chỉ có thể xuất file.")


# ══════════════════════════════════════════════════════════════════════════════
# Tổng hợp tín hiệu IQ (theo khối, giới hạn đỉnh bộ nhớ)
# ══════════════════════════════════════════════════════════════════════════════

CHUNK_SAMPLES_DEFAULT = 2_000_000  # ~1s ở fs=2MHz; giới hạn đỉnh RAM khi burst dài


def make_ca_code(prn_start: int, prn_end: int) -> np.ndarray:
    """Ghép C/A code nhiều PRN, trả về mảng ±1 float32."""
    return np.concatenate([generateCAcode(i) for i in range(prn_start, prn_end + 1)]).astype(np.float32)


def _synthesize_chunk(
    cacodes: np.ndarray,
    total_chips: int,
    start: int,
    end: int,
    tau: int,
    Rc: float,
    fs: float,
    ft: float,
    amplitude: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính I, Q (float32) cho đoạn mẫu [start, end) trong 1 burst."""
    n = np.arange(start, end, dtype=np.float64)  # float64: giữ độ chính xác chỉ số/pha
    idx = (np.floor((n + tau) / fs * Rc).astype(np.int64)) % total_chips
    r = cacodes[idx].astype(np.float32)
    phase = (2 * np.pi * ft * n / fs).astype(np.float32)
    i_val = amplitude * r * np.cos(phase)
    q_val = amplitude * r * np.sin(phase)
    return i_val, q_val


def synthesize_burst_sc16(
    prn_start: int,
    prn_end: int,
    tau: int,
    Rc: float,
    fs: float,
    ft: float,
    n_burst: int,
    amplitude: float,
    chunk_size: int = CHUNK_SAMPLES_DEFAULT,
) -> np.ndarray:
    """Tổng hợp 1 burst thẳng ra SC16_Q11 interleaved [I0,Q0,I1,Q1,...]."""
    total_chips = (prn_end - prn_start + 1) * 1023
    cacodes = make_ca_code(prn_start, prn_end)
    out = np.empty(n_burst * 2, dtype=np.int16)

    for start in range(0, n_burst, chunk_size):
        end = min(start + chunk_size, n_burst)
        i_val, q_val = _synthesize_chunk(cacodes, total_chips, start, end, tau, Rc, fs, ft, amplitude)
        out[2 * start : 2 * end : 2] = np.clip(np.round(i_val), -2047, 2047).astype(np.int16)
        out[2 * start + 1 : 2 * end : 2] = np.clip(np.round(q_val), -2047, 2047).astype(np.int16)
    return out


def save_burst_sequence(
    path: str,
    prn_start: int,
    prn_end: int,
    tau: int,
    Rc: float,
    fs: float,
    ft: float,
    n_burst: int,
    n_gap: int,
    amplitude: float,
    num_periods: int,
    chunk_size: int = CHUNK_SAMPLES_DEFAULT,
) -> None:
    """Ghi num_periods chu kỳ [burst + gap] ra file complex64 theo khối."""
    total_chips = (prn_end - prn_start + 1) * 1023
    cacodes = make_ca_code(prn_start, prn_end)
    gap = np.zeros(n_gap, dtype=np.complex64) if n_gap > 0 else None
    with open(path, "wb") as f:
        for _ in range(num_periods):
            for start in range(0, n_burst, chunk_size):
                end = min(start + chunk_size, n_burst)
                i_val, q_val = _synthesize_chunk(cacodes, total_chips, start, end, tau, Rc, fs, ft, amplitude)
                (i_val + 1j * q_val).astype(np.complex64).tofile(f)
            if gap is not None:
                gap.tofile(f)


# ══════════════════════════════════════════════════════════════════════════════
# BladeRF TX (burst)
# ══════════════════════════════════════════════════════════════════════════════

def open_bladerf_tx(freq_hz: float, fs: float, bw: float, tx_gain: int, serial: str = ""):
    dev_id = f"*:serial={serial}" if serial else ""
    b = _bladerf.BladeRF(dev_id) if dev_id else _bladerf.BladeRF()
    print(f"[INFO] Thiết bị: {b.get_board_name()}  serial={serial or 'auto'}")
    ch = _bladerf.CHANNEL_TX(0)
    b.set_sample_rate(ch, fs)
    b.set_frequency(ch, freq_hz)
    b.set_bandwidth(ch, bw)
    b.set_gain(ch, tx_gain)
    print(f"[INFO] TX  fc={freq_hz/1e6:.3f} MHz  fs={fs/1e6:.2f} MHz  gain={tx_gain} dB")
    return b


def transmit_bursts(b, burst_sc16: np.ndarray, gap_sc16: np.ndarray | None, num_bursts: int):
    """Phát lặp: burst (có tín hiệu) -> gap (mẫu 0). num_bursts=0 -> vô hạn."""
    ch = _bladerf.CHANNEL_TX(0)
    b.sync_config(
        layout=_bladerf.ChannelLayout.TX_X1,
        fmt=_bladerf.Format.SC16_Q11,
        num_buffers=16,
        buffer_size=8192,
        num_transfers=8,
        stream_timeout=3500,
    )
    b.enable_module(ch, True)

    n_burst = len(burst_sc16) // 2
    n_gap = len(gap_sc16) // 2 if gap_sc16 is not None else 0
    plan = "lặp vô hạn" if num_bursts == 0 else f"{num_bursts} burst"
    print(f"[TX]  burst={n_burst} mẫu ON | gap={n_gap} mẫu OFF | {plan}  (Ctrl+C để dừng)")

    k = 0
    t0 = time.time()
    try:
        while num_bursts == 0 or k < num_bursts:
            b.sync_tx(burst_sc16, n_burst)
            if n_gap:
                b.sync_tx(gap_sc16, n_gap)
            k += 1
            if k % 20 == 0 or k == num_bursts:
                print(f"[TX]  đã phát {k} burst  ({time.time() - t0:.1f}s)")
    except KeyboardInterrupt:
        print("\n[TX]  Nhận Ctrl+C — dừng phát.")
    finally:
        b.enable_module(ch, False)
        b.close()
        print(f"[TX]  Đã đóng BladeRF. Tổng {k} burst.")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    p = argparse.ArgumentParser(description="Phát tín hiệu GNSS kiểu BURST qua BladeRF TX (libbladeRF).")
    p.add_argument("--freq_hz",    type=float, default=1575.42e6, help="Tần số RF sóng mang (Hz).")
    p.add_argument("--fs",         type=float, default=2e6,     help="Sample rate (Hz).")
    p.add_argument("--Rc",         type=float, default=1.023e6, help="Chip rate (Hz).")
    p.add_argument("--ft",         type=float, default=0.0,     help="Doppler offset baseband (Hz).")
    p.add_argument("--burst_ms",   type=float, default=20.0,    help="Độ dài 1 burst (ms).")
    p.add_argument("--gap_ms",     type=float, default=80.0,    help="Khoảng lặng giữa 2 burst (ms).")
    p.add_argument("--num_bursts", type=int,   default=0,       help="Số burst cần phát. 0 = lặp vô hạn.")
    p.add_argument("--tau",        type=int,   default=40,      help="Độ trễ code (samples).")
    p.add_argument("--prn_start",  type=int,   default=11,      help="PRN bắt đầu.")
    p.add_argument("--prn_end",    type=int,   default=20,      help="PRN kết thúc.")
    p.add_argument("--amplitude",  type=float, default=1024.0,  help="Biên độ IQ (0–2047).")
    p.add_argument("--tx_gain",    type=int,   default=70,      help="Gain TX (dB).")
    p.add_argument("--serial",     default="",                  help="Serial BladeRF TX.")
    p.add_argument("--save_file",  default="",                  help="Nếu đặt, lưu chuỗi burst ra file .bin rồi thoát.")
    p.add_argument("--chunk_samples", type=int, default=CHUNK_SAMPLES_DEFAULT,
                   help="Số mẫu/khối khi tổng hợp burst (giới hạn đỉnh bộ nhớ).")
    args = p.parse_args(argv)

    n_burst = int(args.fs * args.burst_ms / 1000.0)
    n_gap = int(args.fs * args.gap_ms / 1000.0)
    bw = args.fs * 0.8

    if n_burst <= 0:
        print("[ERROR] burst_ms quá nhỏ -> n_burst = 0.")
        return 1
    if n_gap <= 0:
        print("[WARN] gap_ms = 0 -> phát liên tục, phía RX sẽ không tách được burst.")

    period_ms = args.burst_ms + args.gap_ms
    duty = args.burst_ms / period_ms * 100.0 if period_ms > 0 else 100.0
    print("══════════════════════════════════════════════════════")
    print("  phat_tin_hieu_bladerf_burst.py  —  BladeRF TX (burst)")
    print(f"  PRN {args.prn_start}–{args.prn_end}  |  fs={args.fs/1e6:.2f} MHz"
          f"  |  fc={args.freq_hz/1e6:.3f} MHz")
    print(f"  burst={args.burst_ms}ms ({n_burst} mẫu)  gap={args.gap_ms}ms ({n_gap} mẫu)"
          f"  duty={duty:.0f}%")
    print(f"  ft={args.ft} Hz  |  tau={args.tau}  |  num_bursts={args.num_bursts or 'vô hạn'}")
    print("══════════════════════════════════════════════════════\n")

    # Lưu file nếu yêu cầu — ghi theo khối
    if args.save_file:
        num_periods = max(args.num_bursts, 1)
        print(f"[INFO] Đang tổng hợp và lưu {num_periods} chu kỳ [burst+gap]...")
        save_burst_sequence(
            args.save_file, args.prn_start, args.prn_end, args.tau,
            args.Rc, args.fs, args.ft, n_burst, n_gap, args.amplitude,
            num_periods, chunk_size=args.chunk_samples,
        )
        print(f"[INFO] Đã lưu file complex64: {args.save_file}")
        return 0

    print("[INFO] Đang tổng hợp 1 burst (SC16_Q11 trực tiếp)...")
    burst_sc16 = synthesize_burst_sc16(
        prn_start=args.prn_start,
        prn_end=args.prn_end,
        tau=args.tau,
        Rc=args.Rc,
        fs=args.fs,
        ft=args.ft,
        n_burst=n_burst,
        amplitude=args.amplitude,
        chunk_size=args.chunk_samples,
    )
    gap_sc16 = np.zeros(n_gap * 2, dtype=np.int16) if n_gap > 0 else None
    print(f"[INFO] Burst: {n_burst} mẫu → {len(burst_sc16)} int16 SC16_Q11")

    if not HAS_BLADERF:
        print("[ERROR] Module bladerf chưa cài. Dùng --save_file để xuất file thay thế.")
        return 1

    try:
        b = open_bladerf_tx(args.freq_hz, args.fs, bw, args.tx_gain, args.serial)
    except Exception as e:
        print(f"[ERROR] Không mở được BladeRF: {e}")
        return 1

    transmit_bursts(b, burst_sc16, gap_sc16, args.num_bursts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
