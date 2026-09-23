"""
phat_tin_hieu_bladerf_24_08_2026.py
====================================
Bản tối ưu hiệu năng của phat_tin_hieu_bladerf.py (giữ nguyên CLI/behavior).

Thay đổi áp dụng so với bản gốc:
  1) Tổng hợp tín hiệu theo khối (chunked) thay vì cấp phát toàn bộ N mẫu
     (float64 idx/phase + complex64 iq) cùng lúc — giới hạn đỉnh bộ nhớ khi
     --time_s lớn (N = fs * time_s có thể lên tới chục triệu mẫu).
  2) Sinh trực tiếp ra SC16_Q11 theo khối, bỏ bước trung gian tạo mảng
     complex64 đầy đủ rồi mới ép kiểu — giảm 1 lượt cấp phát + duyệt mảng.
  3) --save_file cũng ghi theo khối thẳng ra file (không giữ toàn bộ tín
     hiệu trong RAM trước khi ghi).

Cấu trúc tín hiệu, cách chạy: xem phat_tin_hieu_bladerf.py (không đổi).
"""

import argparse
import sys
import time

import numpy as np

# --- Import gnss_utils từ thư mục cha ---
import os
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

CHUNK_SAMPLES_DEFAULT = 2_000_000  # ~1s ở fs=2MHz; giới hạn đỉnh RAM khi N lớn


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
    """Tính I, Q (float32) cho đoạn mẫu [start, end)."""
    n = np.arange(start, end, dtype=np.float64)  # float64: giữ độ chính xác chỉ số/pha khi N lớn
    idx = (np.floor((n + tau) / fs * Rc).astype(np.int64)) % total_chips
    r = cacodes[idx].astype(np.float32)
    phase = (2 * np.pi * ft * n / fs).astype(np.float32)
    i_val = amplitude * r * np.cos(phase)
    q_val = amplitude * r * np.sin(phase)
    return i_val, q_val


def synthesize_iq_sc16(
    prn_start: int,
    prn_end: int,
    tau: int,
    Rc: float,
    fs: float,
    ft: float,
    N: int,
    amplitude: float,
    chunk_size: int = CHUNK_SAMPLES_DEFAULT,
) -> np.ndarray:
    """
    Tổng hợp trực tiếp ra SC16_Q11 interleaved [I0,Q0,I1,Q1,...], xử lý theo
    khối chunk_size mẫu để giới hạn đỉnh bộ nhớ khi N lớn (time_s dài).
    """
    total_chips = (prn_end - prn_start + 1) * 1023
    cacodes = make_ca_code(prn_start, prn_end)
    out = np.empty(N * 2, dtype=np.int16)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        i_val, q_val = _synthesize_chunk(cacodes, total_chips, start, end, tau, Rc, fs, ft, amplitude)
        out[2 * start : 2 * end : 2] = np.clip(np.round(i_val), -2047, 2047).astype(np.int16)
        out[2 * start + 1 : 2 * end : 2] = np.clip(np.round(q_val), -2047, 2047).astype(np.int16)
    return out


def save_iq_complex64(
    path: str,
    prn_start: int,
    prn_end: int,
    tau: int,
    Rc: float,
    fs: float,
    ft: float,
    N: int,
    amplitude: float,
    chunk_size: int = CHUNK_SAMPLES_DEFAULT,
) -> None:
    """Ghi tín hiệu complex64 ra file theo khối, không giữ toàn bộ N mẫu trong RAM."""
    total_chips = (prn_end - prn_start + 1) * 1023
    cacodes = make_ca_code(prn_start, prn_end)
    with open(path, "wb") as f:
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            i_val, q_val = _synthesize_chunk(cacodes, total_chips, start, end, tau, Rc, fs, ft, amplitude)
            iq_chunk = (i_val + 1j * q_val).astype(np.complex64)
            iq_chunk.tofile(f)


# ══════════════════════════════════════════════════════════════════════════════
# BladeRF TX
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


def transmit_loop(b, iq_sc16: np.ndarray):
    """Phát lặp liên tục đến khi nhấn Ctrl+C."""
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
    num_samples = len(iq_sc16) // 2
    print(f"[TX]  Bắt đầu phát {num_samples} mẫu/vòng... (Ctrl+C để dừng)")
    try:
        while True:
            b.sync_tx(iq_sc16, num_samples)
    except KeyboardInterrupt:
        print("\n[TX]  Nhận Ctrl+C — dừng phát.")
    finally:
        b.enable_module(ch, False)
        b.close()
        print("[TX]  Đã đóng BladeRF.")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    p = argparse.ArgumentParser(description="Phát tín hiệu GNSS qua BladeRF TX (libbladeRF). [Bản tối ưu 24-08-2026]")
    p.add_argument("--freq_hz",   type=float, default=1575.42e6, help="Tần số RF sóng mang (Hz). Mặc định GPS L1 = 1575.42 MHz.")
    p.add_argument("--fs",        type=float, default=2e6,     help="Sample rate (Hz).")
    p.add_argument("--Rc",        type=float, default=1.023e6, help="Chip rate (Hz).")
    p.add_argument("--ft",        type=float, default=0.0,     help="Doppler offset baseband (Hz).")
    p.add_argument("--time_s",    type=float, default=1.0,     help="Thời lượng 1 vòng tín hiệu (giây).")
    p.add_argument("--tau",       type=int,   default=40,      help="Độ trễ code (samples).")
    p.add_argument("--prn_start", type=int,   default=11,      help="PRN bắt đầu.")
    p.add_argument("--prn_end",   type=int,   default=20,      help="PRN kết thúc.")
    p.add_argument("--amplitude", type=float, default=1024.0,  help="Biên độ IQ (0–2047).")
    p.add_argument("--tx_gain",   type=int,   default=70,      help="Gain TX (dB).")
    p.add_argument("--serial",    default="", help="Serial BladeRF TX.")
    p.add_argument("--save_file", default="",                  help="Nếu đặt, lưu tín hiệu ra file .bin rồi thoát.")
    p.add_argument("--chunk_samples", type=int, default=CHUNK_SAMPLES_DEFAULT,
                   help="Số mẫu/khối khi tổng hợp tín hiệu (giới hạn đỉnh bộ nhớ).")
    args = p.parse_args(argv)

    N = int(args.fs * args.time_s)
    bw = args.fs * 0.8

    print("══════════════════════════════════════════════════════")
    print("  phat_tin_hieu_bladerf_24_08_2026.py  —  BladeRF TX")
    print(f"  PRN {args.prn_start}–{args.prn_end}  |  fs={args.fs/1e6:.2f} MHz"
          f"  |  fc={args.freq_hz/1e6:.3f} MHz")
    print(f"  ft={args.ft} Hz  |  tau={args.tau}  |  N={N} samples/vòng"
          f"  |  chunk={args.chunk_samples}")
    print("══════════════════════════════════════════════════════\n")

    # Lưu file nếu yêu cầu — ghi theo khối, không giữ toàn bộ N mẫu trong RAM
    if args.save_file:
        print("[INFO] Đang tổng hợp và lưu tín hiệu theo khối...")
        save_iq_complex64(
            args.save_file, args.prn_start, args.prn_end, args.tau,
            args.Rc, args.fs, args.ft, N, args.amplitude,
            chunk_size=args.chunk_samples,
        )
        print(f"[INFO] Đã lưu file complex64: {args.save_file}")
        return 0

    # Tổng hợp tín hiệu trực tiếp ra SC16_Q11, theo khối
    print("[INFO] Đang tổng hợp tín hiệu IQ (theo khối, SC16_Q11 trực tiếp)...")
    iq_sc16 = synthesize_iq_sc16(
        prn_start=args.prn_start,
        prn_end=args.prn_end,
        tau=args.tau,
        Rc=args.Rc,
        fs=args.fs,
        ft=args.ft,
        N=N,
        amplitude=args.amplitude,
        chunk_size=args.chunk_samples,
    )
    print(f"[INFO] Tín hiệu: {N} mẫu → {len(iq_sc16)} int16 SC16_Q11")

    # Phát qua BladeRF
    if not HAS_BLADERF:
        print("[ERROR] Module bladerf chưa cài. Dùng --save_file để xuất file thay thế.")
        return 1

    try:
        b = open_bladerf_tx(args.freq_hz, args.fs, bw, args.tx_gain, args.serial)
    except Exception as e:
        print(f"[ERROR] Không mở được BladeRF: {e}")
        return 1

    transmit_loop(b, iq_sc16)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
