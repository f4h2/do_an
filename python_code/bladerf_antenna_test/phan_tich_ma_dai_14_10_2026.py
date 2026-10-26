"""
phan_tich_ma_dai_14_10_2026.py
===============================
Công cụ offline (không cần BladeRF) đi kèm web_newton_server_14_10_2026.py.

1) PHÂN TÍCH MÃ (mặc định): với mỗi cấu hình --tx_prn_ranges, tính
     - chu kỳ mã
     - đỉnh phụ tự tương quan lớn nhất (PSL, dB so với đỉnh chính)
     - tương quan chéo lớn nhất giữa từng cặp TX (dB so với đỉnh chính)
       -> cách ly near-far: TX gần mạnh hơn TX xa quá ~|giá trị này| dB thì
          phần lọt của TX gần che mất đỉnh TX xa.
   Dùng để chọn số PRN / TX trước khi đo thật.

2) MÔ PHỎNG (--sim): tạo tín hiệu 3 TX ở C/N0 cho trước (mỗi TX lệch tần
   khác nhau, có thể lệch công suất để thử near-far), so sánh
     - kiểu cũ (bản 14_09): coherent 1 chu kỳ mã, 1 khối, ft chung
     - kiểu mới (bản 14_10): dò Doppler 2 tầng riêng từng TX + coherent
       --coh_ms + non-coherent --noncoh_n + FLL
   In z-score từng TX và tau đúng/sai. --save_file ghi IQ complex64 để chạy
   thử server: web_newton_server_14_10_2026.py --file <file> --input_fmt complex64

3) QUÉT FILE THU (--scan_file): khi server không thấy đỉnh. Đọc file IQ
   thu (ghi bằng --record_file của server), in mức tín hiệu (RMS, clip),
   rồi quét Doppler RỘNG (mặc định ±5 kHz) cho từng TX và in z-score theo
   tần -> biết TX có đang thu được không, và lệch tần thực tế bao nhiêu.

Ví dụ:
    python phan_tich_ma_dai_14_10_2026.py --tx_prn_ranges "11:15,16:20,26:30" "1:10,11:20,21:30" "1,2,3"
    python phan_tich_ma_dai_14_10_2026.py --sim --cn0 34 36 38 --coh_ms 20 --noncoh_n 10
    python phan_tich_ma_dai_14_10_2026.py --sim --cn0 40 --power_db 0,-20,-25   # near-far
    python phan_tich_ma_dai_14_10_2026.py --scan_file rx.c64 --sim_prn_ranges 11:15,16:20,26:30
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gnss_dsp_longint import (  # noqa: E402
    NonCoherentAccumulator,
    coarse_acquire,
    correlate_folded,
    estimate_freq_residual,
    fine_acquire,
    make_local_code,
    power_to_metrics,
)


def parse_ranges(spec: str) -> list[tuple[int, int]]:
    out = []
    for s in spec.split(","):
        if ":" in s:
            a, b = s.split(":", 1)
            out.append((int(a), int(b)))
        else:
            out.append((int(s), int(s)))
    return out


def db(x: float) -> float:
    return 20.0 * np.log10(max(x, 1e-12))


# ══════════════════════════════════════════════════════════════════════════════
# 1) Phân tích mã
# ══════════════════════════════════════════════════════════════════════════════

def analyze_codes(spec: str, fs: float, rc: float) -> None:
    ranges = parse_ranges(spec)
    try:
        codes = [make_local_code(a, b, fs, rc) for a, b in ranges]
    except ValueError as e:
        print(f"  {spec}: {e}")
        return
    if len({c.size for c in codes}) != 1:
        print(f"  {spec}: các TX khác số PRN — bản 14_10 không hỗ trợ.")
        return
    pc = codes[0].size
    ffts = [np.fft.fft(c) for c in codes]
    # Vùng loại trừ quanh đỉnh chính: ±1 chip (đỉnh tam giác rộng 2 chip)
    excl = int(np.ceil(fs / rc)) + 1
    print(f"\n  Cấu hình {spec}: mã {pc / fs * 1e3:.1f} ms ({pc} mẫu, {pc * rc / fs:.0f} chip)")
    for i, f in enumerate(ffts):
        ac = np.abs(np.fft.ifft(f * np.conj(f)))
        main = ac[0]
        side = np.concatenate([ac[excl:pc - excl]])
        print(f"    TX{i+1} PRN {ranges[i][0]}–{ranges[i][1]}: đỉnh phụ tự tương quan  {db(side.max() / main):6.1f} dB")
    for i in range(len(ffts)):
        for j in range(i + 1, len(ffts)):
            cc = np.abs(np.fft.ifft(ffts[i] * np.conj(ffts[j])))
            main = np.abs(np.fft.ifft(ffts[i] * np.conj(ffts[i])))[0]
            print(f"    TX{i+1}×TX{j+1}: tương quan chéo lớn nhất {db(cc.max() / main):6.1f} dB  "
                  f"(trung bình rms {db(np.sqrt(np.mean(cc ** 2)) / main):6.1f} dB)")


# ══════════════════════════════════════════════════════════════════════════════
# 2) Mô phỏng
# ══════════════════════════════════════════════════════════════════════════════

class SignalGen:
    """Tín hiệu 3 TX liên tục (pha mã + pha sóng mang liền mạch giữa các khối)."""

    def __init__(self, codes: np.ndarray, fs: float, cn0_db: float, f_sig: list[float],
                 taus: list[int], power_db: list[float], drift_hz_s: float, seed: int):
        self.codes, self.fs = codes, fs
        self.pc = codes.shape[1]
        self.rng = np.random.default_rng(seed)
        self.f_sig = np.asarray(f_sig, dtype=float)
        self.taus = taus
        # Nhiễu công suất 1/mẫu -> C/N0 = A²·fs
        self.amp = np.sqrt(10 ** (cn0_db / 10) / fs) * 10 ** (np.asarray(power_db) / 20)
        self.drift = drift_hz_s
        self.n0 = 0
        self.phase = np.zeros(len(taus))

    def get(self, n: int) -> np.ndarray:
        idx = np.arange(self.n0, self.n0 + n)
        x = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2)
        t0 = self.n0 / self.fs
        for i in range(len(self.taus)):
            f = self.f_sig[i] + self.drift * t0  # trôi tần tuyến tính theo thời gian (TCXO)
            ph = self.phase[i] + 2 * np.pi * f * np.arange(n) / self.fs
            x += self.amp[i] * self.codes[i][(idx + self.taus[i]) % self.pc] * np.exp(1j * ph)
            self.phase[i] = (self.phase[i] + 2 * np.pi * f * n / self.fs) % (2 * np.pi)
        self.n0 += n
        return x.astype(np.complex64)


def run_sim(args: argparse.Namespace) -> None:
    fs, rc = args.fs, args.Rc
    ranges = parse_ranges(args.sim_prn_ranges)
    codes = np.stack([make_local_code(a, b, fs, rc) for a, b in ranges])
    f_local = np.fft.fft(codes, axis=1)
    pc = codes.shape[1]
    k = max(1, int(round(args.coh_ms / (pc / fs * 1e3))))
    nb = k * pc
    taus_true = [int(t) for t in args.taus.split(",")]
    f_sig = [float(f) for f in args.f_sig.split(",")]
    power_db = [float(p) for p in args.power_db.split(",")]
    ok_tol = 2  # tau đúng nếu lệch <= 2 mẫu

    print(f"\nMô phỏng: mã {pc / fs * 1e3:.0f} ms, coherent {nb / fs * 1e3:.0f} ms (K={k}), "
          f"non-coherent {args.noncoh_n}, tần lệch TX {f_sig} Hz, công suất {power_db} dB, "
          f"trôi {args.drift_hz_s} Hz/s")
    print(f"{'C/N0':>6} | {'cũ: z (5ms, ft chung)':>28} | {'mới: z':>22} | ft mới (Hz)              | tau mới đúng")
    for cn0 in args.cn0:
        gen = SignalGen(codes, fs, cn0, f_sig, taus_true, power_db, args.drift_hz_s, args.seed)

        # --- Kiểu cũ: 1 chu kỳ mã, 1 ft chung (dò như acquire_doppler cũ: tổng z lớn nhất) ---
        blk_old = gen.get(pc)
        best = None
        for ft in np.arange(-args.search_hz, args.search_hz + 1e-9, 50.0):
            c = correlate_folded(blk_old, f_local, np.full(len(ranges), ft), fs)
            _, taus, _, z, _ = power_to_metrics(c.real ** 2 + c.imag ** 2)
            if best is None or z.sum() > best[0].sum():
                best = (z, taus)
        z_old, taus_old = best
        ok_old = [abs(int(taus_old[i]) - taus_true[i]) <= ok_tol for i in range(len(ranges))]

        # --- Kiểu mới ---
        acq = [gen.get(nb) for _ in range(args.noncoh_n)]
        coarse_step = fs / (2 * pc)
        ft, _ = coarse_acquire(acq, f_local, fs, 0.0, args.search_hz, coarse_step)
        ft, _ = fine_acquire(acq, f_local, fs, ft, coarse_step / 2, fs / (2 * nb))
        acc = NonCoherentAccumulator(args.noncoh_n)
        seg = pc if k >= 2 else pc // 2
        for _ in range(args.track_blocks):
            b = gen.get(nb)
            c = correlate_folded(b, f_local, ft, fs)
            _, taus, _, z, tf = power_to_metrics(acc.push(c.real ** 2 + c.imag ** 2))
            fr, q = estimate_freq_residual(b, codes, ft, taus, fs, seg)
            ft = ft - 0.5 * fr * ((z >= 8) & (q >= 0.3))
        ok_new = [abs(int(taus[i]) - taus_true[i]) <= ok_tol for i in range(len(ranges))]

        fmt_z = lambda zz, ok: " ".join(f"{v:5.1f}{'' if o else '✗'}" for v, o in zip(zz, ok))  # noqa: E731
        print(f"{cn0:6.1f} | {fmt_z(z_old, ok_old):>28} | {fmt_z(z, ok_new):>22} | "
              f"{' '.join(f'{v:+7.1f}' for v in ft):24} | {sum(ok_new)}/{len(ranges)}")
    print("(✗ = tau sai -> đỉnh giả. Ngưỡng hợp lệ mặc định z >= 8. ft mới đúng = -tần lệch TX.)")

    if args.save_file:
        gen = SignalGen(codes, fs, args.cn0[0], f_sig, taus_true, power_db, args.drift_hz_s, args.seed)
        n_total = int(args.save_seconds * fs)
        with open(args.save_file, "wb") as f:
            for s in range(0, n_total, nb):
                gen.get(min(nb, n_total - s)).tofile(f)
        print(f"\nĐã ghi {args.save_seconds}s IQ complex64 (C/N0={args.cn0[0]} dB-Hz) -> {args.save_file}\n"
              f"  python web_newton_server_14_10_2026.py --file {args.save_file} --input_fmt complex64 "
              f"--tx_prn_ranges {args.sim_prn_ranges} --coh_ms {args.coh_ms:g} --noncoh_n {args.noncoh_n}")


def scan_file(args: argparse.Namespace) -> None:
    fs, rc = args.fs, args.Rc
    ranges = parse_ranges(args.sim_prn_ranges)
    codes = np.stack([make_local_code(a, b, fs, rc) for a, b in ranges])
    f_local = np.fft.fft(codes, axis=1)
    pc = codes.shape[1]
    if args.input_fmt == "complex64":
        iq = np.fromfile(args.scan_file, dtype=np.complex64)
    else:
        raw = np.fromfile(args.scan_file, dtype=np.int16).astype(np.float32)
        iq = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    n_use = min(iq.size, int(args.scan_ms / 1000 * fs)) // pc * pc
    if n_use < pc:
        raise SystemExit("File quá ngắn.")
    iq = iq[:n_use]
    peak = max(np.abs(iq.real).max(), np.abs(iq.imag).max())
    clip = np.mean((np.abs(iq.real) >= 2040) | (np.abs(iq.imag) >= 2040)) * 100
    dc = np.abs(iq.mean())
    print(f"File {args.scan_file}: dùng {n_use / fs * 1e3:.0f} ms | RMS I/Q = {np.sqrt(np.mean(np.abs(iq) ** 2) / 2):.1f} "
          f"| peak = {peak:.0f}/2047 | clip = {clip:.2f}% | DC = {dc:.1f}")
    if clip > 1:
        print("  [!] ADC bị clip — giảm --rx_gain (hoặc TX gain / dời xa anten).")
    if peak < 20:
        print("  [!] Mức thu rất nhỏ — kiểm tra anten / --rx_gain.")

    # Coherent 1 chu kỳ mã, non-coherent qua toàn bộ file — quét rộng, bước 1/(2·Tc).
    step = fs / (2 * pc)
    blocks = [iq[i:i + pc * 4] for i in range(0, n_use, pc * 4)]
    freqs = np.arange(-args.scan_hz, args.scan_hz + 1e-9, step)
    zs = np.zeros((len(freqs), len(ranges)))
    taus = np.zeros((len(freqs), len(ranges)), dtype=int)
    for j, f in enumerate(freqs):
        _, z = coarse_acquire(blocks, f_local, fs, f, 0.0, step)  # 1 tần duy nhất
        zs[j] = z
    for i in range(len(ranges)):  # tau chỉ cần ở tần tốt nhất của từng TX
        f = freqs[int(np.argmax(zs[:, i]))]
        power = sum(np.abs(correlate_folded(b[: pc], f_local, np.full(len(ranges), f), fs)) ** 2
                    for b in (iq[k:k + pc] for k in range(0, n_use, pc)))
        taus[:, i] = int(np.argmax(power[i]))
    print(f"Quét ±{args.scan_hz:.0f} Hz, bước {step:.0f} Hz (coherent {pc / fs * 1e3:.0f} ms × {n_use // pc} chu kỳ non-coherent).")
    print("  z >= 8: thấy TX.  Ở ĐÚNG tần thì z nổi hẳn lên so với các tần khác.")
    for i, (a, b) in enumerate(ranges):
        j = int(np.argmax(zs[:, i]))
        top = np.argsort(zs[:, i])[::-1][:3]
        verdict = "THẤY" if zs[j, i] >= 8 else "KHÔNG THẤY"
        print(f"  TX{i+1} PRN {a}–{b}: {verdict}  best ft={freqs[j]:+.0f} Hz z={zs[j, i]:.1f} tau={taus[j, i]}"
              f"   | top3: " + ", ".join(f"{freqs[k]:+.0f}Hz z={zs[k, i]:.1f}" for k in top))
    if args.plot:
        import matplotlib.pyplot as plt
        for i in range(len(ranges)):
            plt.plot(freqs, zs[:, i], label=f"TX{i+1}")
        plt.axhline(8, color="r", ls="--", label="ngưỡng 8")
        plt.xlabel("ft (Hz)"); plt.ylabel("z-score"); plt.legend(); plt.grid(True); plt.show()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phân tích mã dài + mô phỏng tích luỹ dài (bản 14-10-2026).")
    p.add_argument("--fs", type=float, default=2e6)
    p.add_argument("--Rc", type=float, default=1.023e6)
    p.add_argument("--tx_prn_ranges", nargs="+",
                   default=["1,2,3", "11:15,16:20,26:30", "1:10,11:20,21:30"],
                   help="Các cấu hình cần phân tích (mỗi cấu hình 1 chuỗi kiểu --tx_prn_ranges).")
    p.add_argument("--sim", action="store_true", help="Chạy mô phỏng so sánh kiểu cũ / kiểu mới.")
    p.add_argument("--sim_prn_ranges", default="11:15,16:20,26:30")
    p.add_argument("--cn0", type=float, nargs="+", default=[32.0, 35.0, 38.0, 42.0], help="C/N0 (dB-Hz).")
    p.add_argument("--coh_ms", type=float, default=20.0)
    p.add_argument("--noncoh_n", type=int, default=10)
    p.add_argument("--track_blocks", type=int, default=30, help="Số khối bám sau khi dò (để FLL hội tụ).")
    p.add_argument("--f_sig", default="180,-230,37", help="Tần lệch từng TX (Hz).")
    p.add_argument("--taus", default="1234,5678,9100", help="Độ trễ mã từng TX (mẫu).")
    p.add_argument("--power_db", default="0,0,0", help="Công suất tương đối từng TX (dB) — thử near-far.")
    p.add_argument("--drift_hz_s", type=float, default=0.0, help="Trôi tần chung (Hz/s).")
    p.add_argument("--search_hz", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save_file", default="", help="Ghi IQ mô phỏng (complex64) ở C/N0 đầu tiên.")
    p.add_argument("--save_seconds", type=float, default=3.0)
    p.add_argument("--scan_file", default="", help="File IQ thu để quét Doppler rộng (chẩn đoán không thấy đỉnh).")
    p.add_argument("--input_fmt", choices=["complex64", "sc16"], default="complex64")
    p.add_argument("--scan_hz", type=float, default=5000.0, help="Nửa dải quét (Hz).")
    p.add_argument("--scan_ms", type=float, default=400.0, help="Dùng bao nhiêu ms đầu file.")
    p.add_argument("--plot", action="store_true", help="Vẽ z-score theo tần.")
    args = p.parse_args(argv)

    if args.scan_file:
        scan_file(args)
    elif args.sim:
        t = time.time()
        run_sim(args)
        print(f"({time.time() - t:.1f}s)")
    else:
        print("Phân tích mã (fs={:.3g}, Rc={:.4g}):".format(args.fs, args.Rc))
        for spec in args.tx_prn_ranges:
            analyze_codes(spec, args.fs, args.Rc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
