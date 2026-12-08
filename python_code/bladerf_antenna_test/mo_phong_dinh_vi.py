"""
mo_phong_dinh_vi.py — Mô phỏng 3 TX + 1 RX DI CHUYỂN, dùng CHÍNH code xử lý
của web_newton_server_14_10_2026.py (tương quan, nội suy τ, khoá Delta_m, Newton).

Mỗi khối 20 ms: tạo tín hiệu 3 TX (mã PRN, trễ theo khoảng cách thật + lệch
đồng hồ), cộng nhiễu, lọc băng 1.5 MHz -> correlate_folded -> non-coherent 10
khối -> power_to_metrics -> pseudorange -> Newton. RX đứng yên ở điểm hiệu chuẩn
vài khối để khoá Delta_m, rồi đi bộ theo 1 vòng.

Kịch bản:
  A  Code CŨ (trước 06-12-2026), TX chung đồng hồ
  B  Code server ĐÃ SỬA      , TX chung đồng hồ
  C  Đã sửa                   , TX đồng hồ RIÊNG (lệch vài phần trăm ppm)
  D  Đã sửa, TX chung đồng hồ , tín hiệu YẾU

Lỗi đã sửa trong server ngày 06-12-2026 (bản A mô phỏng code cũ, B/C/D code mới):
  1) newton_position: Jacobian chia cho obs (có bias hàng trăm km) thay vì
     khoảng cách hình học -> Newton hội tụ sai khi bias lớn.
  2) correlate_folded trả tau = -trễ (mod Pc) nhưng pseudorange = +tau·c/fs
     -> càng xa TX pseudorange càng NHỎ -> vị trí chạy ngược hướng.
  3) Khoá Delta_m dùng tau nguyên (state.taus) -> lệch tới ±75 m.

Chạy:  python mo_phong_dinh_vi.py  [--seconds 60] [--speed 1.5]
Ra:    mo_phong_dinh_vi.png  + bảng sai số trên terminal.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnss_dsp_longint import (NonCoherentAccumulator, correlate_folded,  # noqa: E402
                              make_local_code, power_to_metrics, wrap_tau_diff)
from web_newton_server_14_10_2026 import (SPEED_OF_LIGHT, build_default_coords,  # noqa: E402
                                          latlon_to_xy, newton_position)

C = SPEED_OF_LIGHT
FS, RC = 2e6, 1.023e6
PRN = [(11, 15), (16, 20), (26, 30)]


def newton_old(tx_xy, obs, pos0, iters=10):
    """Bản newton_position TRƯỚC 06-12-2026 (Jacobian chia obs) — chỉ để so sánh."""
    pos = pos0.astype(float).copy()
    for _ in range(iters):
        dx, dy = tx_xy[:, 0] - pos[0], tx_xy[:, 1] - pos[1]
        f = obs - np.hypot(dx, dy) - pos[2]
        den = np.where(obs != 0, obs, 1.0)
        J = np.column_stack([-dx / den, -dy / den, np.ones(len(obs))])
        pos = pos + np.linalg.solve(J, f)
    return pos


def trajectory(rx0, seconds, speed, n_blocks):
    """Vòng chữ nhật 120 x 80 m, bắt đầu tại điểm hiệu chuẩn rx0."""
    w, h = 120.0, 80.0
    corners = np.array([[0, 0], [w, 0], [w, -h], [0, -h], [0, 0]]) + rx0
    seg = np.diff(corners, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(L)])
    t = np.arange(n_blocks) * 0.02
    s = (speed * t) % cum[-1]
    k = np.searchsorted(cum, s, side="right") - 1
    frac = (s - cum[k]) / L[k]
    return corners[k] + seg[k] * frac[:, None]


def run(scn, tx_xy, rx0, codes_full, f_local, pc, args, rng):
    nblk = int(round(0.02 * FS))
    n = np.arange(nblk, dtype=np.float64)
    cal_blocks = 20
    n_move = int(args.seconds / 0.02)
    path = np.vstack([np.repeat(rx0[None], cal_blocks, 0), trajectory(rx0, args.seconds, args.speed, n_move)])
    off = rng.uniform(0, pc, 3)                         # TX khởi động lúc tuỳ ý
    ppm = np.array([0.0, 0.0, 0.0]) if scn["sync"] else np.array(scn.get("ppm", [0.0, 0.25, -0.15]))
    snr_ref = scn["snr_db"]                             # SNR/mẫu ở 100 m
    H = np.abs(np.fft.fftfreq(nblk, 1 / FS)) <= 0.75e6  # lọc băng RX 1.5 MHz
    acc = NonCoherentAccumulator(10)
    delta_m = np.zeros(3)
    out_t, out_true, out_est = [], [], []
    for b, p in enumerate(path):
        t = b * 0.02
        d = np.hypot(tx_xy[:, 0] - p[0], tx_xy[:, 1] - p[1])
        delay = d / C * FS + off + ppm * 1e-6 * FS * t   # trễ (mẫu), có trôi đồng hồ
        x = np.zeros(nblk, np.complex128)
        for i in range(3):
            amp = 10 ** ((snr_ref - 20 * np.log10(max(d[i], 1) / 100)) / 20)
            idx = np.floor((n + b * nblk - delay[i]) / FS * RC).astype(np.int64) % codes_full[i].size
            x += amp * codes_full[i][idx] * np.exp(1j * rng.uniform(0, 2 * np.pi))
        x += (rng.standard_normal(nblk) + 1j * rng.standard_normal(nblk)) / np.sqrt(2)
        x = np.fft.ifft(np.fft.fft(x) * H).astype(np.complex64)
        corr = correlate_folded(x, f_local, np.zeros(3), FS)
        power = acc.push(corr.real ** 2 + corr.imag ** 2)
        _, taus, _, z, tau_frac = power_to_metrics(power)
        if z.min() < 8:
            continue
        if b == cal_blocks - 1:                          # ── khoá Delta_m (như /api/calibration/lock)
            rx_nhap = rx0 + np.array(scn.get("cal_err", [0.0, 0.0]))  # vị trí RX người dùng nhập
            d0 = np.hypot(tx_xy[:, 0] - rx_nhap[0], tx_xy[:, 1] - rx_nhap[1])
            # code cũ: tau nguyên, dấu như server. Đã sửa: trễ = -tau (correlate_folded
            # trả tau = -trễ mod Pc), dùng tau_frac.
            src = taus.astype(float) if scn["old"] else -tau_frac
            for j in (1, 2):
                t0 = (d0[0] - d0[j]) / C * FS
                td = float(wrap_tau_diff(src[0] - src[j], pc))
                if scn.get("cal_int", scn["old"]):
                    td = round(td)
                delta_m[j] = (td - t0) / FS * C
            continue
        if b < cal_blocks or b % 5:
            continue
        tm = tau_frac if scn["old"] else -tau_frac
        tau_u = tm[0] + wrap_tau_diff(tm - tm[0], pc)
        pr = tau_u / FS * C + delta_m
        pos0 = np.array([rx0[0], rx0[1], 0.0])
        try:
            est = newton_old(tx_xy, pr, pos0, 10) if scn["old"] else newton_position(tx_xy, pr, pos0, 10)
        except np.linalg.LinAlgError:
            continue
        out_t.append(t - cal_blocks * 0.02)
        out_true.append(p)
        out_est.append(est[:2])
    return np.array(out_t), np.array(out_true), np.array(out_est)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=1.5, help="m/s (đi bộ ~1.5)")
    ap.add_argument("--out", default="mo_phong_dinh_vi.png")
    args = ap.parse_args()

    co = build_default_coords()
    ref = (co["TX1_lat"], co["TX1_lon"])
    tx_xy = np.array([latlon_to_xy(*ref, co[f"TX{i}_lat"], co[f"TX{i}_lon"]) for i in (1, 2, 3)])
    rx0 = np.array(latlon_to_xy(*ref, co["RX_lat"], co["RX_lon"]))
    from gnss_utils import generateCAcode
    codes_full = [np.concatenate([generateCAcode(k) for k in range(a, b + 1)]).astype(np.float32) for a, b in PRN]
    local = np.stack([make_local_code(a, b, FS, RC) for a, b in PRN])
    pc = local.shape[1]
    f_local = np.fft.fft(local, axis=1)

    scns = {
        "A  Code cũ, TX chung đồng hồ": dict(old=True, sync=True, snr_db=-10),
        "B  Đã sửa, TX chung đồng hồ": dict(old=False, sync=True, snr_db=-10),
        "C  Đã sửa, TX đồng hồ riêng": dict(old=False, sync=False, snr_db=-10),
        "D  Đã sửa, chung đồng hồ, tín hiệu yếu": dict(old=False, sync=True, snr_db=-30),
    }
    res = {}
    print(f"TX (m): {np.round(tx_xy, 1).tolist()}   RX hiệu chuẩn: {np.round(rx0, 1).tolist()}")
    print(f"{'Kịch bản':42} {'số điểm':>7} {'trung vị':>10} {'95%':>10} {'% sai<20m':>10}")
    for name, s in scns.items():
        t, tr, es = run(s, tx_xy, rx0, codes_full, f_local, pc, args, np.random.default_rng(1))
        res[name] = (t, tr, es)
        if len(t) == 0:
            print(f"{name:42} {0:7d}   (không có đủ 3 TX z>=8)")
            continue
        e = np.hypot(*(es - tr).T)
        f = lambda v: f"{v:9.1f}m" if v < 1e5 else "  >100 km"
        print(f"{name:42} {len(e):7d} {f(np.median(e))} {f(np.percentile(e, 95))} {100*np.mean(e<20):9.0f}%")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(20, 9))
    for k, (name, (t, tr, es)) in enumerate(res.items()):
        ax = axs[0, k]
        ax.plot(*tx_xy.T, "r^", ms=10, label="TX")
        if len(t):
            ax.plot(*tr.T, "k-", lw=2, label="đường thật")
            ax.plot(*es.T, ".", ms=3, alpha=0.6, label="ước lượng")
            e = np.hypot(*(es - tr).T)
            axs[1, k].plot(t, np.minimum(e, 1e5))
        ax.set_title(name, fontsize=10)
        ax.set_aspect("equal")
        lim = np.vstack([tx_xy, rx0[None]])
        ax.set_xlim(lim[:, 0].min() - 100, lim[:, 0].max() + 100)
        ax.set_ylim(lim[:, 1].min() - 100, lim[:, 1].max() + 100)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        axs[1, k].set_xlabel("thời gian (s)")
        axs[1, k].set_ylabel("sai số (m)")
        axs[1, k].set_yscale("log")
        axs[1, k].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"[ẢNH] {args.out}")


if __name__ == "__main__":
    main()
