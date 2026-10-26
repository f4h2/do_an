"""
gnss_dsp_longint.py
====================
Các hàm DSP cho web_newton_server_14_10_2026.py — TÍCH LUỸ DÀI để tăng độ
nhạy (tức tăng tầm xa thu-phát). KHÔNG phụ thuộc Flask/BladeRF, test độc lập
được bằng dữ liệu mô phỏng (xem phan_tich_ma_dai_14_10_2026.py).

Ý tưởng chính: SNR sau tương quan ≈ C/N0 · T. Độ nhạy chỉ phụ thuộc tổng thời
gian tích luỹ T, không phụ thuộc độ dài mã. Mã dài hơn (ghép nhiều PRN) chỉ
giúp cách ly giữa các TX (near-far) và hạ đỉnh phụ.

  Mã của 1 TX  = ghép C/A các PRN prn_start..prn_end, chu kỳ Pc mẫu
                 (vd 5 PRN = 5115 chip = 5 ms = 10000 mẫu ở fs=2 MHz).
  Khối coherent = K chu kỳ mã liên tiếp (Nb = K·Pc mẫu, T_coh = K·Tc).

1) correlate_folded()   — Tích luỹ coherent: bù tần riêng từng TX, CỘNG CHỒNG
   (fold) K chu kỳ mã trong khối thành 1 chu kỳ rồi mới tương quan bằng FFT
   dài Pc. Tương đương tương quan 1 lần trên cả khối dài T_coh nhưng chỉ tốn
   1 FFT Pc / TX. Tín hiệu cộng cùng pha (×K), nhiễu cộng ngẫu nhiên (×√K)
   -> +10·log10(K) dB.

2) NonCoherentAccumulator — Cộng |corr|² của M khối gần nhất (cửa sổ trượt).
   Dùng khi không thể kéo dài coherent hơn nữa (trôi pha dao động). Mỗi lần
   gấp đôi M được ~1,5–2 dB (squaring loss), kém hơn coherent (3 dB).

3) coarse_acquire() + fine_acquire() — Dò Doppler 2 tầng, RIÊNG TỪNG TX
   (mỗi bladeRF TX lệch tần khác nhau, bản cũ dùng 1 ft chung):
     - thô : coherent 1 chu kỳ mã, non-coherent qua mọi chu kỳ của các khối
             dò, bước 1/(2·Tc) (vd 100 Hz với mã 5 ms).
     - tinh: coherent đủ T_coh quanh kết quả thô, bước 1/(2·T_coh).
   Tổn hao do lệch tần là sinc(π·Δf·T): T dài thì Δf phải nhỏ tương ứng.

4) estimate_freq_residual() — Vòng FLL đơn giản: đo lệch pha của đỉnh tương
   quan giữa các đoạn liên tiếp trong khối -> tần dư -> chỉnh ft từng TX mỗi
   khối. Bù trôi TCXO theo thời gian, giữ được tích luỹ coherent dài mà không
   phải dò lại liên tục.

Quy ước dấu/độ trễ giữ NGUYÊN như correlate_multi() của các bản trước:
  - bù tần: iq · exp(+j·2π·ft·n/fs)
  - corr[m] = Σ local[n+m] · conj(iq[n]) -> đỉnh tại m = tau của TX.
"""

from __future__ import annotations

import numpy as np

from gnss_dsp_extra import compute_peak_zscore, fit_subsample_tau

__all__ = [
    "code_period_samples",
    "make_local_code",
    "mix",
    "correlate_folded",
    "power_to_metrics",
    "NonCoherentAccumulator",
    "coarse_acquire",
    "fine_acquire",
    "estimate_freq_residual",
    "wrap_tau_diff",
    "compute_peak_zscore",
    "fit_subsample_tau",
]


# ══════════════════════════════════════════════════════════════════════════════
# Mã cục bộ
# ══════════════════════════════════════════════════════════════════════════════

def code_period_samples(n_chips: int, fs: float, rc: float) -> int:
    """Số mẫu của 1 chu kỳ mã. Bắt buộc là số nguyên để cộng chồng các chu kỳ
    không bị trượt pha mã (vd 1023 chip ở 1,023 Mcps, fs=2 MHz -> 2000 mẫu)."""
    pc = n_chips * fs / rc
    pc_int = int(round(pc))
    if abs(pc - pc_int) > 1e-6:
        raise ValueError(
            f"Chu kỳ mã {n_chips} chip ở fs={fs:g}, Rc={rc:g} = {pc:.4f} mẫu — không nguyên. "
            f"Chọn fs là bội của Rc/1023 (vd 2e6, 4e6, 10e6 với Rc=1.023e6)."
        )
    return pc_int


def make_local_code(prn_start: int, prn_end: int, fs: float, rc: float) -> np.ndarray:
    """1 chu kỳ mã ghép PRN prn_start..prn_end, lấy mẫu ở fs. Trả về ±1 float32
    độ dài Pc. Cách lấy mẫu giống hệt máy phát (floor(n/fs·Rc) % total_chips)."""
    from gnss_utils import generateCAcode  # import muộn: gnss_utils ở thư mục cha

    cacodes = np.concatenate([generateCAcode(i) for i in range(prn_start, prn_end + 1)]).astype(np.float32)
    total_chips = cacodes.size
    pc = code_period_samples(total_chips, fs, rc)
    n = np.arange(pc, dtype=np.float64)
    idx = np.floor(n / fs * rc).astype(np.int64) % total_chips
    return cacodes[idx]


# ══════════════════════════════════════════════════════════════════════════════
# Tương quan coherent (fold) + non-coherent
# ══════════════════════════════════════════════════════════════════════════════

def _phasor(ft: float, fs: float, length: int, stride: int = 1) -> np.ndarray:
    """exp(+j·2π·ft·stride·i/fs), i = 0..length-1.

    Tách i = a·B + b -> exp(jω·a·B)·exp(jω·b): chỉ ~B + length/B lần cos/sin,
    phần còn lại là phép nhân (nhanh hơn np.exp/cos trên cả mảng nhiều lần).
    """
    w = 2 * np.pi * ft / fs * stride
    blk = 64
    n_outer = -(-length // blk)
    inner = np.exp(1j * w * np.arange(blk, dtype=np.float64))
    outer = np.exp(1j * w * blk * np.arange(n_outer, dtype=np.float64))
    return (outer[:, np.newaxis] * inner[np.newaxis, :]).ravel()[:length].astype(np.complex64)


def mix(block: np.ndarray, ft: float, fs: float) -> np.ndarray:
    """Bù tần: block · exp(+j·2π·ft·n/fs). ft = 0 trả lại chính block."""
    if ft == 0.0:
        return block
    return block * _phasor(ft, fs, block.size)


def _period_phasors(ft: float, fs: float, pc: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Tách exp(j·2π·ft·(k·Pc + m)/fs) = e_k[k] · e_m[m] -> chỉ tính K + Pc
    phần tử thay vì K·Pc."""
    return _phasor(ft, fs, k, stride=pc), _phasor(ft, fs, pc)


def _mix_fold(block: np.ndarray, ft: float, fs: float, pc: int) -> np.ndarray:
    """mix + cộng chồng K = len//Pc chu kỳ thành 1 chu kỳ (bỏ phần lẻ cuối):
    Σ_k mixed[k·Pc + m] = e_m[m] · Σ_k e_k[k]·x[k, m]."""
    k = block.size // pc
    x = block[: k * pc].reshape(k, pc)
    if ft == 0.0:
        return x.sum(axis=0)
    e_k, e_m = _period_phasors(ft, fs, pc, k)
    return e_m * (e_k @ x)


def correlate_folded(
    block: np.ndarray,
    f_local_stack: np.ndarray,  # (num_tr, Pc) — FFT 1 chu kỳ mã cục bộ từng TX
    ft_per_tx: np.ndarray,      # (num_tr,) — tần bù riêng từng TX (Hz)
    fs: float,
) -> np.ndarray:
    """Tương quan coherent cả khối (K chu kỳ mã) cho mọi TX.

    Trả về corr phức (num_tr, Pc). Các TX có cùng ft dùng chung 1 lần mix+FFT.
    """
    num_tr, pc = f_local_stack.shape
    out = np.empty((num_tr, pc), dtype=np.complex128)
    cache: dict[float, np.ndarray] = {}
    for i in range(num_tr):
        ft = float(ft_per_tx[i])
        f_y_conj = cache.get(ft)
        if f_y_conj is None:
            f_y_conj = np.conj(np.fft.fft(_mix_fold(block, ft, fs, pc)))
            cache[ft] = f_y_conj
        out[i] = np.fft.ifft(f_local_stack[i] * f_y_conj)
    return out


def power_to_metrics(power: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Từ profile công suất (num_tr, Pc) -> (mag, taus, peaks, zscores, tau_frac).

    mag = sqrt(power) để z-score / nội suy dưới-mẫu dùng cùng thang "biên độ"
    như các bản trước (ngưỡng --peak_zscore_min giữ ý nghĩa tương tự).
    """
    mag = np.sqrt(np.maximum(power, 0.0))
    taus = np.argmax(mag, axis=1)
    peaks = mag[np.arange(mag.shape[0]), taus]
    zscores = compute_peak_zscore(mag, peaks)
    tau_frac = np.array([fit_subsample_tau(mag[i], int(taus[i])) for i in range(mag.shape[0])], dtype=float)
    return mag, taus, peaks, zscores, tau_frac


class NonCoherentAccumulator:
    """Cửa sổ trượt M khối gần nhất của |corr|² (num_tr, Pc) — cập nhật mỗi
    khối, không phải đợi đủ M khối mới ra kết quả mới."""

    def __init__(self, n_blocks: int):
        self.n_blocks = max(1, int(n_blocks))
        self._ring: list[np.ndarray] = []
        self._sum: np.ndarray | None = None

    def reset(self) -> None:
        self._ring.clear()
        self._sum = None

    def push(self, power: np.ndarray) -> np.ndarray:
        """Thêm 1 khối, trả về công suất TRUNG BÌNH của cửa sổ hiện tại."""
        if self._sum is None or self._sum.shape != power.shape:
            self.reset()
            self._sum = np.zeros_like(power, dtype=np.float64)
        self._ring.append(power)
        self._sum += power
        if len(self._ring) > self.n_blocks:
            self._sum -= self._ring.pop(0)
        return self._sum / len(self._ring)

    def __len__(self) -> int:
        return len(self._ring)


# ══════════════════════════════════════════════════════════════════════════════
# Dò Doppler 2 tầng, riêng từng TX
# ══════════════════════════════════════════════════════════════════════════════

def coarse_acquire(
    blocks: list[np.ndarray],
    f_local_stack: np.ndarray,
    fs: float,
    center_hz: float,
    search_range_hz: float,
    step_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Dò thô: coherent 1 chu kỳ mã, non-coherent qua mọi chu kỳ của mọi khối.

    Lưới tần dùng chung cho mọi TX (1 lần mix + FFT / chu kỳ) nhưng chọn ft
    tốt nhất RIÊNG cho từng TX theo z-score. Trả về (ft_per_tx, z_per_tx).
    """
    num_tr, pc = f_local_stack.shape
    step_hz = step_hz if step_hz > 0 else fs / (2.0 * pc)
    n_steps = max(0, int(round(search_range_hz / step_hz)))
    best_ft = np.full(num_tr, center_hz, dtype=float)
    best_z = np.full(num_tr, -np.inf, dtype=float)
    for k in range(-n_steps, n_steps + 1):
        ft = center_hz + k * step_hz
        power = np.zeros((num_tr, pc), dtype=np.float64)
        for b in blocks:
            kp = b.size // pc
            e_k, e_m = _period_phasors(ft, fs, pc, kp)
            x = b[: kp * pc].reshape(kp, pc) * e_m[np.newaxis, :] * e_k[:, np.newaxis]
            f_y_conj = np.conj(np.fft.fft(x, axis=1))  # (K, Pc)
            c = np.fft.ifft(f_local_stack[:, np.newaxis, :] * f_y_conj[np.newaxis, :, :], axis=2)
            power += (c.real ** 2 + c.imag ** 2).sum(axis=1)
        _, _, _, z, _ = power_to_metrics(power)
        better = z > best_z
        best_z[better] = z[better]
        best_ft[better] = ft
    return best_ft, best_z


def fine_acquire(
    blocks: list[np.ndarray],
    f_local_stack: np.ndarray,
    fs: float,
    ft_per_tx: np.ndarray,
    half_width_hz: float,
    step_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Dò tinh quanh ft_per_tx với coherent đủ cả khối (T_coh), bước step_hz
    (nên = 1/(2·T_coh)). Non-coherent qua các khối dò. Trả về (ft, z)."""
    num_tr, _pc = f_local_stack.shape
    n_steps = max(0, int(np.ceil(half_width_hz / step_hz))) if step_hz > 0 else 0
    best_ft = np.asarray(ft_per_tx, dtype=float).copy()
    best_z = np.full(num_tr, -np.inf, dtype=float)
    for k in range(-n_steps, n_steps + 1):
        ft_try = np.asarray(ft_per_tx, dtype=float) + k * step_hz
        power = None
        for b in blocks:
            c = correlate_folded(b, f_local_stack, ft_try, fs)
            p = c.real ** 2 + c.imag ** 2
            power = p if power is None else power + p
        _, _, _, z, _ = power_to_metrics(power)
        better = z > best_z
        best_z[better] = z[better]
        best_ft[better] = ft_try[better]
    return best_ft, best_z


# ══════════════════════════════════════════════════════════════════════════════
# FLL: ước lượng tần dư từ pha đỉnh tương quan
# ══════════════════════════════════════════════════════════════════════════════

def estimate_freq_residual(
    block: np.ndarray,
    code_stack: np.ndarray,  # (num_tr, Pc) — mã cục bộ miền thời gian (±1)
    ft_per_tx: np.ndarray,
    taus: np.ndarray,
    fs: float,
    seg_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tần dư (Hz) từng TX sau khi đã bù ft_per_tx, và độ tin cậy |Σ|/Σ|·| ∈ [0,1].

    Chia khối thành các đoạn seg_len mẫu (seg_len phải là ước của Pc), mỗi
    đoạn tính 1 giá trị tương quan phức tại đúng tau: z_s = Σ x[n] · code[(n+tau) % Pc]. Lệch pha giữa 2 đoạn
    liên tiếp = 2π·f_dư·seg_len/fs. Dải bắt được ±fs/(2·seg_len)
    (vd ±100 Hz với đoạn 5 ms) — khớp với sai số còn lại sau dò thô/tinh.

    Muốn đưa tần dư về 0 thì: ft_mới = ft - f_dư.
    """
    num_tr, pc = code_stack.shape
    if seg_len <= 0 or pc % seg_len:
        raise ValueError("seg_len phải là ước của chu kỳ mã Pc")
    k = block.size // pc
    s_per = pc // seg_len
    f_res = np.zeros(num_tr, dtype=float)
    quality = np.zeros(num_tr, dtype=float)
    if k * s_per < 2:
        return f_res, quality
    x = block[: k * pc].reshape(k, pc)
    m_idx = np.arange(pc)
    for i in range(num_tr):
        # Pha mẫu (k, m) = e_k[k]·e_m[m]: nhân e_m và mã đã dịch tau trên 1 chu
        # kỳ, cộng theo đoạn, rồi mới nhân e_k của từng chu kỳ.
        e_k, e_m = _period_phasors(float(ft_per_tx[i]), fs, pc, k)
        ref = code_stack[i][(m_idx + int(taus[i])) % pc] * e_m
        z = ((x * ref[np.newaxis, :]).reshape(k, s_per, seg_len).sum(axis=2) * e_k[:, np.newaxis]).ravel()
        d = z[1:] * np.conj(z[:-1])
        s = d.sum()
        denom = np.abs(d).sum()
        f_res[i] = float(np.angle(s)) / (2 * np.pi * seg_len / fs)
        quality[i] = float(np.abs(s) / denom) if denom > 0 else 0.0
    return f_res, quality


def wrap_tau_diff(diff: np.ndarray | float, pc: int) -> np.ndarray | float:
    """Đưa hiệu tau (mẫu) về [-Pc/2, Pc/2) — tránh nhảy ±Pc khi 1 TX vừa vượt
    qua biên chu kỳ mã còn TX kia chưa."""
    return (np.asarray(diff) + pc / 2.0) % pc - pc / 2.0
