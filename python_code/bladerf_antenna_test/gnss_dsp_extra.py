"""
gnss_dsp_extra.py
==================
Các hàm DSP bổ sung cho web_newton_server_dsp_*.py — KHÔNG phụ thuộc
Flask/BladeRF nên có thể unit-test độc lập bằng dữ liệu mô phỏng.

Học từ 2 dự án GNSS SDR tham khảo có sẵn trong máy (không thuộc
bladerf_antenna_test, chỉ dùng làm tài liệu tham khảo kỹ thuật):

  - GPS-SDR-Receiver (Python)
    gnss_new/GPS-SDR-Receiver/GPS-SDR-Receiver/src/gpslib.py
  - GNSS-SDR (C++, chuẩn công nghiệp — dùng để lấy giá trị tham số điển hình)
    gnss_new/gnss-sdr/conf/RealTime_input/gnss-sdr_GPS_L1_bladeRF.conf

3 TÍNH NĂNG trong file này:

  1) fit_subsample_tau()   — Nội suy dưới-mẫu quanh đỉnh tương quan (tam giác
     + parabol, lấy trung bình 2 fit). Đỉnh tương quan trước đây chỉ lấy
     argmax (số nguyên mẫu) — ở fs=2 MHz, lệch 1 mẫu ≈ 150 m sai số khoảng
     cách. Hàm này giảm sai số đó xuống dưới mét mà không cần tăng fs.
     Tham khảo: gpslib.py::fitCodePhase().

  2) compute_peak_zscore() — Đánh giá 1 đỉnh tương quan có ý nghĩa thống kê
     hay chỉ là nhiễu/sidelobe, bằng z-score = (peak - mean) / std tính trên
     TOÀN BỘ profile tương quan của chính TX đó (không cần biết nền nhiễu
     tuyệt đối / không cần calibrate ngưỡng dB tay). Dùng để LOẠI đỉnh giả
     trước khi đưa vào Newton positioning — quan trọng khi 1 TX bị che
     khuất, tắt, hoặc (ở bản burst) đang ở khoảng lặng giữa 2 burst.
     Tham khảo: gpslib.py::findCodePhase() (ngưỡng mặc định CORR_MIN=8).

  3) acquire_doppler()     — Dò Doppler/lệch tần tự động: quét 1 dải tần
     quanh 1 tần số trung tâm, với mỗi ứng viên demod + tương quan TẤT CẢ TX
     rồi cộng z-score lại làm điểm số, chọn tần cho điểm cao nhất. Thay vì
     phải tự đoán đúng --ft bằng tay. Tham khảo: gpslib.py::sweepFrequency()
     / getCorrMax() / demodDoppler(). Dải/bước quét mặc định ở nơi gọi hàm
     này lấy cảm hứng từ tham số acquisition PCPS điển hình trong gnss-sdr
     (doppler_max=10000 Hz, doppler_step=500 Hz) nhưng thu hẹp lại (vài kHz,
     bước vài chục Hz) vì bài toán antenna test giả định lệch tần nhỏ
     (lệch LO giữa TX/RX), không phải Doppler vệ tinh chuyển động thật.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

# Chữ ký của correlate_multi() trong web_newton_server_dsp_*.py — truyền vào
# làm tham số để acquire_doppler() không phải import ngược module đó.
CorrelateFn = Callable[
    [np.ndarray, np.ndarray, float, float, int, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


def compute_peak_zscore(mag: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """z-score của đỉnh tương quan so với nền của chính profile đó.

    mag   : (num_tr, nfft) — toàn bộ profile |corr| từng TX (mag[i] = 1 TX).
    peaks : (num_tr,)      — giá trị đỉnh mag[i, taus[i]] từng TX.

    Trả về mảng (num_tr,) z-score. So sánh với 1 ngưỡng (vd 8.0) để quyết
    định đỉnh có "thật" hay không, không cần biết nền nhiễu tuyệt đối.
    """
    mean = mag.mean(axis=1)
    std = mag.std(axis=1)
    std = np.where(std > 1e-9, std, 1e-9)  # tránh chia 0 khi profile phẳng tuyệt đối
    return (peaks - mean) / std


def fit_subsample_tau(mag_row: np.ndarray, tau_int: int) -> float:
    """Nội suy dưới-mẫu quanh đỉnh nguyên tau_int, trả về vị trí thực (float).

    Fit 3 điểm [tau-1, tau, tau+1] quanh đỉnh bằng cả tam giác cân và parabol,
    lấy trung bình 2 kết quả (thực nghiệm cho sai số thấp hơn dùng riêng 1
    loại fit). Chỉ số lấy vòng quanh (wrap-around) vì profile tương quan là
    tuần hoàn theo chu kỳ mã C/A.

    mag_row : (nfft,) — profile |corr| của 1 TX.
    tau_int : đỉnh nguyên (từ np.argmax(mag_row)).
    """
    n = mag_row.size
    ma = tau_int - 1 if tau_int > 0 else n - 1
    mb = tau_int + 1 if tau_int < n - 1 else 0
    ya = float(mag_row[ma])
    ym = float(mag_row[tau_int])
    yb = float(mag_row[mb])

    # Fit tam giác cân quanh đỉnh, phạm vi [-0.5, +0.5]
    denom_tri = (ym - yb) if ya > yb else (ym - ya)
    tri = 0.5 * (yb - ya) / denom_tri if abs(denom_tri) > 1e-9 else 0.0

    # Fit parabol quanh đỉnh, phạm vi [-0.5, +0.5]
    denom_par = 2.0 * ym - yb - ya
    par = 0.5 * (yb - ya) / denom_par if abs(denom_par) > 1e-9 else 0.0

    return tau_int + 0.5 * (tri + par)


def acquire_doppler(
    correlate_fn: CorrelateFn,
    iq: np.ndarray,
    f_locals_stack: np.ndarray,
    fs: float,
    nfft: int,
    iq_padded: np.ndarray,
    n_arange: np.ndarray,
    center_hz: float,
    search_range_hz: float,
    search_step_hz: float,
) -> tuple[float, float]:
    """Quét Doppler/lệch tần quanh center_hz, trả về (ft tốt nhất, tổng z-score).

    Với mỗi ft ứng viên trong [center_hz - search_range_hz, center_hz +
    search_range_hz] (bước search_step_hz), demod + tương quan TẤT CẢ TX
    trong 1 lượt (correlate_fn = correlate_multi có sẵn, đã vector hoá theo
    TX), cộng z-score của từng TX lại làm điểm số — ft có tổng z-score cao
    nhất được chọn. Quét hết dải (không early-stop kiểu sweepFrequency() gốc)
    vì correlate_fn đã rẻ sẵn nhờ vector hoá.
    """
    if search_step_hz <= 0:
        search_step_hz = 50.0
    n_steps = max(0, int(round(search_range_hz / search_step_hz)))

    best_ft = center_hz
    best_score = float("-inf")
    for k in range(-n_steps, n_steps + 1):
        ft_try = center_hz + k * search_step_hz
        mag, _taus, peaks = correlate_fn(iq, f_locals_stack, ft_try, fs, nfft, iq_padded, n_arange)
        score = float(np.sum(compute_peak_zscore(mag, peaks)))
        if score > best_score:
            best_score = score
            best_ft = ft_try
    return best_ft, best_score
