"""
web_newton_server_dsp_11_09_2026.py
====================================
Bản mở rộng DSP của web_newton_server_24_08_2026.py — giữ nguyên TOÀN BỘ web
UI / API / luồng calibration Delta_m / mode ghi tín hiệu thu của bản đó.
Các hàm DSP mới nằm ở gnss_dsp_extra.py (không phụ thuộc Flask/BladeRF, tự
test độc lập được), học từ 2 dự án GNSS SDR tham khảo có sẵn trong máy:

  - GPS-SDR-Receiver (Python) — gnss_new/GPS-SDR-Receiver/GPS-SDR-Receiver/src/gpslib.py
  - GNSS-SDR (C++)            — gnss_new/gnss-sdr (tham số acquisition PCPS điển hình)

3 TÍNH NĂNG MỚI SO VỚI BẢN `_24_08_2026`:

  1) NỘI SUY DƯỚI-MẪU (sub-sample code phase)
     Đỉnh tương quan trước đây chỉ lấy argmax (số nguyên mẫu) — ở fs=2 MHz,
     lệch 1 mẫu ≈ 150 m sai số khoảng cách, ảnh hưởng trực tiếp độ chính xác
     Newton positioning. Nay fit tam giác + parabol quanh đỉnh
     (gnss_dsp_extra.fit_subsample_tau) để lấy vị trí đỉnh dưới-mẫu, dùng
     TRỰC TIẾP trong pseudorange thay cho tau nguyên.
     Trường mới trong /api/status: corr[i].tau_frac.

  2) LOẠI ĐỈNH TƯƠNG QUAN GIẢ (peak validity / z-score)
     Mỗi đỉnh được chấm điểm z-score = (peak - mean)/std trên toàn profile
     tương quan của chính TX đó (gnss_dsp_extra.compute_peak_zscore). Newton
     positioning CHỈ chạy khi CẢ 3 TX đều có z-score >= --peak_zscore_min
     (mặc định 8.0) — tránh định vị trên đỉnh nhiễu khi 1 TX bị che khuất,
     tắt, hoặc (ở kịch bản near/far) tín hiệu quá yếu.
     Trường mới: corr[i].zscore, corr[i].valid.

  3) DÒ DOPPLER TỰ ĐỘNG (auto Doppler acquisition)
     Thay vì phải tự đoán đúng --ft bằng tay, server quét 1 dải tần quanh
     --ft ngay khi khởi động (gnss_dsp_extra.acquire_doppler), chọn tần cho
     tổng z-score cao nhất trên cả 3 TX. Nếu định vị "thiếu TX hợp lệ" liên
     tục --reacquire_bad_chunks chunk, tự động dò lại (bù trôi tần theo thời
     gian mà không cần vòng PLL bám liên tục). Bật/tắt bằng --auto_doppler
     on/off; điều khiển lúc chạy qua POST /api/doppler
     {"action":"reacquire"} hoặc {"action":"set","auto":false,"ft_hz":123.0}.
     Trường mới trong /api/status: doppler.{auto, ft_hz, acquired, last_score,
     search_range_hz, search_step_hz}.

THAM SỐ DÒNG LỆNH MỚI (tham số cũ giữ nguyên — xem web_newton_server_24_08_2026.py):
  --auto_doppler on|off       Bật/tắt dò Doppler tự động. Mặc định on.
  --doppler_search_hz         Nửa bề rộng dải quét quanh --ft (Hz). Mặc định 2000.0.
  --doppler_search_step_hz    Bước quét Doppler (Hz). Mặc định 50.0.
  --peak_zscore_min           Ngưỡng z-score hợp lệ (loại đỉnh giả). Mặc định 8.0.
  --reacquire_bad_chunks      Số chunk liên tiếp thiếu TX hợp lệ trước khi tự dò lại Doppler. Mặc định 100.

TƯƠNG THÍCH NGƯỢC: mọi field/API cũ giữ nguyên hành vi; nếu --auto_doppler
off và không TX nào bị loại bởi z-score (--peak_zscore_min <= 0 sẽ luôn hợp
lệ), hành vi giống hệt bản _24_08_2026. Template calibration.html /
positioning.html cũ bỏ qua các khoá JSON mới, không ảnh hưởng gì (cùng cách
bản `_burst` đã làm — xem README.md).

Ví dụ chạy:
    cd python_code/bladerf_antenna_test
    conda activate gnss_env
    python web_newton_server_dsp_11_09_2026.py \
        --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed --freq_hz 433e6 \
        --tx_prn_ranges 11:15,16:20,26:30 \
        --doppler_search_hz 1000 --doppler_search_step_hz 25 \
        --peak_zscore_min 8
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gnss_utils import calcDistance, generateCAcode  # noqa: E402

from gnss_dsp_extra import acquire_doppler, compute_peak_zscore, fit_subsample_tau  # noqa: E402

try:
    from bladerf import _bladerf  # type: ignore

    HAS_BLADERF = True
except Exception:
    HAS_BLADERF = False

SPEED_OF_LIGHT = 299792458.0


def parse_prn_ranges(specs: list[str]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for spec in specs:
        if ":" in spec:
            a, b = spec.split(":", 1)
            out.append((int(a), int(b)))
        else:
            prn = int(spec)
            out.append((prn, prn))
    return out


def make_local_fft_ref(prn_start: int, prn_end: int, fs: float, rc: float, nfft: int) -> np.ndarray:
    total_chips = (prn_end - prn_start + 1) * 1023
    cacodes = np.concatenate([generateCAcode(i) for i in range(prn_start, prn_end + 1)])
    n_local = np.arange(nfft)
    idx = np.floor(n_local / fs * rc).astype(int) % total_chips
    return np.fft.fft(cacodes[idx].astype(np.complex64))


def sc16q11_to_complex64(buf: np.ndarray) -> np.ndarray:
    i = buf[0::2].astype(np.float32)
    q = buf[1::2].astype(np.float32)
    return (i + 1j * q).astype(np.complex64)


def int16_iq_file_to_complex64(raw: np.ndarray) -> np.ndarray:
    i = raw[0::2].astype(np.float32)
    q = raw[1::2].astype(np.float32)
    return (i + 1j * q).astype(np.complex64)


def latlon_to_xy(ref_lat: float, ref_lon: float, lat: float, lon: float) -> tuple[float, float]:
    r_earth = 6371000.0
    x = np.radians(lon - ref_lon) * np.cos(np.radians((lat + ref_lat) / 2.0)) * r_earth
    y = np.radians(lat - ref_lat) * r_earth
    return float(x), float(y)


class Recorder:
    """Ghi luồng IQ thu được ra file để phát lại sau bằng --file.

    complex64 : mảng np.complex64 thô        -> đọc lại với --input_fmt complex64
    sc16      : int16 I/Q xen kẽ, thang ±2047 -> đọc lại với --input_fmt sc16

    Chỉ processing_loop ghi file; Recorder có lock riêng để /api/record có thể
    stop an toàn từ thread Flask.
    """

    def __init__(self, path: str, fmt: str = "complex64", max_samples: int = 0, bursts_only: bool = False):
        self.path = path
        self.fmt = fmt if fmt in ("complex64", "sc16") else "complex64"
        self.max_samples = int(max_samples)  # 0 = không giới hạn
        self.bursts_only = bool(bursts_only)  # chỉ có tác dụng ở bản burst
        self.lock = threading.Lock()
        self.enabled = bool(path)
        self._f = None
        self._n = 0
        self._since_flush = 0
        self._done = False

    def open(self) -> None:
        if self.enabled and self._f is None and not self._done:
            self._f = open(self.path, "wb")

    def write(self, iq: np.ndarray, in_burst: bool = True) -> None:
        if not self.enabled or self._done or self._f is None:
            return
        if self.bursts_only and not in_burst:
            return
        with self.lock:
            if self._done or self._f is None:
                return
            data = iq
            if self.max_samples:
                room = self.max_samples - self._n
                if room <= 0:
                    self._finish()
                    return
                if data.size > room:
                    data = data[:room]
            if self.fmt == "sc16":
                out = np.empty(data.size * 2, dtype=np.int16)
                out[0::2] = np.clip(np.round(data.real), -2047, 2047).astype(np.int16)
                out[1::2] = np.clip(np.round(data.imag), -2047, 2047).astype(np.int16)
                out.tofile(self._f)
            else:
                data.astype(np.complex64, copy=False).tofile(self._f)
            self._n += int(data.size)
            self._since_flush += 1
            if self._since_flush >= 16:  # chốt xuống đĩa định kỳ (~80ms ở chunk 5ms)
                self._f.flush()
                self._since_flush = 0
            if self.max_samples and self._n >= self.max_samples:
                self._finish()

    def _finish(self) -> None:
        if self._f is not None:
            try:
                self._f.flush()
                self._f.close()
            finally:
                self._f = None
        self._done = True

    def close(self) -> None:
        with self.lock:
            self._finish()

    def stats(self, fs: float) -> dict:
        return {
            "enabled": bool(self.enabled),
            "path": self.path,
            "fmt": self.fmt,
            "bursts_only": bool(self.bursts_only),
            "samples": int(self._n),
            "seconds": float(self._n / fs) if fs else 0.0,
            "done": bool(self._done),
        }


def correlate_multi(
    iq: np.ndarray,
    f_locals_stack: np.ndarray,  # shape (num_tr, nfft), complex, FFT của mã cục bộ từng TX
    ft: float,
    fs: float,
    nfft: int,
    iq_padded: np.ndarray,
    n_arange: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tương quan chunk IQ với mã cục bộ của TẤT CẢ TX trong 1 lượt.

    fft(iq) chỉ tính 1 lần (giống nhau cho mọi TX vì iq/ft chung), sau đó
    batch-ifft theo trục TX để lấy toàn bộ profile tương quan cùng lúc.

    Cũng được acquire_doppler() (gnss_dsp_extra.py) gọi lại nhiều lần với các
    ft ứng viên khác nhau trong lúc dò Doppler — giữ nguyên chữ ký hàm.
    """
    if ft != 0.0:
        iq_shifted = iq * np.exp(1j * 2 * np.pi * ft * n_arange / fs)
    else:
        iq_shifted = iq
    iq_padded.fill(0)
    iq_padded[: iq.size] = iq_shifted.astype(np.complex64, copy=False)
    f_iq_conj = np.conj(np.fft.fft(iq_padded))
    mag = np.abs(np.fft.ifft(f_locals_stack * f_iq_conj[np.newaxis, :], axis=1))
    taus = np.argmax(mag, axis=1)
    peaks = mag[np.arange(mag.shape[0]), taus]
    return mag, taus, peaks


def newton_position(tx_xy: np.ndarray, obs: np.ndarray, pos0: np.ndarray | None = None, num_iterations: int = 10) -> np.ndarray:
    pos = np.zeros(3) if pos0 is None else pos0.astype(float).copy()
    n = tx_xy.shape[0]
    for _ in range(num_iterations):
        dx = tx_xy[:, 0] - pos[0]
        dy = tx_xy[:, 1] - pos[1]
        geom = np.hypot(dx, dy)
        f_vec = obs - geom - pos[2]
        denom = np.where(obs != 0, obs, 1.0)
        j_mat = np.empty((n, 3), dtype=float)
        j_mat[:, 0] = -dx / denom
        j_mat[:, 1] = -dy / denom
        j_mat[:, 2] = 1.0
        if n == 3:
            delta = np.linalg.solve(j_mat, f_vec)
        else:
            delta, _, _, _ = np.linalg.lstsq(j_mat, f_vec, rcond=None)
        pos = pos + delta
    return pos


class BladeRFReceiver:
    def __init__(self, freq_hz: float, fs: float, bw: float, rx_gain: int, chunk_samples: int, serial: str = ""):
        import queue

        self._q = queue.Queue(maxsize=100)
        self._stop_event = threading.Event()
        self._freq = freq_hz
        self._fs = fs
        self._bw = bw
        self._gain = rx_gain
        self._chunk = chunk_samples
        self._serial = serial
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5)

    def get_chunk(self, timeout: float = 1.0) -> np.ndarray | None:
        import queue

        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def _run(self) -> None:
        if not HAS_BLADERF:
            return
        try:
            dev_id = f"*:serial={self._serial}" if self._serial else ""
            b = _bladerf.BladeRF(dev_id) if dev_id else _bladerf.BladeRF()
        except Exception:
            return

        ch = _bladerf.CHANNEL_RX(0)
        b.set_sample_rate(ch, self._fs)
        b.set_frequency(ch, self._freq)
        b.set_bandwidth(ch, self._bw)
        b.set_gain(ch, self._gain)

        b.sync_config(
            layout=_bladerf.ChannelLayout.RX_X1,
            fmt=_bladerf.Format.SC16_Q11,
            num_buffers=16,
            buffer_size=8192,
            num_transfers=8,
            stream_timeout=3500,
        )
        b.enable_module(ch, True)

        buf = np.zeros(self._chunk * 2, dtype=np.int16)
        try:
            while not self._stop_event.is_set():
                b.sync_rx(buf, self._chunk)
                chunk = sc16q11_to_complex64(buf)
                if not self._q.full():
                    self._q.put(chunk.copy())
        finally:
            b.enable_module(ch, False)
            b.close()


def build_default_coords() -> dict[str, float]:
    return {
        "TX1_lat": 20.9896100,
        "TX1_lon": 105.7110745,
        "TX2_lat": 20.9924397,
        "TX2_lon": 105.7106347,
        "TX3_lat": 20.9905000,
        "TX3_lon": 105.7125000,
        "RX_lat": 20.9911114,
        "RX_lon": 105.7107914,
    }


@dataclass
class PairCalib:
    tx_a: int                          # Chỉ số TX mốc trong cặp (thường 0 = TX1)
    tx_b: int                          # Chỉ số TX còn lại (1=TX2 hoặc 2=TX3)
    dist_rx_tx_a: float = 0.0          # Khoảng cách thật RX→TXa (m), nhập lúc hiệu chuẩn
    dist_rx_tx_b: float = 0.0          # Khoảng cách thật RX→TXb (m)
    dist_tx_tx: float = 0.0            # Khoảng cách giữa 2 TX (m), tham chiếu hình học
    t0_samples: float | None = None    # T0 = (d_a - d_b)/c * fs — chênh lệch mẫu do hình học
    tau_diff: int | None = None        # τ_a - τ_b đo từ tương quan (samples)
    delta_t_fixed: float | None = None # (τ_a - τ_b) - T0 — bias thời gian còn lại (samples)
    delta_m: float | None = None       # delta_t_fixed đổi ra mét: bias đồng bộ giữa TXa và TXb


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()  # Khoá chia sẻ state giữa thread xử lý RF và Flask
        self.mode = "calibration"  # "calibration" | "positioning" — bước hiện tại của web UI

        # --- Tham số tín hiệu / xử lý ---
        self.fs = 2e6              # Sample rate (Hz)
        self.rc = 1.023e6          # Chip rate C/A (Hz)
        self.ft = 0.0              # Offset Doppler baseband khi tương quan (Hz) — cũng là tâm dò Doppler
        self.nchunk = 10_000       # Số mẫu IQ mỗi khung xử lý
        self.nfft = 20_000         # Độ dài FFT (lũy thừa 2 gần nhất >= 2 * nchunk)
        self.newton_iters = 10     # Số vòng lặp Newton
        self.num_tr = 3            # Số trạm phát (TX)

        # --- Mã tham chiếu ---
        self.prn_ranges: list[tuple[int, int]] = [(1, 1), (2, 2), (3, 3)]  # (prn_start, prn_end) từng TX
        self.f_locals: list[np.ndarray] = []  # FFT mã cục bộ đã resample, 1 mảng / TX
        self.f_locals_stack: np.ndarray = np.zeros((self.num_tr, self.nfft), dtype=np.complex64)  # stack để batch-ifft

        # --- Hình học ---
        self.coords = build_default_coords()  # Lat/lon TX1..TX3 và RX (dict)
        self.tx_xy = np.zeros((self.num_tr, 2), dtype=float)  # Toạ độ TX local (m), gốc TX1
        self.rx_hint = (0.0, 0.0)  # Toạ độ RX thật local (m) — khởi tạo Newton + tính sai số
        self.true_dist = np.zeros(self.num_tr, dtype=float)  # Khoảng cách Haversine RX→từng TX (m)

        # --- Kết quả tương quan realtime ---
        self.corr_profiles: list[np.ndarray] = [np.zeros(self.nfft, dtype=np.float32) for _ in range(self.num_tr)]  # Đường |corr| từng TX
        self.taus = np.zeros(self.num_tr, dtype=int)   # Chỉ số đỉnh tương quan τ nguyên (samples) từng TX
        self.peaks = np.zeros(self.num_tr, dtype=float)  # Biên độ đỉnh tương quan từng TX

        # --- [MỚI] Nội suy dưới-mẫu + loại đỉnh giả (xem gnss_dsp_extra.py) ---
        self.tau_frac = np.zeros(self.num_tr, dtype=float)  # τ dưới-mẫu (samples, float) — dùng cho pseudorange
        self.zscores = np.zeros(self.num_tr, dtype=float)   # z-score đỉnh từng TX
        self.peak_zscore_min = 8.0                          # Ngưỡng z-score hợp lệ (loại đỉnh giả)

        # --- [MỚI] Dò Doppler tự động (xem gnss_dsp_extra.py) ---
        self.doppler_auto = True                 # Bật/tắt qua --auto_doppler hoặc POST /api/doppler
        self.doppler_search_range_hz = 2000.0     # Nửa bề rộng dải quét quanh self.ft
        self.doppler_search_step_hz = 50.0        # Bước quét
        self.doppler_acquired = False             # True sau lần dò đầu tiên thành công
        self.doppler_last_score = None            # Tổng z-score của lần dò gần nhất
        self.doppler_reacquire_request = False    # processing_loop tự đặt True khi mất khoá kéo dài

        # --- Hiệu chuẩn đồng bộ ---
        # 2 cặp: TX1 so với TX2 / TX3
        self.pairs = [PairCalib(0, 1), PairCalib(0, 2)]
        self.delta_m_locked = False  # True sau khi POST /api/calibration/lock thành công
        # Bias (m) cộng vào pseudorange: TX1=0, TX2/TX3 = Δ_m(TX1−TXi)
        self.delta_m_by_tx = np.zeros(self.num_tr, dtype=float)

        # Kết quả Newton gần nhất: pos (x,y,b), pseudorange, err_norm, ...
        self.newton_out: dict | None = None

        # Cache JSON dựng sẵn trong processing_loop cho /api/status (tránh tính lại mỗi GET)
        self.status_cache: dict | None = None

        # Ghi tín hiệu thu (mode lưu). None = không ghi. Đổi qua --record_file hoặc /api/record.
        self.recorder: Recorder | None = None

    def recalc_geometry(self) -> None:
        tx_latlons = [
            (self.coords["TX1_lat"], self.coords["TX1_lon"]),
            (self.coords["TX2_lat"], self.coords["TX2_lon"]),
            (self.coords["TX3_lat"], self.coords["TX3_lon"]),
        ]
        rx_lat, rx_lon = self.coords["RX_lat"], self.coords["RX_lon"]
        ref_lat, ref_lon = tx_latlons[0]
        tx_xy = []
        true_dist = []
        for lat, lon in tx_latlons:
            tx_xy.append(latlon_to_xy(ref_lat, ref_lon, lat, lon))
            true_dist.append(calcDistance(lat, lon, rx_lat, rx_lon))
        self.tx_xy = np.array(tx_xy, dtype=float)
        self.rx_hint = latlon_to_xy(ref_lat, ref_lon, rx_lat, rx_lon)
        self.true_dist = np.array(true_dist, dtype=float)


def downsample_profile(y: np.ndarray, max_points: int = 1200) -> tuple[list[int], list[float]]:
    n = int(y.size)
    if n <= max_points:
        return list(range(n)), y.astype(float).tolist()
    step = max(1, n // max_points)
    idx = np.arange(0, n, step, dtype=int)
    return idx.tolist(), y[idx].astype(float).tolist()


def compute_t0_samples(pair: PairCalib, fs: float) -> float:
    # T0 (samples) = (T_a - T_b)/c * fs, với T_a/T_b là khoảng cách RX→TXa/TXb (m)
    return (pair.dist_rx_tx_a - pair.dist_rx_tx_b) / SPEED_OF_LIGHT * fs


def build_status_dict(state: AppState) -> dict:
    """Dựng payload /api/status. Gọi trong lúc đang giữ state.lock."""
    corr = []
    have_extra = state.tau_frac.size == state.num_tr and state.zscores.size == state.num_tr
    for i in range(state.num_tr):
        x, y = downsample_profile(state.corr_profiles[i])
        ps, pe = state.prn_ranges[i]
        label = f"TX{i+1} PRN {ps}" + (f"–{pe}" if pe != ps else "")
        z = float(state.zscores[i]) if have_extra else 0.0
        corr.append(
            {
                "label": label,
                "x": x,
                "y": y,
                "tau": int(state.taus[i]),
                "tau_frac": float(state.tau_frac[i]) if have_extra else float(state.taus[i]),
                "peak": float(state.peaks[i]),
                "zscore": z,
                "valid": bool(z >= state.peak_zscore_min),
            }
        )

    pairs_out = [
        {
            "tx_a": p.tx_a,
            "tx_b": p.tx_b,
            "tau_diff": p.tau_diff,
            "t0_samples": p.t0_samples,
            "delta_t_fixed": p.delta_t_fixed,
            "delta_m": p.delta_m,
        }
        for p in state.pairs
    ]

    return {
        "mode": state.mode,
        "delta_m_locked": state.delta_m_locked,
        "pairs": pairs_out,
        "corr": corr,
        "coords": {k: float(v) for k, v in state.coords.items()},
        "tx_xy": state.tx_xy.tolist(),
        "rx_hint": [float(state.rx_hint[0]), float(state.rx_hint[1])],
        "newton": state.newton_out,
        "record": state.recorder.stats(state.fs) if state.recorder is not None else {"enabled": False},
        "doppler": {
            "auto": bool(state.doppler_auto),
            "ft_hz": float(state.ft),
            "acquired": bool(state.doppler_acquired),
            "last_score": state.doppler_last_score,
            "search_range_hz": float(state.doppler_search_range_hz),
            "search_step_hz": float(state.doppler_search_step_hz),
        },
    }


def build_app(state: AppState, args: argparse.Namespace) -> Flask:
    app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), "templates"))

    @app.get("/")
    def calibration_page():
        return render_template("calibration.html")

    @app.get("/positioning")
    def positioning_page():
        return render_template("positioning.html")

    @app.post("/api/calibration/distances")
    def set_distances():
        body = request.get_json(force=True, silent=True) or {}
        pairs = body.get("pairs", [])
        with state.lock:
            for p_in in pairs:
                a = int(p_in.get("tx_a", -1))
                b = int(p_in.get("tx_b", -1))
                for p in state.pairs:
                    if p.tx_a == a and p.tx_b == b:
                        p.dist_rx_tx_a = float(p_in.get("dist_rx_tx_a", p.dist_rx_tx_a))
                        p.dist_rx_tx_b = float(p_in.get("dist_rx_tx_b", p.dist_rx_tx_b))
                        p.dist_tx_tx = float(p_in.get("dist_tx_tx", p.dist_tx_tx))
                        p.t0_samples = compute_t0_samples(p, state.fs)
        return jsonify({"ok": True})

    @app.post("/api/calibration/lock")
    def lock_delta_m():
        with state.lock:
            if state.taus.size != state.num_tr:
                return jsonify({"locked": False})
            for p in state.pairs:
                p.t0_samples = compute_t0_samples(p, state.fs)
                p.tau_diff = int(state.taus[p.tx_a] - state.taus[p.tx_b])
                # ΔT_fixed (samples) = (tau_a - tau_b) - T0
                p.delta_t_fixed = float(p.tau_diff) - float(p.t0_samples)
                p.delta_m = p.delta_t_fixed / state.fs * SPEED_OF_LIGHT

            # Bù vào pseudorange theo mốc TX1: P_b_corr = P_b + Delta_m(TX1-TXb)
            state.delta_m_by_tx[:] = 0.0
            for p in state.pairs:
                if p.delta_m is not None:
                    state.delta_m_by_tx[p.tx_b] = float(p.delta_m)
            state.delta_m_locked = True
            return jsonify({"locked": True, "delta_m_by_tx": state.delta_m_by_tx.tolist()})

    @app.post("/api/next")
    def next_step():
        with state.lock:
            if not state.delta_m_locked:
                return jsonify({"ok": False, "error": "delta_m_not_locked"})
            state.mode = "positioning"
        return jsonify({"ok": True})

    @app.post("/api/geometry")
    def set_geometry():
        body = request.get_json(force=True, silent=True) or {}
        coords = body.get("coords", {})
        with state.lock:
            for k, v in coords.items():
                if k in state.coords:
                    state.coords[k] = float(v)
            state.recalc_geometry()
        return jsonify({"ok": True})

    @app.get("/api/status")
    def status():
        # Đọc cache đã dựng sẵn trong processing_loop — giữ lock tối thiểu.
        with state.lock:
            cache = state.status_cache
            if cache is None:
                cache = build_status_dict(state)
        return jsonify(cache)

    @app.post("/api/record")
    def record_ctl():
        """Bật/tắt ghi tín hiệu thu lúc đang chạy.

        body: {"action": "start"|"stop"|"status",
               "path": "...", "fmt": "complex64"|"sc16",
               "seconds": <giới hạn thời lượng, 0=không giới hạn>,
               "bursts_only": <bool, chỉ bản burst>}
        """
        body = request.get_json(force=True, silent=True) or {}
        action = str(body.get("action", "status")).lower()
        with state.lock:
            rec = state.recorder
        if action == "start":
            path = str(body.get("path") or (rec.path if rec else "") or "rx_capture.c64")
            fmt = str(body.get("fmt", rec.fmt if rec else "complex64"))
            seconds = float(body.get("seconds", 0) or 0)
            bursts_only = bool(body.get("bursts_only", rec.bursts_only if rec else False))
            max_samples = int(seconds * state.fs) if seconds > 0 else 0
            new_rec = Recorder(path, fmt=fmt, max_samples=max_samples, bursts_only=bursts_only)
            new_rec.open()
            with state.lock:
                old = state.recorder
                state.recorder = new_rec
            if old is not None and old is not new_rec:
                old.close()
            return jsonify({"ok": True, "record": new_rec.stats(state.fs)})
        if action == "stop":
            if rec is not None:
                rec.close()
            return jsonify({"ok": True, "record": rec.stats(state.fs) if rec else {"enabled": False}})
        return jsonify({"record": rec.stats(state.fs) if rec else {"enabled": False}})

    @app.post("/api/doppler")
    def doppler_ctl():
        """[MỚI] Điều khiển dò Doppler tự động lúc đang chạy.

        body: {"action": "status"|"reacquire"|"set",
               "auto": <bool, chỉ action="set">,
               "ft_hz": <float, chỉ action="set" — đặt tay tần trung tâm>}

        "reacquire": yêu cầu processing_loop dò lại ở chunk kế tiếp.
        "set": bật/tắt auto và/hoặc đặt lại self.ft (tâm dò lần sau).
        """
        body = request.get_json(force=True, silent=True) or {}
        action = str(body.get("action", "status")).lower()
        with state.lock:
            if action == "reacquire":
                state.doppler_reacquire_request = True
            elif action == "set":
                if "auto" in body:
                    state.doppler_auto = bool(body["auto"])
                if "ft_hz" in body:
                    state.ft = float(body["ft_hz"])
            return jsonify(
                {
                    "auto": state.doppler_auto,
                    "ft_hz": state.ft,
                    "acquired": state.doppler_acquired,
                    "last_score": state.doppler_last_score,
                }
            )

    return app


def processing_loop(state: AppState, args: argparse.Namespace) -> None:
    fs = state.fs
    nfft = state.nfft
    nchunk = state.nchunk
    iq_padded = np.zeros(nfft, dtype=np.complex64)
    n_arange = np.arange(nchunk, dtype=np.float32)  # cache — kích thước chunk cố định

    use_file = bool(args.file)
    receiver: BladeRFReceiver | None = None
    file_iq: np.ndarray | None = None
    file_ptr = 0

    if use_file:
        if not os.path.exists(args.file):
            raise FileNotFoundError(args.file)
        if args.input_fmt == "complex64":
            file_iq = np.fromfile(args.file, dtype=np.complex64)
        else:
            raw = np.fromfile(args.file, dtype=np.int16)
            file_iq = int16_iq_file_to_complex64(raw)
    else:
        if not HAS_BLADERF:
            raise RuntimeError("bladerf module not available (use --file).")
        receiver = BladeRFReceiver(
            freq_hz=args.freq_hz,
            fs=fs,
            bw=fs * 0.8,
            rx_gain=args.rx_gain,
            chunk_samples=nchunk,
            serial=args.serial or "",
        )
        receiver.start()
        time.sleep(0.5)

    buffer_iq = np.array([], dtype=np.complex64)
    acquired_once = False  # [MỚI] đã dò Doppler lần đầu chưa
    consecutive_bad = 0    # [MỚI] số chunk liên tiếp thiếu TX hợp lệ

    try:
        while True:
            if use_file:
                assert file_iq is not None
                if file_ptr + nchunk > len(file_iq):
                    file_ptr = 0
                chunk = file_iq[file_ptr : file_ptr + nchunk]
                file_ptr += nchunk
            else:
                assert receiver is not None
                chunk = receiver.get_chunk(timeout=0.2)
                if chunk is None:
                    continue

            # Trường hợp phổ biến: chunk đến đã đúng nchunk mẫu -> dùng thẳng,
            # tránh concatenate/slice cấp phát mảng mới mỗi vòng lặp.
            if buffer_iq.size == 0 and chunk.size == nchunk:
                iq = chunk
            else:
                buffer_iq = np.concatenate((buffer_iq, chunk)) if buffer_iq.size else chunk
                if buffer_iq.size < nchunk:
                    continue
                iq = buffer_iq[:nchunk]
                buffer_iq = buffer_iq[nchunk:]

            # Mode lưu tín hiệu thu: ghi chunk IQ đang xử lý ra file (nếu bật).
            rec = state.recorder
            if rec is not None:
                rec.write(iq, True)

            with state.lock:
                f_locals_stack = state.f_locals_stack
                ft = state.ft
                tx_xy = state.tx_xy.copy()
                rx_hint = np.array([state.rx_hint[0], state.rx_hint[1], 0.0], dtype=float)
                delta_m_by_tx = state.delta_m_by_tx.copy()
                do_newton = state.delta_m_locked and state.mode == "positioning"
                auto_doppler = state.doppler_auto
                z_min = state.peak_zscore_min
                need_acq = auto_doppler and (not acquired_once or state.doppler_reacquire_request)
                search_range = state.doppler_search_range_hz
                search_step = state.doppler_search_step_hz

            # ── [MỚI] Dò Doppler tự động ─────────────────────────────────
            # Dùng nguyên 1 chunk chỉ để dò (không định vị bằng chunk này),
            # chạy 1 lần lúc khởi động và mỗi khi mất khoá kéo dài.
            if need_acq:
                best_ft, best_score = acquire_doppler(
                    correlate_multi, iq, f_locals_stack, fs, nfft, iq_padded, n_arange,
                    center_hz=ft, search_range_hz=search_range, search_step_hz=search_step,
                )
                with state.lock:
                    state.ft = best_ft
                    state.doppler_acquired = True
                    state.doppler_last_score = best_score
                    state.doppler_reacquire_request = False
                acquired_once = True
                consecutive_bad = 0
                print(f"[DOPPLER] Dò xong: ft={best_ft:+.1f} Hz  score={best_score:.1f}")
                continue

            # 1 FFT thuận dùng chung cho cả num_tr kênh + batch ifft.
            mag, taus, peaks = correlate_multi(iq, f_locals_stack, ft, fs, nfft, iq_padded, n_arange)
            corr_profiles = [mag[i].astype(np.float32) for i in range(state.num_tr)]

            # ── [MỚI] Loại đỉnh giả (z-score) + nội suy dưới-mẫu ─────────
            zscores = compute_peak_zscore(mag, peaks)
            valid = zscores >= z_min
            n_valid = int(np.count_nonzero(valid))
            tau_frac = np.array(
                [fit_subsample_tau(mag[i], int(taus[i])) for i in range(state.num_tr)], dtype=float
            )

            if auto_doppler:
                if n_valid >= state.num_tr:
                    consecutive_bad = 0
                else:
                    consecutive_bad += 1
                    if consecutive_bad >= args.reacquire_bad_chunks:
                        with state.lock:
                            state.doppler_reacquire_request = True
                        consecutive_bad = 0

            newton_out = None
            # Chỉ định vị khi CẢ num_tr TX đều có đỉnh hợp lệ (hệ 3 ẩn cần đủ 3 pt).
            if do_newton and n_valid >= state.num_tr:
                pseudorange = tau_frac / fs * SPEED_OF_LIGHT
                # bù Delta_m để đưa TX2/TX3 về cùng mốc TX1
                pseudorange = pseudorange + delta_m_by_tx
                pos = newton_position(tx_xy, pseudorange, pos0=rx_hint, num_iterations=state.newton_iters)
                err_x = pos[0] - rx_hint[0]
                err_y = pos[1] - rx_hint[1]
                err_norm = float(np.hypot(err_x, err_y))
                newton_out = {
                    "taus": taus.tolist(),
                    "tau_frac": tau_frac.tolist(),
                    "pseudorange": pseudorange.tolist(),
                    "pos": pos.tolist(),
                    "true_dist": state.true_dist.tolist(),
                    "err_norm": err_norm,
                    "zscore": zscores.tolist(),
                }

            with state.lock:
                state.corr_profiles = corr_profiles
                state.taus = taus.astype(int)
                state.tau_frac = tau_frac
                state.peaks = peaks.astype(float)
                state.zscores = zscores
                state.newton_out = newton_out
                state.status_cache = build_status_dict(state)

            if buffer_iq.size > nchunk * 50:
                buffer_iq = np.array([], dtype=np.complex64)
    finally:
        if receiver is not None:
            receiver.stop()
        if state.recorder is not None:
            state.recorder.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Web UI: calibration Delta_m + Newton positioning (3 TX). "
            "[Bản mở rộng DSP 11-09-2026: nội suy dưới-mẫu, loại đỉnh giả, auto Doppler]"
        )
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--freq_hz", type=float, default=1575.42e6)
    p.add_argument("--fs", type=float, default=2e6)
    p.add_argument("--Rc", type=float, default=1.023e6)
    p.add_argument("--ft", type=float, default=0.0)
    p.add_argument("--rx_gain", type=int, default=60)
    p.add_argument("--chunk_ms", type=float, default=5.0)
    p.add_argument("--serial", default="")
    p.add_argument("--file", default="")
    p.add_argument("--input_fmt", choices=["sc16", "complex64"], default="sc16")
    p.add_argument("--tx_prns", default="1,2,3")
    p.add_argument("--tx_prn_ranges", default="")
    p.add_argument("--newton_iters", type=int, default=10)
    # --- Mode lưu tín hiệu thu ---
    p.add_argument("--record_file", default="",
                   help="Nếu đặt, ghi luồng IQ thu được ra file này (phát lại bằng --file).")
    p.add_argument("--record_fmt", choices=["complex64", "sc16"], default="complex64",
                   help="Định dạng file ghi: complex64 (mặc định) hoặc sc16 (int16 I/Q xen kẽ).")
    p.add_argument("--record_seconds", type=float, default=0.0,
                   help="Giới hạn thời lượng ghi (giây). 0 = ghi đến khi dừng server / Ctrl+C.")
    # --- [MỚI] Dò Doppler tự động + loại đỉnh giả ---
    p.add_argument("--auto_doppler", choices=["on", "off"], default="on",
                   help="Tự động dò Doppler/lệch tần quanh --ft trước khi định vị. Mặc định on.")
    p.add_argument("--doppler_search_hz", type=float, default=2000.0,
                   help="Nửa bề rộng dải quét Doppler quanh --ft (Hz).")
    p.add_argument("--doppler_search_step_hz", type=float, default=50.0,
                   help="Bước quét Doppler (Hz).")
    p.add_argument("--peak_zscore_min", type=float, default=8.0,
                   help="Ngưỡng z-score tối thiểu để coi đỉnh tương quan là hợp lệ (loại đỉnh nhiễu giả).")
    p.add_argument("--reacquire_bad_chunks", type=int, default=100,
                   help="Số chunk liên tiếp thiếu TX hợp lệ trước khi tự dò lại Doppler.")
    args = p.parse_args(argv)

    state = AppState()
    state.fs = float(args.fs)
    state.rc = float(args.Rc)
    state.ft = float(args.ft)
    state.nchunk = int(state.fs * float(args.chunk_ms) / 1000.0)
    state.nfft = state.nchunk * 2
    state.newton_iters = int(args.newton_iters)
    state.doppler_auto = (args.auto_doppler == "on")
    state.doppler_search_range_hz = float(args.doppler_search_hz)
    state.doppler_search_step_hz = float(args.doppler_search_step_hz)
    state.peak_zscore_min = float(args.peak_zscore_min)
    state.recalc_geometry()

    if args.tx_prn_ranges:
        prn_ranges = parse_prn_ranges(args.tx_prn_ranges.split(","))
    else:
        prns = [int(x) for x in args.tx_prns.split(",")]
        if len(prns) != state.num_tr:
            raise SystemExit(f"Cần đúng {state.num_tr} PRN, nhận {len(prns)}.")
        prn_ranges = [(prn, prn) for prn in prns]
    if len(prn_ranges) != state.num_tr:
        raise SystemExit(f"Cần đúng {state.num_tr} dải PRN.")
    state.prn_ranges = prn_ranges
    state.f_locals = [make_local_fft_ref(ps, pe, state.fs, state.rc, state.nfft) for (ps, pe) in prn_ranges]
    state.f_locals_stack = np.stack(state.f_locals).astype(np.complex64)
    state.corr_profiles = [np.zeros(state.nfft, dtype=np.float32) for _ in range(state.num_tr)]

    if args.record_file:
        max_samples = int(args.record_seconds * state.fs) if args.record_seconds > 0 else 0
        state.recorder = Recorder(args.record_file, fmt=args.record_fmt, max_samples=max_samples)
        state.recorder.open()
        print(f"[REC] Ghi tín hiệu thu -> {args.record_file} ({args.record_fmt}"
              + (f", {args.record_seconds}s)" if max_samples else ", không giới hạn)"))

    print(
        f"[DOPPLER] auto={'on' if state.doppler_auto else 'off'}  "
        f"ft0={state.ft:+.1f} Hz  range=±{state.doppler_search_range_hz:.0f} Hz  "
        f"step={state.doppler_search_step_hz:.0f} Hz  |  "
        f"peak_zscore_min={state.peak_zscore_min:.1f}"
    )

    # Đảm bảo file ghi được đóng gọn cả khi Ctrl+C (daemon thread không chạy finally).
    import atexit
    atexit.register(lambda: state.recorder.close() if state.recorder is not None else None)

    t = threading.Thread(target=processing_loop, args=(state, args), daemon=True)
    t.start()

    app = build_app(state, args)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# python web_newton_server_dsp_11_09_2026.py --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed --freq_hz 433e6 --tx_prn_ranges 11:15,16:20,26:30
