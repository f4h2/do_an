"""
web_newton_server_14_10_2026.py
================================
Bản TÍCH LUỸ DÀI của web_newton_server_14_09_2026.py — mục tiêu: THU ĐƯỢC TX
Ở XA HƠN. Giữ nguyên web UI / luồng calibration Delta_m / Newton / ghi tín
hiệu thu; thay toàn bộ phần tương quan bằng gnss_dsp_longint.py.

CƠ SỞ: SNR sau tương quan ≈ C/N0 · T. Độ nhạy do TỔNG THỜI GIAN TÍCH LUỸ T
quyết định, không phải độ dài mã. Mã dài hơn (ghép nhiều PRN / TX) giúp cách
ly giữa các TX (near-far) và hạ đỉnh phụ, không tăng độ nhạy với nhiễu nhiệt.

KẾ HOẠCH (đã thực hiện trong bản này + phat_tin_hieu_bladerf_14_10_2026.py):

  B1) MÃ DÀI = GHÉP NHIỀU PRN C/A (giữ cách phát cũ, không đổi bộ sinh mã).
      L PRN / TX -> chu kỳ mã Tc = L ms. Ví dụ --tx_prn_ranges
      1:10,11:20,21:30 -> mã 10 ms (10230 chip). Kiểm tra cách ly giữa các
      bộ PRN bằng phan_tich_ma_dai_14_10_2026.py trước khi đo thật.
      Yêu cầu: mọi TX cùng số PRN (cùng chu kỳ mã), fs·L·1023/Rc nguyên.

  B2) MÁY PHÁT LIỀN MẠCH (phat_tin_hieu_bladerf_14_10_2026.py): độ dài vòng
      phát làm tròn thành bội số chu kỳ mã + cảnh báo nếu pha sóng mang ft
      bị nhảy ở chỗ nối vòng. Bản cũ có thể nhảy pha mã mỗi vòng -> phá tích
      luỹ coherent khối nào chứa chỗ nối. Tín hiệu vốn không có bit dữ liệu
      (pilot) nên kéo dài coherent không bị giới hạn bởi bit nav.

  B3) TÍCH LUỸ COHERENT T_coh (--coh_ms, mặc định 20 ms): đọc 1 khối liền
      mạch K = T_coh/Tc chu kỳ mã, bù tần RIÊNG từng TX, cộng chồng K chu kỳ
      rồi tương quan 1 FFT dài Tc. Độ lợi +10·log10(T_coh/Tc) dB so với tương
      quan 1 chu kỳ mã.

  B4) TÍCH LUỸ NON-COHERENT (--noncoh_n, mặc định 10): cửa sổ trượt cộng
      |corr|² của M khối gần nhất -> thêm vài dB, vẫn cập nhật mỗi khối.

  B5) DOPPLER RIÊNG TỪNG TX + 2 TẦNG + FLL: bản cũ dùng 1 ft chung cho cả
      3 TX (mỗi bladeRF lệch TCXO khác nhau ~±1 ppm) — chấp nhận được với
      5 ms nhưng mất nhiều dB khi T dài vì tổn hao sinc(π·Δf·T). Nay:
        - dò thô: coherent 1 chu kỳ mã, bước 1/(2·Tc)
        - dò tinh: coherent T_coh, bước 1/(2·T_coh)
        - FLL mỗi khối: đo lệch pha đỉnh giữa các chu kỳ mã -> chỉnh ft từng TX
          (bù trôi TCXO liên tục, không cần dò lại).

  B6) HIỆU TAU QUẤN VỀ [-Tc/2, Tc/2): calibration và pseudorange dùng hiệu
      tau so với TX1 đã quấn, tránh nhảy ±1 chu kỳ mã khi 1 TX vừa qua biên.

  Ngoài phạm vi phần mềm nhưng nên làm song song (thường được nhiều dB hơn
  với ít công sức): dùng chung nguồn 10 MHz/GPSDO cho các bladeRF (nới giới
  hạn T coherent, bỏ trôi tau giữa các TX), tăng công suất TX, anten độ lợi
  cao, LNA nhiễu thấp ngay sau anten thu.

ĐỘ LỢI ƯỚC LƯỢNG so với bản 14_09 (coherent 5 ms, 1 khối, ft chung):
  T_coh=20 ms   : +6 dB coherent
  noncoh_n=10   : +~5 dB
  ft riêng / TX : +0..4 dB (tuỳ lệch tần giữa các TX)
  => ~+11 dB -> tầm xa không gian tự do ×~3,5 (đổi lại: cập nhật vị trí
     trễ hơn, cửa sổ 200 ms; CPU dò Doppler lúc khởi động ~1–2 s).
  Mô phỏng (phan_tich_ma_dai_14_10_2026.py --sim): ở C/N0 = 36 dB-Hz, kiểu
  cũ 5 ms cho z ≈ 8 (sát ngưỡng), 20 ms ×10 non-coherent cho z ≈ 40.

  Giới hạn thực tế: T_coh tối đa do trôi pha giữa TX/RX (vài chục–vài trăm
  ms nếu TCXO riêng); nếu FLL quality thấp / z-score không tăng khi tăng
  --coh_ms thì giảm --coh_ms và tăng --noncoh_n.

THAM SỐ MỚI (tham số cũ giữ nguyên ý nghĩa):
  --coh_ms                Thời gian tích luỹ coherent (ms), làm tròn xuống bội chu kỳ mã. Mặc định 20.
  --noncoh_n              Số khối cộng non-coherent (cửa sổ trượt). Mặc định 10.
  --acq_blocks            Số khối dùng để dò Doppler. Mặc định = --noncoh_n.
  --doppler_search_step_hz  0 = tự chọn 1/(2·Tc) cho dò thô (mặc định 0).
  --fine_step_hz          Bước dò tinh. 0 = tự chọn 1/(2·T_coh).
  --fll on|off            Vòng bám tần mỗi khối. Mặc định on.
  --fll_gain              Hệ số FLL (0..1). Mặc định 0.5.
  --reacquire_bad_chunks  Nay tính theo KHỐI (mỗi khối = T_coh). Mặc định 50.
  --chunk_ms              BỎ (thay bằng --coh_ms), vẫn nhận để không vỡ lệnh cũ.

TRƯỜNG MỚI trong /api/status: corr[i].{ft_hz, fll_quality},
doppler.{ft_per_tx, stage}, integration.{code_period_ms, coh_ms, k_per_block,
noncoh_n, noncoh_filled, total_ms, dropped_blocks, est_gain_db}.
POST /api/doppler {"action":"set","ft_per_tx":[..,..,..]} đặt tay ft từng TX.

Ví dụ chạy (TX phát bằng phat_tin_hieu_bladerf_14_10_2026.py, mỗi TX 5 PRN):
    cd python_code/bladerf_antenna_test
    conda activate gnss_env
    python web_newton_server_14_10_2026.py \
        --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed --freq_hz 433e6 \
        --tx_prn_ranges 11:15,16:20,26:30 \
        --coh_ms 20 --noncoh_n 10 --doppler_search_hz 1000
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
from gnss_utils import calcDistance  # noqa: E402

from gnss_dsp_longint import (  # noqa: E402
    NonCoherentAccumulator,
    coarse_acquire,
    correlate_folded,
    estimate_freq_residual,
    fine_acquire,
    make_local_code,
    power_to_metrics,
    wrap_tau_diff,
)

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


def newton_position(tx_xy: np.ndarray, obs: np.ndarray, pos0: np.ndarray | None = None, num_iterations: int = 10) -> np.ndarray:
    pos = np.zeros(3) if pos0 is None else np.asarray(pos0, dtype=float).copy()
    n = tx_xy.shape[0]
    # [SỬA 06-12-2026] Khởi tạo bias đồng hồ từ dữ liệu: pseudorange chứa bias
    # tuỳ ý (tới hàng trăm km) nên bias=0 là điểm khởi đầu rất xa nghiệm.
    pos[2] = float(np.mean(obs - np.hypot(tx_xy[:, 0] - pos[0], tx_xy[:, 1] - pos[1])))
    for _ in range(num_iterations):
        dx = tx_xy[:, 0] - pos[0]
        dy = tx_xy[:, 1] - pos[1]
        geom = np.maximum(np.hypot(dx, dy), 1e-3)
        f_vec = obs - geom - pos[2]
        # [SỬA 06-12-2026] Đạo hàm của khoảng cách hình học theo x, y là -dx/geom,
        # -dy/geom. Bản cũ chia cho obs (có bias) -> Newton hội tụ sai khi bias lớn.
        j_mat = np.empty((n, 3), dtype=float)
        j_mat[:, 0] = -dx / geom
        j_mat[:, 1] = -dy / geom
        j_mat[:, 2] = 1.0
        if n == 3:
            delta = np.linalg.solve(j_mat, f_vec)
        else:
            delta, _, _, _ = np.linalg.lstsq(j_mat, f_vec, rcond=None)
        pos = pos + delta
    return pos


class BladeRFReceiver:
    """Đọc từng KHỐI liền mạch block_samples mẫu bằng 1 lần sync_rx.

    Tích luỹ coherent chỉ diễn ra BÊN TRONG 1 khối, nên nếu hàng đợi đầy và
    phải bỏ khối thì các khối còn lại vẫn đúng (chỉ đếm vào dropped_blocks).
    """

    def __init__(self, freq_hz: float, fs: float, bw: float, rx_gain: int, block_samples: int, serial: str = ""):
        import queue

        self._q = queue.Queue(maxsize=32)
        self._stop_event = threading.Event()
        self._freq = freq_hz
        self._fs = fs
        self._bw = bw
        self._gain = rx_gain
        self._block = block_samples
        self._serial = serial
        self.dropped_blocks = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5)

    def get_block(self, timeout: float = 1.0) -> np.ndarray | None:
        import queue

        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> None:
        """Bỏ các khối cũ đang chờ (sau khi dò Doppler lâu)."""
        import queue

        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def _run(self) -> None:
        if not HAS_BLADERF:
            return
        try:
            dev_id = f"*:serial={self._serial}" if self._serial else ""
            b = _bladerf.BladeRF(dev_id) if dev_id else _bladerf.BladeRF()
        except Exception as e:
            # [SỬA 06-12-2026] Trước đây im lặng -> giao diện trống mà không biết vì sao.
            print(f"[RX] LỖI: không mở được bladeRF {self._serial or '(tự chọn)'}: {e}\n"
                  f"     Kiểm tra: bladeRF-cli -p có thấy serial này không / cáp USB / thiết bị đang bị chương trình khác giữ.",
                  flush=True)
            return

        ch = _bladerf.CHANNEL_RX(0)
        b.set_sample_rate(ch, self._fs)
        b.set_frequency(ch, self._freq)
        b.set_bandwidth(ch, self._bw)
        # Tắt AGC để --rx_gain có hiệu lực (bladeRF 2.0 mặc định có thể bật AGC)
        try:
            b.set_gain_mode(ch, _bladerf.GainMode.Manual)
        except Exception as e:
            print(f"[RX] không đặt được gain mode manual: {e}")
        b.set_gain(ch, self._gain)
        try:
            print(f"[RX] gain thực tế = {b.get_gain(ch)} dB (yêu cầu {self._gain})")
        except Exception:
            pass

        b.sync_config(
            layout=_bladerf.ChannelLayout.RX_X1,
            fmt=_bladerf.Format.SC16_Q11,
            num_buffers=32,
            buffer_size=8192,
            num_transfers=16,
            stream_timeout=3500,
        )
        b.enable_module(ch, True)

        buf = np.zeros(self._block * 2, dtype=np.int16)
        try:
            while not self._stop_event.is_set():
                b.sync_rx(buf, self._block)
                block = sc16q11_to_complex64(buf)
                if self._q.full():
                    self.dropped_blocks += 1
                else:
                    self._q.put(block)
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
    tau_diff: float | None = None      # trễ_a - trễ_b đo từ tương quan (samples, dưới-mẫu)
    delta_t_fixed: float | None = None # (τ_a - τ_b) - T0 — bias thời gian còn lại (samples)
    delta_m: float | None = None       # delta_t_fixed đổi ra mét: bias đồng bộ giữa TXa và TXb


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()  # Khoá chia sẻ state giữa thread xử lý RF và Flask
        self.mode = "calibration"  # "calibration" | "positioning" — bước hiện tại của web UI

        # --- Tham số tín hiệu / xử lý ---
        self.fs = 2e6              # Sample rate (Hz)
        self.rc = 1.023e6          # Chip rate C/A (Hz)
        self.newton_iters = 10     # Số vòng lặp Newton
        self.num_tr = 3            # Số trạm phát (TX)

        # --- [MỚI] Tích luỹ dài (xem gnss_dsp_longint.py) ---
        self.pc = 2000             # Chu kỳ mã (samples) — giống nhau cho mọi TX
        self.k_per_block = 1       # Số chu kỳ mã / khối coherent
        self.nblock = 2000         # Số mẫu / khối coherent = k_per_block * pc
        self.noncoh_n = 1          # Số khối cộng non-coherent
        self.noncoh_filled = 0     # Số khối đang có trong cửa sổ non-coherent
        self.dropped_blocks = 0    # Số khối RX bị bỏ do xử lý không kịp

        # --- Mã tham chiếu ---
        self.prn_ranges: list[tuple[int, int]] = [(1, 1), (2, 2), (3, 3)]  # (prn_start, prn_end) từng TX
        self.code_stack: np.ndarray = np.zeros((self.num_tr, self.pc), dtype=np.float32)  # mã miền thời gian (±1)
        self.f_local_stack: np.ndarray = np.zeros((self.num_tr, self.pc), dtype=np.complex64)  # FFT 1 chu kỳ mã

        # --- Hình học ---
        self.coords = build_default_coords()  # Lat/lon TX1..TX3 và RX (dict)
        self.tx_xy = np.zeros((self.num_tr, 2), dtype=float)  # Toạ độ TX local (m), gốc TX1
        self.rx_hint = (0.0, 0.0)  # Toạ độ RX thật local (m) — khởi tạo Newton + tính sai số
        self.true_dist = np.zeros(self.num_tr, dtype=float)  # Khoảng cách Haversine RX→từng TX (m)

        # --- Kết quả tương quan realtime ---
        self.corr_profiles: list[np.ndarray] = [np.zeros(self.pc, dtype=np.float32) for _ in range(self.num_tr)]
        self.taus = np.zeros(self.num_tr, dtype=int)      # Đỉnh τ nguyên (samples) từng TX
        self.peaks = np.zeros(self.num_tr, dtype=float)   # Biên độ đỉnh từng TX
        self.tau_frac = np.zeros(self.num_tr, dtype=float)  # τ dưới-mẫu (samples) — dùng cho pseudorange
        self.zscores = np.zeros(self.num_tr, dtype=float)   # z-score đỉnh từng TX
        self.peak_zscore_min = 8.0                          # Ngưỡng z-score hợp lệ (loại đỉnh giả)

        # --- Doppler: [MỚI] riêng từng TX + FLL ---
        self.ft = 0.0                                       # Tâm dò Doppler (Hz) — --ft
        self.ft_per_tx = np.zeros(self.num_tr, dtype=float)  # Tần bù hiện tại từng TX (Hz)
        self.fll_quality = np.zeros(self.num_tr, dtype=float)  # Độ tin cậy ước lượng tần FLL [0,1]
        self.fll_on = True
        self.fll_gain = 0.5
        self.doppler_auto = True                 # Bật/tắt qua --auto_doppler hoặc POST /api/doppler
        self.doppler_search_range_hz = 2000.0     # Nửa bề rộng dải dò thô quanh self.ft
        self.doppler_search_step_hz = 0.0         # Bước dò thô (0 = 1/(2·Tc))
        self.fine_step_hz = 0.0                   # Bước dò tinh (0 = 1/(2·T_coh))
        self.doppler_stage = "idle"               # "idle" | "collecting" | "acquiring" | "tracking"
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

    @property
    def coh_ms(self) -> float:
        return self.nblock / self.fs * 1000.0

    @property
    def code_period_ms(self) -> float:
        return self.pc / self.fs * 1000.0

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


def estimate_gain_db(coh_ms: float, noncoh_n: int) -> float:
    """Độ lợi xử lý ước lượng so với coherent 1 ms: coherent 10·log10(T) +
    non-coherent ~1,75 dB / lần gấp đôi (squaring loss ở SNR thấp)."""
    return 10.0 * np.log10(max(coh_ms, 1e-9)) + 1.75 * np.log2(max(noncoh_n, 1))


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
    for i in range(state.num_tr):
        x, y = downsample_profile(state.corr_profiles[i])
        ps, pe = state.prn_ranges[i]
        label = f"TX{i+1} PRN {ps}" + (f"–{pe}" if pe != ps else "")
        z = float(state.zscores[i])
        corr.append(
            {
                "label": label,
                "x": x,
                "y": y,
                "tau": int(state.taus[i]),
                "tau_frac": float(state.tau_frac[i]),
                "peak": float(state.peaks[i]),
                "zscore": z,
                "valid": bool(z >= state.peak_zscore_min),
                "ft_hz": float(state.ft_per_tx[i]),
                "fll_quality": float(state.fll_quality[i]),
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
            "ft_hz": float(np.mean(state.ft_per_tx)),
            "ft_per_tx": state.ft_per_tx.tolist(),
            "stage": state.doppler_stage,
            "fll": bool(state.fll_on),
            "acquired": bool(state.doppler_acquired),
            "last_score": state.doppler_last_score,
            "search_range_hz": float(state.doppler_search_range_hz),
            "search_step_hz": float(state.doppler_search_step_hz),
        },
        "integration": {
            "code_period_ms": state.code_period_ms,
            "coh_ms": state.coh_ms,
            "k_per_block": int(state.k_per_block),
            "noncoh_n": int(state.noncoh_n),
            "noncoh_filled": int(state.noncoh_filled),
            "total_ms": state.coh_ms * state.noncoh_filled,
            "dropped_blocks": int(state.dropped_blocks),
            "est_gain_db": float(estimate_gain_db(state.coh_ms, state.noncoh_filled or 1)),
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
                # [SỬA 06-12-2026] correlate_folded trả tau = -trễ (mod Pc) -> trễ = -tau_frac.
                # Dùng tau_frac (dưới-mẫu), không làm tròn (làm tròn gây lệch tới ±75 m).
                delay = -state.tau_frac
                p.tau_diff = float(wrap_tau_diff(delay[p.tx_a] - delay[p.tx_b], state.pc))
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
        """Điều khiển Doppler lúc đang chạy.

        body: {"action": "status"|"reacquire"|"set",
               "auto": <bool>, "fll": <bool>,
               "ft_hz": <float — đặt tay CÙNG 1 tần cho mọi TX (cũng là tâm dò lần sau)>,
               "ft_per_tx": <list[float] — [MỚI] đặt tay tần riêng từng TX>}
        """
        body = request.get_json(force=True, silent=True) or {}
        action = str(body.get("action", "status")).lower()
        with state.lock:
            if action == "reacquire":
                state.doppler_reacquire_request = True
            elif action == "set":
                if "auto" in body:
                    state.doppler_auto = bool(body["auto"])
                if "fll" in body:
                    state.fll_on = bool(body["fll"])
                if "ft_hz" in body:
                    state.ft = float(body["ft_hz"])
                    state.ft_per_tx[:] = state.ft
                if "ft_per_tx" in body:
                    vals = [float(v) for v in body["ft_per_tx"]]
                    if len(vals) == state.num_tr:
                        state.ft_per_tx[:] = vals
            return jsonify(
                {
                    "auto": state.doppler_auto,
                    "fll": state.fll_on,
                    "ft_hz": float(np.mean(state.ft_per_tx)),
                    "ft_per_tx": state.ft_per_tx.tolist(),
                    "stage": state.doppler_stage,
                    "acquired": state.doppler_acquired,
                    "last_score": state.doppler_last_score,
                }
            )

    return app


class BlockSource:
    """Nguồn khối IQ liền mạch nblock mẫu: từ file (lặp vòng) hoặc BladeRF."""

    def __init__(self, state: AppState, args: argparse.Namespace):
        self.nblock = state.nblock
        self.receiver: BladeRFReceiver | None = None
        self.file_iq: np.ndarray | None = None
        self.file_ptr = 0
        if args.file:
            if not os.path.exists(args.file):
                raise FileNotFoundError(args.file)
            if args.input_fmt == "complex64":
                self.file_iq = np.fromfile(args.file, dtype=np.complex64)
            else:
                self.file_iq = int16_iq_file_to_complex64(np.fromfile(args.file, dtype=np.int16))
            if self.file_iq.size < self.nblock:
                raise SystemExit(f"File {args.file} ngắn hơn 1 khối coherent ({self.nblock} mẫu).")
        else:
            if not HAS_BLADERF:
                raise RuntimeError("bladerf module not available (use --file).")
            self.receiver = BladeRFReceiver(
                freq_hz=args.freq_hz,
                fs=state.fs,
                bw=state.fs * 0.8,
                rx_gain=args.rx_gain,
                block_samples=self.nblock,
                serial=args.serial or "",
            )
            self.receiver.start()
            time.sleep(0.5)

    def get(self) -> np.ndarray | None:
        if self.file_iq is not None:
            if self.file_ptr + self.nblock > self.file_iq.size:
                self.file_ptr = 0
            block = self.file_iq[self.file_ptr : self.file_ptr + self.nblock]
            self.file_ptr += self.nblock
            return block
        assert self.receiver is not None
        return self.receiver.get_block(timeout=0.5)

    def flush(self) -> None:
        if self.receiver is not None:
            self.receiver.flush()

    @property
    def dropped_blocks(self) -> int:
        return self.receiver.dropped_blocks if self.receiver is not None else 0

    def close(self) -> None:
        if self.receiver is not None:
            self.receiver.stop()


# Báo cho thread xử lý dừng khi Ctrl+C, để đóng bladeRF ĐÚNG THỨ TỰ trước khi Python thoát
# (nếu không, daemon thread còn kẹt trong sync_rx của libbladeRF lúc interpreter huỷ -> Segfault).
SHUTDOWN = threading.Event()


def processing_loop(state: AppState, args: argparse.Namespace) -> None:
    fs = state.fs
    pc = state.pc
    num_tr = state.num_tr
    # Đoạn FLL: 1 chu kỳ mã nếu khối có >= 2 chu kỳ, ngược lại nửa chu kỳ.
    fll_seg = pc if state.k_per_block >= 2 else max(1, pc // 2)

    source = BlockSource(state, args)
    acc = NonCoherentAccumulator(state.noncoh_n)
    acq_buf: list[np.ndarray] = []
    acquired_once = False  # đã dò Doppler lần đầu chưa
    consecutive_bad = 0    # số KHỐI liên tiếp thiếu TX hợp lệ
    last_valid = np.zeros(num_tr, dtype=bool)  # TX nào đang bám được ở khối gần nhất
    # Chu kỳ dò lại (khối): bắt đầu = --reacquire_bad_chunks, nhân đôi mỗi lần dò
    # mà vẫn thiếu TX (vd 1 TX chưa bật), tối đa ~30 s — tránh dò lại liên tục.
    reacq_interval = args.reacquire_bad_chunks
    reacq_interval_max = max(args.reacquire_bad_chunks, int(30_000 / state.coh_ms))

    try:
        while not SHUTDOWN.is_set():
            block = source.get()
            if block is None:
                continue

            # Mode lưu tín hiệu thu: ghi khối IQ đang xử lý ra file (nếu bật).
            rec = state.recorder
            if rec is not None:
                rec.write(block, True)

            with state.lock:
                f_local_stack = state.f_local_stack
                code_stack = state.code_stack
                ft_per_tx = state.ft_per_tx.copy()
                ft_snapshot = ft_per_tx.copy()
                ft_center = state.ft
                tx_xy = state.tx_xy.copy()
                rx_hint = np.array([state.rx_hint[0], state.rx_hint[1], 0.0], dtype=float)
                delta_m_by_tx = state.delta_m_by_tx.copy()
                do_newton = state.delta_m_locked and state.mode == "positioning"
                auto_doppler = state.doppler_auto
                fll_on = state.fll_on
                fll_gain = state.fll_gain
                z_min = state.peak_zscore_min
                need_acq = auto_doppler and (not acquired_once or state.doppler_reacquire_request)
                search_range = state.doppler_search_range_hz
                coarse_step = state.doppler_search_step_hz or fs / (2.0 * pc)
                fine_step = state.fine_step_hz or fs / (2.0 * state.nblock)
                state.dropped_blocks = source.dropped_blocks

            # ── Dò Doppler 2 tầng, riêng từng TX ───────────────────────────
            # Gom đủ --acq_blocks khối rồi dò (thô 1 chu kỳ mã -> tinh T_coh).
            # Các khối dò không dùng để định vị.
            if need_acq:
                acq_buf.append(block)
                if len(acq_buf) < args.acq_blocks:
                    with state.lock:
                        state.doppler_stage = "collecting"
                        state.status_cache = build_status_dict(state)
                    continue
                with state.lock:
                    state.doppler_stage = "acquiring"
                    state.status_cache = build_status_dict(state)
                t_acq = time.time()
                # Mức tín hiệu thu thô (SC16: ±2047) — chẩn đoán khi không thấy TX nào.
                acq_all = np.concatenate(acq_buf)
                lvl_rms = float(np.sqrt(np.mean(acq_all.real ** 2 + acq_all.imag ** 2) / 2))
                lvl_peak = float(max(np.abs(acq_all.real).max(), np.abs(acq_all.imag).max()))
                lvl_clip = float(np.mean((np.abs(acq_all.real) >= 2040) | (np.abs(acq_all.imag) >= 2040)) * 100)
                lvl_dc = float(np.abs(acq_all.mean()))
                del acq_all
                ft_c, z_c = coarse_acquire(acq_buf, f_local_stack, fs, ft_center, search_range, coarse_step)
                ft_f, z_f = fine_acquire(acq_buf, f_local_stack, fs, ft_c, coarse_step / 2.0, fine_step)
                acq_buf = []
                acc.reset()
                source.flush()  # bỏ khối cũ dồn lại trong lúc dò
                found = z_f >= z_min
                # TX đang bám tốt mà lần dò này không thấy -> giữ ft cũ, không phá khoá.
                keep_old = last_valid & ~found
                ft_new = np.where(keep_old, ft_per_tx, ft_f)
                if np.all(found | keep_old):
                    reacq_interval = args.reacquire_bad_chunks
                else:
                    reacq_interval = min(reacq_interval * 2, reacq_interval_max)
                with state.lock:
                    state.ft_per_tx = ft_new
                    state.doppler_acquired = True
                    state.doppler_last_score = float(np.sum(z_f))
                    state.doppler_reacquire_request = False
                    state.doppler_stage = "tracking"
                    state.noncoh_filled = 0
                    state.status_cache = build_status_dict(state)
                acquired_once = True
                consecutive_bad = 0
                print(
                    f"[DOPPLER] Dò xong ({time.time() - t_acq:.2f}s): "
                    + "  ".join(
                        f"TX{i+1} ft={ft_new[i]:+.1f} Hz z={z_f[i]:.1f}"
                        + ("" if found[i] else (" (giữ ft cũ)" if keep_old[i] else " ✗CHƯA THẤY"))
                        for i in range(num_tr)
                    )
                    + f"  (thô: bước {coarse_step:.1f} Hz, tinh: bước {fine_step:.1f} Hz)"
                    + f"\n[RX] mức thu: RMS={lvl_rms:.1f}  peak={lvl_peak:.0f}/2047  clip={lvl_clip:.2f}%  DC={lvl_dc:.1f}"
                    + ("  [!] ADC bị clip -> giảm --rx_gain" if lvl_clip > 1 else "")
                    + ("  [!] mức thu rất nhỏ -> kiểm tra anten / cổng RX / --rx_gain" if lvl_peak < 30 else "")
                    + ("" if np.all(found | keep_old) else
                       f"\n[DOPPLER] Thiếu TX (z < {z_min:g}) -> dò lại sau {reacq_interval * state.coh_ms / 1000:.1f}s "
                       f"nếu vẫn thiếu. Kiểm tra TX đó đã phát chưa / tần lệch có nằm ngoài ±{search_range:.0f} Hz không.")
                )
                continue

            # ── Tích luỹ coherent (fold K chu kỳ) + non-coherent (M khối) ──
            corr = correlate_folded(block, f_local_stack, ft_per_tx, fs)
            power = acc.push(corr.real ** 2 + corr.imag ** 2)
            mag, taus, peaks, zscores, tau_frac = power_to_metrics(power)
            valid = zscores >= z_min
            n_valid = int(np.count_nonzero(valid))

            # ── FLL: chỉnh ft từng TX theo tần dư đo được trong khối này ────
            fll_q = np.zeros(num_tr, dtype=float)
            if fll_on:
                f_res, fll_q = estimate_freq_residual(block, code_stack, ft_per_tx, taus, fs, fll_seg)
                upd = valid & (fll_q >= args.fll_min_quality)
                ft_per_tx = ft_per_tx - fll_gain * f_res * upd

            if auto_doppler:
                if n_valid >= num_tr:
                    consecutive_bad = 0
                else:
                    consecutive_bad += 1
                    if consecutive_bad >= reacq_interval:
                        with state.lock:
                            state.doppler_reacquire_request = True
                        consecutive_bad = 0

            last_valid = valid
            newton_out = None
            # Chỉ định vị khi CẢ num_tr TX đều có đỉnh hợp lệ (hệ 3 ẩn cần đủ 3 pt).
            if do_newton and n_valid >= num_tr:
                # [MỚI] quấn hiệu tau so với TX1 về [-Pc/2, Pc/2) — cùng cách lock_delta_m
                # [SỬA 06-12-2026] trễ = -tau_frac (correlate_folded trả tau = -trễ mod Pc);
                # dùng +tau_frac làm pseudorange thì càng xa TX càng nhỏ -> vị trí chạy ngược.
                delay = -tau_frac
                tau_u = delay[0] + wrap_tau_diff(delay - delay[0], pc)
                pseudorange = tau_u / fs * SPEED_OF_LIGHT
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
                state.corr_profiles = [mag[i].astype(np.float32) for i in range(num_tr)]
                state.taus = taus.astype(int)
                state.tau_frac = tau_frac
                state.peaks = peaks.astype(float)
                state.zscores = zscores
                state.fll_quality = fll_q
                # Chỉ ghi ft của FLL nếu không ai vừa đặt tay qua /api/doppler trong lúc xử lý khối này.
                if np.array_equal(state.ft_per_tx, ft_snapshot):
                    state.ft_per_tx = ft_per_tx
                state.noncoh_filled = len(acc)
                state.newton_out = newton_out
                state.status_cache = build_status_dict(state)
    finally:
        source.close()
        if state.recorder is not None:
            state.recorder.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Web UI: calibration Delta_m + Newton positioning (3 TX). "
            "[Bản 14-10-2026: tích luỹ coherent dài + non-coherent + Doppler riêng từng TX + FLL]"
        )
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--freq_hz", type=float, default=1575.42e6)
    p.add_argument("--fs", type=float, default=2e6)
    p.add_argument("--Rc", type=float, default=1.023e6)
    p.add_argument("--ft", type=float, default=0.0,
                   help="Tâm dò Doppler (Hz); nếu --auto_doppler off thì là ft cố định ban đầu của mọi TX.")
    p.add_argument("--rx_gain", type=int, default=60)
    p.add_argument("--chunk_ms", type=float, default=None,
                   help="BỎ từ bản 14-10-2026 — dùng --coh_ms. Vẫn nhận để không vỡ lệnh cũ.")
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
    # --- [MỚI] Tích luỹ dài ---
    p.add_argument("--coh_ms", type=float, default=20.0,
                   help="Thời gian tích luỹ coherent (ms), làm tròn xuống bội chu kỳ mã (tối thiểu 1 chu kỳ).")
    p.add_argument("--noncoh_n", type=int, default=10,
                   help="Số khối coherent cộng non-coherent (cửa sổ trượt). 1 = tắt.")
    p.add_argument("--acq_blocks", type=int, default=0,
                   help="Số khối dùng để dò Doppler. 0 = bằng --noncoh_n.")
    # --- Doppler ---
    p.add_argument("--auto_doppler", choices=["on", "off"], default="on",
                   help="Dò Doppler 2 tầng riêng từng TX quanh --ft trước khi định vị. Mặc định on.")
    p.add_argument("--doppler_search_hz", type=float, default=2000.0,
                   help="Nửa bề rộng dải dò thô quanh --ft (Hz). ~1 ppm × tần sóng mang là đủ.")
    p.add_argument("--doppler_search_step_hz", type=float, default=0.0,
                   help="Bước dò thô (Hz). 0 = tự chọn 1/(2·chu kỳ mã).")
    p.add_argument("--fine_step_hz", type=float, default=0.0,
                   help="Bước dò tinh (Hz). 0 = tự chọn 1/(2·T_coh).")
    p.add_argument("--fll", choices=["on", "off"], default="on",
                   help="Vòng bám tần mỗi khối (bù trôi TCXO). Mặc định on.")
    p.add_argument("--fll_gain", type=float, default=0.5, help="Hệ số FLL (0..1).")
    p.add_argument("--fll_min_quality", type=float, default=0.3,
                   help="Chỉ cập nhật FLL khi độ tin cậy pha >= ngưỡng này (0..1).")
    p.add_argument("--peak_zscore_min", type=float, default=8.0,
                   help="Ngưỡng z-score tối thiểu để coi đỉnh tương quan là hợp lệ (loại đỉnh nhiễu giả).")
    p.add_argument("--reacquire_bad_chunks", type=int, default=50,
                   help="Số KHỐI liên tiếp thiếu TX hợp lệ trước khi tự dò lại Doppler "
                        "(tự nhân đôi nếu dò lại vẫn thiếu TX, tối đa ~30 s).")
    args = p.parse_args(argv)

    if args.chunk_ms is not None:
        print("[WARN] --chunk_ms không còn dùng từ bản 14-10-2026 — dùng --coh_ms (bỏ qua giá trị này).")

    state = AppState()
    state.fs = float(args.fs)
    state.rc = float(args.Rc)
    state.ft = float(args.ft)
    state.newton_iters = int(args.newton_iters)
    state.doppler_auto = (args.auto_doppler == "on")
    state.doppler_search_range_hz = float(args.doppler_search_hz)
    state.doppler_search_step_hz = float(args.doppler_search_step_hz)
    state.fine_step_hz = float(args.fine_step_hz)
    state.fll_on = (args.fll == "on")
    state.fll_gain = float(np.clip(args.fll_gain, 0.0, 1.0))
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
    n_prn = {pe - ps + 1 for ps, pe in prn_ranges}
    if len(n_prn) != 1:
        raise SystemExit("Bản 14-10-2026 cần mọi TX cùng số PRN (cùng chu kỳ mã) để cộng chồng khối coherent.")
    state.prn_ranges = prn_ranges
    try:
        codes = [make_local_code(ps, pe, state.fs, state.rc) for (ps, pe) in prn_ranges]
    except ValueError as e:
        raise SystemExit(str(e))
    state.code_stack = np.stack(codes).astype(np.float32)
    state.f_local_stack = np.fft.fft(state.code_stack, axis=1).astype(np.complex64)
    state.pc = int(state.code_stack.shape[1])

    k = int(np.floor(args.coh_ms / state.code_period_ms + 1e-9))
    if k < 1:
        print(f"[WARN] --coh_ms={args.coh_ms} < chu kỳ mã {state.code_period_ms:.1f} ms -> dùng 1 chu kỳ.")
        k = 1
    state.k_per_block = k
    state.nblock = k * state.pc
    state.noncoh_n = max(1, int(args.noncoh_n))
    args.acq_blocks = int(args.acq_blocks) if args.acq_blocks > 0 else state.noncoh_n
    state.ft_per_tx = np.full(state.num_tr, state.ft, dtype=float)
    state.corr_profiles = [np.zeros(state.pc, dtype=np.float32) for _ in range(state.num_tr)]

    if args.record_file:
        max_samples = int(args.record_seconds * state.fs) if args.record_seconds > 0 else 0
        state.recorder = Recorder(args.record_file, fmt=args.record_fmt, max_samples=max_samples)
        state.recorder.open()
        print(f"[REC] Ghi tín hiệu thu -> {args.record_file} ({args.record_fmt}"
              + (f", {args.record_seconds}s)" if max_samples else ", không giới hạn)"))

    coarse_step = state.doppler_search_step_hz or state.fs / (2.0 * state.pc)
    fine_step = state.fine_step_hz or state.fs / (2.0 * state.nblock)
    print(
        f"[INTEG] mã {state.code_period_ms:.1f} ms ({state.pc} mẫu)  |  coherent {state.coh_ms:.1f} ms "
        f"(K={state.k_per_block})  ×  non-coherent {state.noncoh_n}  =  {state.coh_ms * state.noncoh_n:.0f} ms/kết quả\n"
        f"[INTEG] độ lợi ước lượng so với 1 ms: +{estimate_gain_db(state.coh_ms, state.noncoh_n):.1f} dB  "
        f"(bản 14_09 mặc định 5 ms: +{estimate_gain_db(5.0, 1):.1f} dB)\n"
        f"[DOPPLER] auto={'on' if state.doppler_auto else 'off'}  ft0={state.ft:+.1f} Hz  "
        f"range=±{state.doppler_search_range_hz:.0f} Hz  thô={coarse_step:.1f} Hz  tinh={fine_step:.1f} Hz  "
        f"acq_blocks={args.acq_blocks}  |  FLL={'on' if state.fll_on else 'off'} gain={state.fll_gain:.2f}  |  "
        f"peak_zscore_min={state.peak_zscore_min:.1f}"
    )

    # Đảm bảo file ghi được đóng gọn cả khi Ctrl+C (daemon thread không chạy finally).
    import atexit
    atexit.register(lambda: state.recorder.close() if state.recorder is not None else None)

    t = threading.Thread(target=processing_loop, args=(state, args), daemon=True)
    t.start()

    app = build_app(state, args)
    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        print("[EXIT] Đang dừng RX và đóng bladeRF...", flush=True)
        SHUTDOWN.set()
        t.join(timeout=10)
        print("[EXIT] Đã đóng.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# python web_newton_server_14_10_2026.py --serial a0e5ffb5f1c28a2d57f5f5d9d13372ed --freq_hz 433e6 --tx_prn_ranges 11:15,16:20,26:30 --coh_ms 20 --noncoh_n 10
