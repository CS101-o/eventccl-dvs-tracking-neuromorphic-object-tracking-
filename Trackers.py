"""
Trackers A-F2 (fixed). See CHANGES.md for every change from the dissertation code.

All trackers share one constructor signature:
    Tracker(start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H, **options)
and one method:
    process_events(events) -> (cx, cy, w, h)
"""
import os
import numpy as np
import cv2
import torch

from config import SENSOR_W, SENSOR_H, CCL_DT_US, CCL_MIN_EVENTS, CCL_TIE_BREAK
from eventCCL import DVSEventCCL
from FovealCSNN import FovealVectorBrain

DEFAULT_MODEL = "foveal_csnn_best.pth"
BOX_MIN, BOX_MAX = 15.0, 150.0


def make_ccl(canvas_w, canvas_h, pool=1):
    """EventCCL sized to the (pooled) sensor. Ceil so the last column/row fits."""
    return DVSEventCCL(resolution=(-(-canvas_w // pool), -(-canvas_h // pool)),
                       time_threshold_us=CCL_DT_US, min_events=CCL_MIN_EVENTS,
                       tie_break=CCL_TIE_BREAK)


def clamp_point(x, y, canvas_w, canvas_h):
    return (float(np.clip(x, 0, canvas_w - 1)), float(np.clip(y, 0, canvas_h - 1)))


# --- CSNN loading: once per (path, device), and never silently ---------------
_SNN_CACHE = {}


def load_snn(model_path, device):
    key = (os.path.abspath(model_path), str(device))
    if key not in _SNN_CACHE:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"CSNN weights not found: {model_path}. Train first (training.py) "
                f"or point model_path at an existing .pth file.")
        net = FovealVectorBrain().to(device)
        net.load_state_dict(torch.load(model_path, map_location=device))  # strict=True
        net.eval()
        _SNN_CACHE[key] = net
    return _SNN_CACHE[key]


# --- Dynamic bounding box -----------------------------------------------------
def get_dynamic_scale(events, cx, cy, current_w, current_h, alpha=0.15):
    """
    Percentile (5th-95th) box around (cx, cy), EMA-smoothed.
    FIX: the shrink paths now respect the same 15 px floor as measured boxes,
    so boxes can no longer collapse to zero during sparse stretches.
    """
    if len(events) < 10:
        return max(current_w * 0.9, BOX_MIN), max(current_h * 0.9, BOX_MIN)

    search_radius = min(max(current_w, current_h) * 1.2, 80.0)
    mask = ((events['x'] >= cx - search_radius) & (events['x'] <= cx + search_radius) &
            (events['y'] >= cy - search_radius) & (events['y'] <= cy + search_radius))
    local = events[mask]

    if len(local) > 15:
        mw = np.clip(np.percentile(local['x'], 95) - np.percentile(local['x'], 5), BOX_MIN, BOX_MAX)
        mh = np.clip(np.percentile(local['y'], 95) - np.percentile(local['y'], 5), BOX_MIN, BOX_MAX)
        return (1 - alpha) * current_w + alpha * mw, (1 - alpha) * current_h + alpha * mh

    return max(current_w * 0.95, BOX_MIN), max(current_h * 0.95, BOX_MIN)


def pool_events(events, p):
    pooled = events.copy()
    pooled['x'] = pooled['x'] // p
    pooled['y'] = pooled['y'] // p
    return pooled


def unpool(v, p):
    """Centre of a pooled cell in full-resolution pixels (FIX: was v*p, biased by (p-1)/2)."""
    return v * p + (p - 1) / 2.0


# =====================================================================
# TRACKER A: PURE CCL (baseline) - nearest cluster
# =====================================================================
class Tracker_A_PureCCL:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H, **_):
        self.center = (float(start_x), float(start_y))
        self.w, self.h = 64.0, 64.0
        self.canvas = (canvas_w, canvas_h)
        self.dvs_ccl = make_ccl(canvas_w, canvas_h)

    def process_events(self, events):
        clusters = self.dvs_ccl.process_events(events)
        if clusters:
            best = min(clusters, key=lambda c: (c['center'][0] - self.center[0]) ** 2 +
                                               (c['center'][1] - self.center[1]) ** 2)
            self.center = best['center']
        self.w, self.h = get_dynamic_scale(events, *self.center, self.w, self.h)
        return self.center[0], self.center[1], self.w, self.h


# =====================================================================
# TRACKER A2: density-weighted attention (count / distance)
# =====================================================================
class Tracker_A2_FovealBias:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H, **_):
        self.center = (float(start_x), float(start_y))
        self.w, self.h = 64.0, 64.0
        self.dvs_ccl = make_ccl(canvas_w, canvas_h)

    def process_events(self, events):
        clusters = self.dvs_ccl.process_events(events)
        if clusters:
            cx, cy = self.center
            best = max(clusters, key=lambda c: c['count'] /
                       max(np.hypot(c['center'][0] - cx, c['center'][1] - cy), 1.0))
            self.center = best['center']
        self.w, self.h = get_dynamic_scale(events, *self.center, self.w, self.h)
        return self.center[0], self.center[1], self.w, self.h


# =====================================================================
# TRACKER B: MVP6 (EMA velocity + density selection)
# NOTE: B freezes in place when no cluster is found (velocity decays, centre
# does not move). That is the original behaviour and is kept; the dissertation
# text (§3.5.8, "coasts") is what needs correcting.
# =====================================================================
class Tracker_B_MVP6:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H, **_):
        self.center = (float(start_x), float(start_y))
        self.w, self.h = 64.0, 64.0
        self.prev_target = None
        self.velocity = np.array([0.0, 0.0])
        self.dvs_ccl = make_ccl(canvas_w, canvas_h)

    def process_events(self, events):
        clusters = self.dvs_ccl.process_events(events)
        if clusters:
            px, py = self.center[0] + self.velocity[0], self.center[1] + self.velocity[1]
            best = max(clusters, key=lambda c: c['count'] /
                       max(np.hypot(c['center'][0] - px, c['center'][1] - py), 1.0))
            cx, cy = best['center']
            if self.prev_target is not None:
                self.velocity = 0.3 * np.array([cx - self.prev_target[0], cy - self.prev_target[1]]) + 0.7 * self.velocity
            self.prev_target = (cx, cy)
            self.center = (0.5 * self.center[0] + 0.5 * cx, 0.5 * self.center[1] + 0.5 * cy)
        else:
            self.velocity *= 0.8
        self.w, self.h = get_dynamic_scale(events, *self.center, self.w, self.h)
        return self.center[0], self.center[1], self.w, self.h


# =====================================================================
# TRACKER C: hybrid SNN (fixed 64x64 box)
# =====================================================================
class Tracker_C_Hybrid_SNN:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H,
                 model_path=DEFAULT_MODEL, fovea_size=64, scale_factor=15.0, **_):
        self.center = (float(start_x), float(start_y))
        self.canvas = (canvas_w, canvas_h)
        self.dvs_ccl = make_ccl(canvas_w, canvas_h)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fovea_size = fovea_size
        self.half = fovea_size // 2
        self.scale_factor = scale_factor
        self.snn = load_snn(model_path, self.device)   # FIX: raises instead of random weights
        self.snn_override_frames = 0                     # how often the SNN branch wins
        self.frames = 0

    def events_to_voxel(self, events):
        if len(events) == 0:
            return None
        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        mask = ((events['x'] >= cx - self.half) & (events['x'] < cx + self.half) &
                (events['y'] >= cy - self.half) & (events['y'] < cy + self.half))
        fe = events[mask]
        if len(fe) == 0:
            return None
        lx = (fe['x'] - (cx - self.half)).astype(int)
        ly = (fe['y'] - (cy - self.half)).astype(int)
        vox = np.zeros((4, 2, self.fovea_size, self.fovea_size), dtype=np.float32)
        t_min = fe['t'].min()
        dur = max(fe['t'].max() - t_min, 1)
        bins = np.floor(((fe['t'] - t_min) / dur) * 3.999).astype(int)
        np.add.at(vox, (bins, fe['p'].astype(int), ly, lx), 1)
        return torch.tensor(np.clip(vox, 0, 1)).to(self.device).unsqueeze(0)

    def process_events(self, events):
        self.frames += 1
        clusters = self.dvs_ccl.process_events(events)
        ccl_guess = self.center
        if clusters:
            best = min(clusters, key=lambda c: (c['center'][0] - self.center[0]) ** 2 +
                                               (c['center'][1] - self.center[1]) ** 2)
            ccl_guess = best['center']

        v = np.zeros(2)
        vox = self.events_to_voxel(events)
        if vox is not None:
            with torch.no_grad():
                v = self.snn(vox).cpu().numpy()[0] * self.scale_factor

        snn_pred = np.array(self.center) + v
        if np.linalg.norm(v) > 0.5 and np.linalg.norm(np.array(ccl_guess) - snn_pred) > 5.0:
            self.center = tuple(snn_pred)
            self.snn_override_frames += 1
        else:
            self.center = tuple(ccl_guess)
        self.center = clamp_point(*self.center, *self.canvas)
        return self.center[0], self.center[1], 64.0, 64.0


# =====================================================================
# TRACKER D: C + dynamic percentile box
# =====================================================================
class Tracker_D_FusionGate:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H,
                 model_path=DEFAULT_MODEL, **_):
        self.snn_tracker = Tracker_C_Hybrid_SNN(start_x, start_y, canvas_w, canvas_h, model_path)
        self.w, self.h = 64.0, 64.0

    def process_events(self, events):
        x, y, _, _ = self.snn_tracker.process_events(events)
        self.w, self.h = get_dynamic_scale(events, x, y, self.w, self.h)
        return x, y, self.w, self.h


# =====================================================================
# TRACKER E: D + Kalman coasting
# =====================================================================
class Tracker_E_KalmanSNN:
    """
    FIXES: the filter now starts at the start position (OpenCV predicts from
    statePost, which was left at zero), with a non-zero initial covariance and
    an explicit measurement noise; outputs are clamped to the sensor.
    Unchanged design: when > 50 events arrive in the frame, the Tracker C
    position is returned (and used to correct the filter); otherwise the
    filter's prediction is returned.
    """
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H,
                 model_path=DEFAULT_MODEL, min_events=50, **_):
        self.snn_tracker = Tracker_C_Hybrid_SNN(start_x, start_y, canvas_w, canvas_h, model_path)
        self.canvas = (canvas_w, canvas_h)
        self.w, self.h = 64.0, 64.0
        self.min_events = min_events
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        kf.statePost = np.array([[start_x], [start_y], [0.0], [0.0]], np.float32)
        kf.errorCovPost = np.diag([10.0, 10.0, 25.0, 25.0]).astype(np.float32)
        self.kf = kf

    def predicted_position(self):
        """One-step prediction without advancing the filter (used by Tracker G)."""
        s = self.kf.transitionMatrix @ self.kf.statePost
        return clamp_point(float(s[0, 0]), float(s[1, 0]), *self.canvas)

    def process_events(self, events):
        pred = self.kf.predict()
        kx, ky = clamp_point(float(pred[0, 0]), float(pred[1, 0]), *self.canvas)
        sx, sy, _, _ = self.snn_tracker.process_events(events)
        if len(events) > self.min_events:
            self.kf.correct(np.array([[sx], [sy]], np.float32))
            fx, fy = sx, sy
        else:
            fx, fy = kx, ky
        self.w, self.h = get_dynamic_scale(events, fx, fy, self.w, self.h)
        return fx, fy, self.w, self.h


# =====================================================================
# TRACKER F: spatial pooling + nearest cluster
# =====================================================================
class Tracker_F_SpatialPool:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H, pool_factor=2, **_):
        self.center = (float(start_x), float(start_y))
        self.p = pool_factor
        self.w, self.h = 64.0, 64.0
        self.dvs_ccl = make_ccl(canvas_w, canvas_h, pool_factor)

    def process_events(self, events):
        if len(events) == 0:
            self.w, self.h = get_dynamic_scale(events, *self.center, self.w, self.h)
            return self.center[0], self.center[1], self.w, self.h
        clusters = self.dvs_ccl.process_events(pool_events(events, self.p))
        if clusters:
            pcx, pcy = (self.center[0] - (self.p - 1) / 2) / self.p, (self.center[1] - (self.p - 1) / 2) / self.p
            best = min(clusters, key=lambda c: (c['center'][0] - pcx) ** 2 + (c['center'][1] - pcy) ** 2)
            self.center = (unpool(best['center'][0], self.p), unpool(best['center'][1], self.p))
        self.w, self.h = get_dynamic_scale(events, *self.center, self.w, self.h)
        return self.center[0], self.center[1], self.w, self.h


# =====================================================================
# TRACKER F2: pooled events -> Tracker C
# FIXES: the inner tracker starts in pooled coordinates and runs on the pooled
# canvas; the no-event path now returns full-resolution coordinates.
# NOTE (design, unchanged): the CSNN sees a pooled 64x64 crop (128x128 real
# pixels), which differs from its full-resolution training crops.
# =====================================================================
class Tracker_F2_SNN_SpatialPool:
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H,
                 pool_factor=2, model_path=DEFAULT_MODEL, **_):
        self.p = pool_factor
        pw, ph = -(-canvas_w // pool_factor), -(-canvas_h // pool_factor)
        self.snn_tracker = Tracker_C_Hybrid_SNN((start_x - (self.p - 1) / 2) / self.p,
                                                (start_y - (self.p - 1) / 2) / self.p,
                                                pw, ph, model_path)
        self.w, self.h = 64.0, 64.0

    def _full_res(self):
        c = self.snn_tracker.center
        return unpool(c[0], self.p), unpool(c[1], self.p)

    def process_events(self, events):
        if len(events) > 0:
            self.snn_tracker.process_events(pool_events(events, self.p))
        fx, fy = self._full_res()
        self.w, self.h = get_dynamic_scale(events, fx, fy, self.w, self.h)
        return fx, fy, self.w, self.h
