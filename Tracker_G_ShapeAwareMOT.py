"""
Tracker G: shape-aware multi-object tracker (fixed). See CHANGES.md.

What the fixes change compared with the dissertation code:
  * Detections get a real box from the cluster's spatial spread (EventCCL now
    reports variance), and, once any track is shape-locked, their own
    silhouette signature. The aspect / solidity / circularity / angle terms in
    the cost matrix therefore depend on the detection, so they can actually
    change which detection a track is matched to.
  * Track prediction uses the (fixed) Kalman filter via predicted_position().
  * A matched detection re-anchors its track's engine (anchor_to_detection=True),
    so assignment influences where the track goes. Set False for the old
    behaviour, where each engine searched on its own.
  * Empty-frame calls pass a correctly typed empty event array.
  * Per-frame debug printing is off unless verbose=True.
  * The visualiser referenced an undefined Aligned_MOT; it now uses MOT.
Track ending is unchanged: a track is deleted after `max_missed` frames with
no match within `gate_px`. There is no shape-based kill switch.
"""
import numpy as np
import cv2
from scipy.spatial import distance
from scipy.optimize import linear_sum_assignment

from config import SENSOR_W, SENSOR_H, G_ANCHOR, G_REACQUIRE
from data_utils import EVENT_DTYPE
from Trackers import Tracker_E_KalmanSNN, make_ccl, unpool, pool_events

EMPTY_EVENTS = np.empty(0, dtype=EVENT_DTYPE)


# =====================================================================
# Silhouette signature and thumbnail
# =====================================================================
def _acc_map(events, cx, cy, w, h):
    w, h = int(max(w, 4)), int(max(h, 4))
    x1, y1 = int(max(0, cx - w // 2)), int(max(0, cy - h // 2))
    m = (events['x'] >= x1) & (events['x'] < x1 + w) & (events['y'] >= y1) & (events['y'] < y1 + h)
    local = events[m]
    if len(local) < 10:
        return None, (x1, y1, w, h)
    acc = np.zeros((h, w), dtype=np.float32)
    lx = np.clip((local['x'] - x1).astype(int), 0, w - 1)
    ly = np.clip((local['y'] - y1).astype(int), 0, h - 1)
    np.add.at(acc, (ly, lx), np.where(local['p'] == 1, 1.0, 0.4))
    if acc.max() == 0:
        return None, (x1, y1, w, h)
    return acc / acc.max(), (x1, y1, w, h)


def thumbnail_similarity(t1, t2):
    if t1 is None or t2 is None or t1.shape != t2.shape:
        return 0.5
    return max(0.0, float(cv2.matchTemplate(t1.astype(np.float32), t2.astype(np.float32),
                                            cv2.TM_CCOEFF_NORMED)[0][0]))


def extract_silhouette_signature(events, centroid, size):
    norm, bbox = _acc_map(events, centroid[0], centroid[1], size[0], size[1])
    if norm is None:
        return None
    binary = (norm > 0.25).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 15:
        return None
    (_, _), (ow, oh), angle = cv2.minAreaRect(largest)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    perim = cv2.arcLength(largest, True)
    return {
        'angle': float(angle),
        'area': float(area),
        'aspect_ratio': float(max(ow, oh) / (min(ow, oh) + 1e-6)),
        'solidity': float(area / hull_area) if hull_area > 0 else 0.0,
        'circularity': float(4 * np.pi * area / perim ** 2) if perim > 0 else 0.0,
        'contour': largest,
        'bbox_local': bbox,
        'thumbnail': cv2.resize(norm, (32, 32), interpolation=cv2.INTER_AREA),
    }


def shape_distance(sig_t, sig_d):
    """Detection-dependent shape cost in [0, ~4]. 0.5 per term when unknown."""
    if sig_d is None:
        return 2.0
    a = abs(np.log((sig_t['aspect_ratio'] + 1e-6) / (sig_d['aspect_ratio'] + 1e-6)))
    s = abs(sig_t['solidity'] - sig_d['solidity'])
    c = abs(sig_t['circularity'] - sig_d['circularity'])
    da = abs(sig_t['angle'] - sig_d['angle']) % 90.0
    ang = min(da, 90.0 - da) / 45.0
    return float(min(a, 1.0) + s + c + ang)


# =====================================================================
# MOT engine
# =====================================================================
class MOT:
    def __init__(self, engine_factory, canvas_w=SENSOR_W, canvas_h=SENSOR_H, pool_factor=6,
                 min_det_events=50, gate_px=80.0, max_missed=5, lock_score=0.95,
                 anchor_to_detection=True, verbose=False):
        self.engine_factory = engine_factory     # callable(x, y) -> Tracker_E-like engine
        self.canvas = (canvas_w, canvas_h)
        self.p = pool_factor
        self.global_ccl = make_ccl(canvas_w, canvas_h, pool_factor)
        self.min_det_events = min_det_events
        self.gate_px = gate_px
        self.max_missed = max_missed
        self.lock_score = lock_score
        self.anchor = anchor_to_detection
        self.verbose = verbose
        self.next_id = 1
        self.tracks = {}
        self.engines = []        # every engine ever created (for SNN override statistics)

    # --- detections ------------------------------------------------------
    def _detect(self, events):
        dets = []
        if len(events) == 0:
            return dets
        for c in self.global_ccl.process_events(pool_events(events, self.p)):
            if c['count'] < self.min_det_events:
                continue
            cx, cy = unpool(c['center'][0], self.p), unpool(c['center'][1], self.p)
            sx = np.sqrt(c['var_x']) * self.p
            sy = np.sqrt(c['var_y']) * self.p
            dets.append({'centroid': (cx, cy),
                         'score': min(c['count'] / 150.0, 1.0),
                         'w': float(np.clip(4 * sx, 16, 150)),
                         'h': float(np.clip(4 * sy, 16, 150)),
                         'sig': None})
        if self.verbose:
            print(f"  [MOT] detections: {len(dets)}")
        return dets

    def _new_track(self, det, events):
        eng = self.engine_factory(det['centroid'][0], det['centroid'][1])
        self.engines.append(eng)
        nx, ny, nw, nh = eng.process_events(events)
        self.tracks[self.next_id] = {'engine': eng, 'centroid': (nx, ny), 'size': (nw, nh),
                                     'score': det['score'], 'disappeared': 0, 'signature': None}
        self.next_id += 1

    def _coast(self, tid):
        tr = self.tracks[tid]
        tr['disappeared'] += 1
        gx, gy, gw, gh = tr['engine'].process_events(EMPTY_EVENTS)
        tr.update({'centroid': (gx, gy), 'size': (gw, gh)})
        if tr['disappeared'] > self.max_missed:
            del self.tracks[tid]

    # --- main update -----------------------------------------------------
    def update(self, events):
        dets = self._detect(events)

        if not dets:
            for tid in list(self.tracks):
                self._coast(tid)
            return self.tracks

        if not self.tracks:
            for d in dets:
                self._new_track(d, events)
            return self.tracks

        t_ids = list(self.tracks)
        preds = np.array([self.tracks[t]['engine'].predicted_position() for t in t_ids])
        D_spatial = distance.cdist(preds, np.array([d['centroid'] for d in dets]))
        D_attr = np.zeros_like(D_spatial)

        any_locked = any(self.tracks[t]['signature'] is not None for t in t_ids)
        if any_locked:
            for d in dets:
                d['sig'] = extract_silhouette_signature(events, d['centroid'], (d['w'], d['h']))

        for r, tid in enumerate(t_ids):
            tr = self.tracks[tid]
            sig = tr['signature']
            for c, d in enumerate(dets):
                cost = abs(tr['score'] - d['score']) * 50.0
                if sig is not None:
                    cost += shape_distance(sig, d['sig']) * 25.0   # shape terms, up to ~100
                    sim = thumbnail_similarity(sig['thumbnail'], d['sig']['thumbnail'] if d['sig'] else None)
                    cost += (1.0 - sim) * 30.0
                D_attr[r, c] = cost

        rows, cols = linear_sum_assignment(D_spatial + D_attr)
        used_r, used_c = set(), set()
        for r, c in zip(rows, cols):
            if D_spatial[r, c] > self.gate_px:
                continue
            tid, d = t_ids[r], dets[c]
            tr = self.tracks[tid]
            eng = tr['engine']
            if self.anchor:
                eng.snn_tracker.center = d['centroid']
            nx, ny, nw, nh = eng.process_events(events)
            tr['score'] = 0.3 * d['score'] + 0.7 * tr['score']
            tr.update({'centroid': (nx, ny), 'size': (nw, nh), 'disappeared': 0})
            if tr['score'] >= self.lock_score and tr['signature'] is None:
                sig = extract_silhouette_signature(events, (nx, ny), (nw, nh))
                if sig is not None:
                    tr['signature'] = sig
                    if self.verbose:
                        print(f"  [SHAPE LOCK] id={tid} aspect={sig['aspect_ratio']:.2f} "
                              f"solidity={sig['solidity']:.2f} circ={sig['circularity']:.2f}")
            used_r.add(r); used_c.add(c)

        for r, tid in enumerate(t_ids):
            if r not in used_r:
                self._coast(tid)
        for c, d in enumerate(dets):
            if c not in used_c:
                self._new_track(d, events)
        return self.tracks


# =====================================================================
# Single-object adapter used by the benchmark
# =====================================================================
class Wrapper_G_ShapeAwareMOT:
    """
    Reports one track as the tracker output.
    reacquire="nearest" (default): start on the visible track nearest the
      start position, keep it while visible, and when it is lost switch to the
      visible track nearest the last reported position.
    reacquire="oldest": original behaviour (lowest visible track ID).
    When nothing is visible, the last position is held (the "freeze").
    """
    def __init__(self, start_x, start_y, canvas_w=SENSOR_W, canvas_h=SENSOR_H,
                 model_path=None, reacquire=None, **mot_kwargs):
        reacquire = reacquire or G_REACQUIRE                  # config default: "nearest"
        mot_kwargs.setdefault("anchor_to_detection", G_ANCHOR)  # config default: True
        kw = {} if model_path is None else {'model_path': model_path}
        factory = lambda x, y: Tracker_E_KalmanSNN(x, y, canvas_w, canvas_h, **kw)
        self.mot = MOT(factory, canvas_w, canvas_h, **mot_kwargs)
        self.reacquire = reacquire
        self.main_id = None
        self.last_known = (float(start_x), float(start_y), 64.0, 64.0)

    def snn_stats(self):
        """(SNN override frames, frames) summed over every engine G created."""
        inner = [e.snn_tracker for e in self.mot.engines]
        return sum(c.snn_override_frames for c in inner), sum(c.frames for c in inner)

    def process_events(self, events):
        tracks = self.mot.update(events)
        visible = [t for t, d in tracks.items() if d['disappeared'] == 0]
        if visible:
            if self.main_id not in visible:
                if self.reacquire == "oldest":
                    self.main_id = min(visible)
                else:
                    lx, ly = self.last_known[:2]
                    self.main_id = min(visible, key=lambda t: np.hypot(tracks[t]['centroid'][0] - lx,
                                                                      tracks[t]['centroid'][1] - ly))
            tr = tracks[self.main_id]
            self.last_known = (tr['centroid'][0], tr['centroid'][1], tr['size'][0], tr['size'][1])
        return self.last_known


# =====================================================================
# Visualiser (GIF export) - not used by the benchmark
# =====================================================================
def run_aligned_tracking(hdf5_path, video_path, transform=None, model_path=None,
                         out_gif="aligned_tracking_final.gif", show=False):
    import imageio
    from config import FRAME_US
    from data_utils import load_raw, transform_events

    from config import EVENTS_TRANSFORM
    transform = transform or EVENTS_TRANSFORM
    raw, _, _ = load_raw(hdf5_path, video_path)
    ev = transform_events(raw, transform, (int(raw['x'].max()), int(raw['y'].max())))
    W, H = SENSOR_W, SENSOR_H
    kw = {} if model_path is None else {'model_path': model_path}
    mot = MOT(lambda x, y: Tracker_E_KalmanSNN(x, y, W, H, **kw), W, H)
    frames = []
    t0, t_end = int(ev['t'][0]), int(ev['t'][-1])
    edges = np.searchsorted(ev['t'], np.arange(t0, t_end + FRAME_US, FRAME_US))
    for a, b in zip(edges[:-1], edges[1:]):
        chunk = ev[a:b]
        tracks = mot.update(chunk)
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[chunk['y'], chunk['x']] = np.where(chunk['p'][:, None] == 1, [255, 200, 100], [150, 50, 50])
        for tid, d in tracks.items():
            if d['disappeared']:
                continue
            cx, cy = d['centroid']; tw, th = d['size']
            col = (0, 255, 0) if d['signature'] is not None else (130, 130, 130)
            cv2.rectangle(img, (int(cx - tw / 2), int(cy - th / 2)), (int(cx + tw / 2), int(cy + th / 2)), col, 1)
            cv2.putText(img, str(tid), (int(cx - tw / 2), int(cy - th / 2) - 2), 0, 0.3, col, 1)
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if show:
            cv2.imshow("Tracker G", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    imageio.mimsave(out_gif, frames, fps=30)
    return out_gif


if __name__ == "__main__":
    from config import HDF5_PATH
    run_aligned_tracking(HDF5_PATH, "Cehovin/gymnastics", show=True)
