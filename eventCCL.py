import os
import warnings
import numpy as np

try:  # optional compiled kernel; identical results, ~100x faster than the Python loop
    import numba
    _HAVE_NUMBA = os.environ.get("DVS_NO_NUMBA", "") == ""
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    @numba.njit(cache=True)
    def _ccl_kernel(xs, ys, ts, surf_t, surf_l, w, h, dt, next_label, recent):
        """Label every event; -1 = dropped (outside the surface). Same rules as
        the Python loop in process_events: 3x3 neighbourhood (self included),
        valid = labelled and fired within dt; 'recent' takes the valid cell with
        the largest timestamp (first in raster order on ties), else the first
        valid cell in raster order; no valid cell -> new label."""
        n = xs.shape[0]
        labels = np.empty(n, np.int64)
        dropped = 0
        for i in range(n):
            x = xs[i]; y = ys[i]; t = ts[i]
            if x < 0 or x >= w or y < 0 or y >= h:
                labels[i] = -1
                dropped += 1
                continue
            best_l = -1
            best_t = 0
            found = False
            for yy in range(max(0, y - 1), min(h, y + 2)):
                for xx in range(max(0, x - 1), min(w, x + 2)):
                    lab = surf_l[yy, xx]
                    if lab != -1 and t - surf_t[yy, xx] <= dt:
                        if not found:
                            found = True
                            best_l = lab; best_t = surf_t[yy, xx]
                            if not recent:
                                break
                        elif surf_t[yy, xx] > best_t:
                            best_l = lab; best_t = surf_t[yy, xx]
                if found and not recent:
                    break
            if not found:
                best_l = next_label
                next_label += 1
            surf_t[y, x] = t
            surf_l[y, x] = best_l
            labels[i] = best_l
        return labels, dropped, next_label


class DVSEventCCL:
    """
    Spatiotemporal clustering (event-based CCL) on a per-pixel Surface Map.

    Each event looks at its 3x3 neighbourhood. Neighbours that fired within
    `time_threshold_us` and carry a label are "valid". The event takes one
    valid neighbour's label (no Union-Find merge); otherwise it starts a new
    label. Work per event is O(1), so a batch of n events costs O(n), plus an
    optional O(k log k) sort of the k output clusters.

    Changes from the dissertation version (see CHANGES.md):
      * `resolution` must match the sensor. Events outside it are counted in
        `self.dropped` and trigger a one-time warning instead of vanishing.
      * `tie_break="recent"` (default) picks the neighbour with the most recent
        timestamp, as Algorithm 1 in the dissertation states. `"first"`
        reproduces the old behaviour (first valid neighbour in raster order).
      * Centroids are floats (no integer truncation) and each cluster also
        reports its spatial variance (`var_x`, `var_y`), still O(1) per event.
    """

    def __init__(self, resolution=(128, 128), time_threshold_us=10000,
                 min_events=10, tie_break="recent", sort_output=True, use_numba=None,
                 label_reset=100000):
        if tie_break not in ("recent", "first"):
            raise ValueError("tie_break must be 'recent' or 'first'")
        self.w, self.h = int(resolution[0]), int(resolution[1])
        self.dt = int(time_threshold_us)
        self.min_events = int(min_events)
        self.tie_break = tie_break
        self.sort_output = sort_output

        # Surface Map: [..., 0] = timestamp of last event, [..., 1] = its label
        self.surface = np.zeros((self.h, self.w, 2), dtype=np.int64)
        self.surface[:, :, 1] = -1
        self.next_label = 0
        self.dropped = 0
        self._warned = False
        self.label_reset = int(label_reset)   # labels restart after this many (tests lower it)
        self.resets = 0
        self.use_numba = _HAVE_NUMBA if use_numba is None else (use_numba and _HAVE_NUMBA)

    def _process_numba(self, events):
        if len(events) == 0:
            return []
        xs = np.ascontiguousarray(events['x'], dtype=np.int64)
        ys = np.ascontiguousarray(events['y'], dtype=np.int64)
        ts = np.ascontiguousarray(events['t'], dtype=np.int64)
        st = np.ascontiguousarray(self.surface[:, :, 0])
        sl = np.ascontiguousarray(self.surface[:, :, 1])
        labels, dropped, self.next_label = _ccl_kernel(
            xs, ys, ts, st, sl, self.w, self.h, self.dt, self.next_label, self.tie_break == "recent")
        self.surface[:, :, 0] = st
        self.surface[:, :, 1] = sl
        if dropped:
            self.dropped += int(dropped)
            if not self._warned:
                bad = np.flatnonzero(labels == -1)[0]
                warnings.warn(
                    f"DVSEventCCL: event at ({xs[bad]},{ys[bad]}) is outside the "
                    f"{self.w}x{self.h} surface and was dropped. Pass the real "
                    f"sensor size as `resolution`.", RuntimeWarning)
                self._warned = True
        keep = labels >= 0
        labels, xs, ys = labels[keep], xs[keep].astype(np.float64), ys[keep].astype(np.float64)
        if len(labels) == 0:
            return []
        # clusters in order of first appearance (= dict order of the Python loop)
        uniq, first, inv, counts = np.unique(labels, return_index=True, return_inverse=True,
                                             return_counts=True)
        sx = np.bincount(inv, xs); sy = np.bincount(inv, ys)
        sxx = np.bincount(inv, xs * xs); syy = np.bincount(inv, ys * ys)
        results = []
        for k in np.argsort(first, kind="stable"):
            n = int(counts[k])
            if n > self.min_events:
                cx, cy = sx[k] / n, sy[k] / n
                results.append({'id': int(uniq[k]), 'center': (float(cx), float(cy)), 'count': n,
                                'var_x': max(float(sxx[k] / n - cx * cx), 0.0),
                                'var_y': max(float(syy[k] / n - cy * cy), 0.0)})
        return results

    def process_events(self, events):
        """
        Input: structured array with fields x, y, t (time-ordered).
        Output: list of {'id', 'center', 'count', 'var_x', 'var_y'} for
        clusters with more than `min_events` events in this batch.
        """
        if self.use_numba:
            results = self._process_numba(events)
            if self.sort_output:
                results.sort(key=lambda c: c['count'], reverse=True)
            if self.next_label > self.label_reset:
                self.next_label = 0
                self.surface[:, :, 1] = -1
                self.resets += 1
            return results

        active = {}
        surface = self.surface
        w, h, dt = self.w, self.h, self.dt
        recent = self.tie_break == "recent"

        for e in events:
            x, y, t = int(e['x']), int(e['y']), int(e['t'])
            if not (0 <= x < w and 0 <= y < h):
                self.dropped += 1
                if not self._warned:
                    warnings.warn(
                        f"DVSEventCCL: event at ({x},{y}) is outside the "
                        f"{w}x{h} surface and was dropped. Pass the real "
                        f"sensor size as `resolution`.", RuntimeWarning)
                    self._warned = True
                continue

            x0, x1 = max(0, x - 1), min(w, x + 2)
            y0, y1 = max(0, y - 1), min(h, y + 2)
            region = surface[y0:y1, x0:x1]
            valid = ((t - region[:, :, 0]) <= dt) & (region[:, :, 1] != -1)

            if valid.any():
                if recent:
                    # most temporally recent valid neighbour (<= 9 cells)
                    ts = np.where(valid, region[:, :, 0], np.iinfo(np.int64).min)
                    iy, ix = np.unravel_index(int(np.argmax(ts)), ts.shape)
                    label = int(region[iy, ix, 1])
                else:
                    label = int(region[valid, 1][0])
            else:
                label = self.next_label
                self.next_label += 1

            surface[y, x, 0] = t
            surface[y, x, 1] = label

            s = active.get(label)
            if s is None:
                s = active[label] = [0.0, 0.0, 0.0, 0.0, 0]  # sx, sy, sxx, syy, n
            s[0] += x; s[1] += y; s[2] += x * x; s[3] += y * y; s[4] += 1

        results = []
        for label, (sx, sy, sxx, syy, n) in active.items():
            if n > self.min_events:
                cx, cy = sx / n, sy / n
                results.append({
                    'id': label,
                    'center': (cx, cy),
                    'count': n,
                    'var_x': max(sxx / n - cx * cx, 0.0),
                    'var_y': max(syy / n - cy * cy, 0.0),
                })

        if self.sort_output:
            results.sort(key=lambda c: c['count'], reverse=True)

        # Periodic label reset (amortised O(1) per new label).
        if self.next_label > self.label_reset:
            self.next_label = 0
            surface[:, :, 1] = -1
            self.resets += 1

        return results
