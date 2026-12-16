from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

class Track:
    _next_id = 1

    def __init__(self, z, size, label, cfg):
        self.id = Track._next_id
        Track._next_id += 1
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([cfg.r_pos ** 2, cfg.r_pos ** 2, cfg.init_vel_std ** 2, cfg.init_vel_std ** 2])
        self.size = np.array(size, dtype=float) 
        self.labels = Counter()
        if label != "unknown":
            self.labels[label] += 1
        self.hits = 1
        self.misses = 0
        self.age = 0
        self.confirmed = False
    @property
    def label(self):
        return self.labels.most_common(1)[0][0] if self.labels else "unknown"
    @property
    def kind(self):
        L = self.labels
        veh = L["car"] + L["truck"] + L["bus"]
        ped = L["person"]
        bike = L["bicycle"] + L["motorcycle"]
        if ped >= 2 and ped >= veh:
            return "pedestrian"
        if bike >= 2 and bike > veh:
            return "cyclist"
        if veh >= 1:
            return "vehicle"
        if L["pedestrian_like"] >= 3 and max(self.size) < 1.3:
            return "pedestrian"
        if ped or bike:
            return "pedestrian" if ped else "cyclist"
        return "vehicle" if max(self.size) > 2.4 else "unknown"

    @property
    def camera_confirmed(self):
        return self.labels["person"] + self.labels["bicycle"] >= 2

    @property
    def speed(self):
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def vel_std(self):
        return float(np.sqrt(max(self.P[2, 2], self.P[3, 3])))


class MultiObjectTracker:
    def __init__(self, cfg, dt):
        self.cfg = cfg
        self.dt = dt
        self.tracks = []
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        self._GG = G @ G.T
        self.Q = self._GG * cfg.q_accel ** 2
        self.Q_ped = self._GG * cfg.get("q_accel_vru", cfg.q_accel * 2.0) ** 2
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        self.R = np.eye(2) * cfg.r_pos ** 2

    def step(self, detections):
        c = self.cfg
        for t in self.tracks:
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + (self.Q_ped if t.kind in ("pedestrian", "cyclist") else self.Q)
            t.age += 1

        unmatched_dets = set(range(len(detections)))
        if self.tracks and detections:
            tx = np.array([t.x[:2] for t in self.tracks])
            dx = np.array([d["xy"] for d in detections])
            cost = np.linalg.norm(tx[:, None, :] - dx[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(cost)
            matched_tracks = set()
            for r, ci in zip(rows, cols):
                if cost[r, ci] > c.gate:
                    continue
                self._update(self.tracks[r], detections[ci])
                matched_tracks.add(r)
                unmatched_dets.discard(ci)
            for r, t in enumerate(self.tracks):
                if r not in matched_tracks:
                    t.misses += 1
        else:
            for t in self.tracks:
                t.misses += 1

        for ci in unmatched_dets:
            d = detections[ci]
            self.tracks.append(Track(d["xy"], d["size"], d["label"], c))

        mature_hits = c.get("mature_hits", 15)
        mature_misses = c.get("max_misses_mature", c.max_misses)
        self.tracks = [t for t in self.tracks
                       if t.misses <= (mature_misses if t.hits >= mature_hits else c.max_misses)]
        return [t for t in self.tracks if t.confirmed]

    def _update(self, t, det):
        z = np.asarray(det["xy"], dtype=float)
        y = z - self.H @ t.x
        S = self.H @ t.P @ self.H.T + self.R
        K = t.P @ self.H.T @ np.linalg.inv(S)
        t.x = t.x + K @ y
        t.P = (np.eye(4) - K @ self.H) @ t.P
        a = self.cfg.size_smoothing
        t.size = (1 - a) * t.size + a * np.asarray(det["size"], dtype=float)
        if det["label"] != "unknown":
            t.labels[det["label"]] += 1
        t.hits += 1
        t.misses = 0
        if t.hits >= self.cfg.min_hits:
            t.confirmed = True
