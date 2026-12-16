import numpy as np
from scipy.ndimage import uniform_filter1d
from avstack.common.geometry import wrap_angle

class ReferencePath:
    def __init__(self, xy, ds=0.5, smooth_m=3.0):
        xy = np.asarray(xy, dtype=float)
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-3]
        xy = xy[keep]
        if len(xy) < 2:
            raise ValueError("reference path needs at least two distinct points")

        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s_raw = np.r_[0.0, np.cumsum(seg)]
        self.ds = ds
        self.s = np.arange(0.0, s_raw[-1], ds)
        x = np.interp(self.s, s_raw, xy[:, 0])
        y = np.interp(self.s, s_raw, xy[:, 1])
        win = max(1, int(round(smooth_m / ds)) | 1)
        if win > 1 and len(x) > win:
            x = uniform_filter1d(x, win, mode="nearest")
            y = uniform_filter1d(y, win, mode="nearest")
        self.x, self.y = x, y
        self.yaw = np.arctan2(np.gradient(y), np.gradient(x))
        yaw_u = np.unwrap(self.yaw)
        self._yaw_u = yaw_u
        self.kappa = np.gradient(yaw_u) / ds
        self.length = float(self.s[-1]) if len(self.s) else 0.0
        self._last_idx = None

    def project(self, px, py, hint=None, window=80, remember=False):
        n = len(self.s)
        if hint is None and remember:
            hint = self._last_idx
        if hint is None:
            lo, hi = 0, n
        else:
            lo, hi = max(0, hint - window // 4), min(n, hint + window)
        dx = self.x[lo:hi] - px
        dy = self.y[lo:hi] - py
        i = lo + int(np.argmin(dx * dx + dy * dy))

        if hint is not None and (i == lo or i == hi - 1) and 0 < i < n - 1:
            d2 = (self.x - px) ** 2 + (self.y - py) ** 2
            i = int(np.argmin(d2))
        if remember:
            self._last_idx = i

        c, s = np.cos(self.yaw[i]), np.sin(self.yaw[i])
        ex, ey = px - self.x[i], py - self.y[i]
        along = ex * c + ey * s
        d = -ex * s + ey * c

        s_val = float(self.s[i] + along)
        return s_val, float(d), i

    def interpolate(self, s):
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.length)
        x = np.interp(s, self.s, self.x)
        y = np.interp(s, self.s, self.y)
        yaw = wrap_angle(np.interp(s, self.s, self._yaw_u))
        kappa = np.interp(s, self.s, self.kappa)
        return x, y, yaw, kappa

    def frenet_to_xy(self, s, d):
        x, y, yaw, _ = self.interpolate(s)
        d = np.asarray(d, dtype=float)
        return x - d * np.sin(yaw), y + d * np.cos(yaw)

    def heading_at(self, s):
        return float(self.interpolate(s)[2])
