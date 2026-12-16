import numpy as np

class LaneProfile:
    def __init__(self, ref, map_api, step=4.0, default_width=3.5):
        self.step = float(step)
        self.s = np.arange(0.0, ref.length + step, step)
        n = len(self.s)
        self.width = np.full(n, default_width)
        self.left_ok = np.zeros(n, bool)
        self.right_ok = np.zeros(n, bool)
        self.junction = np.zeros(n, bool)
        self.left_off = np.full(n, default_width)
        self.right_off = np.full(n, default_width)
        xs, ys, _, _ = ref.interpolate(self.s)
        for i in range(n):
            info = map_api.lane_info(float(xs[i]), float(ys[i]))
            if info is None:
                continue
            w = float(info.width)
            self.width[i] = w
            self.left_ok[i] = bool(info.left_ok)
            self.right_ok[i] = bool(info.right_ok)
            self.junction[i] = bool(info.in_junction)
            lw = info.left_width if info.left_width else w
            rw = info.right_width if info.right_width else w
            self.left_off[i] = 0.5 * (w + lw)
            self.right_off[i] = 0.5 * (w + rw)
            
    # lookups
    def _i(self, s):
        return int(np.clip(round(s / self.step), 0, len(self.s) - 1))
    def width_at(self, s):
        return float(self.width[self._i(s)])
    def left_offset_at(self, s):
        return float(self.left_off[self._i(s)])
    def right_offset_at(self, s):
        return float(self.right_off[self._i(s)])
    def in_junction(self, s):
        return bool(self.junction[self._i(s)])
    def run_length(self, s0, flag, max_len):

        arr = getattr(self, flag)
        i0 = self._i(s0)
        n = int(np.ceil(max_len / self.step))
        seg = arr[i0:i0 + n + 1]
        if len(seg) == 0 or not seg[0]:
            return 0.0
        bad = np.where(~seg)[0]
        if len(bad) == 0:
            return float(max_len)
        return float(bad[0] * self.step)

    def next_junction(self, s0, max_len):
        i0 = self._i(s0)
        n = int(np.ceil(max_len / self.step))
        seg = self.junction[i0:i0 + n + 1]
        hit = np.where(seg)[0]
        if len(hit) == 0:
            return None
        return float(max(0.0, hit[0] * self.step - (s0 - self.s[i0])))
