import math
import numpy as np
from avstack.common.geometry import wrap_angle

def _nearest(px, py, x, y):
    d2 = (x - px) ** 2 + (y - py) ** 2
    return int(np.argmin(d2))

class StanleyController:
    def __init__(self, cfg, geom):
        self.cfg = cfg
        self.g = geom
        self.prev = 0.0

    def step(self, x, y, yaw, v, path, dt):
        c, g = self.cfg, self.g
        fx = x + g.front_axle * math.cos(yaw)
        fy = y + g.front_axle * math.sin(yaw)
        px, py, pyaw = path["x"], path["y"], path["yaw"]
        i = _nearest(fx, fy, px, py)
        ex, ey = fx - px[i], fy - py[i]
        e = -ex * math.sin(pyaw[i]) + ey * math.cos(pyaw[i])
        heading_err = float(wrap_angle(pyaw[i] - yaw))

        j = min(i + 1, len(px) - 1)
        k0 = max(i - 1, 0)
        ds = max(math.hypot(px[j] - px[k0], py[j] - py[k0]), 1e-3)
        kappa = float(wrap_angle(pyaw[j] - pyaw[k0])) / ds

        delta = (heading_err
                 - math.atan2(c.k * e, max(v, 0.0) + c.k_soft)
                 + c.ff_gain * math.atan(g.wheelbase * kappa))
        return self._finish(delta, dt), e

    def _finish(self, delta, dt):
        g, c = self.g, self.cfg
        cmd = float(np.clip(delta / g.max_steer_rad, -1.0, 1.0))
        max_step = c.max_steer_rate * dt  # normalised units per second
        cmd = float(np.clip(cmd, self.prev - max_step, self.prev + max_step))
        self.prev = cmd
        return cmd

class PurePursuitController(StanleyController):
    """delta = atan(2 L sin(alpha) / Ld), Ld = clip(k_ld * v, min_ld, max_ld)."""

    def step(self, x, y, yaw, v, path, dt):
        c, g = self.cfg, self.g
        rx = x - g.rear_axle * math.cos(yaw)
        ry = y - g.rear_axle * math.sin(yaw)
        px, py = path["x"], path["y"]
        ld = float(np.clip(c.k_lookahead * v, c.min_lookahead, c.max_lookahead))
        dist = np.hypot(px - rx, py - ry)
        i0 = int(np.argmin(dist))
        ahead = np.nonzero(dist[i0:] >= ld)[0]
        j = i0 + int(ahead[0]) if len(ahead) else len(px) - 1
        alpha = float(wrap_angle(math.atan2(py[j] - ry, px[j] - rx) - yaw))
        delta = math.atan2(2.0 * g.wheelbase * math.sin(alpha), ld)

        pyaw = path["yaw"][i0]
        e = -(rx - px[i0]) * math.sin(pyaw) + (ry - py[i0]) * math.cos(pyaw)
        return self._finish(delta, dt), e

def make_lateral_controller(cfg, geom):
    if cfg.type == "pure_pursuit":
        return PurePursuitController(cfg.pure_pursuit, geom)
    return StanleyController(cfg.stanley, geom)
