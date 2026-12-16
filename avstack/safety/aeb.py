import numpy as np
from avstack.common.geometry import world_to_vehicle_2d

class EmergencyBrake:
    def __init__(self, cfg, ego_half_length, ego_half_width):
        self.c = cfg
        self.hl = ego_half_length
        self.hw = ego_half_width
        self.reset()

    def reset(self):
        self.until = -1.0
        self.last = {"active": False, "why": "", "dist": None}

    def check(self, t, v, pose, path, lidar_pts, heights, obstacles, conflicts):
        c = self.c
        info = {"active": False, "why": "", "dist": None}
        if not c.enabled:
            self.last = info
            return info
        hazard = None
        if v > c.min_speed:
            hazard = self._corridor(v, pose, path, lidar_pts, heights, obstacles) \
                or self._conflict(conflicts)
        if hazard is not None:
            self.until = t + c.hold_time
            info.update({"active": True, "why": hazard[0], "dist": hazard[1]})
        elif t < self.until and v > 0.3:
            info.update({"active": True, "why": "hold", "dist": None})
        self.last = info
        return info

    def _conflict(self, conflicts):
        c = self.c
        for k in conflicts:
            if k["t"] < c.conflict_ttc and k["a_req"] > c.decel_trigger:
                return ("conflict #%d %s (needs %.1f m/s2)" % (k["id"], k["kind"], k["a_req"]),
                        k["dist"] - self.hl)
        return None

    def _corridor(self, v, pose, path, pts, heights, obstacles):
        c = self.c
        if pts is None or len(pts) == 0:
            return None
        x, y, yaw = pose[:3]
        d_look = v * c.reaction_time + v * v / (2.0 * c.brake_decel) * c.safety + 6.0
        sel = (heights > c.min_height) & (heights < c.max_height) & (pts[:, 0] > 0.0) \
            & (np.hypot(pts[:, 0], pts[:, 1]) < d_look + 6.0 + self.hl)
        if not sel.any():
            return None
        P = pts[sel, :2]
        pv = world_to_vehicle_2d(x, y, yaw, np.stack([path["x"], path["y"]], axis=1))[::2]
        arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pv, axis=0).T))]

        half = self.hw + c.corridor_margin
        best_arc, hit = [], []
        for a in range(0, len(P), 512):
            blk = P[a:a + 512]
            d2 = ((blk[:, None, :] - pv[None, :, :]) ** 2).sum(-1)
            j = np.argmin(d2, axis=1)
            lat = np.sqrt(d2[np.arange(len(blk)), j])
            best_arc.append(arc[j])
            hit.append(lat < half)
        best_arc = np.concatenate(best_arc)
        hit = np.concatenate(hit)
        if hit.sum() < c.min_points:
            return None
        a_hit = np.sort(best_arc[hit])

        for i in range(len(a_hit) - c.min_points + 1):
            if a_hit[i + c.min_points - 1] - a_hit[i] < 1.5:
                dist = max(a_hit[i] - self.hl, 0.0)
                break
        else:
            return None
        v_rel = self._closing_speed(v, P[hit][np.argmin(best_arc[hit])], pose, obstacles)
        crit = (v_rel * c.reaction_time + v_rel * v_rel / (2.0 * c.brake_decel)) * c.safety
        if v_rel > 0.5 and dist < crit:
            return ("obstacle %.1f m ahead (v_rel %.1f)" % (dist, v_rel), dist)
        return None

    @staticmethod
    def _closing_speed(v, pt_vehicle, pose, obstacles):

        x, y, yaw = pose[:3]
        cy, sy = np.cos(yaw), np.sin(yaw)
        wx = x + cy * pt_vehicle[0] - sy * pt_vehicle[1]
        wy = y + sy * pt_vehicle[0] + cy * pt_vehicle[1]
        best, best_d = None, 1e9
        for o in obstacles:
            d = np.hypot(o["xy"][0] - wx, o["xy"][1] - wy)
            if d < best_d and d < max(o["half_len"], 1.5) + 1.5:
                best, best_d = o, d
        if best is not None and best["moving"] and best["v_s"] > 0.0:
            return max(v - best["v_s"], 0.0)
        return v
