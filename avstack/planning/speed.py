import math
import numpy as np

class SpeedPlanner:
    def __init__(self, cfg, ego_half_length, ego_half_width):
        self.cfg = cfg
        self.hl = ego_half_length
        self.hw = ego_half_width
        self._occ = {}

    def curvature_limit(self, ref, s0, v, v_cap):
        c = self.cfg
        look = max(30.0, v * v / (2 * c.comfort_decel) + 10.0)
        s = np.arange(s0, s0 + look, 1.0)
        _, _, _, kappa = ref.interpolate(s)
        v_curve = np.sqrt(c.max_lat_accel / np.maximum(np.abs(kappa), 1e-4))
        v_allow = np.sqrt(v_curve ** 2 + 2.0 * c.comfort_decel * (s - s0))
        return float(min(v_cap, np.min(v_allow)))

    def _zone_cap(self, v_zone, dist_to_start, inside):
        if inside or dist_to_start <= 0.0:
            return v_zone
        return math.sqrt(v_zone ** 2 + 2.0 * self.cfg.comfort_decel * dist_to_start)

    def idm(self, v, v0, gap=None, v_lead=0.0):
        c = self.cfg
        v0 = max(v0, 0.1)
        free = 1.0 - (max(v, 0.0) / v0) ** 4
        if gap is None:
            return c.max_accel * free
        dv = v - v_lead
        s_star = c.min_gap + max(0.0, v * c.time_gap + v * dv / (2.0 * math.sqrt(c.max_accel * c.comfort_decel)))
        return c.max_accel * (free - (s_star / max(gap, 0.1)) ** 2)

    def plan(self, ref, s0, v, path, obstacles, stop_lines, v_cap=None, conflicts=(), zones=(),
             d_junction=None, t=None, relax=None):

        c = self.cfg
        v_cap = c.max_speed if v_cap is None else v_cap
        v_base = max(v_cap, v - c.limit_soft_decel)
        v0 = self.curvature_limit(ref, s0, v, v_base)
        why_v0 = "cruise" if v0 >= v_cap - 0.1 else "curve"
        leaders = []  # (gap, v_lead, reason)
        relax = relax or {}
        if relax:                            
            v0 = min(v0, float(relax.get("speed", 3.0)))
            why_v0 = "creeping"


        if d_junction is not None and d_junction < c.junction_caution_dist + 40.0:
            cap = self._zone_cap(c.junction_caution_speed, d_junction - c.junction_caution_dist,
                                 d_junction <= 0.0)
            if cap < v0:
                v0, why_v0 = cap, "junction"
        for z in zones:
            if z["s_end"] < s0:
                continue
            dist = z["s_start"] - s0 - self.hl
            inside = dist <= 0.0
            v_zone = c.crosswalk_wait_speed if z["waiting"] else c.crosswalk_caution_speed
            cap = self._zone_cap(v_zone, dist - c.crosswalk_caution_dist, inside)
            if cap < v0:
                v0, why_v0 = cap, "crosswalk"
            if z["busy"] and dist > -0.5 and not relax.get("yield"):
                gap = max(dist - c.crosswalk_stop_margin, 0.0) + c.min_gap
                leaders.append((gap, 0.0, "yield: crosswalk"))

        now = 0.0 if t is None else float(t)
        for o in obstacles:
            if o.get("kind") == "pedestrian" or o.get("moving") or o.get("hits", 99) < c.occluder_min_hits:
                continue
            if o["half_len"] < c.occluder_min_half_length:
                continue
            self._occ[o["id"]] = dict(s=o["s"], half_len=o["half_len"], d=o["d"],
                                      half_wid=o["half_wid"], t=now)
        seen = {o["id"] for o in obstacles}
        for k in [k for k, m in self._occ.items() if now - m["t"] > c.occluder_memory]:
            del self._occ[k]
        for k, o in self._occ.items():
            if k not in seen and t is None:
                continue
            if o["s"] + o["half_len"] + c.occluder_after < s0 - self.hl:
                continue
            d_now = float(path["d"][0])
            d_path = float(np.interp(o["s"], path["s"], path["d"]))
            side_gap = min(abs(o["d"] - d_now), abs(o["d"] - d_path)) - o["half_wid"] - self.hw
            if side_gap > c.occluder_lateral:
                continue
            dist = (o["s"] - o["half_len"]) - s0 - self.hl
            cap = self._zone_cap(c.occluder_speed, dist - c.occluder_dist, dist <= 0.0)
            if cap < v0:
                v0, why_v0 = cap, "passing parked vehicle"

        for o in obstacles:
            if o["s"] <= s0:
                continue
            d_path = float(np.interp(o["s"], path["s"], path["d"]))
            if abs(o["d"] - d_path) < o["half_wid"] + self.hw + c.lead_lateral_margin:
                gap = o["s"] - s0 - o["half_len"] - self.hl
                if o.get("kind") != "pedestrian":
                    gap -= c.static_extra_gap * min(max(1.0 - max(o["v_s"], 0.0) / 2.0, 0.0), 1.0)
                leaders.append((max(gap, 0.1), o["v_s"], "follow #%d" % o["id"]))

        for s_stop, is_stop, state in stop_lines:
            dist = s_stop - s0 - self.hl
            if not is_stop or dist < -1.0 or relax.get("light"):
                continue
            decel = c.max_decel if state == "red" else c.yellow_decel
            if dist < v * v / (2.0 * decel):
                continue
            leaders.append((dist - c.stop_line_margin + c.min_gap, 0.0, "red light" if state == "red" else "yellow light"))

        for k in conflicts:
            if relax.get("yield") and k["t"] > float(relax.get("conflict_t", 1.5)):
                continue
            leaders.append((max(k["dist"], 0.1), 0.0, "yield #%d (%s)" % (k["id"], k["kind"])))

        a = self.idm(v, v0)
        reason = why_v0
        for gap, v_lead, why in leaders:
            a_l = self.idm(v, v0, gap, v_lead)
            if a_l < a:
                a, reason = a_l, why
        if path.get("blocked"):
            reason += " (blocked)"
        a = float(np.clip(a, -c.max_decel, c.max_accel))
        return a, {"v0": v0, "reason": reason, "n_leaders": len(leaders)}
