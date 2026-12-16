import numpy as np

def quintic_coeffs(d0, dd0, ddd0, d1, dd1, ddd1, L):
    a0, a1, a2 = d0, dd0, ddd0 / 2.0
    L2, L3, L4, L5 = L * L, L ** 3, L ** 4, L ** 5
    A = np.array([[L3, L4, L5], [3 * L2, 4 * L3, 5 * L4], [6 * L, 12 * L2, 20 * L3]])
    b = np.array([
        d1 - (a0 + a1 * L + a2 * L2),
        dd1 - (a1 + 2 * a2 * L),
        ddd1 - 2 * a2,
    ])
    a3, a4, a5 = np.linalg.solve(A, b)
    return np.array([a0, a1, a2, a3, a4, a5])


def eval_quintic(c, s):
    d = c[0] + c[1] * s + c[2] * s ** 2 + c[3] * s ** 3 + c[4] * s ** 4 + c[5] * s ** 5
    dd = c[1] + 2 * c[2] * s + 3 * c[3] * s ** 2 + 4 * c[4] * s ** 3 + 5 * c[5] * s ** 4
    ddd = 2 * c[2] + 6 * c[3] * s + 12 * c[4] * s ** 2 + 20 * c[5] * s ** 3
    return d, dd, ddd


class LatticePlanner:
    def __init__(self, cfg, ego_half_length, ego_half_width):
        self.cfg = cfg
        self.hl = ego_half_length
        self.hw = ego_half_width
        self.prev_target = 0.0
        self.prev = None  # previous chosen path 

    def reset(self):
        self.prev_target = 0.0
        self.prev = None

    def _start_state(self, s0, d0, dd_meas):
        p = self.prev
        if p is not None and p["s"][0] <= s0 <= p["s"][-1]:
            d_plan = float(np.interp(s0, p["s"], p["d"]))
            if abs(d_plan - d0) < self.cfg.replan_threshold:
                return (d_plan, float(np.interp(s0, p["s"], p["dd"])),
                        float(np.interp(s0, p["s"], p["ddd"])))
        return d0, dd_meas, 0.0

    def candidate_offsets(self, behavior):
        c = self.cfg
        centres = [0.0] if behavior is None else [behavior["d_target"]]
        if behavior is not None and behavior["target"] != behavior["current"]:
            centres.append(behavior["d_current"])
        offs = [ctr + n for ctr in centres for n in c.nudge_offsets]
        return sorted(set(round(o, 3) for o in offs))

    def _duration(self, delta):
        c = self.cfg
        return max(c.lateral_time, float(np.sqrt(5.77 * abs(delta) / c.a_lat_max)))

    def plan(self, ref, s0, d0, heading_err, v, obstacles, lane_width, behavior=None):
        c = self.cfg
        v_plan = max(v, c.min_plan_speed)
        d_start, dd0, ddd0 = self._start_state(s0, d0, float(np.clip(np.tan(heading_err), -0.5, 0.5)))
        d_pref = 0.0 if behavior is None else behavior["d_target"]
        d_home = 0.0 if behavior is None else behavior["d_current"]

        lane_half = lane_width / 2.0
        relevant = []
        for o in obstacles:
            ahead = o["s"] > s0
            in_our_lane = abs(o["d"] - d0) < lane_half
            if o["moving"] and in_our_lane and ahead:
                continue  
            behind = (o["s"] + o["half_len"]) < (s0 - self.hl)
            if behind and abs(o["d"] - d_start) < lane_half:
                continue  
            relevant.append(o)

        Ls = {}
        offsets = self.candidate_offsets(behavior)
        for dt in offsets:
            T = self._duration(dt - d_start)
            L = float(np.clip(T * v_plan, c.min_lateral_dist, c.max_lateral_dist))
            p = self.prev
            if p is not None and abs(dt - self.prev_target) < 1e-6 and p["end_s"] > s0:
                L = max(p["end_s"] - s0, c.min_remaining_lateral)
            Ls[dt] = L
        horizon = max(c.min_horizon, c.horizon_time * v_plan, max(Ls.values()) + 10.0)
        s_rel = np.arange(0.0, horizon + 1e-6, c.ds)
        cands = []
        for dt in offsets:
            L = Ls[dt]
            coeffs = quintic_coeffs(d_start, dd0, ddd0, dt, 0.0, 0.0, L)
            d, dd, ddd = eval_quintic(coeffs, np.minimum(s_rel, L))
            d = np.where(s_rel <= L, d, dt)
            dd = np.where(s_rel <= L, dd, 0.0)
            ddd = np.where(s_rel <= L, ddd, 0.0)
            hard, violation = self._collides(s0, s_rel, d, v_plan, relevant)
            switching = abs(dt - self.prev_target) > 1e-6
            lo, hi = min(d_start, dt) - c.overshoot_tol, max(d_start, dt) + c.overshoot_tol
            overshoot = float(max(np.max(d) - hi, lo - np.min(d), 0.0))
            cost = (c.w_offset * abs(dt - d_pref)
                    + c.w_overshoot * overshoot
                    + c.w_switch * abs(dt - self.prev_target)
                    + (c.w_switch_const if switching else 0.0)  
                    + c.w_curvature * float(np.max(np.abs(ddd)))
                    + c.w_clearance * violation)
                    
            if hard:
                cost = np.inf
            cands.append({"target": dt, "s": s0 + s_rel, "d": d, "dd": dd, "ddd": ddd, "cost": cost,
                          "collide": hard, "clearance_violation": violation, "end_s": s0 + L})

        best = min(cands, key=lambda k: k["cost"])
        p = self.prev
        if (p is not None and p["end_s"] > s0 + 2.0 and abs(self.prev_target - d_start) > 0.25
                and abs(self.prev_target - d_pref) <= 1.0):
            keep = [k for k in cands if abs(k["target"] - self.prev_target) < 1e-6 and not k["collide"]]
            if keep:
                best = keep[0]
        blocked = not np.isfinite(best["cost"])
        if blocked:
            best = min(cands, key=lambda k: abs(k["target"] - d_home))
        self.prev_target = best["target"]
        self.prev = {"s": best["s"], "d": best["d"], "dd": best["dd"], "ddd": best["ddd"],
                     "end_s": best["end_s"]}

        for k in cands:
            k["x"], k["y"] = ref.frenet_to_xy(k["s"], k["d"])
        bx, by = best["x"], best["y"]
        yaw = np.arctan2(np.gradient(by), np.gradient(bx))
        out = dict(best)
        out.update({"yaw": yaw, "blocked": blocked})
        return out, cands

    def _collides(self, s0, s_rel, d, v, obstacles):
        c = self.cfg
        if not obstacles:
            return False, 0.0
        t = np.arange(0.0, c.check_time + 1e-6, c.check_dt)
        violation = 0.0
        for o in obstacles:
            v_ego = v
            if o["s"] > s0 and o["v_s"] > 0.5:
                v_ego = min(v, o["v_s"] + c.follow_closing)
            s_ego = np.minimum(v_ego * t, s_rel[-1])
            d_ego = np.interp(s_ego, s_rel, d)
            s_ego = s0 + s_ego
            s_obs = o["s"] + o["v_s"] * t
            lon = np.abs(s_ego - s_obs) - (self.hl + o["half_len"])
            lat = np.abs(d_ego - o["d"]) - (self.hw + o["half_wid"])
            if np.any((lon < c.hard_buffer) & (lat < c.hard_buffer)):
                return True, np.inf
            near = lon < c.margin_lon
            if np.any(near):
                violation = max(violation, float(np.max(c.margin_lat - lat[near])))
        return False, max(0.0, violation)
