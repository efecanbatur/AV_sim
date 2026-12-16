import math
import numpy as np
from avstack.common.geometry import wrap_angle

VRU_KINDS = ("pedestrian", "cyclist")


def obb_overlap(c1, yaw1, h1, c2, yaw2, h2):

    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    T = len(c1)
    yaw1 = np.broadcast_to(np.asarray(yaw1, float), (T,))
    yaw2 = np.broadcast_to(np.asarray(yaw2, float), (T,))
    h1 = np.broadcast_to(np.asarray(h1, float), (T, 2))
    h2 = np.broadcast_to(np.asarray(h2, float), (T, 2))
    d = c2 - c1
    u1 = np.stack([np.cos(yaw1), np.sin(yaw1)], -1)
    v1 = np.stack([-np.sin(yaw1), np.cos(yaw1)], -1)
    u2 = np.stack([np.cos(yaw2), np.sin(yaw2)], -1)
    v2 = np.stack([-np.sin(yaw2), np.cos(yaw2)], -1)
    separated = np.zeros(T, bool)
    for a in (u1, v1, u2, v2):
        r1 = h1[:, 0] * np.abs((u1 * a).sum(1)) + h1[:, 1] * np.abs((v1 * a).sum(1))
        r2 = h2[:, 0] * np.abs((u2 * a).sum(1)) + h2[:, 1] * np.abs((v2 * a).sum(1))
        separated |= np.abs((d * a).sum(1)) > r1 + r2
    return ~separated


def point_polygon_distance(p, poly):
    p = np.asarray(p, float)
    poly = np.asarray(poly, float)
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    cross = e[:, 0] * (p[1] - a[:, 1]) - e[:, 1] * (p[0] - a[:, 0])
    if np.all(cross >= 0) or np.all(cross <= 0):
        return 0.0
    t = np.clip(((p - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0.0, 1.0)
    proj = a + e * t[:, None]
    return float(np.min(np.linalg.norm(proj - p, axis=1)))


class ConflictDetector:
    def __init__(self, cfg, ego_half_length, ego_half_width):
        self.c = cfg
        self.hl = ego_half_length
        self.hw = ego_half_width

    def detect(self, path, ref, v, objs):

        c = self.c
        if not objs:
            return []
        px, py = np.asarray(path["x"], float), np.asarray(path["y"], float)
        arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
        pyaw = np.arctan2(np.gradient(py), np.gradient(px))
        t = np.arange(0.0, c.horizon + 1e-6, c.dt)
        v_eff = max(v, c.min_ego_speed)
        
        a_ego = np.minimum(v_eff * t, arc[-1])
        ex, ey = np.interp(a_ego, arc, px), np.interp(a_ego, arc, py)
        eyaw = np.interp(a_ego, arc, np.unwrap(pyaw))
        s_ego = np.interp(a_ego, arc, np.asarray(path["s"], float))
        
        ego_c = np.stack([ex, ey], 1)
        ego_h = np.array([self.hl + c.buffer_lon, self.hw + c.buffer_lat])

        out = []
        for o in objs:
            kind = o["kind"]
            vxy = np.asarray(o["vxy"], float)
            spd = float(np.hypot(*vxy))
            vru = kind in VRU_KINDS
            if spd < c.min_object_speed:
                vxy, spd = np.zeros(2), 0.0
            if vru and spd > c.ped_speed_cap:
                vxy = vxy * (c.ped_speed_cap / spd)
                spd = c.ped_speed_cap
            xy0 = np.asarray(o["xy"], float)
            if np.hypot(*(xy0 - ego_c[0])) > c.max_range:
                continue
            vel_std = float(o.get("vel_std", 0.0))
            if not vru:
                if spd < 1.0:
                    continue  
                fast = spd >= c.fast_speed
                min_hits = c.min_hits_fast if fast else c.min_hits_vehicle
                max_std = c.max_vel_std_fast if fast else c.max_vel_std_vehicle
                if o.get("hits", 99) < min_hits or vel_std > max_std:
                    continue

                i0 = int(np.argmin(np.hypot(px - xy0[0], py - xy0[1])))
                ang = abs(float(wrap_angle(math.atan2(vxy[1], vxy[0]) - pyaw[i0])))
                if ang < math.radians(c.parallel_deg) or ang > math.radians(180.0 - c.parallel_deg):
                    continue
            pos = xy0[None, :] + t[:, None] * vxy[None, :]
            if vru:

                m = c.ped_margin + (c.ped_margin_growth + 0.5 * min(vel_std, 1.5)) * t
                r = max(o["half_len"], o["half_wid"], 0.3)
                h = np.stack([r + m, r + m], 1)
                oyaw = 0.0
            else:
                m = c.veh_margin + c.veh_margin_growth * t
                h = np.stack([o["half_len"] + m, o["half_wid"] + m], 1)
                oyaw = math.atan2(vxy[1], vxy[0])
            hit = obb_overlap(ego_c, eyaw, ego_h, pos, oyaw, h)
            if not hit.any():
                continue
            k = int(np.argmax(hit))
            dist = float(a_ego[k])
            gap = max(dist - self.hl, 0.1)
            out.append({
                "id": o["id"], "kind": kind, "s": float(s_ego[k]), "dist": dist, "t": float(t[k]),
                "a_req": v * v / (2.0 * gap) if v > 0.5 else 0.0,
            })
        out.sort(key=lambda r: r["dist"])
        return out


class CrosswalkMonitor:

    def __init__(self, cfg, ego_half_length):
        self.c = cfg
        self.hl = ego_half_length
        self._last_busy = {}  # zone key 
        self._still = {}      # pedestrian id 
        self._hist = {}       # pedestrian id 
        self._last_wait = {}  # zone key 

    def _motion(self, t, pid, p):

        c = self.c
        h = self._hist.setdefault(pid, [])
        h.append((t, np.asarray(p["xy"], float)))
        while h and t - h[0][0] > c.motion_window:
            h.pop(0)
        span = t - h[0][0]
        inst = float(np.hypot(*p["vxy"]))
        if span < 0.8 * c.motion_window:
            moving = True        
        else:
            moving = inst > c.moving_speed_hard or float(np.linalg.norm(h[-1][1] - h[0][1])) / span > c.moving_speed
        if moving:
            self._still.pop(pid, None)
            return True, 0.0
        self._still.setdefault(pid, t)
        return False, t - self._still[pid]

    def update(self, t, ref, s0, d0, idx, polys, vrus, ego_xy, lane_half=1.75, ego_half_width=1.0):

        c = self.c
        zones = []
        live = set()
        for poly in polys:
            ctr = poly.mean(axis=0)
            if np.hypot(*(ctr - ego_xy)) > c.range:
                continue
            ss, dd = [], []
            for p in poly:
                s, d, _ = ref.project(float(p[0]), float(p[1]), hint=idx, window=600)
                ss.append(s)
                dd.append(d)
            s_start, s_end = min(ss), max(ss)
            if not (min(dd) < 0.5 and max(dd) > -0.5):
                continue
            if s_end < s0 - 1.0 or s_start > s0 + c.range:
                continue
            key = (round(float(ctr[0]), 1), round(float(ctr[1]), 1))
            busy, waiting = False, False
            for p in vrus:
                if not p.get("confirmed", True):
                    continue  
                dist = point_polygon_distance(p["xy"], poly)
                if dist > c.occupy_margin:
                    continue
                pid = p.get("id")
                live.add(pid)
                moving, still_for = self._motion(t, pid, p)
                on_it = dist < 0.05
                s_p, d_p, _ = ref.project(float(p["xy"][0]), float(p["xy"][1]), hint=idx, window=600)
                hd = ref.heading_at(s_p)
                v_d = -p["vxy"][0] * np.sin(hd) + p["vxy"][1] * np.cos(hd)
                rel = d_p - d0
                clear = lane_half + ego_half_width + c.clear_margin
                beyond = abs(rel) > clear
                far = abs(rel) > clear + c.kerb_extra
                if moving:
                    if beyond and rel * v_d >= 0.0:
                        continue                  
                    busy = True
                elif far or still_for > c.patience:
      
                    waiting = True
                elif on_it:
                    busy = True 
                else:
                    waiting = True  
            if busy:
                self._last_busy[key] = t
            if waiting:
                self._last_wait[key] = t
            held = (t - self._last_busy.get(key, -1e9)) < c.hold_time
            wait_held = (t - self._last_wait.get(key, -1e9)) < c.hold_time
            zones.append({"key": key, "s_start": float(s_start), "s_end": float(s_end),
                          "busy": busy or held, "waiting": waiting or wait_held, "poly": poly})
        for d in (self._still, self._hist):
            for pid in [i for i in d if i not in live]:
                del d[pid]
        return zones
