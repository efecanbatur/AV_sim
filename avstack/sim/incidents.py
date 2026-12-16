import math
import random
import numpy as np
from avstack.sim.scenario import (CrossingPedestrian, Jaywalker, ScenarioDirector, Speeder)
from avstack.sim.scenario_geom import project_on_polyline

FINAL = ("done", "failed", "missed")
KINDS = ("slow_car", "speeder", "jaywalker", "zebra", "runner", "parked")

def _u(rng, lohi):
    return rng.uniform(float(lohi[0]), float(lohi[1]))

class Stage(ScenarioDirector):

    def __init__(self, env, cfg, wps, rng, kind, t_created):
        super().__init__(env, cfg, wps=wps, rng=rng)
        self.kind, self.t_created, self.params = kind, t_created, {}
        self.rc = cfg.stochastic
        self.retired = False

    def build(self, force=False):
        return getattr(self, "build_" + self.kind)(force)

    def _end(self):
        return float(self.cs[-1])

    def _straight_free(self, s0, s1):
        for k, w in enumerate(self.wps):
            if s0 <= self.cs[k] <= s1 and w.is_junction:
                return False
        return True

    def build_slow_car(self, force=False):
        ahead = _u(self.rng, self.rc.ahead)
        if ahead + 40.0 > self._end() or not self._straight_free(ahead - 15.0, ahead + 15.0):
            return False
        kmh = _u(self.rng, self.rc.slow_kmh)
        car = self._slow_car(ahead, kmh, 0, "slow car in the ego lane")
        if car is None:
            return False
        self.params = {"ahead_m": round(ahead), "kmh": round(kmh)}
        if self.rng.random() < float(self.rc.slow_pair_prob):
            s2 = float(np.clip(ahead + self.rng.uniform(-6.0, 14.0), 20.0, self._end() - 30.0))
            kmh2 = kmh + self.rng.uniform(2.0, 9.0)
            if self._straight_free(s2 - 15.0, s2 + 15.0) and \
                    self._slow_car(s2, kmh2, -1, "slower car in the left lane") is not None:
                self.params.update({"left_ahead_m": round(s2), "left_kmh": round(kmh2)})
        return True

    def build_speeder(self, force=False):
        kmh = _u(self.rng, self.rc.speeder_kmh)
        behind = _u(self.rng, self.rc.speeder_behind)
        lane = "same" if self.rng.random() < float(self.rc.speeder_same_lane_prob) else "left"
        ev = Speeder(self, 0.0, kmh, behind, lane=lane)
        self.events.append(ev)
        self.params = {"kmh": round(kmh), "behind_m": round(behind), "lane": lane}
        return True

    def build_jaywalker(self, force=False):
        s = 55.0 if force else self._plain_stretch(_u(self.rng, (125.0, 185.0)))
        if s is None or s > self._end() - 25.0:
            return False
        ttc = _u(self.rng, self.rc.jaywalker_ttc)
        run = _u(self.rng, self.rc.jaywalker_speed)
        ev = Jaywalker(self, s, ttc=ttc, run_speed=run)
        self.events.append(ev)
        if force:
            ev.forced = True
        self.params = {"ahead_m": round(s), "ttc_s": round(ttc, 1), "run_ms": round(run, 1)}
        return True

    def _zebras(self, s_min):
        out = []
        for poly in self.env.crosswalks():
            c = poly.mean(axis=0)
            s, lat, _ = project_on_polyline(self.xy, self.cs, c[0], c[1])
            if s_min < s < self._end() - 15.0 and abs(lat) < 3.0:
                out.append((s, poly))
        return sorted(out, key=lambda t: t[0])

    def build_zebra(self, force=False):
        found = self._zebras(15.0 if force else 80.0)
        if not found:
            return False
        s, poly = found[0]
        waiting = (not force) and self.rng.random() < float(self.rc.ped_wait_prob)
        ev = CrossingPedestrian(self, poly, s, standing=waiting)
        ev.speed = _u(self.rng, self.rc.ped_speed)
        self.events.append(ev)
        if force:
            ev.forced = True
        self.params = {"ahead_m": round(s), "waiting": waiting, "walk_ms": round(ev.speed, 1)}
        return True

    def build_runner(self, force=False):
        kmh = _u(self.rng, self.rc.runner_kmh)
        spawn = _u(self.rng, self.rc.runner_spawn_dist)
        ev = self._arm_runner(kmh=kmh, spawn_dist=spawn, min_s=15.0 if force else 90.0)
        if ev is None:
            return False
        if force:
            ev.forced = True
        self.params = {"junction_m": round(ev.s_stop), "kmh": round(kmh), "spawn_m": round(spawn)}
        return True

    def build_parked(self, force=False):
        s = _u(self.rng, self.rc.ahead)
        if s + 40.0 > self._end() or not self._straight_free(s - 45.0, s + 30.0):
            return False
        for ss in np.arange(max(s - 45.0, 0.0), min(s + 30.0, self._end()), 10.0):
            if self.lane_to_left(self.wp_at(ss)) is None:
                return False
        car = self.spawn_vehicle(self.wp_at(s), 0.0, role="parked", hand_brake=True)
        if car is None:
            return False
        self.params = {"ahead_m": round(s)}
        return True

    def pending(self):
        return [e for e in self.events if e.state not in FINAL]

    def vehicles_near(self, x, y, dist):
        for car in self.spawned:
            try:
                loc = car.get_location()
                if math.hypot(loc.x - x, loc.y - y) < dist:
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    def active(self, x, y):
        return bool(self.pending()) or self.vehicles_near(x, y, 120.0)

    def destroy_all(self):
        for ev in self.events:
            for a in ev.actors:
                try:
                    a.destroy()
                except Exception: 
                    pass
            ev.actors = []
        for car in self.spawned:
            try:
                car.destroy()
            except Exception:  
                pass
        self.spawned, self.slow_cars = [], []
        self.retired = True

    def reap(self, x, y, dist=260.0):
        keep = []
        for car in self.spawned:
            try:
                loc = car.get_location()
                far = math.hypot(loc.x - x, loc.y - y) > dist
            except Exception: 
                far = True
            if far:
                try:
                    car.destroy()
                except Exception:  
                    pass
            else:
                keep.append(car)
        self.spawned = keep
        self.slow_cars = [c for c in self.slow_cars if c in keep]

    def record(self):
        return {"kind": self.kind, "t": round(self.t_created, 1), "params": self.params,
                "events": [{"name": e.name, "state": e.state, "note": e.note} for e in self.events]}


class StochasticDirector:

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        self.rc = cfg.stochastic
        self.rng = random.Random(int(cfg.sim.seed) * 7919 + 13)
        self.stages, self.history = [], []
        self.next_t = float(self.rc.first_incident_after)
        self.i_route, self._route_version = 0, -1
        self.last = {"t": 0.0, "x": 0.0, "y": 0.0, "v": 0.0}
        self.still_since = None
        self.n_made = 0
        self._tick = 0
        self._status = None
        self.events = []   

    def setup(self):
        pass

    def _window(self, x, y, length):
        wps = self.env.route_wps
        xy = self.env.route_xy
        if wps is None or xy is None or len(wps) < 15:
            return None
        if self._route_version != self.env.route_version:
            self._route_version, self.i_route = self.env.route_version, 0
            lo, hi = 0, len(xy)
        else:
            lo, hi = max(0, self.i_route - 5), min(len(xy), self.i_route + 150)
        d = np.hypot(xy[lo:hi, 0] - x, xy[lo:hi, 1] - y)
        i = int(np.argmin(d)) + lo
        if float(np.min(d)) > 25.0:     
            d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
            i = int(np.argmin(d))
            if float(d[i]) > 25.0:
                return None
        self.i_route = i
        seg = xy[i:]
        cs = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]) if len(seg) > 1 else np.zeros(1)
        j = int(np.searchsorted(cs, length))
        out = wps[i:i + max(j, 2)]
        return out if len(out) >= 15 else None

    def _pick_kinds(self):
        mix = {k: float(v) for k, v in self.rc.mix.items() if k in KINDS and float(v) > 0}
        kinds, weights = list(mix), list(mix.values())
        order = []
        while kinds:
            k = self.rng.choices(kinds, weights)[0]
            i = kinds.index(k)
            kinds.pop(i)
            weights.pop(i)
            order.append(k)
        return order

    def _new_incident(self, t, x, y, kinds=None, force=False):
        wps = self._window(x, y, float(self.rc.window_length))
        if wps is None:
            return None
        for kind in (kinds or self._pick_kinds()):
            st = Stage(self.env, self.cfg, wps, self.rng, kind, t)
            try:
                if st.build(force):
                    self.stages.append(st)
                    self.n_made += 1
                    print("[incident #%d] t=%.0f s: %s %s" % (self.n_made, t, kind.replace("_", " "), st.params))
                    return st
            except Exception: 
                pass
            st.destroy_all()
        return None

    def step(self, t, x, y, v):
        self._tick += 1
        self.last = {"t": t, "x": x, "y": y, "v": v}
        if t >= self.next_t:
            active = sum(1 for s in self.stages if s.active(x, y))
            if active < int(self.rc.max_active):
                made = self._new_incident(t, x, y)
                self.next_t = t + (_u(self.rng, self.rc.incident_interval) if made else 5.0)
            else:
                self.next_t = t + 4.0
        for st in list(self.stages):
            st.step(t, x, y, v)
            if st.retired:
                self.stages.remove(st)
        if self._tick % 40 == 0:
            for st in list(self.stages):
                st.reap(x, y)
                if not st.pending() and not st.spawned:
                    self._retire(st)
        self._watchdog(t, x, y, v)

    def on_teleport(self):
        for st in list(self.stages):
            self._retire(st)
        self.still_since = None
        self.next_t = self.last["t"] + float(self.rc.first_incident_after)

    def _retire(self, st):
        self.history.append(st.record())
        st.destroy_all()
        if st in self.stages:
            self.stages.remove(st)

    def _watchdog(self, t, x, y, v):
        if v > 0.3:
            self.still_since = None
            return
        if self.still_since is None:
            self.still_since = t
        if t - self.still_since > float(self.rc.stuck_after):
            n = 0
            for st in list(self.stages):
                if st.vehicles_near(x, y, 90.0) or st.pending():
                    print("[incidents] ego stuck for %.0f s: removing '%s'" % (t - self.still_since, st.kind))
                    self._retire(st)
                    n += 1
            self.still_since = t
            self.next_t = max(self.next_t, t + 10.0)

    def trigger(self, key):
        kind = {"j": "jaywalker", "r": "runner", "p": "zebra", "v": "speeder"}.get(key)
        if kind is None:
            return
        e = self.last
        st = self._new_incident(e["t"], e["x"], e["y"], kinds=[kind], force=True)
        if st is not None and kind == "speeder":
            st.events[-1].forced = True

    def status(self):
        if self._tick % 20 == 1 or self._status is None: 
            bits = []
            for st in self.stages:
                ev = [e for e in st.events if e.state not in ("done",)]
                if ev:
                    bits.append("%s: %s" % (st.kind.replace("_", " "), ev[0].state))
                elif st.vehicles_near(self.last["x"], self.last["y"], 120.0):
                    bits.append(st.kind.replace("_", " "))
            self._status = " | ".join(bits[:3])
        nxt = max(0.0, self.next_t - self.last["t"])
        head = "seed %d | #%d | next in %.0f s" % (self.cfg.sim.seed, self.n_made, nxt)
        return head + (" | " + self._status if self._status else "")

    def summary(self):
        inc = self.history + [s.record() for s in self.stages]
        return {"seed": int(self.cfg.sim.seed), "incidents": sorted(inc, key=lambda h: h["t"])}

    def close(self):
        for st in list(self.stages):
            self.history.append(st.record())
            st.destroy_all()
        self.stages = []
