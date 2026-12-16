import math
import random
import numpy as np
import carla
from avstack.sim.scenario_geom import (cumulative_s, crosswalk_axis, eta, point_at, project_on_polyline, wrap_deg)

CAR_BPS = ("vehicle.audi.a2", "vehicle.audi.tt", "vehicle.citroen.c3", "vehicle.toyota.prius",
           "vehicle.seat.leon", "vehicle.mini.cooper_s", "vehicle.nissan.micra",
           "vehicle.volkswagen.t2", "vehicle.tesla.model3", "vehicle.bmw.grandtourer",
           "vehicle.mercedes.coupe", "vehicle.dodge.charger_police", "vehicle.ford.mustang")
VAN_BPS = ("vehicle.volkswagen.t2", "vehicle.carlamotors.carlacola", "vehicle.mercedes.sprinter",
           "vehicle.ford.ambulance")

def _loc(x, y, z=0.0):
    return carla.Location(x=float(x), y=float(y), z=float(z))

class Event:
    name = "event"

    def __init__(self, d):
        self.d = d
        self.state = "armed"  
        self.actors = []
        self.note = ""

    def fail(self, why):
        self.state, self.note = "failed", why

    def update(self, ego): 
        pass

    def label(self):
        return "%s: %s%s" % (self.name, self.state, (" (%s)" % self.note) if self.note else "")

class WalkingPedestrian(Event):
    speed = 1.4

    def _spawn(self, a, b):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        z = self.d.ground_z(self.a[0], self.a[1])
        bp = random.choice(self.d.walker_bps)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        w = self.d.world.try_spawn_actor(bp, carla.Transform(_loc(self.a[0], self.a[1], z + 0.9)))
        if w is None:
            return False
        self.walker = w
        self.actors.append(w)
        self.d.env.npc_ids.append(w.id)
        u = self.b - self.a
        self.dir = u / (np.hypot(*u) or 1.0)
        self.length = float(np.hypot(*u))
        return True

    def _walk(self, speed):
        self.walker.apply_control(carla.WalkerControl(carla.Vector3D(float(self.dir[0]), float(self.dir[1]), 0.0),
                                                      float(speed), False))

    def _progress(self):
        loc = self.walker.get_location()
        return float((loc.x - self.a[0]) * self.dir[0] + (loc.y - self.a[1]) * self.dir[1])

    def _finish(self):
        for a in self.actors:
            try:
                a.destroy()
            except Exception:
                pass
        self.actors = []
        self.state = "done"


class CrossingPedestrian(WalkingPedestrian):
    name = "zebra"

    def __init__(self, d, poly, s_cw, standing=False):
        super().__init__(d)
        c, u, half_len, _ = crosswalk_axis(poly)
        a, b = c - u * (half_len + 1.0), c + u * (half_len + 1.0)
        _, lat_a, _ = project_on_polyline(d.xy, d.cs, a[0], a[1])
        if lat_a < 0:  
            a, b = b, a
        self.p_start, self.p_end = a, b
        self.s_cw, self.standing, self.forced = s_cw, standing, False
        self.name = "zebra-wait" if standing else "zebra"
        self.t_done = None

    def force(self, ego):
        self.forced = True

    def update(self, ego):
        dist = self.s_cw - ego["s"]
        if self.state == "armed":
            if self.standing:
                if 0.0 < dist < 70.0 or self.forced:
                    self.state = "active"
                    u = (self.p_end - self.p_start) / np.hypot(*(self.p_end - self.p_start))
                    if not self._spawn(self.p_start + u * 0.5, self.p_end):   # stands on the kerb
                        return self.fail("could not spawn the pedestrian")
                    self._walk(0.0)
            elif self.forced or 0.0 < dist < float(np.clip(ego["v"] * 5.0, 25.0, 55.0)):
                if not self._spawn(self.p_start, self.p_end):
                    return self.fail("could not spawn the pedestrian")
                self.state = "active"
                self._walk(self.speed)
                print("[scenario] pedestrian steps onto the zebra %.0f m ahead" % dist)
        elif self.state == "active":
            if self.standing:
                if dist < -15.0:
                    self._finish()
                return
            if self._progress() >= self.length:
                self._walk(0.0)
                if self.t_done is None:
                    self.t_done = ego["t"]
                if ego["t"] - self.t_done > 4.0:
                    self._finish()
            else:
                self._walk(self.speed)


class Jaywalker(WalkingPedestrian):
    name = "jaywalker"

    def __init__(self, d, s_cross, ttc=2.6, run_speed=3.0):
        super().__init__(d)
        self.s_cross, self.ttc, self.run = s_cross, ttc, run_speed
        self.forced = False

    def _geometry(self):
        d = self.d
        x, y, yaw = point_at(d.xy, d.cs, self.s_cross)
        right = np.array([-math.sin(yaw), math.cos(yaw)]) 
        lane = d.wp_at(self.s_cross)
        edge = d.road_edge(lane, +1)
        e = edge.transform.location
        kerb = np.array([e.x, e.y]) + right * (edge.lane_width / 2.0 + 1.6)
        n_left = d.lanes_to_the_left(lane)
        far = np.array([x, y]) - right * (n_left * 3.6 + 3.0 + 5.0)
        return kerb, far, lane, edge

    def prepare(self):
        try:
            kerb, far, lane, edge = self._geometry()
            if not self._spawn(kerb, far):
                return self.fail("could not spawn the pedestrian")
            self._walk(0.0)
            if edge.lane_type == carla.LaneType.Parking:
                self.d.spawn_vehicle(edge, 0.0, role="parked", vans=True, hand_brake=True)
            self.state = "standing"
        except Exception as e:  
            self.fail(str(e))

    def update(self, ego):
        if self.state == "armed":
            if ego["s"] > self.s_cross - 130.0:
                self.prepare()
        elif self.state == "standing":
            dist = self.s_cross - ego["s"]
            if self.forced or (0.0 < dist and eta(dist, ego["v"], 4.0) <= self.ttc):
                self.state = "active"
                self._walk(self.run)
                print("[scenario] jaywalker runs into the road, ego %.0f m away" % dist)
        elif self.state == "active":
            if self._progress() >= self.length or ego["s"] > self.s_cross + 25.0:
                self._finish()
            else:
                self._walk(self.run)

    def force(self, ego):
        if self.state in ("armed", "failed", "done", "missed"):
            self.s_cross = ego["s"] + max(30.0, ego["v"] * self.ttc)
            self.state = "armed"
            self.prepare()
        self.forced = True


class Speeder(Event):
    name = "speeder"

    def __init__(self, d, delay, kmh, behind, lane="left"):
        super().__init__(d)
        self.delay, self.kmh, self.behind, self.lane = delay, kmh, behind, lane
        self.forced = False

    def update(self, ego):
        if self.state != "armed":
            return
        if self.forced or ego["t"] >= self.delay:
            here = self.d.map.get_waypoint(_loc(ego["x"], ego["y"]), project_to_road=True)
            back = here.previous(self.behind) if here is not None else []
            if not back:
                return self.fail("no road behind the ego car")
            lane = (self.d.lane_to_left(back[0]) if self.lane == "left" else None) or back[0]
            car = self.d.spawn_vehicle(lane, self.kmh, role="speeder", speed_pct=-60.0)
            if car is None:
                return self.fail("could not spawn")
            self.actors.append(car)
            self.state = "active"
            print("[scenario] speeder (%.0f km/h) is coming up from behind" % self.kmh)

    def force(self, ego):
        self.forced = True


class RedLightRunner(Event):
    name = "red-light runner"

    def __init__(self, d, tl, s_stop, junction, kmh=45.0, spawn_dist=90.0):
        super().__init__(d)
        self.tl, self.s_stop, self.junction = tl, s_stop, junction
        self.kmh, self.spawn_dist = kmh, spawn_dist
        self.v_run = kmh / 3.6 * 0.9
        self.forced = False
        self.entry = self.exit = None

    def _pick_cross_lane(self):
        d = self.d
        x, y, yaw = point_at(d.xy, d.cs, self.s_stop + 6.0)
        ego_yaw = math.degrees(yaw)
        best, best_score = None, 1e9
        for entry, exit_ in self.junction.get_waypoints(carla.LaneType.Driving):
            ang = abs(wrap_deg(entry.transform.rotation.yaw - ego_yaw))
            if not 65.0 < ang < 115.0:
                continue
            straight = abs(wrap_deg(exit_.transform.rotation.yaw - entry.transform.rotation.yaw))
            score = straight + 0.05 * math.hypot(entry.transform.location.x - x, entry.transform.location.y - y)
            if score < best_score:
                best, best_score = (entry, exit_), score
        return best

    def update(self, ego):
        d = self.d
        if self.state != "armed":
            return
        dist = self.s_stop + 8.0 - ego["s"] 
        if dist < -5.0:
            self.state, self.note = "missed", "ego already through"
            return
        t_run = (self.spawn_dist + 8.0) / self.v_run
        t_ego = eta(dist, ego["v"], 4.0)
        green = True
        try:
            green = self.tl.get_state() == carla.TrafficLightState.Green
        except Exception:  
            pass
        window = self.forced or (green and ego["v"] > 3.0 and t_run - 2.0 <= t_ego <= t_run + 0.3)
        if not window:
            if green and t_ego < t_run - 2.0 and ego["v"] > 3.0:
                self.state, self.note = "missed", "ego was too close when the light was green"
            return
        try:
            pair = self._pick_cross_lane()
            if pair is None:
                return self.fail("no cross street at that junction")
            entry, exit_ = pair
            prev = entry.previous(self.spawn_dist)
            spawn_wp = prev[0] if prev else entry
            car = d.spawn_vehicle(spawn_wp, self.kmh, role="runner", speed_pct=-30.0,
                                  ignore_lights=True, ignore_vehicles=True, initial_speed=self.v_run)
            if car is None:
                return self.fail("could not spawn the car on the cross street")
            self.actors.append(car)
            try:
                nxt = exit_.next(60.0)
                path = [spawn_wp.transform.location, entry.transform.location, exit_.transform.location]
                if nxt:
                    path.append(nxt[0].transform.location)
                d.env.tm.set_path(car, path)
            except Exception:  
                pass
            self.state = "active"
            print("[scenario] a car is about to run its red light: %.0f m from the junction, ego ETA %.1f s"
                  % (self.spawn_dist, t_ego))
        except Exception as e:  
            self.fail(str(e))

    def force(self, ego):
        self.forced = True

class ScenarioDirector:
    def __init__(self, env, cfg, wps=None, rng=None):
        self.env, self.cfg = env, cfg
        self.sc = cfg.scenario
        self.world, self.map = env.world, env.map
        self.events = []
        self.slow_cars = []
        self.spawned = []  
        bl = self.world.get_blueprint_library()
        self.walker_bps = list(bl.filter("walker.pedestrian.*"))
        self.rng = rng or random.Random(cfg.sim.seed + 7)
        self.wps = wps if wps is not None else env.scout_route["wps"]
        self.xy = np.array([[w.transform.location.x, w.transform.location.y] for w in self.wps])
        self.cs = cumulative_s(self.xy)
        self.i_ego = 0
        self.last = {"s": 0.0, "v": 0.0, "t": 0.0}

    def wp_at(self, s):
        i = int(np.clip(np.searchsorted(self.cs, s), 0, len(self.wps) - 1))
        return self.wps[i]

    def ground_z(self, x, y):
        try:
            lp = self.world.ground_projection(_loc(x, y, 50.0), 100.0)
            if lp is not None:
                return float(lp.location.z)
        except Exception:  
            pass
        return float(self.env._ego_z)

    @staticmethod
    def _same_dir_driving(a, b):
        return (b is not None and b.lane_type == carla.LaneType.Driving and a.lane_id * b.lane_id > 0)

    def lane_to_left(self, wp):
        try:
            left = wp.get_left_lane()
        except Exception:  
            return None
        return left if self._same_dir_driving(wp, left) else None

    def lanes_to_the_left(self, wp):
        n, cur = 0, wp
        while True:
            nxt = self.lane_to_left(cur)
            if nxt is None:
                return n
            n += 1
            cur = nxt
            if n > 4:
                return n

    def road_edge(self, wp, side=+1):
        cur = wp
        for _ in range(6):
            nxt = cur.get_right_lane() if side > 0 else cur.get_left_lane()
            if nxt is None or nxt.lane_type not in (carla.LaneType.Driving, carla.LaneType.Parking,
                                                    carla.LaneType.Shoulder, carla.LaneType.Bidirectional):
                break
            if nxt.lane_type == carla.LaneType.Driving and nxt.lane_id * wp.lane_id < 0:
                break  
            cur = nxt
        return cur

    def spawn_vehicle(self, wp, kmh, role="npc", speed_pct=None, ignore_lights=False,
                      ignore_vehicles=False, initial_speed=None, vans=False, hand_brake=False):
        bl = self.world.get_blueprint_library()
        names = [n for n in (VAN_BPS if vans else CAR_BPS) if bl.filter(n)]
        bp = bl.filter(self.rng.choice(names))[0] if names else self.rng.choice(list(bl.filter("vehicle.*")))
        if bp.has_attribute("color"):
            bp.set_attribute("color", self.rng.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", role)
        tf = wp.transform
        tf = carla.Transform(_loc(tf.location.x, tf.location.y, tf.location.z + 0.3), tf.rotation)
        car = self.world.try_spawn_actor(bp, tf)
        if car is None:
            return None
        self.env.npc_ids.append(car.id)
        self.spawned.append(car)
        if hand_brake:
            car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            return car
        tm = self.env.tm
        car.set_autopilot(True, tm.get_port())
        try:
            tm.auto_lane_change(car, False)
            tm.distance_to_leading_vehicle(car, 4.0)
            tm.ignore_lights_percentage(car, 100.0 if ignore_lights else 0.0)
            tm.ignore_vehicles_percentage(car, 100.0 if ignore_vehicles else 0.0)
            if speed_pct is not None:
                tm.vehicle_percentage_speed_difference(car, float(speed_pct))
            try:
                tm.set_desired_speed(car, float(kmh))      
            except Exception:  
                pass
        except Exception:  
            pass
        if initial_speed:
            f = tf.get_forward_vector()
            car.set_target_velocity(carla.Vector3D(f.x * initial_speed, f.y * initial_speed, 0.0))
        return car

    def _lane_path(self, s0, length, offset):
        out = []
        for s in np.arange(s0, min(s0 + length, self.cs[-1]), 12.0):
            w = self.wp_at(s)
            if offset < 0:
                w = self.lane_to_left(w)
                if w is None:
                    break
            out.append(w.transform.location)
        return out

    def _slow_car(self, ahead, kmh, offset, why):
        wp = self.wp_at(ahead)
        if offset < 0:
            wp = self.lane_to_left(wp)
            if wp is None:
                return None
        car = self.spawn_vehicle(wp, kmh, role="slow", speed_pct=60.0)
        if car is None:
            return None
        try:
            path = self._lane_path(ahead, 500.0, offset)
            if len(path) > 2:
                self.env.tm.set_path(car, path)
        except Exception: 
            pass
        self.slow_cars.append(car)
        return car

    def setup(self):
        sc = self.sc
        s_end = float(self.cs[-1])
        if sc.parked_car_ahead:
            wp = self.wp_at(float(sc.parked_car_ahead))
            self.spawn_vehicle(wp, 0.0, role="parked", hand_brake=True)
        if sc.slow_car.ahead:
            self._slow_car(float(sc.slow_car.ahead), float(sc.slow_car.kmh), 0, "slow car in the ego lane")
        if sc.slow_left_car.ahead:
            self._slow_car(float(sc.slow_left_car.ahead), float(sc.slow_left_car.kmh), -1,
                           "slower car in the left lane")
        if sc.speeder.enabled:
            self.events.append(Speeder(self, float(sc.speeder.delay), float(sc.speeder.kmh),
                                       float(sc.speeder.behind)))
        n_cw = int(sc.crosswalk_pedestrians)
        found = []
        for poly in self.env.crosswalks():
            c = poly.mean(axis=0)
            s, lat, _ = project_on_polyline(self.xy, self.cs, c[0], c[1])
            if 110.0 < s < s_end - 20.0 and abs(lat) < 3.0:
                found.append((s, poly))
        found.sort(key=lambda t: t[0])
        for k, (s, poly) in enumerate(found[:n_cw]):
            try:
                self.events.append(CrossingPedestrian(self, poly, s, standing=(k % 2 == 1)))
            except Exception:  
                pass
        if sc.red_light_runner.enabled:
            self._arm_runner()
        if sc.jaywalker.enabled:
            s_j = self._plain_stretch(float(sc.jaywalker.ahead))
            if s_j is not None:
                self.events.append(Jaywalker(self, s_j, ttc=float(sc.jaywalker.ttc)))

    def _plain_stretch(self, s_min):
        s_end = float(self.cs[-1])
        bad = []
        for k, w in enumerate(self.wps):
            if w.is_junction:
                bad.append(float(self.cs[k]))
        for poly in self.env.crosswalks():
            c = poly.mean(axis=0)
            s, lat, _ = project_on_polyline(self.xy, self.cs, c[0], c[1])
            if abs(lat) < 6.0:
                bad.append(s)
        s = s_min
        while s < s_end - 40.0:
            if all(abs(s - b) > 40.0 for b in bad):
                return s
            s += 10.0
        return None

    def _arm_runner(self, kmh=None, spawn_dist=None, min_s=100.0):
        sc = self.sc
        kmh = float(sc.red_light_runner.kmh) if kmh is None else kmh
        spawn_dist = float(sc.red_light_runner.spawn_dist) if spawn_dist is None else spawn_dist
        for tl, pts in self.env._lights:
            for (x, y, yaw) in pts:
                s, lat, i = project_on_polyline(self.xy, self.cs, x, y)
                head = abs(wrap_deg(math.degrees(yaw) - math.degrees(point_at(self.xy, self.cs, s)[2])))
                if s < min_s or abs(lat) > 5.0 or head > 40.0:
                    continue
                j = next((w for k, w in enumerate(self.wps) if self.cs[k] > s and w.is_junction), None)
                if j is None:
                    continue
                junction = j.get_junction()
                if junction is None:
                    continue
                ev = RedLightRunner(self, tl, s, junction, kmh=kmh, spawn_dist=spawn_dist)
                self.events.append(ev)
                return ev
        return None

    def step(self, t, x, y, v):
        s, lat, i = project_on_polyline(self.xy, self.cs, x, y, hint=self.i_ego)
        self.i_ego = i
        ego = {"s": s, "v": v, "t": t, "lat": lat, "x": x, "y": y}
        self.last = ego
        for ev in self.events:
            if ev.state in ("done", "failed", "missed"):
                continue
            try:
                ev.update(ego)
            except Exception as e:  
                ev.fail("%s: %s" % (type(e).__name__, e))
        for car in list(self.slow_cars):
            try:
                if car.get_location().distance(_loc(x, y)) > 400.0:
                    self.slow_cars.remove(car)
            except Exception:  
                self.slow_cars.remove(car)

    def trigger(self, key):
        ego = self.last
        kind = {"j": Jaywalker, "r": RedLightRunner, "v": Speeder, "p": CrossingPedestrian}.get(key)
        if kind is None:
            return
        for ev in self.events:
            if isinstance(ev, kind) and hasattr(ev, "force"):
                ev.force(ego)
                return
        if kind is Jaywalker:
            ev = Jaywalker(self, ego["s"] + 60.0, ttc=float(self.sc.jaywalker.ttc))
            self.events.append(ev)
            ev.force(ego)
        elif kind is Speeder:
            ev = Speeder(self, 0.0, float(self.sc.speeder.kmh), 70.0)
            self.events.append(ev)
            ev.force(ego)

    def status(self):
        act = [e.label() for e in self.events if e.state not in ("done",)]
        return " | ".join(act[:4]) if act else "scenario finished"
