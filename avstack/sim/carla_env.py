import math
import os
import queue
import random
import sys
import numpy as np
import carla
from avstack.common.geometry import transform_matrix
from avstack.sim.frame import (EgoGeometry, GnssSample, GroundTruth, ImuSample, LaneInfo, SensorFrame, StopLine)
from avstack.sim.scenario_geom import split_crosswalks, wrap_deg

def _carla_tf(d):
    return carla.Transform(
        carla.Location(x=float(d.get("x", 0.0)), y=float(d.get("y", 0.0)), z=float(d.get("z", 0.0))),
        carla.Rotation(pitch=float(d.get("pitch", 0.0)), yaw=float(d.get("yaw", 0.0)),
                       roll=float(d.get("roll", 0.0))),
    )

def sensor_matrix(d):
    return transform_matrix(d.get("x", 0.0), d.get("y", 0.0), d.get("z", 0.0),
                            d.get("roll", 0.0), d.get("pitch", 0.0), d.get("yaw", 0.0))

class CarlaEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        sim = cfg.sim
        random.seed(sim.seed)
        self.rng = np.random.default_rng(sim.seed)

        self.client = carla.Client(sim.host, sim.port)
        self.client.set_timeout(60.0)
        world = self.client.get_world()
        if sim.town and sim.town not in world.get_map().name:
            world = self.client.load_world(sim.town)
        self.world = world
        self.map = world.get_map()
        print("[env] map:", self.map.name)

        self._orig_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = sim.dt
        world.apply_settings(settings)

        self.tm = self.client.get_trafficmanager(sim.tm_port)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(sim.seed)
        self.tm.set_global_distance_to_leading_vehicle(2.5)

        self.stoch = bool(cfg.get("stochastic", {}).get("enabled", False))
        self.ego = None
        self.sensors = []
        self.npc_ids = []
        self.collisions = []
        self.director = None
        self._walkers = []
        self.scout_route = None
        self._first_route = None
        self._queues = {}
        self._prev_yaw = None
        self._ego_z = 0.0
        self._sim_t = 0.0
        self.route_wps, self.route_xy, self.route_version = None, None, 0
        self._orig_weather = None
        try:
            self._grp = self._make_route_planner()
            self._cache_traffic_lights()
            self._cache_crosswalks()
            if self.stoch:
                self._randomize_run()
            self._scout()
            self._spawn_ego()
            self.route_wps, self.route_xy = self.scout_route["wps"], self.scout_route["xy"]
            self._spawn_sensors()
            self._spawn_traffic()
            self._spawn_walkers()
            if cfg.scenario.enabled:
                if self.stoch:
                    from avstack.sim.incidents import StochasticDirector
                    self.director = StochasticDirector(self, cfg)
                else:
                    from avstack.sim.scenario import ScenarioDirector
                    self.director = ScenarioDirector(self, cfg)
                self.director.setup()
            for _ in range(3):
                self.world.tick()
            self._drain_queues()
            self.geom = self._read_geometry()
        except Exception:
            self.close()
            raise

    def _randomize_run(self):
        rc = self.cfg.stochastic
        r = random.Random(int(self.cfg.sim.seed) + 101)
        self.cfg.traffic.vehicles = r.randint(int(rc.vehicles[0]), int(rc.vehicles[1]))
        self.cfg.traffic.walkers = r.randint(int(rc.walkers[0]), int(rc.walkers[1]))
        self.cfg.traffic.speed_difference_pct = r.uniform(float(rc.traffic_speed_diff[0]), float(rc.traffic_speed_diff[1]))
        if rc.get("weather", False):
            try:
                self._orig_weather = self.world.get_weather()
                w = carla.WeatherParameters(
                    cloudiness=r.uniform(0.0, 70.0), precipitation=r.choice([0.0, 0.0, r.uniform(5.0, 45.0)]),
                    precipitation_deposits=r.uniform(0.0, 40.0), wind_intensity=r.uniform(0.0, 40.0),
                    fog_density=r.choice([0.0, 0.0, r.uniform(2.0, 15.0)]),
                    sun_altitude_angle=r.uniform(25.0, 80.0), sun_azimuth_angle=r.uniform(0.0, 360.0))
                self.world.set_weather(w)
            except Exception:  
                pass

    def _personalise_traffic(self, ids):
        rc = self.cfg.stochastic
        r = random.Random(int(self.cfg.sim.seed) + 202)
        n = {"fast": 0, "slow": 0, "red": 0}
        for aid in ids:
            car = self.world.get_actor(aid)
            if car is None:
                continue
            x = r.random()
            try:
                if x < float(rc.traffic_speeders):
                    self.tm.vehicle_percentage_speed_difference(car, -r.uniform(*[float(v) for v in rc.traffic_speeder_over]))
                    n["fast"] += 1
                elif x < float(rc.traffic_speeders) + float(rc.traffic_slowpokes):
                    self.tm.vehicle_percentage_speed_difference(car, r.uniform(*[float(v) for v in rc.traffic_slow_under]))
                    n["slow"] += 1
                if r.random() < float(rc.traffic_red_runners):
                    self.tm.ignore_lights_percentage(car, r.uniform(60.0, 100.0))
                    n["red"] += 1
                self.tm.distance_to_leading_vehicle(car, r.uniform(1.0, 4.0))
            except Exception: 
                return

    def _spawn_ego(self):
        vc = self.cfg.vehicle
        bl = self.world.get_blueprint_library()
        bps = bl.filter(vc.blueprint)
        if not bps:
            bps = bl.filter("vehicle.audi.etron")
        bp = bps[0]
        bp.set_attribute("role_name", "hero")
        if vc.get("color") and bp.has_attribute("color"):
            try:
                bp.set_attribute("color", str(vc.color))
            except RuntimeError:
                pass

        spawns = self.map.get_spawn_points()
        if vc.spawn_index is not None and vc.spawn_index >= 0:
            order = [spawns[vc.spawn_index % len(spawns)]]
        elif self._scout_start is not None:
            order = [self._scout_start] + self._scenario_friendly_spawns(spawns)
        else:
            order = self._scenario_friendly_spawns(spawns)
        for sp in order:
            self.ego = self.world.try_spawn_actor(bp, sp)
            if self.ego is not None:
                break
        if self.ego is None:
            raise RuntimeError("could not spawn the ego vehicle")
        self.ego_spawn = sp
        self._ego_z = sp.location.z
        if self.scout_route is None or sp is not self._scout_start:

            self.scout_route = self._follow_route(self.map.get_waypoint(sp.location), self.cfg.scenario.route_length)
            self._first_route = None

    def _scenario_friendly_spawns(self, spawns):
        good, rest = [], []
        for sp in spawns:
            wp = self.map.get_waypoint(sp.location)
            ok = wp is not None
            if ok:
                probe = wp
                for _ in range(8):
                    left = probe.get_left_lane()
                    if (probe.is_junction or left is None or left.lane_type != carla.LaneType.Driving
                            or left.lane_id * probe.lane_id <= 0
                            or probe.lane_change not in (carla.LaneChange.Left, carla.LaneChange.Both)):
                        ok = False
                        break
                    nxt = probe.next(10.0)
                    if not nxt:
                        ok = False
                        break
                    probe = nxt[0]
            (good if ok else rest).append(sp)
        random.shuffle(good)
        random.shuffle(rest)
        return good + rest

    def _spawn_sensors(self):
        sc = self.cfg.sensors
        bl = self.world.get_blueprint_library()
        dt = self.cfg.sim.dt

        cam = bl.find("sensor.camera.rgb")
        cam.set_attribute("image_size_x", str(sc.camera.width))
        cam.set_attribute("image_size_y", str(sc.camera.height))
        cam.set_attribute("fov", str(sc.camera.fov))
        self._attach("camera", cam, sc.camera)

        lid = bl.find("sensor.lidar.ray_cast")
        for k in ("channels", "range", "points_per_second", "upper_fov", "lower_fov",
                  "dropoff_general_rate", "noise_stddev"):
            lid.set_attribute(k, str(sc.lidar[k]))
        lid.set_attribute("rotation_frequency", str(1.0 / dt))  # one full sweep per tick
        self._attach("lidar", lid, sc.lidar)

        imu = bl.find("sensor.other.imu")
        for axis in "xyz":
            imu.set_attribute("noise_accel_stddev_" + axis, str(sc.imu.noise_accel_std))
            imu.set_attribute("noise_gyro_stddev_" + axis, str(sc.imu.noise_gyro_std))
        imu.set_attribute("noise_gyro_bias_z", str(sc.imu.noise_gyro_bias_z))
        self._attach("imu", imu, sc.imu)

        gnss = bl.find("sensor.other.gnss")
        geo0 = self.map.transform_to_geolocation(carla.Location())
        lat_deg = sc.gnss.noise_std_m / 111320.0
        lon_deg = sc.gnss.noise_std_m / (111320.0 * math.cos(math.radians(geo0.latitude)))
        gnss.set_attribute("noise_lat_stddev", str(lat_deg))
        gnss.set_attribute("noise_lon_stddev", str(lon_deg))
        gnss.set_attribute("noise_seed", str(self.cfg.sim.seed))
        self._attach("gnss", gnss, sc.gnss)

        col = bl.find("sensor.other.collision")
        col_actor = self.world.spawn_actor(col, carla.Transform(), attach_to=self.ego)
        col_actor.listen(lambda e: self.collisions.append(
            (e.frame, e.other_actor.type_id if e.other_actor is not None else "static")))
        self.sensors.append(col_actor)

    def _attach(self, name, bp, mount):
        actor = self.world.spawn_actor(bp, _carla_tf(mount), attach_to=self.ego)
        q = queue.Queue()
        actor.listen(q.put)
        self._queues[name] = q
        self.sensors.append(actor)

    _scout_start = None

    def _follow_route(self, wp, length, step=2.0):
        wps, cur, dist = [wp], wp, 0.0
        yaw0 = wp.transform.rotation.yaw
        while dist < length:
            nxt = cur.next(step)
            if not nxt:
                break
            cur = min(nxt, key=lambda w: abs(wrap_deg(w.transform.rotation.yaw - cur.transform.rotation.yaw)))
            if abs(wrap_deg(cur.transform.rotation.yaw - yaw0)) > 35.0:
                break    
            wps.append(cur)
            dist += step
        xy = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
        return {"wps": wps, "xy": xy}

    def _left_ok(self, wp):
        try:
            left = wp.get_left_lane()
        except RuntimeError:
            return False
        return (left is not None and left.lane_type == carla.LaneType.Driving and left.lane_id * wp.lane_id > 0
                and wp.lane_change in (carla.LaneChange.Left, carla.LaneChange.Both))

    def _score_route(self, wps):
        xy = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
        plain = [w for w in wps if not w.is_junction]
        left_frac = sum(self._left_ok(w) for w in plain) / max(len(plain), 1)
        lights = 0
        for tl, pts in self._lights:
            for x, y, _ in pts:
                if np.min(np.hypot(xy[:, 0] - x, xy[:, 1] - y)) < 5.0:
                    lights += 1
                    break
        cw = 0
        for poly in self._crosswalk_polys:
            c = poly.mean(axis=0)
            if np.min(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1])) < 3.0:
                cw += 1
        return 3.0 * left_frac + min(lights, 2) + 0.7 * min(cw, 2), (left_frac, lights, cw)

    def _scout(self):
        sc = self.cfg.scenario
        self._scout_start = None
        if not sc.scout:
            return
        spawns = list(self.map.get_spawn_points())
        random.shuffle(spawns)
        found = []
        for sp in spawns[: int(sc.scout_candidates)]:
            wp = self.map.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp is None or wp.is_junction:
                continue
            route = self._follow_route(wp, sc.route_length)
            if len(route["wps"]) < 0.9 * sc.route_length / 2.0:
                continue
            score, info = self._score_route(route["wps"])
            found.append((score, sp, route, info))
        if not found:
            return
        found.sort(key=lambda t: -t[0])
        if self.stoch:     
            k = max(1, int(self.cfg.stochastic.get("scout_top_k", 6)))
            best = random.choice(found[:k])
        else:
            best = found[0]
        score, sp, route, (left_frac, lights, cw) = best
        wp0 = route["wps"][0].transform
        self._scout_start = carla.Transform(carla.Location(x=wp0.location.x, y=wp0.location.y, z=wp0.location.z + 0.3),
                                            wp0.rotation)
        self.scout_route = route
        self._first_route = route["xy"]

    def _cache_crosswalks(self):
        try:
            pts = [(l.x, l.y) for l in self.map.get_crosswalks()]
        except RuntimeError:
            pts = []
        self._crosswalk_polys = split_crosswalks(pts)

    def crosswalks(self):
        return self._crosswalk_polys

    def _spawn_walkers(self):
        n = int(self.cfg.traffic.walkers)
        if n <= 0:
            return
        bl = self.world.get_blueprint_library()
        walker_bps = list(bl.filter("walker.pedestrian.*"))
        ctrl_bp = bl.find("controller.ai.walker")
        for _ in range(n * 3):
            if len(self._walkers) >= n:
                break
            loc = self.world.get_random_location_from_navigation()
            if loc is None or loc.distance(self.ego.get_location()) < 25.0:
                continue
            bp = random.choice(walker_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            if bp.has_attribute("speed"):
                bp.set_attribute("speed", bp.get_attribute("speed").recommended_values[1])
            w = self.world.try_spawn_actor(bp, carla.Transform(loc))
            if w is None:
                continue
            c = self.world.try_spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
            if c is None:
                w.destroy()
                continue
            self._walkers.append((w, c))
            self.npc_ids += [w.id, c.id]
        self.world.tick()      
        for w, c in self._walkers:
            try:
                c.start()
                c.go_to_location(self.world.get_random_location_from_navigation())
                c.set_max_speed(1.0 + random.random() * 0.8)
            except RuntimeError:
                pass

    def _spawn_traffic(self):
        tc = self.cfg.traffic
        if tc.vehicles <= 0:
            return
        bl = self.world.get_blueprint_library()
        bps = [b for b in bl.filter("vehicle.*")
               if not tc.four_wheels_only or int(b.get_attribute("number_of_wheels")) == 4]
        spawns = self.map.get_spawn_points()
        ego_loc = self.ego.get_location()
        spawns = [s for s in spawns if s.location.distance(ego_loc) > 20.0]
        if self.scout_route is not None:   
            xy = self.scout_route["xy"][:130]
            spawns = [s for s in spawns
                      if np.min(np.hypot(xy[:, 0] - s.location.x, xy[:, 1] - s.location.y)) > 14.0]
        random.shuffle(spawns)
        SpawnActor = carla.command.SpawnActor
        SetAutopilot = carla.command.SetAutopilot
        FutureActor = carla.command.FutureActor
        batch = []
        
        for sp in spawns[: tc.vehicles]:
            bp = random.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "autopilot")
            batch.append(SpawnActor(bp, sp).then(SetAutopilot(FutureActor, True, self.tm.get_port())))
            
        for r in self.client.apply_batch_sync(batch, True):
            if not r.error:
                self.npc_ids.append(r.actor_id)
                
        self.tm.global_percentage_speed_difference(float(tc.speed_difference_pct))
        self._n_traffic = len(self.npc_ids)
        if self.stoch:
            self._personalise_traffic(list(self.npc_ids))

    def _make_route_planner(self):
        root = os.path.expanduser(self.cfg.sim.carla_root)
        agents_path = os.path.join(root, "PythonAPI", "carla")
        if os.path.isdir(agents_path) and agents_path not in sys.path:
            sys.path.append(agents_path)
        try:
            from agents.navigation.global_route_planner import GlobalRoutePlanner
        except ImportError as e:
            raise RuntimeError("could not import CARLA's route planner from %s (%s)" % (agents_path, e))
        return GlobalRoutePlanner(self.map, self.cfg.route.sampling)

    def _cache_traffic_lights(self):
        self._lights = []
        for tl in self.world.get_actors().filter("traffic.traffic_light"):
            try:
                wps = tl.get_stop_waypoints()
            except RuntimeError:
                wps = []
            pts = [(w.transform.location.x, w.transform.location.y, math.radians(w.transform.rotation.yaw))
                   for w in wps]
            if pts:
                self._lights.append((tl, pts))

    def _read_geometry(self):
        bb = self.ego.bounding_box.extent
        pc = self.ego.get_physics_control()
        w = pc.wheels
        tf = self.ego.get_transform()
        fwd = tf.get_forward_vector()
        loc = tf.location

        def along(p):  
            return ((p.x / 100.0 - loc.x) * fwd.x + (p.y / 100.0 - loc.y) * fwd.y
                    + (p.z / 100.0 - loc.z) * fwd.z)

        front = (along(w[0].position) + along(w[1].position)) / 2.0
        rear = -(along(w[2].position) + along(w[3].position)) / 2.0
        wheelbase = front + rear
        if not 1.5 < wheelbase < 5.0:
            front, rear, wheelbase = 1.3, 1.3, 2.6
        max_steer = math.radians(w[0].max_steer_angle)
        return EgoGeometry(bb.x, bb.y, wheelbase, front, rear, max_steer)

    def _drain_queues(self):
        for q in self._queues.values():
            while not q.empty():
                q.get_nowait()

    def tick(self):
        if self.director is not None:
            tf = self.ego.get_transform()
            vel = self.ego.get_velocity()
            self.director.step(self._sim_t, tf.location.x, tf.location.y,
                               math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2))
        self._sim_t += self.cfg.sim.dt
        frame = self.world.tick()
        data = {}
        for name, q in self._queues.items():
            while True:
                try:
                    item = q.get(timeout=self.cfg.sim.sensor_timeout)
                except queue.Empty:
                    raise RuntimeError("sensor '%s' sent nothing for frame %d" % (name, frame))
                if item.frame >= frame:
                    data[name] = item
                    break
        return self._to_frame(frame, data)

    def _to_frame(self, frame, d):
        snap_t = d["imu"].timestamp
        img = d["camera"]
        image = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
        lidar = np.frombuffer(d["lidar"].raw_data, dtype=np.float32).reshape(-1, 4).copy()
        im = d["imu"]
        imu = ImuSample(np.array([im.accelerometer.x, im.accelerometer.y, im.accelerometer.z]),
                        np.array([im.gyroscope.x, im.gyroscope.y, im.gyroscope.z]),
                        float(im.compass))
        gnss = GnssSample(d["gnss"].latitude, d["gnss"].longitude)

        tf = self.ego.get_transform()
        self._ego_z = tf.location.z
        vel = self.ego.get_velocity()
        fwd = tf.get_forward_vector()
        v = vel.x * fwd.x + vel.y * fwd.y + vel.z * fwd.z
        yaw = math.radians(tf.rotation.yaw)
        dt = self.cfg.sim.dt
        yaw_rate = 0.0 if self._prev_yaw is None else \
            ((yaw - self._prev_yaw + math.pi) % (2 * math.pi) - math.pi) / dt
        self._prev_yaw = yaw
        gt = GroundTruth(tf.location.x, tf.location.y, yaw, v, yaw_rate)

        ws = self.cfg.sensors.wheel_speed
        wheel = v * ws.scale + self.rng.normal(0.0, ws.noise_std)

        if self.cfg.sim.follow_spectator:
            self._follow(tf)
        try:
            limit = self.ego.get_speed_limit() / 3.6     
        except RuntimeError:
            limit = 0.0
        return SensorFrame(frame, snap_t, image, lidar, imu, gnss, wheel, gt, limit if limit > 1.0 else None)

    def _follow(self, tf):
        fwd = tf.get_forward_vector()
        loc = carla.Location(x=tf.location.x - 8.0 * fwd.x, y=tf.location.y - 8.0 * fwd.y,
                             z=tf.location.z + 4.0)
        self.world.get_spectator().set_transform(
            carla.Transform(loc, carla.Rotation(pitch=-18.0, yaw=tf.rotation.yaw)))

    def apply_control(self, throttle, steer, brake):
        self.ego.apply_control(carla.VehicleControl(
            throttle=float(throttle), steer=float(steer), brake=float(brake)))

    def plan_route(self, x, y):
        if self._first_route is not None:
            pts, self._first_route = self._first_route, None
            self.route_wps, self.route_xy = self.scout_route["wps"], pts
            self.route_version += 1
            return pts
        rc = self.cfg.route
        start = carla.Location(x=x, y=y, z=self._ego_z)
        spawns = self.map.get_spawn_points()
        cands = []
        for _ in range(40):
            dest = random.choice(spawns).location
            if dest.distance(start) < rc.min_distance:
                continue
            try:
                route = self._grp.trace_route(start, dest)
            except Exception:  
                continue
            if len(route) < 10:
                continue
            pts = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in route])
            length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            if length < rc.min_length:
                continue
            wps = [w for w, _ in route]
            score, _ = self._score_route(wps)
            cands.append((score, pts, length, wps))
            if self.stoch:
                if len(cands) >= 8:
                    break    
            elif score > 3.0:
                break 
        if not cands:
            wp = self.map.get_waypoint(start, project_to_road=True, lane_type=carla.LaneType.Driving)
            r = self._follow_route(wp, 300.0)
            if len(r["wps"]) < 8:
                raise RuntimeError("could not find a route")
            self.route_wps, self.route_xy = r["wps"], r["xy"]
            self.route_version += 1
            return r["xy"]
        if self.stoch: 
            w = [math.exp(c[0] / max(float(self.cfg.stochastic.get("route_temperature", 1.5)), 0.1)) for c in cands]
            best = random.choices(cands, w)[0]
        else:
            best = max(cands, key=lambda c: c[0])
        self.route_wps, self.route_xy = best[3], best[1]
        self.route_version += 1
        return best[1]

    def lane_info(self, x, y):
        wp = self.map.get_waypoint(carla.Location(x=x, y=y, z=self._ego_z), project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
        if wp is None:
            return None

        def ok(other, allowed):
            return (allowed and other is not None and other.lane_type == carla.LaneType.Driving
                    and other.lane_id * wp.lane_id > 0)

        lc = wp.lane_change
        left, right = wp.get_left_lane(), wp.get_right_lane()
        left_ok = ok(left, lc in (carla.LaneChange.Left, carla.LaneChange.Both))
        right_ok = ok(right, lc in (carla.LaneChange.Right, carla.LaneChange.Both))
        return LaneInfo(wp.lane_width, left_ok, right_ok, wp.is_junction,
                        left.lane_width if left_ok else None, right.lane_width if right_ok else None)

    def stop_lines(self):
        out = []
        loc = self.ego.get_location()
        names = {carla.TrafficLightState.Red: "red", carla.TrafficLightState.Yellow: "yellow",
                 carla.TrafficLightState.Green: "green"}
        for tl, pts in self._lights:
            if tl.get_location().distance(loc) > 150.0:
                continue
            st = tl.get_state()
            name = names.get(st, "green")  
            for x, y, yaw in pts:
                out.append(StopLine(x, y, yaw, name in ("red", "yellow"), name))
        return out

    def to_geo(self, x, y):
        g = self.map.transform_to_geolocation(carla.Location(x=x, y=y, z=0.0))
        return g.latitude, g.longitude

    def _other_vehicles(self):
        return [a for a in self.world.get_actors().filter("vehicle.*") if a.id != self.ego.id]

    def _blocker_ahead(self, max_dist=22.0, max_side=2.6, max_speed=1.0):
        tf = self.ego.get_transform()
        fwd, loc = tf.get_forward_vector(), tf.location
        best, best_d = None, 1e9
        for a in self._other_vehicles():
            try:
                l, v = a.get_location(), a.get_velocity()
            except RuntimeError:
                continue
            dx, dy = l.x - loc.x, l.y - loc.y
            ahead = dx * fwd.x + dy * fwd.y
            side = abs(-dx * fwd.y + dy * fwd.x)
            if 0.0 < ahead < max_dist and side < max_side and math.hypot(v.x, v.y) < max_speed and ahead < best_d:
                best, best_d = a, ahead
        return best

    def recover(self, info):
        if info.get("kind", "other") in ("follow", "other", "yield", "aeb"):
            b = self._blocker_ahead()
            if b is not None:
                what = b.type_id
                try:
                    b.destroy()
                except RuntimeError:
                    pass
                return {"action": "removed the standing %s in front of the car" % what, "teleported": False}
        return self._respawn()

    def _respawn(self):
        here = self.ego.get_location()
        others = []
        for a in self._other_vehicles():
            try:
                others.append(a.get_location())
            except RuntimeError:
                pass
        order = list(self.map.get_spawn_points())
        random.shuffle(order)
        for sp in order:
            if sp.location.distance(here) < 80.0 or any(sp.location.distance(o) < 15.0 for o in others):
                continue
            tf = carla.Transform(carla.Location(x=sp.location.x, y=sp.location.y, z=sp.location.z + 0.3), sp.rotation)
            self.ego.set_transform(tf)
            self.ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self.ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self.ego.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            self._ego_z = sp.location.z
            self.route_wps = self.route_xy = None    
            return {"action": "put the car on a new road, %.0f m away" % sp.location.distance(here), "teleported": True}
        return {"action": "no free spawn point found. waiting", "teleported": False}

    def close(self):
        try:
            if self.director is not None and hasattr(self.director, "close"):
                self.director.close()
        except Exception:
            pass
        try:
            if self._orig_weather is not None:
                self.world.set_weather(self._orig_weather)
        except Exception:
            pass
        try:
            self.world.apply_settings(self._orig_settings)
        except Exception:
            pass
        try:
            self.tm.set_synchronous_mode(False)
        except Exception:
            pass
        for s in self.sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        self.sensors = []
        for w, c in self._walkers:
            try:
                c.stop()
            except Exception:
                pass
        self._walkers = []
        ids = list(self.npc_ids)
        if self.ego is not None:
            ids.append(self.ego.id)
        if ids:
            try:
                self.client.apply_batch([carla.command.DestroyActor(i) for i in ids])
            except Exception:
                pass
        self.npc_ids, self.ego = [], None
