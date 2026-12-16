import math
import time
import numpy as np
from collections import namedtuple
from avstack.common.geometry import vehicle_to_world_2d, wrap_angle
from avstack.control.lateral import make_lateral_controller
from avstack.control.longitudinal import LongitudinalController
from avstack.localization.ekf import PoseEKF
from avstack.localization.geo import GeoProjector
from avstack.perception.fusion import CameraModel, fuse
from avstack.perception.lidar_gpu import LidarProcessor
from avstack.perception.tracker import MultiObjectTracker
from avstack.planning.behavior import BehaviorPlanner
from avstack.planning.conflicts import ConflictDetector, CrosswalkMonitor
from avstack.planning.lanes import LaneProfile
from avstack.planning.lattice import LatticePlanner
from avstack.planning.reference_path import ReferencePath
from avstack.planning.speed import SpeedPlanner
from avstack.planning.supervisor import StallSupervisor
from avstack.safety.aeb import EmergencyBrake

Control = namedtuple("Control", "throttle steer brake")

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "unknown"}
VRU_KINDS = ("pedestrian", "cyclist")


class AVStack:
    def __init__(self, cfg, geom, map_api, T_cam, T_lidar, device="cpu", detector=None):
        self.cfg = cfg
        self.g = geom
        self.map = map_api
        self.dt = cfg.sim.dt
        self.device = device
        lc = cfg.localization
        self.ekf = PoseEKF(lc)
        self.geo = GeoProjector(map_api.to_geo)
        self.gnss_every = max(1, int(round(1.0 / (lc.gnss_rate_hz * self.dt))))
        self.gnss_denied_manual = False
        self._rng = np.random.default_rng(cfg.sim.seed + 1)
        pc = cfg.perception
        pc.lidar.ego_half_length = max(pc.lidar.ego_half_length, geom.half_length + 0.4)
        pc.lidar.ego_half_width = max(pc.lidar.ego_half_width, geom.half_width + 0.3)
        self.lidar = LidarProcessor(pc.lidar, T_lidar, device)
        cam = cfg.sensors.camera
        self.camera = CameraModel(cam.width, cam.height, cam.fov, T_cam)
        self.detector = detector
        self.tracker = MultiObjectTracker(pc.tracker, self.dt)
        self.dets = []
        self.ref = None
        self.profile = None
        pl = cfg.planning
        self.behavior = BehaviorPlanner(pl.behavior, geom.half_length, geom.half_width)
        self.lattice = LatticePlanner(pl.lattice, geom.half_length, geom.half_width)
        self.conflicts = ConflictDetector(pl.conflicts, geom.half_length, geom.half_width)
        self.crosswalks = CrosswalkMonitor(pl.crosswalk, geom.half_length)
        self.speed = SpeedPlanner(pl.speed, geom.half_length, geom.half_width)
        self.aeb = EmergencyBrake(cfg.safety.aeb, geom.half_length, geom.half_width)
        self.supervisor = StallSupervisor(cfg.supervisor)
        self._relax = None
        self.lat_ctrl = make_lateral_controller(cfg.control.lateral, geom)
        self.lon_ctrl = LongitudinalController(cfg.control.longitudinal, pl.speed.max_speed)
        self._cw_polys = None

        self.k = 0
        self.timing = {}
    def step(self, f):
        t_start = time.perf_counter()
        self.k += 1
        if self.k == 1:
            self.t0 = f.t
        t_rel = f.t - self.t0  # seconds since the stack started
        dbg = {"t": t_rel, "gt": f.gt}

        if not self._localize(f, dbg):
            return Control(0.0, 0.0, 1.0), dbg
        if self.cfg.localization.use_ground_truth:
            x, y, yaw, v = f.gt.x, f.gt.y, f.gt.yaw, f.wheel_speed
        else:
            x, y, yaw, v = self.ekf.pose
        dbg["pose"] = (x, y, yaw, v)

        t0 = time.perf_counter()
        lidar_out = (self.lidar.process(f.lidar) if f.lidar is not None and len(f.lidar)
                     else {"points": np.zeros((0, 3)), "labels": np.zeros(0, int), "clusters": [], "plane": None})
        self.timing["lidar_ms"] = self.lidar.timing_ms
        det_every = self.cfg.perception.detector.every_n_frames
        if self.detector is not None and f.image is not None and self.k % det_every == 0:
            self.dets = self.detector(f.image)
            self.timing["det_ms"] = getattr(self.detector, "timing_ms", 0.0)
        fused = fuse(lidar_out, self.dets, self.camera)
        meas = []
        for o in fused:
            if np.hypot(o["center"][0], o["center"][1]) > self.cfg.perception.max_track_range:
                continue
            wxy = vehicle_to_world_2d(x, y, yaw, o["center"][None, :2])[0]
            meas.append({"xy": wxy, "size": o["extent"][:2], "label": o["label"]})
        tracks = self.tracker.step(meas)
        self.timing["perception_ms"] = (time.perf_counter() - t0) * 1000.0
        dbg.update({"lidar": lidar_out, "dets": self.dets, "fused": fused, "tracks": tracks})

        t0 = time.perf_counter()
        if self.ref is None:
            self._new_route(x, y)
        s0, d0, idx = self.ref.project(x, y, remember=True)
        if s0 > self.ref.length - self.cfg.route.replan_before_end:
            self._new_route(x, y, s_from=s0)
            s0, d0, idx = self.ref.project(x, y, remember=True)
        heading_err = float(wrap_angle(yaw - self.ref.heading_at(s0)))
        v_cap = self._speed_cap(f)

        obstacles = self._frenet_obstacles(tracks, s0, idx)
        stops = self._stop_lines(x, y, s0, d0)
        width = self.profile.width_at(s0)
        d_junction = self.profile.next_junction(s0, self.cfg.planning.speed.junction_look)

        behavior = self.behavior.decide(t_rel, s0, d0, v, v_cap, self.profile, obstacles,
                                        [(s, st) for s, st, _ in stops], relax=self._relax)
        path, cands = self.lattice.plan(self.ref, s0, d0, heading_err, v, obstacles, width, behavior)
        conflicts = self.conflicts.detect(path, self.ref, v, self._conflict_objects(tracks))
        zones = self._crosswalk_zones(t_rel, s0, d0, idx, x, y, tracks, width)
        a_des, sp_info = self.speed.plan(self.ref, s0, v, path, obstacles, stops, v_cap,
                                         conflicts, zones, d_junction, t=t_rel, relax=self._relax)

        pts = lidar_out["points"]
        plane = lidar_out.get("plane")
        heights = (pts @ plane[:3] + plane[3]) if (plane is not None and len(pts)) else np.zeros(len(pts))
        aeb = self.aeb.check(t_rel, v, (x, y, yaw), path, pts, heights, obstacles, conflicts)
        self.timing["planning_ms"] = (time.perf_counter() - t0) * 1000.0

        steer, cte = self.lat_ctrl.step(x, y, yaw, v, path, self.dt)
        if aeb["active"]:
            a_des = -self.cfg.safety.aeb.brake_decel
            throttle, brake = 0.0, 1.0
            self.lon_ctrl.reset(v)
            v_ref = v
            sp_info = dict(sp_info, reason="EMERGENCY BRAKE: " + aeb["why"])
        else:
            throttle, brake, v_ref = self.lon_ctrl.step(a_des, v, self.dt)
        self.timing["loop_ms"] = (time.perf_counter() - t_start) * 1000.0

        stall = {"stalled": 0.0, "level": 0, "kind": "", "relax": None, "recover": False, "message": None}
        if self.cfg.supervisor.enabled:
            stall = self.supervisor.update(t_rel, x, y, v, sp_info["reason"], behavior["reason"], aeb["active"])
            self._relax = stall["relax"]
            if stall["message"]:
                print(stall["message"])

        dbg.update({
            "s0": s0, "d0": d0, "obstacles": obstacles, "stops": stops, "behavior": behavior,
            "path": path, "candidates": cands, "a_des": a_des, "v_ref": v_ref, "v_cap": v_cap,
            "speed_info": sp_info, "cte": cte, "timing": dict(self.timing),
            "control": (throttle, steer, brake), "ref": self.ref, "conflicts": conflicts,
            "zones": zones, "aeb": aeb, "d_junction": d_junction, "stall": stall,
        })
        return Control(throttle, steer, brake), dbg

    def reset_after_teleport(self):
        self.ekf.initialized = False
        self.tracker = MultiObjectTracker(self.cfg.perception.tracker, self.dt)
        self.dets = []
        self.crosswalks = CrosswalkMonitor(self.cfg.planning.crosswalk, self.g.half_length)
        self.speed._occ.clear()
        self.aeb.reset()
        self.ref = None
        self.profile = None
        self.behavior.reset()
        self.lattice.reset()
        self.lon_ctrl.reset(0.0)
        self.supervisor.recovered(self.supervisor.last_t or 0.0, "recoveredr")
        self._relax = None

    def gnss_available(self, t):
        if self.gnss_denied_manual:
            return False
        for a, b in self.cfg.localization.gnss_outages:
            if a <= t < b:
                return False
        return True

    def _localize(self, f, dbg):
        lc = self.cfg.localization
        yaw_meas = None
        if f.imu is not None and math.isfinite(f.imu.compass):
            yaw_meas = float(wrap_angle(f.imu.compass - math.pi / 2.0
                                        + self._rng.normal(0.0, lc.compass_noise_std)))
        gnss_ok = self.gnss_available(f.t - self.t0)
        gnss_xy = None
        if f.gnss is not None and gnss_ok and self.k % self.gnss_every == 0:
            gnss_xy = self.geo.to_xy(f.gnss.lat, f.gnss.lon)
        dbg["gnss_ok"] = gnss_ok
        dbg["gnss_xy"] = gnss_xy

        if not self.ekf.initialized:
            if gnss_xy is None or yaw_meas is None:
                return False
            self.ekf.initialize(gnss_xy[0], gnss_xy[1], yaw_meas, f.wheel_speed)
            self.lon_ctrl.reset(f.wheel_speed)
            return False

        self.ekf.predict(f.imu.accel[0], f.imu.gyro[2], self.dt)
        if gnss_xy is not None:
            self.ekf.update_gnss(*gnss_xy)
        if yaw_meas is not None and lc.use_compass:
            self.ekf.update_heading(yaw_meas)
        self.ekf.update_speed(f.wheel_speed)
        dbg["ekf_std"] = self.ekf.position_std
        return True

    def _new_route(self, x, y, s_from=None):
        if self.ref is not None and s_from is not None:
            rx, ry, _, _ = self.ref.interpolate(min(s_from + 8.0, self.ref.length))
            x, y = float(rx), float(ry)
        pts = self.map.plan_route(x, y)
        self.ref = ReferencePath(pts, ds=self.cfg.route.path_ds, smooth_m=self.cfg.route.smooth_m)
        self.ref.project(x, y, remember=True)
        self.profile = LaneProfile(self.ref, self.map)
        self.lattice.reset()
        self.behavior.reset()

    def _speed_cap(self, f):
        sc = self.cfg.planning.speed
        limit = f.speed_limit if (f.speed_limit is not None and f.speed_limit > 1.0) else sc.default_limit
        return float(min(sc.max_speed, limit * sc.limit_factor))

    def _frenet_obstacles(self, tracks, s0, idx):
        pc = self.cfg.planning.obstacles
        out = []
        for t in tracks:
            s_o, d_o, _ = self.ref.project(t.x[0], t.x[1], hint=idx, window=400)
            if s_o < s0 - pc.behind or s_o > s0 + pc.ahead or abs(d_o) > pc.max_lateral:
                continue
            pyaw = self.ref.heading_at(s_o)
            c, sn = math.cos(pyaw), math.sin(pyaw)
            v_s = t.x[2] * c + t.x[3] * sn
            v_d = -t.x[2] * sn + t.x[3] * c
            kind = t.kind
            vru = kind in VRU_KINDS
            half_len = float(np.clip(t.size[0] / 2.0, 0.25, 3.0))
            half_wid = float(np.clip(t.size[1] / 2.0, 0.25, 1.5))
            min_hl = pc.vru_min_half_length if vru else pc.vehicle_min_half_length
            if half_len < min_hl:
                s_o += math.copysign(min_hl - half_len, s_o - s0)
                half_len = min_hl
            moving_thr = pc.vru_moving_speed if vru else pc.moving_speed
            out.append({
                "id": t.id, "s": s_o, "d": d_o, "v_s": v_s, "v_d": v_d,
                "half_len": half_len, "half_wid": half_wid,
                "moving": t.speed > moving_thr, "label": t.label, "kind": kind,
                "xy": (float(t.x[0]), float(t.x[1])), "hits": t.hits, "vel_std": t.vel_std,
            })
        return out

    def _conflict_objects(self, tracks):
        pc = self.cfg.planning.obstacles
        out = []
        for t in tracks:
            kind = t.kind
            big, small = float(max(t.size)), float(min(t.size))
            if kind == "unknown":
                kind = "pedestrian" if big < 1.4 and t.speed > 0.3 else "vehicle"
            if kind in VRU_KINDS:
                hl, hw = max(big / 2.0, 0.25), max(small / 2.0, 0.25)
            else:
                hl = max(big / 2.0, pc.vehicle_min_half_length)
                hw = float(np.clip(small / 2.0, 0.8, 1.5))
            out.append({"id": t.id, "xy": t.x[:2], "vxy": t.x[2:4], "half_len": hl, "half_wid": hw,
                        "kind": kind, "hits": t.hits, "vel_std": t.vel_std})
        return out
    def _crosswalk_zones(self, t, s0, d0, idx, x, y, tracks, width):
        fn = getattr(self.map, "crosswalks", None)
        if fn is None:
            return []
        if self._cw_polys is None:
            self._cw_polys = [np.asarray(p, float) for p in fn()]
        if not self._cw_polys:
            return []
        vrus = [{"id": tr.id, "xy": tr.x[:2], "vxy": tr.x[2:4],
                 "confirmed": tr.camera_confirmed or tr.speed > 0.3}
                for tr in tracks if tr.kind in VRU_KINDS]
        return self.crosswalks.update(t, self.ref, s0, d0, idx, self._cw_polys, vrus, np.array([x, y]),
                                      lane_half=width / 2.0, ego_half_width=self.g.half_width)
    def _stop_lines(self, x, y, s0, d0):
        out = []
        for sl in self.map.stop_lines():
            if (sl.x - x) ** 2 + (sl.y - y) ** 2 > 90.0 ** 2:
                continue
            s, d, _ = self.ref.project(sl.x, sl.y, window=300)
            if not (s0 - 2.0 < s < s0 + 80.0) or abs(d - d0) > 4.0:
                continue
            if abs(float(wrap_angle(sl.yaw - self.ref.heading_at(s)))) > math.radians(45):
                continue  
            state = sl.state or ("red" if sl.is_stop else "green")
            out.append((s, sl.is_stop, state))
        return out
