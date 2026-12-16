import math
import numpy as np
from avstack.common.geometry import transform_matrix, transform_points, world_to_vehicle_2d
from avstack.perception.fusion import CameraModel
from avstack.planning.conflicts import obb_overlap
from avstack.planning.reference_path import ReferencePath
from avstack.sim.frame import (EgoGeometry, GnssSample, GroundTruth, ImuSample, LaneInfo,
                               SensorFrame, StopLine)

LANE_W = 3.5

def build_road(layout="classic"):
    if layout == "straight":
        return np.array([[x, 0.0] for x in np.arange(-20.0, 3000.0, 1.0)])
    pts = [np.array([x, 0.0]) for x in np.arange(-20.0, 150.0, 1.0)]
    R = 25.0
    cx, cy = 150.0, R  
    for a in np.linspace(-math.pi / 2, 0.0, 60):
        pts.append(np.array([cx + R * math.cos(a), cy + R * math.sin(a)]))
    for y in np.arange(R + 1.0, R + 700.0, 1.0):
        pts.append(np.array([cx + R, y]))
    return np.array(pts)


class Actor:
    _next = 1000
    def __init__(self, kind, hl, hw, h, mode="lane", s=0.0, d=0.0, v=0.0, v0=None,
                 x=0.0, y=0.0, yaw=0.0, vxy=(0.0, 0.0), start=None, stop_at=None, name=""):
        self.id = Actor._next
        Actor._next += 1
        self.kind, self.hl, self.hw, self.h = kind, hl, hw, h
        self.mode = mode
        self.s, self.d, self.v, self.v0 = s, d, v, v0 
        self.x, self.y, self.yaw = x, y, yaw
        self.vxy = np.array(vxy, float)
        self.vxy_go = np.array(vxy, float)
        self.start = start 
        self.started = start is None
        self.stop_at = stop_at 
        self.name = name
        if start is not None:
            self.vxy = np.zeros(2)

    @property
    def area(self): 
        return 0.9 if self.kind == "ped" else 6.0

class FakeEnv:
    def __init__(self, cfg, layout="classic", light_red_until=30.0, parked_s=60.0, lead_s=200.0,
                 lead_v=4.0, seed=0, behind_s=None, speed_limit=None, junction_x=None, light_fn=None,
                 crosswalk_x=None, ego_start_s=20.0):
        self.cfg = cfg
        self.dt = cfg.sim.dt
        self.rng = np.random.default_rng(seed)
        self.layout = layout
        self.road = ReferencePath(build_road(layout), ds=0.5, smooth_m=0.0)
        self.light_red_until = light_red_until
        self.speed_limit = speed_limit
        self.junction_x = junction_x
        self.crosswalk_x = crosswalk_x
        self.light_fn = light_fn
        self.t = 0.0
        self.frame = 0
        x0, y0, yaw0, _ = self.road.interpolate(ego_start_s)
        self.ego_s0 = ego_start_s
        self.state = np.array([float(x0), float(y0), float(yaw0), 0.0])
        self.steer = 0.0
        self.prev_v = 0.0
        self.collisions = []
        self.actors = []
        if layout == "classic":
            if parked_s is not None:
                self.add(Actor("car", 2.25, 0.9, 1.5, s=ego_start_s + parked_s, d=0.0, v=0.0, name="parked"))
            if lead_s is not None:
                self.add(Actor("car", 2.25, 0.9, 1.5, s=ego_start_s + lead_s, d=0.0, v=lead_v, name="lead"))
            if behind_s is not None: 
                self.add(Actor("car", 2.25, 0.9, 1.5, s=ego_start_s + behind_s, d=0.0, v=0.0, name="behind"))
            self.stop_s = ego_start_s + 140.0
        else:
            self.stop_s = (junction_x + 20.0 - 9.0) if junction_x is not None else None  
        self.geom = EgoGeometry(2.0, 0.9, 2.6, 1.3, 1.3, math.radians(70.0))
        self.T_lidar = transform_matrix(0, 0, 2.4)
        self.T_cam = transform_matrix(1.5, 0, 1.6, pitch=-5.0)
        self.camera = CameraModel(800, 450, 90, self.T_cam)
        self.trace = []
        self.min_dist = {}  

    def add(self, actor):
        self.actors.append(actor)
        return actor

    def car(self, name, s, d, v, v0=None, hl=2.25, hw=0.9):
        return self.add(Actor("car", hl, hw, 1.5, s=s, d=d, v=v, v0=v0, name=name))

    def building(self, name, x, y, hl, hw):
        return self.add(Actor("car", hl, hw, 8.0, mode="world", x=x, y=y, yaw=0.0, name=name))

    def parked_van(self, name, s, d):
        return self.add(Actor("car", 3.0, 1.0, 2.6, s=s, d=d, v=0.0, name=name))

    def cross_car(self, name, x, y_start, speed, direction=+1, start=None):
        yaw = math.pi / 2 if direction > 0 else -math.pi / 2
        return self.add(Actor("car", 2.25, 0.9, 1.5, mode="world", x=x, y=y_start, yaw=yaw,
                              vxy=(0.0, direction * speed), start=start, name=name))

    def walker(self, name, x, y, to, speed, start=None):
        to = np.array(to, float)
        dirv = to - np.array([x, y])
        n = np.linalg.norm(dirv)
        dirv = dirv / n if n > 1e-6 else np.array([0.0, -1.0])   
        return self.add(Actor("ped", 0.25, 0.25, 1.75, mode="world", x=x, y=y, yaw=math.atan2(dirv[1], dirv[0]),
                              vxy=dirv * speed, start=start, stop_at=to, name=name))

    def plan_route(self, x, y):
        s, _, i = self.road.project(x, y)
        j = i + 2  
        return np.stack([self.road.x[j:], self.road.y[j:]], axis=1)

    def _junction_at(self, x):
        return self.junction_x is not None and abs(x - self.junction_x) < 8.0

    def lane_info(self, x, y):
        s, _, _ = self.road.project(x, y)
        rx, ry, _, _ = self.road.interpolate(s)
        junc = self._junction_at(float(rx))
        return LaneInfo(LANE_W, not junc, False, junc)

    def _light_state(self, t):
        if self.light_fn is not None:
            return self.light_fn(t)
        return "red" if t < self.light_red_until else "green"

    def stop_lines(self):
        if self.stop_s is None:
            return []
        x, y, yaw, _ = self.road.interpolate(self.stop_s)
        st = self._light_state(self.t)
        return [StopLine(float(x), float(y), float(yaw), st in ("red", "yellow"), st)]

    def cross_light_state(self):
        st = self._light_state(self.t)
        return {"green": "red", "yellow": "red", "red": "green"}[st]

    def crosswalks(self):
        if self.crosswalk_x is None:
            return []
        x = self.crosswalk_x
        return [np.array([[x, -9.0], [x + 3.0, -9.0], [x + 3.0, 6.0], [x, 6.0]])]

    @staticmethod
    def to_geo(x, y):
        return 49.0 - y * 9.0e-6, 8.0 + x * 1.37e-5

    def actor_pose(self, a):
        if a.mode == "lane":
            x, y = self.road.frenet_to_xy(a.s, a.d)
            return float(x), float(y), self.road.heading_at(a.s)
        return a.x, a.y, a.yaw

    def world_boxes(self):
        return [(a, *self.actor_pose(a)) for a in self.actors]

    def _idm_step(self, a, dt):

        gap, v_lead = 1e9, a.v
        others = [(o.s, o.v, o.hl) for o in self.actors if o is not a and o.mode == "lane"
                  and abs(o.d - a.d) < 1.8 and o.s > a.s]
        se, de, _ = self.road.project(self.state[0], self.state[1])
        if abs(de - a.d) < 1.8 and se > a.s:
            others.append((se, self.state[3], self.geom.half_length))
        if others:
            so, vo, hlo = min(others)
            gap, v_lead = so - a.s - hlo - a.hl, vo
        v0 = a.v0(self.t) if callable(a.v0) else a.v0
        acc = 1.5 * (1 - (a.v / v0) ** 4)
        if gap < 1e8:
            s_star = 2.0 + max(0.0, a.v * 1.2 + a.v * (a.v - v_lead) / (2 * math.sqrt(1.5 * 2.0)))
            acc -= 1.5 * (s_star / max(gap, 0.1)) ** 2
        a.v = max(0.0, a.v + float(np.clip(acc, -8.0, 1.5)) * dt)

    def _step_actors(self, dt):
        for a in self.actors:
            if not a.started and a.start(self):
                a.started = True
                a.vxy = a.vxy_go.copy()
            if a.mode == "lane":
                if a.v0 is not None:
                    self._idm_step(a, dt)
                a.s += a.v * dt
            else:
                a.x += a.vxy[0] * dt
                a.y += a.vxy[1] * dt
                if a.stop_at is not None and a.started and np.dot(a.stop_at - np.array([a.x, a.y]), a.vxy_go) <= 0:
                    a.vxy = np.zeros(2)

    def apply_control(self, throttle, steer, brake):
        dt, g = self.dt, self.geom
        x, y, yaw, v = self.state
        self.steer += (steer - self.steer) * min(1.0, dt / 0.1)  # steering lag
        delta = self.steer * g.max_steer_rad
        acc = 3.0 * throttle - 8.0 * brake - 0.1 - 0.01 * v * v
        if v <= 0.0 and acc < 0:
            acc = 0.0
        v = max(0.0, v + acc * dt)
        yaw_rate = v / g.wheelbase * math.tan(delta)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = (yaw + yaw_rate * dt + math.pi) % (2 * math.pi) - math.pi
        self.state = np.array([x, y, yaw, v])
        self.yaw_rate = yaw_rate
        self._step_actors(dt)
        self._check_collision()

    def _check_collision(self):
        x, y, yaw, v = self.state
        for a, ax, ay, ayaw in self.world_boxes():
            hit = obb_overlap(np.array([[x, y]]), yaw, [self.geom.half_length, self.geom.half_width],
                              np.array([[ax, ay]]), ayaw, [a.hl, a.hw])[0]
            if hit:
                self.collisions.append((self.frame, a.name or a.kind, float(v)))
            gap = self._box_gap((x, y, yaw), (ax, ay, ayaw, a.hl, a.hw))
            self.min_dist[a.name] = min(self.min_dist.get(a.name, 1e9), gap)

    def _box_gap(self, ego, box):
        def corners(x, y, yaw, hl, hw):
            c, s = math.cos(yaw), math.sin(yaw)
            return [(x + c * a - s * b, y + s * a + c * b) for a in (-hl, 0, hl) for b in (-hw, 0, hw)]

        def to_dist(pt, x, y, yaw, hl, hw):
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = pt[0] - x, pt[1] - y
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            return math.hypot(max(abs(lx) - hl, 0.0), max(abs(ly) - hw, 0.0))

        ex, ey, eyaw = ego
        ox, oy, oyaw, ohl, ohw = box
        g = self.geom
        d1 = min(to_dist(p, ex, ey, eyaw, g.half_length, g.half_width) for p in corners(ox, oy, oyaw, ohl, ohw))
        d2 = min(to_dist(p, ox, oy, oyaw, ohl, ohw) for p in corners(ex, ey, eyaw, g.half_length, g.half_width))
        return min(d1, d2)

    def tick(self):
        self.frame += 1
        self.t += self.dt
        x, y, yaw, v = self.state
        rng = self.rng
        acc = (v - self.prev_v) / self.dt
        self.prev_v = v
        yaw_rate = getattr(self, "yaw_rate", 0.0)
        imu = ImuSample(np.array([acc + rng.normal(0, 0.05), 0.0, 9.81]),
                        np.array([0.0, 0.0, yaw_rate + rng.normal(0, 0.005)]),
                        float((yaw + math.pi / 2) % (2 * math.pi)))
        gnss = GnssSample(*self.to_geo(x + rng.normal(0, 0.8), y + rng.normal(0, 0.8)))
        gt = GroundTruth(x, y, yaw, v, yaw_rate)
        self.trace.append((self.t, x, y, yaw, v))
        limit = self.speed_limit(x) if callable(self.speed_limit) else self.speed_limit
        image = np.zeros((4, 4, 3), np.uint8) if getattr(self, "with_detector", False) else None
        return SensorFrame(self.frame, self.t, image, self._lidar(), imu, gnss,
                           v + rng.normal(0, 0.05), gt, limit)

    def _visible(self, ego_xy, target, others):
        """Line of sight from the ego to the centre of `target`, blocked by any other box."""
        p0 = np.asarray(ego_xy, float)
        for a, ax, ay, ayaw in others:
            if a is target[0]:
                continue
            c, s = math.cos(ayaw), math.sin(ayaw)
            q0 = np.array([c * (p0[0] - ax) + s * (p0[1] - ay), -s * (p0[0] - ax) + c * (p0[1] - ay)])
            q1 = np.array([c * (target[1] - ax) + s * (target[2] - ay), -s * (target[1] - ax) + c * (target[2] - ay)])
            dq = q1 - q0
            t0, t1 = 0.0, 1.0
            ok = True
            for k, h in enumerate((a.hl, a.hw)):
                if abs(dq[k]) < 1e-9:
                    if abs(q0[k]) > h:
                        ok = False
                        break
                else:
                    ta, tb = (-h - q0[k]) / dq[k], (h - q0[k]) / dq[k]
                    t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
                    if t0 > t1:
                        ok = False
                        break
            if ok and t0 < 0.97:
                return False
        return True

    def _lidar(self):
        x, y, yaw, _ = self.state
        rng = self.rng
        n = 6000
        ground = np.c_[rng.uniform(-40, 40, (n, 2)), rng.normal(0.0, 0.02, n)]
        pts = [ground]
        boxes = self.world_boxes()
        for b in boxes:
            a, ox, oy, oyaw = b
            r = math.hypot(ox - x, oy - y)
            if r > 40 or r < 0.5:
                continue
            if not self._visible((x, y), (a, ox, oy), boxes):
                continue
            m = int(np.clip(rng.poisson(a.area * 4000.0 / (r * r) * 0.9), 0, 400))
            if m < 1:
                continue
            c, s = math.cos(oyaw), math.sin(oyaw)
            ex, ey = c * (x - ox) + s * (y - oy), -s * (x - ox) + c * (y - oy) 
            faces = []  # (fixed axis, sign)
            if abs(ex) > a.hl * 0.2 or True:
                faces.append((0, 1.0 if ex > 0 else -1.0))
            faces.append((1, 1.0 if ey > 0 else -1.0))
            if a.kind == "ped": 
                faces = [faces[0], faces[1]]
            u = rng.uniform(-1, 1, (m, 2))
            which = rng.integers(0, len(faces), m)
            for k, (axis, sign) in enumerate(faces):
                u[which == k, axis] = sign
            local = np.c_[u[:, 0] * a.hl, u[:, 1] * a.hw]
            wx = ox + c * local[:, 0] - s * local[:, 1]
            wy = oy + s * local[:, 0] + c * local[:, 1]
            vxy = world_to_vehicle_2d(x, y, yaw, np.c_[wx, wy])
            pts.append(np.c_[vxy, rng.uniform(0.2, a.h, m)])
        P = np.vstack(pts)
        P = P[np.hypot(P[:, 0], P[:, 1]) < 45]
        P_lidar = transform_points(np.linalg.inv(self.T_lidar), P)
        return np.c_[P_lidar, np.ones(len(P_lidar))].astype(np.float32)

    def detector(self, image):
        x, y, yaw, _ = self.state
        boxes = self.world_boxes()
        out = []
        for b in boxes:
            a, ox, oy, oyaw = b
            r = math.hypot(ox - x, oy - y)
            max_r = 32.0 if a.kind == "ped" else 55.0
            if r > max_r or r < 2.0 or not self._visible((x, y), (a, ox, oy), boxes):
                continue
            if self.rng.random() < 0.08:  
                continue
            cs = []
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for z in (0.0, a.h):
                        c, s = math.cos(oyaw), math.sin(oyaw)
                        cs.append([ox + c * sx * a.hl - s * sy * a.hw, oy + s * sx * a.hl + c * sy * a.hw, z])
            cs = np.array(cs)
            veh = world_to_vehicle_2d(x, y, yaw, cs[:, :2])
            P = np.c_[veh, cs[:, 2]]
            uv, depth, ok = self.camera.project(P)
            if not ok.any():
                continue
            u, v_ = uv[ok, 0], uv[ok, 1]
            out.append({"box": np.array([u.min(), v_.min(), u.max(), v_.max()]),
                        "label": "person" if a.kind == "ped" else "car",
                        "score": float(0.85 + 0.1 * self.rng.random())})
        return out

    def recover(self, info):
        x, y, yaw, v = self.state
        s, _, _ = self.road.project(x, y)
        if info.get("kind", "other") in ("follow", "other", "yield", "aeb"):
            near = [a for a in self.actors if a.mode == "lane" and 0.0 < a.s - s < 25.0 and abs(a.d) < 2.0
                    and a.v < 0.5]
            if near:
                a = min(near, key=lambda q: q.s)
                self.actors.remove(a)
                return {"action": "removed the standing %s in front of the car" % (a.name or a.kind),
                        "teleported": False}
        x2, y2, yaw2, _ = self.road.interpolate(s + 60.0)
        self.state = np.array([float(x2), float(y2), float(yaw2), 0.0])
        self.prev_v = 0.0
        return {"action": "put the car 60 m further down the road", "teleported": True}

    def close(self):
        pass
