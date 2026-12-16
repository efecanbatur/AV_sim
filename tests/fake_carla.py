import math
import sys
import types

class Vector3D:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

class Location(Vector3D):
    def distance(self, o):
        return math.sqrt((self.x - o.x) ** 2 + (self.y - o.y) ** 2 + (self.z - o.z) ** 2)

class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll

class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()

    def get_forward_vector(self):
        y = math.radians(self.rotation.yaw)
        return Vector3D(math.cos(y), math.sin(y), 0.0)

class _Enum:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name

def _enum(*names):
    return types.SimpleNamespace(**{n: _Enum(n) for n in names})


LaneType = _enum("Driving", "Parking", "Shoulder", "Sidewalk", "Bidirectional", "NONE")
LaneChange = _enum("NONE", "Right", "Left", "Both")
TrafficLightState = _enum("Red", "Yellow", "Green", "Off", "Unknown")

class WalkerControl:
    def __init__(self, direction=None, speed=0.0, jump=False):
        self.direction, self.speed, self.jump = direction or Vector3D(), speed, jump

class WeatherParameters:
    def __init__(self, cloudiness=0.0, precipitation=0.0, precipitation_deposits=0.0, wind_intensity=0.0,
                 sun_azimuth_angle=0.0, sun_altitude_angle=0.0, fog_density=0.0, **kw):
        self.cloudiness, self.precipitation, self.precipitation_deposits = cloudiness, precipitation, precipitation_deposits
        self.wind_intensity, self.sun_azimuth_angle, self.sun_altitude_angle = wind_intensity, sun_azimuth_angle, sun_altitude_angle
        self.fog_density = fog_density

class VehicleControl:
    def __init__(self, throttle=0.0, steer=0.0, brake=0.0, hand_brake=False, **kw):
        self.throttle, self.steer, self.brake, self.hand_brake = throttle, steer, brake, hand_brake

class Waypoint:
    def __init__(self, road, s, lane_id, lane_type=LaneType.Driving, y=0.0, x=None, yaw=0.0, junction=None,
                 lane_change=LaneChange.Both):
        self.road, self.s = road, s
        self.lane_id, self.lane_type, self.lane_width = lane_id, lane_type, 3.5
        self.lane_change = lane_change
        self.junction = junction
        self.is_junction = junction is not None
        self.transform = Transform(Location(s if x is None else x, y, 0.0), Rotation(0.0, yaw, 0.0))

    def next(self, d):
        return self.road.at(self, +d)

    def previous(self, d):
        return self.road.at(self, -d)

    def get_left_lane(self):
        return self.road.lane_of(self, -1)

    def get_right_lane(self):
        return self.road.lane_of(self, +1)

    def get_junction(self):
        return self.junction

class Junction:
    def __init__(self, entry, exit_):
        self.pairs = [(entry, exit_)]

    def get_waypoints(self, lane_type):
        return list(self.pairs)

class Road:
    LANES = {-2: 0.0, -1: -3.5}   # lane_id -> y

    def __init__(self):
        self.junction = None
        self.cross = None

    def make(self, s, lane_id):
        in_j = 392.0 <= s <= 412.0
        if lane_id == 99:      # sidewalk
            return Waypoint(self, s, 99, LaneType.Sidewalk, y=5.5)
        return Waypoint(self, s, lane_id, y=self.LANES[lane_id], junction=self.junction if in_j else None)

    def at(self, wp, d):
        if wp.lane_id == 1000: 
            s = wp.s + d
            return [self._cross(s)] if -300.0 <= s <= 300.0 else []
        s = wp.s + d
        if not -50.0 <= s <= 1300.0:
            return []
        return [self.make(s, wp.lane_id)]

    def _cross(self, y):
        w = Waypoint(self, y, 1000, y=y, x=400.0, yaw=90.0)
        w.transform = Transform(Location(400.0, y, 0.0), Rotation(0.0, 90.0, 0.0))
        return w

    def lane_of(self, wp, side):
        if wp.lane_id == 1000:
            return None
        if side < 0:                       # left
            return self.make(wp.s, -1) if wp.lane_id == -2 else None
        return self.make(wp.s, -2) if wp.lane_id == -1 else (self.make(wp.s, 99) if wp.lane_id == -2 else None)

class FakeMap:
    name = "FakeTown"

    def __init__(self):
        self.road = Road()
        entry = self.road._cross(-10.0)
        exit_ = self.road._cross(+10.0)
        self.road.junction = Junction(entry, exit_)
        self._spawns = [Transform(Location(x, 0.0, 0.3), Rotation(0, 0, 0)) for x in (0.0, 30.0)]

    def get_spawn_points(self):
        return list(self._spawns)

    def get_waypoint(self, loc, project_to_road=True, lane_type=None):
        lane = -2 if abs(loc.y) < 1.8 else -1
        return self.road.make(float(loc.x), lane)

    def get_crosswalks(self):
        out = []
        for x in (250.0, 700.0):  
            out += [Location(x, -8.0), Location(x + 3.0, -8.0), Location(x + 3.0, 6.0), Location(x, 6.0), Location(x, -8.0)]
        return out

    def transform_to_geolocation(self, loc):
        return types.SimpleNamespace(latitude=49.0 - loc.y * 9e-6, longitude=8.0 + loc.x * 1.37e-5)

class Actor:
    _n = 100

    def __init__(self, bp, tf, world):
        Actor._n += 1
        self.id, self.type_id, self.bp, self.world = Actor._n, bp.name, bp, world
        self.tf = tf
        self.role = bp.attrs.get("role_name", "")
        self.controls, self.autopilot, self.target_velocity, self.destroyed = [], False, None, False

    def get_location(self):
        return self.tf.location

    def get_transform(self):
        return self.tf

    def get_velocity(self):
        return getattr(self, "vel", None) or Vector3D()

    def set_transform(self, tf):
        self.tf = tf

    def set_target_angular_velocity(self, v):
        self.target_angular_velocity = v

    def set_autopilot(self, on, port=8000):
        self.autopilot = on

    def apply_control(self, c):
        self.controls.append(c)

    def set_target_velocity(self, v):
        self.target_velocity = v

    def destroy(self):
        self.destroyed = True
        return True

class Blueprint:
    def __init__(self, name):
        self.name, self.attrs = name, {}

    def has_attribute(self, k):
        return k in ("color", "is_invincible", "speed", "role_name")

    def set_attribute(self, k, v):
        self.attrs[k] = v

    def get_attribute(self, k):
        return types.SimpleNamespace(recommended_values=["10,10,10", "20,20,20"])

class BlueprintLibrary:
    names = ["vehicle.audi.a2", "vehicle.audi.etron", "vehicle.tesla.model3", "vehicle.volkswagen.t2",
             "walker.pedestrian.0001", "walker.pedestrian.0002", "controller.ai.walker"]

    def filter(self, pat):
        pat = pat.replace(".", r"\.").replace("*", ".*")
        import re
        return [Blueprint(n) for n in self.names if re.fullmatch(pat, n)]

    def find(self, n):
        return Blueprint(n)

class TrafficLight(Actor):
    def __init__(self, world, x, y, yaw):
        self.tf = Transform(Location(x, y, 5.0))
        self.id, self.state = 5000, TrafficLightState.Green
        self._stop = [Waypoint(world.map.road, x, -2, y=0.0, x=x, yaw=yaw)]

    def get_state(self):
        return self.state

    def get_stop_waypoints(self):
        return self._stop

    def get_location(self):
        return self.tf.location

class ActorList(list):
    def filter(self, pat):
        import re
        pat = pat.replace(".", r"\.").replace("*", ".*")
        return ActorList(a for a in self if re.fullmatch(pat, a.type_id))

class World:
    def __init__(self):
        self.map = FakeMap()
        self.actors = []
        self.light = TrafficLight(self, 385.0, 0.0, 0.0)

    def get_map(self):
        return self.map

    def get_blueprint_library(self):
        return BlueprintLibrary()

    def try_spawn_actor(self, bp, tf, attach_to=None):
        a = Actor(bp, tf, self)
        self.actors.append(a)
        return a

    def ground_projection(self, loc, search):
        return types.SimpleNamespace(location=Location(loc.x, loc.y, 0.0))

    def get_random_location_from_navigation(self):
        return Location(10.0, 8.0, 0.0)

    def get_weather(self):
        return getattr(self, "weather", WeatherParameters())

    def set_weather(self, w):
        self.weather = w

    def get_actors(self):
        return ActorList(a for a in self.actors if not a.destroyed)

    def get_actor(self, actor_id):
        for a in self.actors:
            if a.id == actor_id:
                return a
        return None

    def get_snapshot(self):
        return types.SimpleNamespace(timestamp=types.SimpleNamespace(elapsed_seconds=0.0))

    def tick(self):
        return 1


class TrafficManager:
    def __init__(self):
        self.calls = []

    def get_port(self):
        return 8000

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def f(*a, **k):
            self.calls.append((name, a))
        return f


def install():
    m = types.ModuleType("carla")
    for k, v in globals().items():
        if k[0].isupper() or k == "install":
            setattr(m, k, v)
    sys.modules["carla"] = m
    return m
