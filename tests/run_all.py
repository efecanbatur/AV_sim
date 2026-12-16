import math
import os
import sys
import traceback
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.common.config import load_config  # noqa: E402
from avstack.common.geometry import transform_matrix, wrap_angle  # noqa: E402

CFG_PATH = os.path.join(ROOT, "config.yaml")

def cfg():
    c = load_config(CFG_PATH)
    c.perception.device = "cpu"
    return c

def test_transform_matches_carla_convention():
    T = transform_matrix(1, 2, 3, yaw=90)
    p = T @ np.array([1.0, 0, 0, 1]) 
    assert np.allclose(p[:3], [1, 3, 3]), p
    T = transform_matrix(pitch=30)
    fwd = T[:3, 0]
    assert fwd[2] > 0.49, "positive pitch nose up"

def test_reference_path_frenet_roundtrip():
    from avstack.planning.reference_path import ReferencePath
    th = np.linspace(0, math.pi, 200)
    ref = ReferencePath(np.c_[30 * np.cos(th), 30 * np.sin(th)], smooth_m=0)
    for s, d in [(10, 0.0), (40, 1.5), (70, -2.0)]:
        x, y = ref.frenet_to_xy(s, d)
        s2, d2, _ = ref.project(float(x), float(y))
        assert abs(s2 - s) < 0.3 and abs(d2 - d) < 0.05, (s, d, s2, d2)
    assert abs(abs(np.median(ref.kappa)) - 1 / 30.0) < 0.002

def test_ekf_tracks_and_survives_gnss_outage():
    from avstack.localization.ekf import PoseEKF
    c = cfg().localization
    ekf = PoseEKF(c)
    rng = np.random.default_rng(1)
    dt, v, w = 0.05, 8.0, 0.08
    x = y = yaw = 0.0
    ekf.initialize(0.5, -0.5, 0.05, v)
    errs, outage_err = [], 0.0
    for k in range(2400):  # 120 s on a circle
        t = k * dt
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = float(wrap_angle(yaw + w * dt))
        ekf.predict(rng.normal(0, 0.05), w + rng.normal(0, 0.005), dt)
        gnss = not (60 <= t < 80)
        if gnss and k % 4 == 0:
            ekf.update_gnss(x + rng.normal(0, 0.8), y + rng.normal(0, 0.8))
        ekf.update_heading(float(wrap_angle(yaw + rng.normal(0, 0.02))))
        ekf.update_speed(v + rng.normal(0, 0.05))
        e = math.hypot(ekf.x[0] - x, ekf.x[1] - y)
        if t > 5 and gnss:
            errs.append(e)
        if 60 <= t < 80:
            outage_err = max(outage_err, e)
    assert np.mean(errs) < 0.6, np.mean(errs)
    assert outage_err < 3.0, outage_err
    print("EKF mean err %.2f m %.2f m" % (np.mean(errs), outage_err))

def test_lidar_ground_and_clusters():
    from avstack.perception.lidar_gpu import LidarProcessor
    c = cfg()
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(-40, 40, (8000, 2)), rng.normal(-2.4, 0.02, 8000)]
    ground[:, 2] += np.tan(math.radians(3)) * ground[:, 0]
    car = np.c_[rng.uniform(10, 14.5, 500), rng.uniform(-0.9, 0.9, 500), rng.uniform(-2.0, -0.9, 500)]
    car[:, 2] += np.tan(math.radians(3)) * car[:, 0]
    ped = np.c_[rng.uniform(5, 5.5, 150), rng.uniform(4, 4.5, 150), rng.uniform(-2.1, -0.6, 150)]
    ped[:, 2] += np.tan(math.radians(3)) * ped[:, 0]
    pts = np.vstack([ground, car, ped])
    scan = np.c_[pts, np.ones(len(pts))].astype(np.float32)
    lp = LidarProcessor(c.perception.lidar, transform_matrix(0, 0, 2.4), "cpu")
    out = lp.process(scan)
    centers = sorted([tuple(np.round(cl["center"][:2])) for cl in out["clusters"]])
    assert len(out["clusters"]) == 2, centers
    assert any(abs(cx - 12) < 1 and abs(cy) < 1 for cx, cy in centers), centers
    print("      clusters at", centers, "| %.1f ms on CPU" % lp.timing_ms)

def test_fusion_labels_cluster_in_box():
    from avstack.perception.fusion import CameraModel, fuse
    cam = CameraModel(800, 450, 90, transform_matrix(1.5, 0, 1.6))
    pts = np.c_[np.full(50, 20.0), np.linspace(-1, 1, 50), np.linspace(0.3, 1.5, 50)]
    uv, depth, ok = cam.project(pts)
    assert ok.all()
    box = np.r_[uv.min(0) - 5, uv.max(0) + 5]
    lidar_out = {"points": pts, "clusters": [{"center": np.array([20, 0, 0.9]), "extent": np.array([0.5, 2, 1.2]),
                                              "n": 50, "idx": np.arange(50)}]}
    objs = fuse(lidar_out, [{"box": box, "label": "car", "score": 0.9}], cam)
    assert objs[0]["label"] == "car"
    objs = fuse(lidar_out, [{"box": box + 300, "label": "car", "score": 0.9}], cam)
    assert objs[0]["label"] == "unknown"

def test_tracker_estimates_velocity():
    from avstack.perception.tracker import MultiObjectTracker
    c = cfg()
    tr = MultiObjectTracker(c.perception.tracker, 0.05)
    rng = np.random.default_rng(0)
    for k in range(60):
        dets = [{"xy": np.array([10 + 5 * k * 0.05, 0]) + rng.normal(0, 0.2, 2), "size": [4, 2], "label": "car"},
                {"xy": np.array([0.0, 8.0]) + rng.normal(0, 0.2, 2), "size": [1, 1], "label": "unknown"}]
        tracks = tr.step(dets)
    assert len(tracks) == 2
    moving = max(tracks, key=lambda t: t.speed)
    assert abs(moving.x[2] - 5.0) < 1.0 and moving.label == "car", moving.x

def test_controllers_track_a_bend():
    from avstack.control.lateral import make_lateral_controller
    from avstack.sim.frame import EgoGeometry
    c = cfg()
    g = EgoGeometry(2.0, 0.9, 2.6, 1.3, 1.3, math.radians(70))
    s = np.arange(0, 200, 0.5)
    xs, ys = s, 6 * np.sin(s / 20.0)
    path = {"x": xs, "y": ys, "yaw": np.arctan2(np.gradient(ys), np.gradient(xs))}
    for kind in ("stanley", "pure_pursuit"):
        c.control.lateral.type = kind
        ctrl = make_lateral_controller(c.control.lateral, g)
        x, y, yaw, v, st = 0.0, 1.0, 0.2, 8.0, 0.0
        errs = []
        for k in range(400):
            cmd, e = ctrl.step(x, y, yaw, v, path, 0.05)
            st += (cmd - st) * 0.5
            yaw += v / g.wheelbase * math.tan(st * g.max_steer_rad) * 0.05
            x += v * math.cos(yaw) * 0.05
            y += v * math.sin(yaw) * 0.05
            if k > 60 and x < 190:
                errs.append(abs(e))
        print("%-12s mean |cte| %.3f m, max %.3f m" % (kind, np.mean(errs), np.max(errs)))
        assert np.max(errs) < 0.5, (kind, np.max(errs))

def _steady(log, t0, t1):
    return [r for r in log if t0 <= r["t"] <= t1]

def _front(env):
    return env.geom.half_length

def test_classic_route():
    from tests.harness import cfg as hcfg, run_env
    from tests.fake_env import FakeEnv
    c = hcfg()
    env = FakeEnv(c, layout="classic")
    stack, log = run_env(env, 100.0, c)
    assert not env.collisions, env.collisions[:3]
    passing = [r for r in log if abs(r["s"] - 80.0) < 3.0]
    assert passing and min(r["d"] for r in passing) < -2.5, [round(r["d"], 2) for r in passing]
    back = [r for r in log if 110 < r["s"] < 130]
    assert back and abs(back[-1]["d"]) < 0.5, "did not return to its lane"
    stop_s, front = env.stop_s, _front(env)
    red = [r for r in log if r["light"] == "red"]
    assert max(r["s"] for r in red) + front < stop_s + 0.5, "ran the red light"
    assert [r for r in red if r["v"] < 0.2 and r["s"] > stop_s - 15], "never stopped at the light"
    assert log[-1]["s"] > stop_s + 60, "did not continue after green"
    assert env.min_dist["lead"] > 0.8, env.min_dist["lead"]
    after = [r for r in log if r["s"] > stop_s + 20]
    assert min(r["d"] for r in after) < -2.5, "did not pass the slow car"
    lk, last_change = [], -1e9
    for r in log:
        if r["lane"] != 0 or r["lane_target"] != 0:
            last_change = r["t"]
        if r["v"] > 2 and r["t"] - last_change > 4.0:
            lk.append(abs(r["d"]))
    lk = np.array(lk)
    err = [r["err"] for r in log]
    print("no collisions | passed parked + slow car | stopped %.1f m before the line | min gap to lead %.1f m"
          % (stop_s - max(r["s"] for r in red) - front, env.min_dist["lead"]))
    print("lane keeping |d| mean %.2f m, max %.2f m | EKF error mean %.2f m, max %.2f m"
          % (np.mean(lk), np.max(lk), np.mean(err), np.max(err)))
    assert np.mean(lk) < 0.3 and np.max(lk) < 0.9
    assert np.mean(err) < 1.0

def test_gnss_outage():
    from tests.harness import cfg as hcfg, run_env
    from tests.fake_env import FakeEnv
    c = hcfg()
    c.localization.gnss_outages = [[20.0, 45.0]]
    env = FakeEnv(c, layout="classic", parked_s=None, lead_s=None, light_red_until=0.0)
    stack, log = run_env(env, 60.0, c)
    assert not env.collisions
    during = [r["err"] for r in log if 20 <= r["t"] < 45]
    print("25 s without GNSS: max position error %.2f m" % max(during))
    assert max(during) < 4.0

def test_car_parked_behind_at_start():
    from tests.harness import cfg as hcfg, run_env
    from tests.fake_env import FakeEnv
    c = hcfg()
    env = FakeEnv(c, layout="classic", parked_s=None, lead_s=None, light_red_until=0.0, behind_s=-7.0)
    stack, log = run_env(env, 15.0, c, verbose=False)
    assert not env.collisions
    assert not any(r["blocked"] for r in log), "the car behind was treated as being on top of the ego"
    assert log[-1]["s"] - 20.0 > 40.0, "car did not drive off (s=%.1f)" % (log[-1]["s"] - 20.0)
    print("drove %.0f m in 15 s with a car parked 7 m behind" % (log[-1]["s"] - 20.0))

def test_pass_slow_car_then_return():
    from tests import scenarios as sc
    env, log = sc.slow_car_free_left()
    assert not env.collisions, env.collisions[:3]
    left = [r for r in log if r["d"] < -2.5]
    assert left, "never passed"
    t_left = len(left) * (log[1]["t"] - log[0]["t"])
    assert abs(log[-1]["d"]) < 0.5, "did not return to the right lane (d=%.2f)" % log[-1]["d"]
    assert log[-1]["actors"]["slow"][0] < log[-1]["x"] - 5.0, "did not get past"
    assert env.min_dist["slow"] > 0.8
    assert t_left < 22.0, "occupied the left lane for %.0f s" % t_left
    print("passed with %.1f m side gap, %.0f s in the left lane, back in lane afterwards"
          % (env.min_dist["slow"], t_left))

def test_stay_behind_when_both_lanes_slow():
    from tests import scenarios as sc
    env, log = sc.slow_cars_both_lanes()
    assert not env.collisions, env.collisions[:3]
    early = _steady(log, 8.0, 26.0)
    assert min(r["d"] for r in early) > -1.0, "left the lane although the left lane is no faster"
    assert log[-1]["x"] > log[-1]["actors"]["ours"][0] + 5.0, "never passed once the left lane was free"
    assert abs(log[-1]["d"]) < 0.5
    print("stayed behind for 26 s, passed when it was free")

def test_let_speeder_pass_in_left_lane():
    from tests import scenarios as sc
    env, log = sc.violator_from_behind_left()
    assert not env.collisions, env.collisions[:3]
    assert env.min_dist["violator"] > 1.0, env.min_dist["violator"]
    assert log[-1]["actors"]["slow"][0] < log[-1]["x"] - 5.0, "never passed the slow car"
    print("speeder in the left lane: min gap %.1f m, then passed the slow car" % env.min_dist["violator"])

def test_speeder_in_own_lane():
    from tests import scenarios as sc
    env, log = sc.violator_from_behind_same_lane()
    assert not env.collisions
    steady = _steady(log, 10.0, 40.0)
    assert max(r["v"] for r in steady) < 8.33 + 0.6, "exceeded the speed limit"
    assert max(abs(r["d"]) for r in steady) < 0.8, "swerved"
    print("tailgater: held %.1f m/s (limit 8.3), no swerving, min gap %.1f m"
          % (max(r["v"] for r in steady), env.min_dist["violator"]))

def test_obeys_speed_limits():
    from tests import scenarios as sc
    env, log = sc.speed_limit_zone()
    assert not env.collisions
    zone = [r for r in log if 165.0 <= r["x"] < 295.0]
    before = [r for r in log if 60.0 <= r["x"] < 110.0]
    after = [r for r in log if r["x"] > 345.0]
    assert max(r["v"] for r in zone) < 8.33 + 0.6, max(r["v"] for r in zone)
    assert max(r["v"] for r in before) > 10.0 and max(r["v"] for r in after) > 10.0
    print("30 km/h zone: max %.1f m/s inside; %.1f m/s outside" % (max(r["v"] for r in zone), max(r["v"] for r in after)))

def test_traffic_light_cycle():
    from tests import scenarios as sc
    env, log = sc.red_light_cycle()
    assert not env.collisions
    line_x, front = env.stop_s - 20.0, _front(env)
    red = [r for r in log if r["light"] == "red"]
    assert max(r["x"] for r in red) + front < line_x + 0.3, "ran the red light"
    assert [r for r in red if r["v"] < 0.2], "never stopped"
    assert min(r["a_des"] for r in log) > -4.0, "braked harder than necessary"
    assert log[-1]["x"] > line_x + 60.0, "did not go on after green"
    print("yellow -> red: stopped %.1f m before the line, max decel %.1f m/s^2, restarted on green"
          % (line_x - max(r["x"] for r in red) - front, -min(r["a_des"] for r in log)))


def test_yellow_commit():
    from tests import scenarios as sc
    env, log = sc.yellow_commit()
    assert not env.collisions
    junction = [r for r in log if 105.0 < r["x"] < 135.0]
    assert min(r["v"] for r in junction) > 3.0, "stopped inside the junction"
    assert min(r["a_des"] for r in log) > -4.0 and not any(r["aeb"] for r in log), "slammed the brakes"

          % min(r["v"] for r in junction))


def test_red_light_runner():
    from tests import scenarios as sc
    worst = 1e9
    for eta in (9.0, 10.0, 10.7, 11.5, 12.5):
        env, log = sc.red_light_runner(eta=eta)
        assert not env.collisions, "eta=%.1f: %s" % (eta, env.collisions[:2])
        assert env.min_dist["runner"] > 0.5, (eta, env.min_dist["runner"])
        worst = min(worst, env.min_dist["runner"])
        assert log[-1]["x"] > 160.0, "eta=%.1f: did not go on afterwards (x=%.0f)" % (eta, log[-1]["x"])

def test_pedestrian_on_zebra_crossing():
    from tests import scenarios as sc
    env, log = sc.zebra_crossing()
    assert not env.collisions
    assert env.min_dist["walker"] > 1.5, env.min_dist["walker"]
    near = [r for r in log if 90.0 < r["x"] < 108.0]
    assert min(r["v"] for r in near) < 0.5, "did not stop for the pedestrian"
    assert log[-1]["x"] > 140.0, "never went on"

def test_waiting_pedestrian_does_not_block():
    from tests import scenarios as sc
    for y in (4.2, 6.0):
        env, log = sc.waiting_pedestrian(y=y)
        assert not env.collisions
        assert log[-1]["x"] > 140.0, "y=%.1f: blocked the road" % y
        zone = [r for r in log if 108.0 < r["x"] < 113.0]
        assert max(r["v"] for r in zone) < 4.3, (y, max(r["v"] for r in zone))

def test_jaywalker_from_behind_parked_van():
    from tests import scenarios as sc
    res = []
    for ttc in (3.0, 2.0, 1.6, 1.2):
        env, log = sc.jaywalker_from_van(ttc=ttc)
        assert not env.collisions, "ttc=%.1f: %s" % (ttc, env.collisions[:2])
        res.append((ttc, env.min_dist["jaywalker"]))
        assert env.min_dist["van"] > 0.4

def test_carla_adapter_with_a_fake_carla():
    import importlib
    import random
    from tests import fake_carla
    fake_carla.install()
    import avstack.sim.carla_env as ce
    import avstack.sim.scenario as sn
    importlib.reload(ce)
    importlib.reload(sn)
    random.seed(1)
    c = cfg()
    world = fake_carla.World()
    env = ce.CarlaEnv.__new__(ce.CarlaEnv)
    env.cfg, env.world, env.map, env.tm = c, world, world.map, fake_carla.TrafficManager()
    env.npc_ids, env._walkers, env.director, env.scout_route, env._first_route = [], [], None, None, None
    env._ego_z, env._sim_t = 0.0, 0.0
    env.stoch, env._orig_weather = False, None
    env.route_wps, env.route_xy, env.route_version = None, None, 0
    env._lights = [(world.light, [(385.0, 0.0, 0.0)])]
    env._cache_crosswalks()
    assert len(env.crosswalks()) == 2 and env.crosswalks()[0].shape == (4, 2), "crosswalk polygons"
    env._scout()
    assert env.scout_route is not None and env._first_route is not None, "scouting found nothing"
    assert len(env.scout_route["wps"]) > 400
    env.ego = world.try_spawn_actor(fake_carla.Blueprint("vehicle.audi.etron"), env._scout_start)
    first = env.plan_route(0.0, 0.0)
    assert first.shape[1] == 2 and len(first) > 400 and env.plan_route.__self__._first_route is None
    li = env.lane_info(100.0, 0.0)
    assert li.left_ok and not li.in_junction and li.left_width == 3.5
    assert env.lane_info(100.0, -3.5).left_ok is False
    assert env.stop_lines() == [], "lights farther than 150 m are not reported"
    env.ego.tf.location.x = 300.0
    sl = env.stop_lines()
    assert len(sl) == 1 and sl[0].state == "green" and not sl[0].is_stop
    world.light.state = fake_carla.TrafficLightState.Red
    assert env.stop_lines()[0].is_stop and env.stop_lines()[0].state == "red"
    world.light.state = fake_carla.TrafficLightState.Green
    env.ego.tf.location.x = 0.0

    d = sn.ScenarioDirector(env, c)
    env.director = d
    d.setup()
    kinds = sorted(type(e).__name__ for e in d.events)
    assert kinds == ["CrossingPedestrian", "CrossingPedestrian", "Jaywalker", "RedLightRunner", "Speeder"], kinds

    dt, x, t, first_walk = 0.05, 0.0, 0.0, None
    while x < 880.0:
        env.ego.tf.location.x = x
        d.step(t, x, 0.0, 8.0)
        for a in world.actors:
            if a.role == "" and a.controls and a.controls[-1].speed > 2.0 and first_walk is None and a.type_id.startswith("walker"):
                first_walk = (t, x)
        x += 8.0 * dt
        t += dt
    roles = [a.role for a in world.actors]
    assert roles.count("slow") == 2 and roles.count("speeder") == 1 and roles.count("runner") == 1, roles
    walkers = [a for a in world.actors if a.type_id.startswith("walker")]
    assert len(walkers) >= 3, "pedestrians: %d" % len(walkers)
    states = {e.name: e.state for e in d.events}
    assert "failed" not in states.values(), states
    runner = [a for a in world.actors if a.role == "runner"][0]
    assert runner.target_velocity is not None and runner.autopilot
    assert any(n == "set_path" for n, _ in env.tm.calls) and any(n == "ignore_lights_percentage" for n, a in env.tm.calls if a[1] == 100.0)
    speeder = [a for a in world.actors if a.role == "speeder"][0]
    assert speeder.tf.location.x < 100.0, "speeder must appear behind the ego"
    assert first_walk is not None, "the jaywalker / pedestrians never walked"
    print("      events: " + ", ".join("%s=%s" % kv for kv in states.items()))
    print("      scouted a %d m stretch, %d actors placed"
          % (len(env.scout_route["wps"]) * 2, len(world.actors), len(walkers)))

def _fake_carla_world(seed, stochastic=True):
    import importlib
    import random
    from tests import fake_carla
    fake_carla.install()
    import avstack.sim.carla_env as ce
    import avstack.sim.incidents as inc
    import avstack.sim.scenario as sn
    for m in (ce, sn, inc):
        importlib.reload(m)
    random.seed(seed)
    c = cfg()
    c.sim.seed = seed
    c.stochastic.enabled = stochastic
    world = fake_carla.World()
    env = ce.CarlaEnv.__new__(ce.CarlaEnv)
    env.cfg, env.world, env.map, env.tm = c, world, world.map, fake_carla.TrafficManager()
    env.stoch = stochastic
    env.npc_ids, env._walkers, env.director, env.scout_route, env._first_route = [], [], None, None, None
    env._ego_z, env._sim_t, env._orig_weather = 0.0, 0.0, None
    env.route_wps, env.route_xy, env.route_version = None, None, 0
    env._lights = [(world.light, [(385.0, 0.0, 0.0)])]
    env._cache_crosswalks()
    env._scout()
    env.ego = world.try_spawn_actor(fake_carla.Blueprint("vehicle.audi.etron"), env._scout_start)
    env.route_wps, env.route_xy = env.scout_route["wps"], env.scout_route["xy"]
    env.route_version = 1
    return c, world, env, inc, fake_carla

def _drive_fake(env, director, x_end, v=8.0, dt=0.05):
    x, t = 0.0, 0.0
    while x < x_end:
        env.ego.tf.location.x = x
        director.step(t, x, 0.0, v)
        x += v * dt
        t += dt
    return t

def test_stochastic_mode_with_a_fake_carla():
    def run(seed):
        c, world, env, inc, fc = _fake_carla_world(seed)
        c.stochastic.first_incident_after = 2.0
        c.stochastic.incident_interval = [8.0, 14.0]
        c.stochastic.max_active = 3
        d = inc.StochasticDirector(env, c)
        env.director = d
        d.setup()
        _drive_fake(env, d, 1050.0)
        d.close()
        hist = d.summary()["incidents"]
        return c, world, env, d, hist

    c, world, env, d, hist = run(11)
    kinds = [h["kind"] for h in hist]
    print("      seed 11: %d incidents: %s" % (len(hist), ", ".join(kinds)))
    assert len(hist) >= 5, kinds
    assert len(set(kinds)) >= 3, "too little variety: %s" % kinds
    failed = [(h["kind"], e) for h in hist for e in h["events"] if e["state"] == "failed"]
    assert not failed, failed
    assert all(h["params"] for h in hist), "an incident without parameters"
    alive = [a for a in world.actors if not a.destroyed and a is not env.ego]
    assert not alive, "%d actors were left in the world after close()" % len(alive)
    seq = lambda hh: [(h["kind"], tuple(sorted(h["params"].items()))) for h in hh]    
    _, _, _, _, hist2 = run(11)
    assert seq(hist) == seq(hist2), "the same seed must give the same incidents"
    _, _, _, _, hist3 = run(12)
    assert seq(hist) != seq(hist3), "another seed must give other incidents"
    seen = set(kinds)
    for sd in (21, 22, 23, 24, 25, 26):
        _, _, _, _, hh = run(sd)
        assert len(hh) >= 4, (sd, [h["kind"] for h in hh])
        seen |= {h["kind"] for h in hh}
    assert seen >= {"slow_car", "speeder", "jaywalker", "zebra", "runner", "parked"}, "kinds seen: %s" % sorted(seen)
    c, world, env, inc, fc = _fake_carla_world(5)
    env._randomize_run()
    assert c.traffic.vehicles != 20 or c.traffic.walkers != 12 or c.traffic.speed_difference_pct != 20
    assert world.weather.cloudiness <= 70.0 and world.weather.sun_altitude_angle >= 25.0
    cars = [world.try_spawn_actor(fc.Blueprint("vehicle.audi.a2"), fc.Transform(fc.Location(50.0 * i, 0, 0))) for i in range(60)]
    env._personalise_traffic([a.id for a in cars])
    names = [n for n, _ in env.tm.calls]
    assert "vehicle_percentage_speed_difference" in names and "ignore_lights_percentage" in names, set(names)
    seeds_vals = set()
    for sd in range(30, 36):
        c, world, env, inc, fc = _fake_carla_world(sd)
        env._randomize_run()
        seeds_vals.add((c.traffic.vehicles, c.traffic.walkers))
    assert len(seeds_vals) >= 4, "traffic counts hardly vary: %s" % seeds_vals
    c, world, env, inc, fc = _fake_carla_world(7)
    class _GRP:
        def trace_route(self, a, b):
            return [(env.map.road.make(float(a.x) + 2.0 * k, -2), None) for k in range(300)]
    env._grp = _GRP()
    c.route.min_distance, c.route.min_length = 0.0, 100.0
    env._first_route = None
    pts = env.plan_route(100.0, 0.0)
    assert len(pts) == 300 and env.route_version == 2 and len(env.route_wps) == 300

def test_supervisor_escalation():
    from avstack.planning.supervisor import StallSupervisor, classify
    assert classify("red light") == "light" and classify("yield: crosswalk") == "crosswalk"
    assert classify("yield #3 (pedestrian)") == "yield" and classify("follow #2 (blocked)") == "follow"
    assert classify("EMERGENCY BRAKE: x") == "aeb" and classify("cruise") == "other"
    c = cfg()
    sup = StallSupervisor(c.supervisor)
    t, x = 0.0, 0.0
    for _ in range(400):
        t, x = t + 0.05, x + 0.5
        r = sup.update(t, x, 0.0, 10.0, "cruise")
        assert r["level"] == 0 and r["relax"] is None and not r["recover"] and r["message"] is None
    msgs, levels = [], {}
    for _ in range(int(120.0 / 0.05)): 
        t += 0.05
        r = sup.update(t, x, 0.0, 0.0, "follow #1 (blocked)", "follow: left lane not clear")
        if r["message"]:
            msgs.append(r["message"])
        levels.setdefault(r["level"], t)
    assert len(msgs) == 3, msgs 
    assert "follow #1" in msgs[0] and "Asking the simulator" in msgs[2], msgs
    p, e = c.supervisor.patience["follow"], c.supervisor.recover_extra
    assert abs(levels[1] - 20.0 - p) < 1.0 and abs(levels[2] - 20.0 - p - e) < 1.0, levels
    assert r["relax"]["overtake"] and not r["relax"]["light"] and r["recover"]
    sup.recovered(t, "removed it")
    r = sup.update(t + 0.05, x, 0.0, 0.0, "follow #1")
    assert r["level"] == 0 and not r["recover"], "a recovery starts a new episode"
    r = sup.update(t + 3.0, x + 10.0, 0.0, 5.0, "cruise")     # moved on
    assert r["level"] == 0
    s = sup.summary()
    assert s["recoveries"] == 1 and s["stood_still_seconds"]["follow"] > 100.0, s

def test_never_stays_stopped_for_good():
    import contextlib
    import io
    from tests.fake_env import FakeEnv
    from tests.harness import run_env
    X0 = 20.0
    c = cfg()

    def run(env, seconds):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            stack, log = run_env(env, seconds, c, verbose=False)
        return stack, log, buf.getvalue()

    env = FakeEnv(c, layout="straight")
    env.car("ours", X0 + 60.0, 0.0, 0.0)
    env.car("left", X0 + 62.0, -3.5, 0.0)
    stack, log, out = run(env, 110.0)
    assert not env.collisions, env.collisions
    assert stack.supervisor.n_recoveries == 1 and "recovery: removed the standing" in out, out
    assert log[-1]["x"] > 250.0 and log[-1]["v"] > 5.0, "still not driving at the end: x=%.0f" % log[-1]["x"]
    assert max(r["stalled"] for r in log) < 45.0, "stood still too long"

    c = cfg()
    env = FakeEnv(c, layout="straight", junction_x=120.0, light_fn=lambda t: "red")
    stack, log, out = run(env, 125.0)
    assert not env.collisions and "Relaxing the rules" in out, out
    assert log[-1]["x"] > 200.0, "never got through the broken light: x=%.0f" % log[-1]["x"]

    c = cfg()
    env = FakeEnv(c, layout="straight")
    env.car("ours", X0 + 60.0, 0.0, 0.0)
    stack, log, out = run(env, 45.0)
    assert not env.collisions and stack.supervisor.n_recoveries == 0 and "[stall]" not in out, out
    assert log[-1]["x"] > 250.0

def test_recovery_with_a_fake_carla():
    c, world, env, inc, fc = _fake_carla_world(31)
    d = inc.StochasticDirector(env, c)
    env.director = d
    d.setup()
    ego_tf = env.ego.get_transform()
    fwd = ego_tf.get_forward_vector()
    blocker = world.try_spawn_actor(fc.Blueprint("vehicle.audi.a2"),
                                    fc.Transform(fc.Location(ego_tf.location.x + 12.0 * fwd.x,
                                                             ego_tf.location.y + 12.0 * fwd.y, 0.0),
                                                 ego_tf.rotation))
    far = world.try_spawn_actor(fc.Blueprint("vehicle.audi.a2"),
                                fc.Transform(fc.Location(ego_tf.location.x + 80.0 * fwd.x,
                                                         ego_tf.location.y + 80.0 * fwd.y, 0.0), ego_tf.rotation))
    assert env._blocker_ahead() is blocker
    res = env.recover({"kind": "follow"})
    assert blocker.destroyed and not far.destroyed and not res["teleported"], res
    sp = [fc.Transform(fc.Location(x, 0.0, 0.0), fc.Rotation(yaw=0.0)) for x in (5.0, 40.0, 300.0, 700.0, 1100.0)]
    env.map.get_spawn_points = lambda: sp
    far.tf = fc.Transform(fc.Location(300.0, 0.0, 0.0), ego_tf.rotation)     
    here = fc.Location(ego_tf.location.x, ego_tf.location.y, ego_tf.location.z)
    res = env.recover({"kind": "light"})
    new = env.ego.get_transform().location
    assert res["teleported"], res
    assert here.distance(new) > 80.0 and abs(new.x - 300.0) > 15.0, (here.x, new.x)
    assert env.route_wps is None and env.route_xy is None
    d.on_teleport()
    assert not d.stages
    env._first_route = None
    class NoRoutes:
        def trace_route(self, a, b):
            raise RuntimeError("no route")
    env._grp = NoRoutes()
    pts = env.plan_route(env.ego.get_location().x, env.ego.get_location().y)
    assert len(pts) >= 8 and env.route_wps is not None

def main():
    order = [n for n in globals() if n.startswith("test_")]
    failed = 0
    for name in order:
        print("[ RUN  ] %s" % name)
        try:
            globals()[name]()
            print("[  OK  ] %s" % name)
        except Exception:
            failed += 1
            traceback.print_exc()
            print("[ FAIL ] %s" % name)
    print("\n%d/%d passed" % (len(order) - failed, len(order)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
