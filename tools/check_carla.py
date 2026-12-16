import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from avstack.common.config import load_config  # noqa: E402

RESULTS = []

def check(name, fn):
    try:
        info = fn()
        RESULTS.append((name, True, info or ""))
        print("  OK    %-34s %s" % (name, info or ""))
        return True
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, "%s: %s" % (type(e).__name__, e)))
        print("  FAIL  %-34s %s: %s" % (name, type(e).__name__, e))
        if os.environ.get("CHECK_VERBOSE"):
            traceback.print_exc()
        return False

def main(carla=None, client=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(root, "config.yaml"))
    if carla is None:
        import carla
    st = {}
    print("carla-av CARLA check\n")

    def connect():
        st["client"] = client or carla.Client(cfg.sim.host, cfg.sim.port)
        st["client"].set_timeout(20.0)
        st["world"] = st["client"].get_world()
        st["map"] = st["world"].get_map()
        return "server %s, map %s" % (st["client"].get_server_version(), st["map"].name)
    if not check("connect", connect):
        return 1
    world, cmap, client = st["world"], st["map"], st["client"]
    bl = world.get_blueprint_library()

    def blueprints():
        miss = [n for n in (cfg.vehicle.blueprint, "sensor.camera.rgb", "sensor.lidar.ray_cast", "sensor.other.imu",
                            "sensor.other.gnss", "sensor.other.collision", "controller.ai.walker") if not bl.filter(n)]
        if miss:
            raise RuntimeError("missing blueprints: %s" % miss)
        return "%d vehicles, %d pedestrians" % (len(bl.filter("vehicle.*")), len(bl.filter("walker.pedestrian.*")))
    check("blueprints", blueprints)

    def spawns():
        sp = cmap.get_spawn_points()
        st["spawns"] = sp
        return "%d spawn points" % len(sp)
    check("spawn points", spawns)

    def planner():
        sys.path.append(os.path.join(os.path.expanduser(cfg.sim.carla_root), "PythonAPI", "carla"))
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        grp = GlobalRoutePlanner(cmap, cfg.route.sampling)
        sp = st.get("spawns") or cmap.get_spawn_points()
        for k in range(1, min(len(sp), 25)):
            r = grp.trace_route(sp[0].location, sp[k].location)
            if len(r) > 20:
                return "route of %d waypoints" % len(r)
        raise RuntimeError("no route found between spawn points")
    check("route planner", planner)

    def lights():
        tls = list(world.get_actors().filter("traffic.traffic_light"))
        n_stop = 0
        for tl in tls:
            n_stop += len(tl.get_stop_waypoints())
            tl.get_state()
        return "%d lights, %d stop lines" % (len(tls), n_stop)
    check("traffic lights", lights)

    def crosswalks():
        from avstack.sim.scenario_geom import split_crosswalks
        polys = split_crosswalks([(l.x, l.y) for l in cmap.get_crosswalks()])
        return "%d crosswalk polygons" % len(polys)
    check("crosswalks", crosswalks)

    spawned = []

    def traffic_manager():
        tm = client.get_trafficmanager(cfg.sim.tm_port)
        bp = bl.filter("vehicle.audi.a2")[0] if bl.filter("vehicle.audi.a2") else bl.filter("vehicle.*")[0]
        car = None
        for sp in st.get("spawns") or cmap.get_spawn_points():
            car = world.try_spawn_actor(bp, sp)
            if car is not None:
                break
        if car is None:
            raise RuntimeError("could not spawn a test car")
        spawned.append(car)
        car.set_autopilot(True, tm.get_port())
        tm.vehicle_percentage_speed_difference(car, 30.0)
        tm.ignore_lights_percentage(car, 0.0)
        tm.ignore_vehicles_percentage(car, 0.0)
        tm.auto_lane_change(car, False)
        tm.distance_to_leading_vehicle(car, 3.0)
        tm.set_desired_speed(car, 30.0)
        tm.set_path(car, [car.get_location(), cmap.get_waypoint(car.get_location()).next(30.0)[0].transform.location])
        return "autopilot + 7 per-vehicle settings"
    check("traffic manager", traffic_manager)

    def walkers():
        wbp = bl.filter("walker.pedestrian.*")[0]
        loc = world.get_random_location_from_navigation()
        w = world.try_spawn_actor(wbp, carla.Transform(loc))
        if w is None:
            raise RuntimeError("could not spawn a pedestrian")
        spawned.append(w)
        w.apply_control(carla.WalkerControl(carla.Vector3D(1.0, 0.0, 0.0), 1.4, False))
        lp = world.ground_projection(carla.Location(loc.x, loc.y, 50.0), 100.0)
        return "spawn + WalkerControl, ground z %s" % ("%.2f" % lp.location.z if lp is not None else "n/a")
    check("walkers", walkers)

    def weather():
        orig = world.get_weather()
        try:
            world.set_weather(carla.WeatherParameters(cloudiness=30.0, precipitation=0.0, fog_density=0.0,
                                                      sun_altitude_angle=50.0, precipitation_deposits=0.0,
                                                      wind_intensity=10.0, sun_azimuth_angle=90.0))
        finally:
            world.set_weather(orig)
        return "set and restored"
    check("weather", weather)

    def sync_mode():
        s0 = world.get_settings()
        try:
            s = world.get_settings()
            s.synchronous_mode, s.fixed_delta_seconds = True, cfg.sim.dt
            world.apply_settings(s)
            world.tick()
        finally:
            world.apply_settings(s0)
        return "synchronous 20 Hz tick, restored"
    check("synchronous mode", sync_mode)

    for a in spawned:
        try:
            a.destroy()
        except Exception:  # noqa: BLE001
            pass
    bad = [r for r in RESULTS if not r[1]]
    print("\n%d checks, %d failed" % (len(RESULTS), len(bad)))
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
