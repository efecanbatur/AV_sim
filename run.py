import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from avstack.common.config import load_config  # noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    p.add_argument("--town", help="e.g. Town01, Town03, Town10HD_Opt")
    p.add_argument("--npc", type=int, help="number of traffic vehicles")
    p.add_argument("--speed", type=float, help="top speed [m/s]")
    p.add_argument("--walkers", type=int, help="number of background pedestrians")
    p.add_argument("--no-scenario", action="store_true", help="no scripted events")
    p.add_argument("--no-scout", action="store_true", help="a default spawn point")
    p.add_argument("--controller", choices=["stanley", "pure_pursuit"])
    p.add_argument("--no-detector", action="store_true", help="disable the camera CNN")
    p.add_argument("--no-viz", action="store_true", help="no OpenCV window")
    p.add_argument("--cpu", action="store_true", help="force CPU for perception")
    p.add_argument("--gt-pose", action="store_true", help="control with ground-truth pose instead of the EKF")
    p.add_argument("--gnss-outage", type=float, nargs=2, action="append", metavar=("START", "END"),
                   help="GNSS-denied window in seconds since start")
    p.add_argument("--parked-car", type=float, metavar="M", help="park a car this many metres ahead in the ego lane")
    p.add_argument("--random", "--stochastic", dest="random", action="store_true",
                   help="stochastic mode")
    p.add_argument("--seed", type=int, help="random seed")
    p.add_argument("--limit-factor", type=float, metavar="F",
                   help="drive at F * the speed limit")
    p.add_argument("--duration", type=float, help="stop after this duration")
    return p.parse_args()
def apply_overrides(cfg, a):
    if a.town:
        cfg.sim.town = a.town
    if a.npc is not None:
        cfg.traffic.vehicles = a.npc
    if a.speed:
        cfg.planning.speed.max_speed = a.speed
    if a.limit_factor:
        cfg.planning.speed.limit_factor = a.limit_factor
    if a.walkers is not None:
        cfg.traffic.walkers = a.walkers
    if a.no_scenario:
        cfg.scenario.enabled = False
    if a.no_scout:
        cfg.scenario.scout = False
    if a.controller:
        cfg.control.lateral.type = a.controller
    if a.no_detector:
        cfg.perception.detector.enabled = False
    if a.no_viz:
        cfg.viz.enabled = False
    if a.cpu:
        cfg.perception.device = "cpu"
    if a.gt_pose:
        cfg.localization.use_ground_truth = True
    if a.gnss_outage:
        cfg.localization.gnss_outages = [list(w) for w in a.gnss_outage]
    if a.parked_car:
        cfg.scenario.parked_car_ahead = a.parked_car
    if a.random:
        cfg.stochastic.enabled = True
        if a.seed is None:
            import secrets
            cfg.sim.seed = secrets.randbelow(2 ** 31 - 1)
        if a.npc is not None:                  
            cfg.stochastic.vehicles = [a.npc, a.npc]
        if a.walkers is not None:
            cfg.stochastic.walkers = [a.walkers, a.walkers]
    if a.seed is not None:
        cfg.sim.seed = a.seed
def pick_device(pref):
    import torch
    if pref == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
def write_incident_log(director, logger):
    """Stochastic mode"""
    import json
    try:
        director.close()
        info = director.summary()
    except Exception:  # noqa: BLE001
        return
    print("[run] seed %d, %d incident(s):" % (info["seed"], len(info["incidents"])))
    for inc in info["incidents"]:
        st = ", ".join("%s=%s" % (e["name"], e["state"]) for e in inc["events"]) or "cars only"
        print("      t=%5.0f s  %-10s %s  [%s]" % (inc["t"], inc["kind"], inc["params"], st))
    if logger is not None:
        path = os.path.join(logger.dir, "incidents.json")
        with open(path, "w") as f:
            json.dump(info, f, indent=1)
        print("[run] incident log: %s" % path)
def write_run_summary(stack, logger, dist, sim_t):
    import json
    info = stack.supervisor.summary()
    still = sum(info["stood_still_seconds"].values())
    print("[run] drove %.0f m in %.0f s: average %.1f m/s (%.0f km/h); stood still %.0f s%s"
          % (dist, sim_t, dist / max(sim_t, 1e-6), 3.6 * dist / max(sim_t, 1e-6), still,
             (" (" + ", ".join("%s %.0f s" % kv for kv in info["stood_still_seconds"].items()) + ")") if still > 1 else ""))
    if info["recoveries"]:
        print("[run] the supervisor had to step in %d time(s)" % info["recoveries"])
    if logger is not None:
        info.update({"distance_m": round(dist, 1), "seconds": round(sim_t, 1)})
        try:
            with open(os.path.join(logger.dir, "summary.json"), "w") as f:
                json.dump(info, f, indent=1)
        except OSError:
            pass
def count_collisions(events, fps):
    n, last = 0, -10 ** 9
    for frame, _ in events:
        if frame - last > fps:
            n += 1
        last = frame
    return n
def main():
    args = parse_args()
    cfg = load_config(args.config)
    apply_overrides(cfg, args)
    import torch
    device = pick_device(cfg.perception.device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    from avstack.perception.detector import CameraDetector
    from avstack.pipeline import AVStack
    from avstack.recovery import maybe_recover
    from avstack.sim.carla_env import CarlaEnv, sensor_matrix
    from avstack.viz.logger import RunLogger
    if cfg.get("stochastic", {}).get("enabled", False):
        print("[random] seed %d" % cfg.sim.seed)
    env = CarlaEnv(cfg)
    display = logger = stack = None
    sim_t = dist = 0.0
    try:
        detector = None
        if cfg.perception.detector.enabled:
            detector = CameraDetector(cfg.perception.detector, device)
        stack = AVStack(cfg, env.geom, env, sensor_matrix(cfg.sensors.camera),
                        sensor_matrix(cfg.sensors.lidar), device, detector)
        if cfg.viz.enabled:
            from avstack.viz.display import Display
            display = Display(cfg.viz, stack.camera, env.geom)
        if cfg.logging.enabled:
            logger = RunLogger(cfg.logging, args.config)

        fps = int(round(1.0 / cfg.sim.dt))
        status = {"device": device + (" fp16" if detector is not None and detector.use_fp16 else ""),
                  "collisions": 0, "scenario": ""}
        last_print, ticks, wall0 = time.time(), 0, time.time()
        sim_t, dist, errors = 0.0, 0.0, [0, 0]       
        while True:
            try:
                frame = env.tick()
            except Exception as e:  # noqa: BLE001
                errors[0] += 1
                errors[1] += 1
                print("[run] simulator tick failed (%s: %s), trying again" % (type(e).__name__, e))
                if errors[0] > 20:
                    raise
                continue
            try:
                ctrl, dbg = stack.step(frame)
                errors[0] = 0
            except Exception as e:  # noqa: BLE001
                errors[0] += 1
                errors[1] += 1
                if errors[1] <= 3 or errors[1] % 100 == 0:
                    import traceback
                    traceback.print_exc()
                    print("[run] the stack failed in this tick (%s: %s)" % (type(e).__name__, e))
                env.apply_control(0.0, 0.0, 0.6)
                if errors[0] == 5:
                    print("[run] 5 failures in a row: resetting the stack's state")
                    stack.reset_after_teleport()
                if errors[0] > 300:
                    raise
                continue
            env.apply_control(ctrl.throttle, ctrl.steer, ctrl.brake)
            if "pose" in dbg:
                dist += max(dbg["pose"][3], 0.0) * cfg.sim.dt
                sim_t = dbg["t"]
            maybe_recover(env, stack, dbg)
            ticks += 1
            status["collisions"] = count_collisions(env.collisions, fps)
            status["scenario"] = env.director.status() if env.director is not None else ""
            if logger:
                logger.log(dbg, status["collisions"])
            if display:
                key = display.render(frame, dbg, status)
                if key in (ord("q"), 27):
                    break
                if key == ord("g"):
                    stack.gnss_denied_manual = not stack.gnss_denied_manual
                    print("[run] GNSS %s" % ("DENIED" if stack.gnss_denied_manual else "restored"))
                if (cfg.viz.get("manual_triggers", False) and env.director is not None
                        and key in (ord("j"), ord("r"), ord("p"), ord("v"))):
                    env.director.trigger(chr(key))
            now = time.time()
            if now - last_print > 5.0 and "pose" in dbg:
                gt, pose = dbg["gt"], dbg["pose"]
                err = ((pose[0] - gt.x) ** 2 + (pose[1] - gt.y) ** 2) ** 0.5
                print("[t=%6.1fs] v=%4.1f/%4.1f m/s  %-24s lane %+d %-22s EKF err %.2f m  stack %.0f ms  %.1f ticks/s  collisions %d" % (
                    dbg["t"], pose[3], dbg["v_cap"], dbg["speed_info"]["reason"][:24], dbg["behavior"]["current"],
                    dbg["behavior"]["state"], err, dbg["timing"]["loop_ms"], ticks / (now - wall0),
                    status["collisions"]))
                last_print = now
            if args.duration and dbg["t"] >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if env.director is not None and hasattr(env.director, "summary"):
            write_incident_log(env.director, logger)
        if stack is not None:
            write_run_summary(stack, logger, dist, sim_t)
        if logger:
            logger.close()
            print("[run] log: %s" % logger.path)
        if display:
            display.close()
        env.close()

if __name__ == "__main__":
    main()
