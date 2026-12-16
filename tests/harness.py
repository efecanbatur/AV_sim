import math
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avstack.common.config import load_config  

def cfg():
    c = load_config(os.path.join(ROOT, "config.yaml"))
    c.perception.device = "cpu"
    return c

def run_env(env, seconds, c=None, detector=True, verbose=True, outages=(), stop_after_collision=False, recover=True):
    from avstack.pipeline import AVStack
    c = c or cfg()
    c.localization.gnss_outages = [list(o) for o in outages]
    env.with_detector = bool(detector)
    stack = AVStack(c, env.geom, env, env.T_cam, env.T_lidar, "cpu",
                    detector=env.detector if detector else None)
    log = []
    t0 = time.time()
    n = int(seconds / c.sim.dt)
    for _ in range(n):
        f = env.tick()
        ctrl, dbg = stack.step(f)
        env.apply_control(*ctrl)
        if recover and hasattr(env, "recover"):
            from avstack.recovery import maybe_recover
            maybe_recover(env, stack, dbg)
        if "pose" in dbg and "behavior" in dbg:
            s_true, d_true, _ = env.road.project(f.gt.x, f.gt.y)
            beh = dbg["behavior"]
            log.append({
                "t": dbg["t"], "s": s_true, "d": d_true, "v": f.gt.v, "x": f.gt.x, "y": f.gt.y,
                "mode": dbg["speed_info"]["reason"], "target": dbg["path"]["target"],
                "lane": beh["current"], "lane_target": beh["target"], "beh": beh["reason"], "v_pot": beh.get("v_pot"), "zones": [(bool(z["busy"]), bool(z["waiting"])) for z in dbg.get("zones", [])],
                "aeb": dbg["aeb"]["active"], "aeb_why": dbg["aeb"]["why"], "cte": dbg["cte"],
                "blocked": dbg["path"]["blocked"], "v_cap": dbg["v_cap"], "a_des": dbg["a_des"],
                "err": math.hypot(dbg["pose"][0] - f.gt.x, dbg["pose"][1] - f.gt.y),
                "actors": {a.name or str(a.id): (env.actor_pose(a)[0], env.actor_pose(a)[1], a.s if a.mode == "lane" else None,
                                                 a.v if a.mode == "lane" else float(np.hypot(*a.vxy)))
                           for a in env.actors},
                "n_tracks": len(dbg["tracks"]), "n_conf": len(dbg["conflicts"]),
                "stall": dbg["stall"]["level"], "stalled": dbg["stall"]["stalled"],
                "light": env._light_state(f.t) if env.stop_s is not None else "-",
            })
        if stop_after_collision and env.collisions:
            break
    if verbose:
        print("      simulated %.0f s in %.1f s wall (%.1f ms/tick)" % (
            seconds, time.time() - t0, (time.time() - t0) / n * 1000))
    return stack, log
