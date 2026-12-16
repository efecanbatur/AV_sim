import argparse
import sys
import time
import numpy as np
from tests.fake_env import FakeEnv
from tests.harness import cfg, run_env

EGO_HL = 2.0

def sample_world(seed):
    rng = np.random.default_rng(seed)
    U = lambda a, b: float(rng.uniform(a, b)) 
    P = lambda p: bool(rng.random() < p) 
    spec = {"seed": seed, "features": []}
    c = cfg()
    has_speeder = P(0.4)
    ego_s = 250.0 if has_speeder else 20.0
    x0 = ego_s - 20.0 
    spec["speeder"] = None
    order = list(rng.permutation(["junction", "zebra", "jaywalker", "parked"]))
    kinds = [k for k in order if P(0.6)]
    cursor = x0 + U(60.0, 110.0)
    junction_x = crosswalk_x = None
    light_fn = None
    runner = None
    placed = {}
    for k in kinds:
        cursor += U(55.0, 110.0)
        if k == "junction":
            junction_x = cursor
            g, y_, period = U(14.0, 26.0), 3.0, U(36.0, 56.0)
            phase = U(0.0, period)
            def light(t, g=g, y_=y_, period=period, phase=phase):
                u = (t + phase) % period
                return "green" if u < g else "yellow" if u < g + y_ else "red"
            light_fn = light
            spec["features"].append("junction@%.0f (green %.0fs of %.0fs, phase %.0f)" % (cursor - x0, g, period, phase))
            if P(0.6):
                runner = {"eta_off": U(-1.6, 1.6), "speed": U(10.0, 16.0), "y0": -U(110.0, 170.0)}
            cursor += 25.0
        elif k == "zebra":
            crosswalk_x = cursor
            placed["zebra"] = cursor
            spec["features"].append("zebra@%.0f" % (cursor - x0))
            cursor += 10.0
        elif k == "jaywalker":
            placed["jaywalker"] = cursor
            spec["features"].append("jaywalker@%.0f" % (cursor - x0))
            cursor += 10.0
        else:
            placed["parked"] = cursor
            spec["features"].append("parked@%.0f" % (cursor - x0))
            cursor += 10.0
    if junction_x is not None and crosswalk_x is not None and abs(junction_x - crosswalk_x) < 45.0:
        crosswalk_x = None
        placed.pop("zebra", None)
        spec["features"].append("(zebra dropped: too close to the junction)")

    zone = None
    if P(0.4):
        a = x0 + U(80.0, 250.0)
        zone = (a, a + U(100.0, 220.0), U(8.0, 11.2))
        spec["features"].append("limit %.1f m/s from %.0f to %.0f" % (zone[2], zone[0] - x0, zone[1] - x0))

        def limit(x, zone=zone):
            return zone[2] if zone[0] <= x < zone[1] else 13.9
    else:
        limit = 13.9
    spec["zone"] = zone

    env = FakeEnv(c, layout="straight", junction_x=junction_x, light_fn=light_fn, crosswalk_x=crosswalk_x,
                  ego_start_s=ego_s, speed_limit=limit, seed=seed)

    S0 = ego_s
    slow_s = None
    if P(0.65):
        slow_s = S0 + U(35.0, 120.0)
        v = U(3.0, 7.0)
        env.car("slow", slow_s, 0.0, v, v0=v)
        spec["features"].append("slow car @%.0f m, %.1f m/s" % (slow_s - S0, v))
    if P(0.4):
        s = (slow_s if slow_s is not None else S0 + U(50.0, 120.0)) + U(-12.0, 25.0)
        v = U(4.0, 8.5)
        speed_up = P(0.4)
        t_up = U(10.0, 35.0)
        env.car("slow-left", s, -3.5, v, v0=(lambda t, v=v, t_up=t_up, speed_up=speed_up:
                                                 (v if (t < t_up or not speed_up) else 14.0)))
        spec["features"].append("slow left car @%.0f m, %.1f m/s%s" % (s - S0, v, (" (speeds up at %.0fs)" % t_up) if speed_up else ""))
    if has_speeder:
        lane = 0.0 if P(0.35) else -3.5
        v = U(17.0, 25.0)
        s = S0 - U(110.0, 200.0)
        env.car("speeder", s, lane, v, v0=v)
        spec["speeder"] = {"lane": lane, "v": v}
        spec["features"].append("speeder %.1f m/s in the %s lane, %.0f m behind" % (v, "right" if lane == 0 else "left", S0 - s))

    ttc_min = None
    if "parked" in placed:
        env.car("parked", placed["parked"] + 20.0, 0.0, 0.0)
    if "jaywalker" in placed:
        xv = placed["jaywalker"]
        ttc = U(1.8, 3.6)
        run = U(2.2, 3.5)
        ttc_min = ttc
        env.parked_van("van", xv + 20.0, 3.0)
        env.walker("jaywalker", xv + 1.0, 4.6, to=(xv + 1.0, -9.0), speed=run,
                   start=lambda e, ttc=ttc, xv=xv: e.state[0] > xv - ttc * max(e.state[3], 6.0) - 2.0)
        spec["features"].append("jaywalker ttc %.1f s, speed %.1f m/s" % (ttc, run))
    if crosswalk_x is not None:
        if P(0.7):
            sp = U(1.0, 1.8)
            d_trig = U(28.0, 48.0)
            env.walker("zebra-walker", crosswalk_x + 1.5, 7.0, to=(crosswalk_x + 1.5, -9.0), speed=sp,
                       start=lambda e, cx=crosswalk_x, d=d_trig: e.state[0] > cx - d)
            spec["features"].append("zebra pedestrian walks at %.1f m/s (starts %.0f m before)" % (sp, d_trig))
        else:
            y = U(4.2, 6.0)
            env.walker("zebra-waiter", crosswalk_x + 1.5, y, to=(crosswalk_x + 1.5, y), speed=0.0, start=lambda e: False)
            spec["features"].append("zebra: somebody waits at y=%.1f" % y)
    if junction_x is not None and runner is not None:
        env.building("shop_left", junction_x - 22.0, -14.0, 12.0, 8.0)
        env.building("shop_right", junction_x - 22.0, 14.0, 12.0, 8.0)
        d_run = -runner["y0"]
        eta = d_run / runner["speed"] + runner["eta_off"]
        env.cross_car("runner", junction_x, runner["y0"], runner["speed"], direction=+1,
                      start=lambda e, jx=junction_x, eta=eta: (jx - e.state[0]) / max(e.state[3], 1.0) < eta)
        spec["features"].append("red-light runner %.1f m/s (eta %.1f s)" % (runner["speed"], eta))

    spec["hard"] = ttc_min is not None and ttc_min < 1.9
    seconds = 85.0
    return env, c, spec, seconds, x0, junction_x, limit

def check(env, log, spec, x0, junction_x, limit):
    problems, stats = [], {}
    dt = 0.05
    if env.collisions:
        who = sorted({n for _, n, _ in env.collisions})
        speed = max(v for _, _, v in env.collisions)
        problems.append("collision with %s at up to %.1f m/s%s" % (who, speed, " (hard case: ttc < 1.9 s)" if spec["hard"] else ""))
    # red light
    if junction_x is not None:
        stop_x = junction_x - 9.0 + 0.0
        red_since = None
        prev_front = None
        for r in log:
            front = r["x"] + EGO_HL
            if r["light"] == "red":
                red_since = r["t"] if red_since is None else red_since
            else:
                red_since = None
            if prev_front is not None and prev_front <= stop_x < front and r["light"] == "red" \
                    and red_since is not None and r["t"] - red_since > 0.5:
                problems.append("ran a red light at t=%.1f s (red for %.1f s, speed %.1f m/s)" % (r["t"], r["t"] - red_since, r["v"]))
                break
            prev_front = front
    # speeding
    over = 0.0
    worst = 0.0
    prev_lim, allow_until = None, -1.0
    for r in log:
        lim = limit(r["x"]) if callable(limit) else limit
        if prev_lim is not None and lim < prev_lim - 1.0:
            allow_until = r["t"] + max(0.0, (r["v"] - lim - 0.8) / 2.5) + 0.5
        prev_lim = lim
        if r["v"] > lim + 0.8 and r["t"] >= allow_until:
            over += dt
            worst = max(worst, r["v"] - lim)
        else:
            over = 0.0
        if over > 2.0:
            problems.append("speeding: %.1f m/s over the limit at t=%.1f s" % (worst, r["t"]))
            break
    # left-lane hogging
    last_need = -99.0
    waste = 0.0
    for r in log:
        in_left = r["y"] < -1.75
        if not in_left:
            continue
        need = False
        for name, (ax, ay, s_, v_) in r["actors"].items():
            if name.startswith("shop") or name == "runner":
                continue
            if abs(ay) < 1.8 and -15.0 < ax - r["x"] < 70.0 and (v_ is None or v_ < r["v"] + 0.5 or v_ < 9.0):
                need = True
        if need:
            last_need = r["t"]
        elif r["t"] - last_need > 6.0:
            waste += dt
    stats["left_waste_s"] = waste
    if waste > 8.0:
        problems.append("stayed in the left lane for %.0f s without a reason" % waste)
    # progress
    stats["x_end"] = log[-1]["x"] - x0
    if log[-1]["x"] - x0 < 150.0:
        problems.append("made only %.0f m in %.0f s (stuck?)" % (log[-1]["x"] - x0, log[-1]["t"]))
    stats["avg_v"] = float(sum(r["v"] for r in log) / len(log))
    stats["still_s"] = float(sum(dt for r in log if r["v"] < 0.3))
    stats["max_v"] = float(max(r["v"] for r in log))
    stats["max_decel"] = float(-min(r["a_des"] for r in log))
    stats["aeb_ticks"] = sum(1 for r in log if r["aeb"])
    for n, d in env.min_dist.items():
        if n in ("jaywalker", "zebra-walker", "zebra-waiter") and d < 0.6 and not env.collisions:
            problems.append("near miss with %s: %.2f m" % (n, d))
    return problems, stats

def run_trial(seed, verbose=False):
    env, c, spec, seconds, x0, jx, limit = sample_world(seed)
    t0 = time.time()
    stack, log = run_env(env, seconds, c, verbose=False)
    problems, stats = check(env, log, spec, x0, jx, limit)
    return {"seed": seed, "problems": problems, "stats": stats, "spec": spec, "wall": time.time() - t0}

def _worker(seed):
    try:
        return run_trial(seed)
    except Exception as e: 
        import traceback
        return {"seed": seed, "problems": ["EXCEPTION %s: %s\n%s" % (type(e).__name__, e, traceback.format_exc())],
                "stats": {}, "spec": {"features": []}, "wall": 0.0}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--seed", type=int, help="run exactly this trial")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    seeds = [a.seed] if a.seed is not None else list(range(a.seed0, a.seed0 + a.n))
    t0 = time.time()
    if len(seeds) == 1 or a.procs <= 1:
        results = [_worker(s) for s in seeds]
    else:
        import multiprocessing as mp
        with mp.Pool(a.procs) as pool:
            results = []
            for r in pool.imap_unordered(_worker, seeds):
                results.append(r)
                print("seed %d: %s  (%d/%d)" % (r["seed"], "ok" if not r["problems"] else "FAIL", len(results), len(seeds)), flush=True)
    results.sort(key=lambda r: r["seed"])
    bad = [r for r in results if r["problems"]]
    for r in results:
        if r["problems"] or a.verbose:
            print("\nseed %d  %s" % (r["seed"], "FAIL" if r["problems"] else "ok"))
            for f in r["spec"]["features"]:
                print("   -", f)
            for p in r["problems"]:
                print("   !!", p)
            if r["stats"]:
                print("   stats:", {k: round(v, 2) for k, v in r["stats"].items()})
    hard = [r for r in bad if r["spec"].get("hard")]
    print("\n%d trials, %d with problems, %.0f s" % (len(results), len(bad), len(hard), time.time() - t0))
    sys.exit(1 if len(bad) - len(hard) > 0 else 0)

if __name__ == "__main__":
    main()
