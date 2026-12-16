from tests.fake_env import FakeEnv
from tests.harness import cfg, run_env

X0 = 20.0 

def slow_car_free_left():
    c = cfg()
    env = FakeEnv(c, layout="straight")
    env.car("slow", X0 + 70.0, 0.0, 4.0)
    return (env,) + (run_env(env, 40.0, c)[1],)

def slow_cars_both_lanes():
    c = cfg()
    env = FakeEnv(c, layout="straight")
    env.car("ours", X0 + 28.0, 0.0, 4.0)
    env.car("left", X0 + 31.0, -3.5, 4.8, v0=lambda t: 4.8 if t < 28.0 else 14.0)
    return (env,) + (run_env(env, 60.0, c)[1],)

def violator_from_behind_left():
    c = cfg()
    S = 250.0 
    env = FakeEnv(c, layout="straight", ego_start_s=S)
    env.car("slow", S + 70.0, 0.0, 4.0)
    env.car("violator", S - 205.0, -3.5, 20.0, v0=20.0)
    return (env,) + (run_env(env, 40.0, c)[1],)

def violator_from_behind_same_lane():
    c = cfg()
    env = FakeEnv(c, layout="straight", speed_limit=8.3)
    env.car("violator", X0 - 25.0, 0.0, 14.0, v0=22.0)
    return (env,) + (run_env(env, 40.0, c)[1],)

def speed_limit_zone():
    c = cfg()
    env = FakeEnv(c, layout="straight",
                  speed_limit=lambda x: 8.33 if 120.0 <= x < 300.0 else 13.9)
    return (env,) + (run_env(env, 50.0, c)[1],)

def red_light_cycle():
    c = cfg()

    def light(t):
        return "green" if t < 7.0 else "yellow" if t < 10.0 else "red" if t < 32.0 else "green"

    env = FakeEnv(c, layout="straight", junction_x=120.0, light_fn=light)
    return (env,) + (run_env(env, 50.0, c)[1],)

def yellow_commit():
    c = cfg()
    hold = {"t0": None}
    box = {}

    def light(t):
        e = box["env"]
        if hold["t0"] is None and e.state[0] > 101.0:
            hold["t0"] = t
        if hold["t0"] is None:
            return "green"
        dt = t - hold["t0"]
        return "yellow" if dt < 3.0 else "red" if dt < 25.0 else "green"

    env = FakeEnv(c, layout="straight", junction_x=120.0, light_fn=light)
    box["env"] = env
    return (env,) + (run_env(env, 30.0, c)[1],)

def red_light_runner(eta=10.7, speed=14.0):
    c = cfg()
    env = FakeEnv(c, layout="straight", junction_x=140.0, light_fn=lambda t: "green")
    env.building("shop_left", 118.0, -14.0, 12.0, 8.0)
    env.building("shop_right", 118.0, 14.0, 12.0, 8.0)
    env.cross_car("runner", 140.0, -150.0, speed, direction=+1,
                  start=lambda e: (140.0 - e.state[0]) / max(e.state[3], 1.0) < eta)
    return (env,) + (run_env(env, 40.0, c)[1],)

def zebra_crossing():
    c = cfg()
    env = FakeEnv(c, layout="straight", crosswalk_x=110.0)
    env.walker("walker", 111.5, 7.0, to=(111.5, -9.0), speed=1.4,
               start=lambda e: e.state[0] > 72.0)
    return (env,) + (run_env(env, 40.0, c)[1],)

def waiting_pedestrian(y=4.2):
    c = cfg()
    env = FakeEnv(c, layout="straight", crosswalk_x=110.0)
    env.walker("waiter", 111.5, y, to=(111.5, y), speed=0.0, start=lambda e: False)
    return (env,) + (run_env(env, 35.0, c)[1],)

def jaywalker_from_van(ttc=2.0):
    c = cfg()
    env = FakeEnv(c, layout="straight")
    xv = 120.0
    env.parked_van("van", X0 + xv, 3.0)
    env.walker("jaywalker", xv + 1.0, 4.6, to=(xv + 1.0, -9.0), speed=2.6,
               start=lambda e, ttc=ttc: e.state[0] > xv - ttc * max(e.state[3], 6.0) - 2.0)
    return (env,) + (run_env(env, 30.0, c)[1],)
