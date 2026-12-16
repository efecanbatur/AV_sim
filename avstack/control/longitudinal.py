import numpy as np

class LongitudinalController:
    def __init__(self, cfg, v_max):
        self.cfg = cfg
        self.v_max = v_max
        self.v_ref = 0.0
        self.integral = 0.0

    def reset(self, v):
        self.v_ref = v
        self.integral = 0.0

    def step(self, a_des, v, dt):
        c = self.cfg
        self.v_ref = float(np.clip(self.v_ref + a_des * dt, 0.0, self.v_max))
        self.v_ref = float(np.clip(self.v_ref, v - c.max_ref_lead, v + c.max_ref_lead))
        self.v_ref = max(self.v_ref, 0.0)

        if self.v_ref < 0.05 and v < 0.3 and a_des <= 0.05:
            self.integral = 0.0
            return 0.0, c.hold_brake, self.v_ref

        e = self.v_ref - v
        u = a_des + c.kp * e + c.ki * self.integral + c.k_drag_ff * v
        saturated = (u > c.max_throttle_accel) or (u < -c.max_brake_decel)
        if not saturated:
            self.integral = float(np.clip(self.integral + e * dt, -c.i_limit, c.i_limit))
        if u >= 0.0:
            throttle = float(np.clip(u / c.max_throttle_accel, 0.0, c.max_throttle))
            return throttle, 0.0, self.v_ref
        if -u < c.coast_decel:
            return 0.0, 0.0, self.v_ref
        brake = float(np.clip((-u - c.coast_decel) / c.max_brake_decel, 0.0, 1.0))
        return 0.0, brake, self.v_ref
