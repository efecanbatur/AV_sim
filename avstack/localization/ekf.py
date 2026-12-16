import math
import numpy as np
from avstack.common.geometry import wrap_angle

# %99 chi-square thresholds for 1 and 2 degrees of freedom
_CHI2 = {1: 6.63, 2: 9.21}

class PoseEKF:
    def __init__(self, cfg):
        self.cfg = cfg
        self.x = np.zeros(5)
        self.P = np.eye(5)
        self.initialized = False
        self.stats = {"gnss_used": 0, "gnss_rejected": 0}

    def initialize(self, px, py, yaw, v):
        c = self.cfg
        self.x = np.array([px, py, yaw, v, 0.0])
        self.P = np.diag([
            c.gnss_std ** 2, c.gnss_std ** 2,
            math.radians(5.0) ** 2, 1.0, math.radians(0.5) ** 2,
        ])
        self.initialized = True

    def predict(self, accel_x, gyro_z, dt):
        c = self.cfg
        px, py, yaw, v, bg = self.x
        w = c.gyro_sign * gyro_z - bg
        cy, sy = math.cos(yaw), math.sin(yaw)

        self.x = np.array([
            px + v * cy * dt,
            py + v * sy * dt,
            float(wrap_angle(yaw + w * dt)),
            v + accel_x * dt,
            bg,
        ])

        F = np.eye(5)
        F[0, 2] = -v * sy * dt
        F[0, 3] = cy * dt
        F[1, 2] = v * cy * dt
        F[1, 3] = sy * dt
        F[2, 4] = -dt

        Q = np.diag([
            (c.q_pos * dt) ** 2,
            (c.q_pos * dt) ** 2,
            (c.q_gyro * dt) ** 2,
            (c.q_accel * dt) ** 2,
            (c.q_gyro_bias ** 2) * dt,
        ])
        self.P = F @ self.P @ F.T + Q

    def _update(self, z, h, H, R, angle_rows=()):
        y = np.atleast_1d(z - h)
        for r in angle_rows:
            y[r] = wrap_angle(y[r])
        S = H @ self.P @ H.T + R
        Sinv = np.linalg.inv(S)
        nis = float(y @ Sinv @ y)  # normalised innovation squared
        if nis > _CHI2.get(len(y), 13.8):
            return False, nis
        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ y
        self.x[2] = float(wrap_angle(self.x[2]))
        I_KH = np.eye(5) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return True, nis

    def update_gnss(self, px, py):
        H = np.zeros((2, 5))
        H[0, 0] = H[1, 1] = 1.0
        R = np.eye(2) * self.cfg.gnss_std ** 2
        ok, nis = self._update(np.array([px, py]), self.x[:2], H, R)
        self.stats["gnss_used" if ok else "gnss_rejected"] += 1
        self._consec_rej = 0 if ok else getattr(self, "_consec_rej", 0) + 1
        if self._consec_rej >= self.cfg.gnss_reject_reset:
            self.x[0], self.x[1] = px, py
            self.P[:2, :] = 0.0
            self.P[:, :2] = 0.0
            self.P[0, 0] = self.P[1, 1] = self.cfg.gnss_std ** 2
            self._consec_rej = 0
            self.stats["resets"] = self.stats.get("resets", 0) + 1
        return ok
    def update_heading(self, yaw_meas):
        H = np.zeros((1, 5))
        H[0, 2] = 1.0
        R = np.array([[self.cfg.compass_std ** 2]])
        return self._update(np.array([yaw_meas]), np.array([self.x[2]]), H, R, angle_rows=(0,))[0]

    def update_speed(self, v_meas):
        H = np.zeros((1, 5))
        H[0, 3] = 1.0
        R = np.array([[self.cfg.wheel_speed_std ** 2]])
        return self._update(np.array([v_meas]), np.array([self.x[3]]), H, R)[0]
    @property
    def pose(self):
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])

    @property
    def position_std(self):
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]))))
