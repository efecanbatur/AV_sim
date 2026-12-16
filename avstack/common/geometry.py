import math
import numpy as np

def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi

def transform_matrix(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0):
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
        [sp, -cp * sr, cp * cr, z],
        [0.0, 0.0, 0.0, 1.0],
    ])

def transform_points(T, pts):
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ T[:3, :3].T + T[:3, 3]

def vehicle_to_world_2d(x, y, yaw, pts_xy):
    c, s = math.cos(yaw), math.sin(yaw)
    pts_xy = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    wx = x + c * pts_xy[:, 0] - s * pts_xy[:, 1]
    wy = y + s * pts_xy[:, 0] + c * pts_xy[:, 1]
    return np.stack([wx, wy], axis=1)

def world_to_vehicle_2d(x, y, yaw, pts_xy):
    c, s = math.cos(yaw), math.sin(yaw)
    pts_xy = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    dx = pts_xy[:, 0] - x
    dy = pts_xy[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)
