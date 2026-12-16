import math
import numpy as np

def cumulative_s(xy):
    xy = np.asarray(xy, float)
    d = np.hypot(*np.diff(xy, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])

def project_on_polyline(xy, cs, x, y, hint=None, window=120):
    xy = np.asarray(xy, float)
    n = len(xy)
    lo, hi = (0, n - 1) if hint is None else (max(0, hint - 5), min(n - 1, hint + window))
    seg = xy[lo:hi + 1]
    i = int(np.argmin(np.hypot(seg[:, 0] - x, seg[:, 1] - y))) + lo
    i = min(i, n - 2)
    p0, p1 = xy[i], xy[i + 1]
    d = p1 - p0
    L = float(np.hypot(*d)) or 1e-9
    u = d / L
    t = float(np.clip((x - p0[0]) * u[0] + (y - p0[1]) * u[1], 0.0, L))
    foot = p0 + u * t
    lat = (x - foot[0]) * (-u[1]) + (y - foot[1]) * u[0]
    return float(cs[i] + t), float(lat), i

def heading_at(xy, i):
    i = int(np.clip(i, 0, len(xy) - 2))
    return math.atan2(xy[i + 1, 1] - xy[i, 1], xy[i + 1, 0] - xy[i, 0])

def point_at(xy, cs, s):
    s = float(np.clip(s, 0.0, cs[-1]))
    i = int(np.clip(np.searchsorted(cs, s) - 1, 0, len(xy) - 2))
    seg = cs[i + 1] - cs[i] or 1e-9
    t = (s - cs[i]) / seg
    p = xy[i] * (1 - t) + xy[i + 1] * t
    return float(p[0]), float(p[1]), heading_at(xy, i)

def crosswalk_axis(poly):
    P = np.asarray(poly, float)
    if len(P) > 2 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    c = P.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    u = V[:, int(np.argmax(w))]
    v = np.array([-u[1], u[0]])
    return c, u, float(np.max(np.abs((P - c) @ u))), float(np.max(np.abs((P - c) @ v)))

def split_crosswalks(points):
    polys, cur = [], []
    for p in points:
        p = (float(p[0]), float(p[1]))
        if cur and abs(p[0] - cur[0][0]) < 1e-3 and abs(p[1] - cur[0][1]) < 1e-3:
            if len(cur) >= 3:
                polys.append(np.array(cur))
            cur = []
        else:
            cur.append(p)
    if len(cur) >= 3:
        polys.append(np.array(cur))
    return polys

def eta(dist, v, v_min=3.0):
    return max(dist, 0.0) / max(v, v_min)

def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0
