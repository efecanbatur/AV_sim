import math
import numpy as np
from avstack.common.geometry import transform_points

class CameraModel:
    def __init__(self, width, height, fov_deg, T_cam_in_vehicle):
        self.w, self.h = int(width), int(height)
        self.f = self.w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        self.T_veh_to_cam = np.linalg.inv(T_cam_in_vehicle)

    def project(self, pts_vehicle):
        p = transform_points(self.T_veh_to_cam, pts_vehicle)
        depth = p[:, 0]
        
        safe = np.where(depth > 1e-3, depth, 1e-3)
        u = self.f * p[:, 1] / safe + self.cx
        v = self.f * -p[:, 2] / safe + self.cy
        
        valid = (depth > 0.5) & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        return np.stack([u, v], axis=1), depth, valid

VRU_BOXES = ("person", "bicycle")

def fuse(lidar_out, detections, camera, min_fraction=0.5, min_points=3, depth_gate=4.0,
         seed_min_points=2, seed_min_score=0.6, seed_max_range=45.0):
    pts = lidar_out["points"]
    clusters = lidar_out["clusters"]
    objects = []
    if not clusters and not (detections and len(pts)):
        return objects

    if len(pts):
        uv, depth, valid = camera.project(pts)
    matches = []  # (cluster_i, det_j, fraction, median_depth)
    for ci, cl in enumerate(clusters):
        idx = cl["idx"]
        best_j, best_f, med = -1, 0.0, 0.0
        vi = idx[valid[idx]] if len(pts) else idx[:0]
        if len(vi) >= min_points and detections:
            u, v = uv[vi, 0], uv[vi, 1]
            for j, det in enumerate(detections):
                x1, y1, x2, y2 = det["box"]
                inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
                n_in = int(inside.sum())
                frac = n_in / float(len(vi))
                if n_in >= min_points and frac >= min_fraction and frac > best_f:
                    best_j, best_f = j, frac
            med = float(np.median(depth[vi]))
        matches.append((ci, best_j, best_f, med))

    nearest = {}
    for ci, j, f, med in matches:
        if j >= 0:
            nearest[j] = min(nearest.get(j, 1e9), med)

    claimed = set()
    for ci, j, f, med in matches:
        cl = clusters[ci]
        label, score = "unknown", 0.0
        if j >= 0 and med <= nearest[j] + depth_gate:
            label, score = detections[j]["label"], detections[j]["score"]
            claimed.add(j)
        elif j < 0 and _looks_like_pedestrian(cl["extent"]):
            label, score = "pedestrian_like", 0.0
        objects.append({
            "center": cl["center"],
            "extent": cl["extent"],
            "label": label,
            "score": score,
            "n_points": cl["n"],
            "cluster": ci,
        })

    if detections and len(pts):
        labels = lidar_out.get("labels")
        free = np.ones(len(pts), bool) if labels is None else (labels < 0)
        for j, det in enumerate(detections):
            if j in claimed or det["label"] not in VRU_BOXES or det["score"] < seed_min_score:
                continue
            x1, y1, x2, y2 = det["box"]
            inside = free & valid & (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2) \
                & (depth < seed_max_range)
            idx = np.where(inside)[0]
            if len(idx) < seed_min_points:
                continue
            d = depth[idx]
            near = idx[d <= d.min() + 1.5]  
            if len(near) < seed_min_points:
                continue
            p = pts[near]
            lo, hi = p.min(axis=0), p.max(axis=0)
            ext = np.maximum(hi - lo, [0.5, 0.5, 0.8])
            objects.append({
                "center": np.median(p, axis=0), "extent": ext, "label": det["label"],
                "score": det["score"], "n_points": int(len(near)), "cluster": -1,
            })
    return objects


def _looks_like_pedestrian(ext):
    return max(ext[0], ext[1]) <= 1.2 and 0.6 <= ext[2] <= 2.4
