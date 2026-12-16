import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

class LidarProcessor:
    def __init__(self, cfg, T_lidar_in_vehicle, device):
        self.cfg = cfg
        self.dev = torch.device(device)
        T = torch.as_tensor(T_lidar_in_vehicle, dtype=torch.float32, device=self.dev)
        self.R = T[:3, :3]
        self.t = T[:3, 3]
        self.grid_n = int(math.ceil(2 * cfg.max_range / cfg.cell))
        self.last_plane = None
        self.timing_ms = 0.0

    @torch.no_grad()
    def process(self, raw_points):

        t0 = time.perf_counter()
        c = self.cfg
        P = torch.from_numpy(np.ascontiguousarray(raw_points[:, :3])).to(self.dev, non_blocking=True)
        P = P @ self.R.T + self.t  # LiDAR -> vehicle frame

        r = torch.linalg.norm(P[:, :2], dim=1)
        ego = (P[:, 0].abs() < c.ego_half_length) & (P[:, 1].abs() < c.ego_half_width)
        P = P[(r < c.max_range) & ~ego]

        n, d = self._fit_ground(P)
        height = P @ n + d
        obj = P[(height > c.min_height) & (height < c.max_height)]

        labels, clusters = self._cluster(obj)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
            
        self.timing_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "points": obj.cpu().numpy(),
            "labels": labels,
            "clusters": clusters,
            "plane": torch.cat([n, d.view(1)]).cpu().numpy(),
        }

    def _fit_ground(self, P):

        c = self.cfg
        default_n = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
        default_d = torch.tensor(0.0, device=self.dev)

        cand = P[P[:, 2] < c.ground_candidate_z]
        if cand.shape[0] > c.ransac_max_points:
            sel = torch.randperm(cand.shape[0], device=self.dev)[: c.ransac_max_points]
            cand = cand[sel]
        if cand.shape[0] < 30:
            return default_n, default_d

        idx = torch.randint(0, cand.shape[0], (c.ransac_iters, 3), device=self.dev)
        p1, p2, p3 = cand[idx[:, 0]], cand[idx[:, 1]], cand[idx[:, 2]]
        normals = torch.cross(p2 - p1, p3 - p1, dim=1)
        norm = torch.linalg.norm(normals, dim=1, keepdim=True)
        valid = norm.squeeze(1) > 1e-6
        normals = normals / norm.clamp_min(1e-6)
        normals = normals * torch.sign(normals[:, 2:3] + 1e-9)  # point up
        ds = -(normals * p1).sum(dim=1)

        dist = (cand @ normals.T + ds).abs()
        score = (dist < c.ground_threshold).sum(dim=0)
        flat_enough = normals[:, 2] > math.cos(math.radians(c.max_ground_slope_deg))
        score = torch.where(valid & flat_enough, score, torch.full_like(score, -1))
        best = int(torch.argmax(score))
        if int(score[best]) < 30:
            return default_n, default_d

        inl = cand[dist[:, best] < c.ground_threshold]
        centroid = inl.mean(dim=0)
        _, _, Vh = torch.linalg.svd(inl - centroid, full_matrices=False)
        n = Vh[-1]
        if n[2] < 0:
            n = -n
        d = -(n * centroid).sum()
        self.last_plane = (n, d)
        return n, d

    def _cluster(self, obj):
        c = self.cfg
        G = self.grid_n
        if obj.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), []

        ix = ((obj[:, 0] + c.max_range) / c.cell).long().clamp(0, G - 1)
        iy = ((obj[:, 1] + c.max_range) / c.cell).long().clamp(0, G - 1)
        flat = ix * G + iy
        counts = torch.bincount(flat, minlength=G * G).view(1, 1, G, G).float()
        occ = counts > 0
        if c.dilate:
            of = occ.float()
            d1 = F.max_pool2d(of, 3, stride=1, padding=1) > 0
            d2 = F.max_pool2d(of, 5, stride=1, padding=2) > 0
            d3 = F.max_pool2d(of, 7, stride=1, padding=3) > 0
            gx = (torch.arange(G, device=self.dev, dtype=torch.float32) + 0.5) * c.cell - c.max_range
            rng = torch.sqrt(gx.view(G, 1) ** 2 + gx.view(1, G) ** 2).view(1, 1, G, G)
            occ = torch.where(rng < c.dilate_mid, d1, torch.where(rng < c.dilate_far, d2, d3))

        occ_np = occ[0, 0].cpu().numpy()
        grid_labels, n_lab = ndimage.label(occ_np, structure=np.ones((3, 3), dtype=np.int32))
        ix_np, iy_np = ix.cpu().numpy(), iy.cpu().numpy()
        labels = grid_labels[ix_np, iy_np].astype(np.int64) - 1  # -1 = none
        pts = obj.cpu().numpy()

        clusters = []
        if n_lab == 0:
            return labels, clusters
        order = np.argsort(labels, kind="stable")
        sorted_lab = labels[order]
        starts = np.searchsorted(sorted_lab, np.arange(n_lab))
        ends = np.searchsorted(sorted_lab, np.arange(n_lab), side="right")
        out_labels = np.full_like(labels, -1)
        
        for lab, (a, b) in enumerate(zip(starts, ends)):
            if b - a < c.min_points:
                continue
            members = order[a:b]
            p = pts[members]
            lo, hi = p.min(axis=0), p.max(axis=0)
            ext = hi - lo
            
            if max(ext[0], ext[1]) > c.max_extent or ext[2] < c.min_object_height:
                continue
            out_labels[members] = len(clusters)
            clusters.append({
                "center": (lo + hi) / 2.0,
                "extent": ext,
                "n": int(b - a),
                "idx": members,
            })
        return out_labels, clusters
