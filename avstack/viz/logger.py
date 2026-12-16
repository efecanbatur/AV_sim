import csv
import math
import os
import shutil
import time

FIELDS = [
    "t", "gt_x", "gt_y", "gt_yaw", "gt_v", "est_x", "est_y", "est_yaw", "est_v",
    "pos_err", "ekf_std", "gnss_ok", "s", "d", "cte", "v_ref", "a_des", "lattice_target",
    "throttle", "steer", "brake", "n_tracks", "mode", "lidar_ms", "det_ms", "planning_ms",
    "stack_ms", "collisions", "v_cap", "lane", "lane_target", "behavior", "aeb", "n_conflicts",
]

class RunLogger:
    def __init__(self, cfg, config_path):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(cfg.dir, stamp)
        os.makedirs(self.dir, exist_ok=True)
        if config_path and os.path.exists(config_path):
            shutil.copy(config_path, os.path.join(self.dir, "config.yaml"))
        self.path = os.path.join(self.dir, "log.csv")
        self._f = open(self.path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()

    def log(self, dbg, collisions):
        pose = dbg.get("pose")
        if pose is None:
            return
        gt = dbg["gt"]
        t = dbg.get("timing", {})
        c = dbg.get("control", (0, 0, 0))
        self._w.writerow({
            "t": "%.3f" % dbg["t"], "gt_x": "%.3f" % gt.x, "gt_y": "%.3f" % gt.y,
            "gt_yaw": "%.4f" % gt.yaw, "gt_v": "%.3f" % gt.v,
            "est_x": "%.3f" % pose[0], "est_y": "%.3f" % pose[1],
            "est_yaw": "%.4f" % pose[2], "est_v": "%.3f" % pose[3],
            "pos_err": "%.3f" % math.hypot(pose[0] - gt.x, pose[1] - gt.y),
            "ekf_std": "%.3f" % dbg.get("ekf_std", 0.0), "gnss_ok": int(bool(dbg.get("gnss_ok"))),
            "s": "%.2f" % dbg.get("s0", 0), "d": "%.3f" % dbg.get("d0", 0),
            "cte": "%.3f" % dbg.get("cte", 0), "v_ref": "%.3f" % dbg.get("v_ref", 0),
            "a_des": "%.3f" % dbg.get("a_des", 0),
            "lattice_target": "%.2f" % dbg.get("path", {}).get("target", 0.0),
            "throttle": "%.3f" % c[0], "steer": "%.3f" % c[1], "brake": "%.3f" % c[2],
            "n_tracks": len(dbg.get("tracks", [])), "mode": dbg.get("speed_info", {}).get("reason", ""),
            "lidar_ms": "%.2f" % t.get("lidar_ms", 0), "det_ms": "%.2f" % t.get("det_ms", 0),
            "planning_ms": "%.2f" % t.get("planning_ms", 0), "stack_ms": "%.2f" % t.get("loop_ms", 0),
            "collisions": collisions,
            "v_cap": "%.2f" % dbg.get("v_cap", 0.0),
            "lane": dbg.get("behavior", {}).get("current", 0),
            "lane_target": dbg.get("behavior", {}).get("target", 0),
            "behavior": dbg.get("behavior", {}).get("reason", ""),
            "aeb": int(bool(dbg.get("aeb", {}).get("active"))),
            "n_conflicts": len(dbg.get("conflicts", [])),
        })

    def close(self):
        self._f.close()
