import math
import cv2
import numpy as np
from avstack.common.geometry import world_to_vehicle_2d

LABEL_COLORS = {
    "car": (255, 180, 0), "truck": (255, 120, 0), "bus": (255, 80, 0),
    "person": (0, 0, 255), "bicycle": (0, 140, 255), "motorcycle": (0, 140, 255),
    "traffic light": (0, 255, 255), "stop sign": (0, 0, 200), "unknown": (200, 200, 200),
}

class Display:
    def __init__(self, cfg, camera_model, geom):
        self.cfg = cfg
        self.cam = camera_model
        self.g = geom
        self.size = cfg.bev_size
        self.k = self.size / float(cfg.bev_forward + cfg.bev_back)
        self.cx = self.size / 2.0
        self.cy = cfg.bev_forward * self.k
        self.show_dets = True
        self.win = "carla-av  (q quit | g GNSS | d boxes)"
        if cfg.get("manual_triggers", False):
            self.win = "carla-av  (q quit | g GNSS | d boxes | j jaywalker | r red-light runner | p zebra | v speeder)"
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE)

    def _veh_px(self, pts_v):
        pts_v = np.asarray(pts_v).reshape(-1, 2)
        u = self.cx + pts_v[:, 1] * self.k
        v = self.cy - pts_v[:, 0] * self.k
        return np.stack([u, v], axis=1)

    def _world_px(self, pose, pts_w):
        x, y, yaw = pose[:3]
        return self._veh_px(world_to_vehicle_2d(x, y, yaw, pts_w))

    @staticmethod
    def _poly(img, px, color, thick=1):
        if len(px) >= 2:
            cv2.polylines(img, [np.round(px).astype(np.int32)], False, color, thick, cv2.LINE_AA)

    def render(self, frame, dbg, status):
        cam = self._draw_camera(frame.image, dbg)
        bev = self._draw_bev(dbg)
        h = cam.shape[0]
        if bev.shape[0] != h:
            bev = cv2.resize(bev, (int(bev.shape[1] * h / bev.shape[0]), h))
        canvas = np.hstack([cam, bev])
        self._hud(canvas, dbg, status)
        cv2.imshow(self.win, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("d"):
            self.show_dets = not self.show_dets
        return key

    def _draw_camera(self, image, dbg):
        img = image.copy() if image is not None else np.zeros((self.cam.h, self.cam.w, 3), np.uint8)
        pose = dbg.get("pose")
        if self.show_dets:
            for det in dbg.get("dets", []):
                x1, y1, x2, y2 = [int(v) for v in det["box"]]
                col = LABEL_COLORS.get(det["label"], (255, 255, 255))
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
                cv2.putText(img, "%s %.2f" % (det["label"], det["score"]), (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        if pose is None:
            return img
        x, y, yaw = pose[:3]
        path = dbg.get("path")
        if path is not None:
            pv = world_to_vehicle_2d(x, y, yaw, np.stack([path["x"], path["y"]], axis=1))
            pv = pv[pv[:, 0] > 2.0]
            pts = np.c_[pv, np.zeros(len(pv))]
            uv, _, ok = self.cam.project(pts)
            self._poly(img, uv[ok], (0, 255, 0), 2)
        for t in dbg.get("tracks", []):
            tv = world_to_vehicle_2d(x, y, yaw, t.x[None, :2])
            uv, depth, ok = self.cam.project(np.c_[tv, [[0.8]]])
            if ok[0]:
                col = LABEL_COLORS.get(t.label, (255, 255, 255))
                u, v = int(uv[0, 0]), int(uv[0, 1])
                cv2.circle(img, (u, v), 4, col, -1, cv2.LINE_AA)
                cv2.putText(img, "#%d %s %.0fm %.1fm/s" % (t.id, t.label, depth[0], t.speed),
                            (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        return img

    def _draw_bev(self, dbg):
        S = self.size
        img = np.full((S, S, 3), 25, np.uint8)
        for r in range(10, 60, 10):  # range rings
            cv2.circle(img, (int(self.cx), int(self.cy)), int(r * self.k), (45, 45, 45), 1)
        pose = dbg.get("pose")
        if pose is None:
            cv2.putText(img, "waiting for GNSS fix...", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (200, 200, 200), 1, cv2.LINE_AA)
            return img

        lid = dbg.get("lidar")
        if lid is not None and len(lid["points"]):
            px = self._veh_px(lid["points"][:, :2]).astype(np.int32)
            ok = (px[:, 0] >= 0) & (px[:, 0] < S) & (px[:, 1] >= 0) & (px[:, 1] < S)
            px = px[ok]
            lab = lid["labels"][ok]
            img[px[:, 1], px[:, 0]] = (110, 110, 110)
            cl = px[lab >= 0]
            img[cl[:, 1], cl[:, 0]] = (230, 230, 230)

        ref = dbg.get("ref")
        if ref is not None:
            s0 = dbg["s0"]
            ss = np.arange(max(0, s0 - 10), min(ref.length, s0 + 60), 1.0)
            rx, ry, _, _ = ref.interpolate(ss)
            self._poly(img, self._world_px(pose, np.stack([rx, ry], 1)), (90, 90, 90), 1)

        for c in dbg.get("candidates", []):
            col = (40, 40, 160) if c["collide"] else (70, 70, 70)
            self._poly(img, self._world_px(pose, np.stack([c["x"], c["y"]], 1)), col, 1)
        path = dbg.get("path")
        if path is not None:
            self._poly(img, self._world_px(pose, np.stack([path["x"], path["y"]], 1)), (0, 220, 0), 2)

        obst = {o["id"]: o for o in dbg.get("obstacles", [])}
        for t in dbg.get("tracks", []):
            col = LABEL_COLORS.get(t.label, (255, 255, 255))
            c = self._world_px(pose, t.x[None, :2])[0]
            hl, hw = t.size[0] / 2.0 * self.k, t.size[1] / 2.0 * self.k
            cv2.rectangle(img, (int(c[0] - hw), int(c[1] - hl)), (int(c[0] + hw), int(c[1] + hl)),
                          col, 1, cv2.LINE_AA)
            tip = self._world_px(pose, (t.x[:2] + t.x[2:4])[None, :])[0]  # 1 s of motion
            cv2.arrowedLine(img, tuple(np.int32(c)), tuple(np.int32(tip)), col, 1, cv2.LINE_AA, tipLength=0.3)
            tag = "#%d" % t.id + ("*" if t.id in obst and not obst[t.id]["moving"] else "")
            cv2.putText(img, tag, (int(c[0] + hw + 2), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        col, 1, cv2.LINE_AA)

        ref = dbg.get("ref")
        for stop in dbg.get("stops", []):
            s, is_stop = stop[0], stop[1]
            sx, sy, _, _ = ref.interpolate(s)
            p = self._world_px(pose, np.array([[float(sx), float(sy)]]))[0]
            cv2.circle(img, tuple(np.int32(p)), 5, (0, 0, 255) if is_stop else (0, 200, 0), -1)

        for z in dbg.get("zones", []):
            col = (0, 120, 255) if z["busy"] else (0, 220, 255) if z["waiting"] else (90, 90, 90)
            px = np.int32(self._world_px(pose, np.asarray(z["poly"], float)))
            cv2.polylines(img, [px], True, col, 2 if (z["busy"] or z["waiting"]) else 1, cv2.LINE_AA)

        by_id = {t.id: t for t in dbg.get("tracks", [])}
        for k in dbg.get("conflicts", []):
            t = by_id.get(k["id"])
            if t is not None:
                c = self._world_px(pose, t.x[None, :2])[0]
                cv2.circle(img, tuple(np.int32(c)), 12, (0, 0, 255), 2, cv2.LINE_AA)

        g = self.g
        corners = np.array([[g.half_length, -g.half_width], [g.half_length, g.half_width],
                            [-g.half_length, g.half_width], [-g.half_length, -g.half_width]])
        cv2.polylines(img, [np.int32(self._veh_px(corners))], True, (0, 215, 255), 2, cv2.LINE_AA)
        gt = dbg["gt"]
        gp = self._world_px(pose, np.array([[gt.x, gt.y]]))[0]
        cv2.circle(img, tuple(np.int32(gp)), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if dbg.get("ekf_std"):
            cv2.circle(img, (int(self.cx), int(self.cy)), max(2, int(3 * dbg["ekf_std"] * self.k)),
                       (255, 140, 0), 1, cv2.LINE_AA)
        return img

    def _hud(self, canvas, dbg, status):
        lines = []
        pose = dbg.get("pose")
        if pose is not None:
            gt = dbg["gt"]
            err = math.hypot(pose[0] - gt.x, pose[1] - gt.y)
            sp = dbg.get("speed_info", {})
            beh = dbg.get("behavior", {})
            lines += [
                "v %.1f m/s  limit-cap %.1f  a_des %+.2f  v0 %.1f" % (pose[3], dbg.get("v_cap", 0), dbg.get("a_des", 0), sp.get("v0", 0)),
                "mode: %s" % sp.get("reason", "-"),
                "lane %+d -> %+d  (%s)  %s" % (beh.get("current", 0), beh.get("target", 0), beh.get("state", "-"), beh.get("reason", "")),
                "EKF err %.2f m  sigma %.2f  GNSS %s" % (err, dbg.get("ekf_std", 0), "ON" if dbg.get("gnss_ok") else "DENIED"),
                "cte %+.2f m  tracks %d" % (dbg.get("cte", 0), len(dbg.get("tracks", []))),
            ]
        t = dbg.get("timing", {})
        lines.append("lidar %.1f ms | det %.1f ms | plan %.1f ms | stack %.1f ms  [%s]" % (
            t.get("lidar_ms", 0), t.get("det_ms", 0), t.get("planning_ms", 0), t.get("loop_ms", 0), status.get("device", "")))
        lines.append("t %.1f s   collisions %d" % (dbg.get("t", 0), status.get("collisions", 0)))
        if status.get("scenario"):
            lines.append("scenario: " + status["scenario"][:90])
        h = 18 * len(lines) + 8
        y_top = canvas.shape[0] - h
        panel = canvas[y_top:, :640]
        panel[:] = (panel * 0.35).astype(np.uint8)  
        for i, ln in enumerate(lines):
            cv2.putText(canvas, ln, (8, y_top + 18 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (235, 235, 235), 1, cv2.LINE_AA)
        aeb = dbg.get("aeb") or {}
        if aeb.get("active"):   
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 190), -1)
            cv2.putText(canvas, "EMERGENCY BRAKE  " + str(aeb.get("why", "")), (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    def close(self):
        cv2.destroyAllWindows()
