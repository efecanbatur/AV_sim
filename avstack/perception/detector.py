import time
import numpy as np
import torch

KEEP_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck",
                "traffic light", "stop sign"}

class CameraDetector:
    def __init__(self, cfg, device):
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
            fasterrcnn_mobilenet_v3_large_fpn,
        )



        self.cfg = cfg
        self.dev = torch.device(device)
        if cfg.model == "fasterrcnn_mobilenet_v3_large_320_fpn":
            weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
            build = fasterrcnn_mobilenet_v3_large_320_fpn
            kwargs = {}
        else:
            weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            build = fasterrcnn_mobilenet_v3_large_fpn
            kwargs = {"min_size": cfg.min_size, "max_size": max(cfg.min_size * 2, 640)}

        self.model = build(weights=weights, box_score_thresh=cfg.score_threshold, **kwargs)
        self.model.to(self.dev).eval()
        self.categories = weights.meta["categories"]
        self.use_fp16 = bool(cfg.fp16) and self.dev.type == "cuda"
        self.timing_ms = 0.0
        self._warmup()

    def _warmup(self):
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        try:
            self(dummy)
        except RuntimeError:  
            if not self.use_fp16:
                raise
            self.use_fp16 = False
            self(dummy)

    @torch.inference_mode()
    def __call__(self, bgr):
        t0 = time.perf_counter()
        img = torch.from_numpy(bgr).to(self.dev, non_blocking=True) 
        img = img[..., [2, 1, 0]].permute(2, 0, 1).float().div_(255.0) 
        with torch.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=self.use_fp16):
            out = self.model([img])[0]
        boxes = out["boxes"].float().cpu().numpy()
        labels = out["labels"].cpu().numpy()
        scores = out["scores"].float().cpu().numpy()
        self.timing_ms = (time.perf_counter() - t0) * 1000.0

        dets = []
        for b, l, s in zip(boxes, labels, scores):
            name = self.categories[int(l)]
            if name in KEEP_CLASSES:
                dets.append({"box": b, "label": name, "score": float(s)})
        return dets
