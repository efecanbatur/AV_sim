import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

def bench(fn, n=20):
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000.0

def main():
    print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print("GPU  %s | compute capability %d.%d | %d SMs" % (p.name, p.major, p.minor, p.multi_processor_count))
    print("VRAM %.2f GB free of %.2f GB" % (free / 1e9, total / 1e9))

    a = torch.randn(2048, 2048)
    print("\nmatmul 2048x2048   CPU      %7.1f ms" % bench(lambda: a @ a, 5))
    ag = a.cuda()
    print("                   GPU fp32 %7.1f ms" % bench(lambda: ag @ ag))
    ah = ag.half()
    print("                   GPU fp16 %7.1f ms" % bench(lambda: ah @ ah))

    from avstack.common.config import load_config
    from avstack.common.geometry import transform_matrix
    from avstack.perception.lidar_gpu import LidarProcessor

    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "config.yaml"))
    rng = np.random.default_rng(0)
    n = 16000
    pts = np.c_[rng.uniform(-40, 40, (n, 2)), rng.normal(-2.4, 0.03, n), np.ones(n)].astype(np.float32)
    box = np.c_[rng.uniform(9, 13, (800, 1)), rng.uniform(-1, 1, (800, 1)),
                rng.uniform(-2.0, -0.9, (800, 1)), np.ones((800, 1))].astype(np.float32)
    scan = np.vstack([pts, box])
    T = transform_matrix(0, 0, 2.4)
    for dev in ("cpu", "cuda"):
        lp = LidarProcessor(cfg.perception.lidar, T, dev)
        ms = bench(lambda: lp.process(scan), 10)
        print("LiDAR pipeline     %-4s     %7.1f ms  (%d clusters)" % (dev.upper(), ms, len(lp.process(scan)["clusters"])))

    from avstack.perception.detector import CameraDetector
    dc = cfg.perception.detector
    print("\nloading detector %s ..." % dc.model)
    img = (rng.uniform(0, 255, (cfg.sensors.camera.height, cfg.sensors.camera.width, 3))).astype(np.uint8)
    for fp16 in (False, True):
        dc.fp16 = fp16
        det = CameraDetector(dc, "cuda")
        print("detector %dx%d    GPU %s %7.1f ms" % (img.shape[1], img.shape[0], "fp16" if det.use_fp16 else "fp32",
                                                     bench(lambda: det(img), 10)))
    print("peak VRAM used by this process: %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

if __name__ == "__main__":
    main()
