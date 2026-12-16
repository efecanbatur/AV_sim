import csv
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) for r in rows])
        except ValueError:
            cols[k] = np.array([r[k] for r in rows])
    return cols

def shade_outages(ax, t, ok):
    off = ok < 0.5
    if not off.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color="red", alpha=0.12, lw=0)

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else sorted(
        os.path.join("runs", x) for x in os.listdir("runs"))[-1]
    c = load(os.path.join(d, "log.csv"))
    t = c["t"]
    fig, ax = plt.subplots(3, 2, figsize=(14, 12))

    a = ax[0, 0]
    a.plot(c["gt_x"], c["gt_y"], "k-", lw=2, label="ground truth")
    a.plot(c["est_x"], c["est_y"], "C1--", lw=1, label="EKF")
    a.set_aspect("equal")
    a.invert_yaxis()
    a.set_title("Trajectory")
    a.legend()

    a = ax[0, 1]
    a.plot(t, c["pos_err"], label="position error")
    a.plot(t, 3 * c["ekf_std"], "--", label="EKF 3-sigma")
    shade_outages(a, t, c["gnss_ok"])
    a.set_title("Localisation error [m]  (red = GNSS denied)")
    a.legend()

    a = ax[1, 0]
    a.plot(t, c["gt_v"], label="speed")
    a.plot(t, c["v_ref"], "--", label="reference")
    if "v_cap" in c:
        a.plot(t, c["v_cap"], ":", color="gray", label="speed-limit cap")
    if "aeb" in c and c["aeb"].any():
        a.fill_between(t, 0, np.max(c["gt_v"]), where=c["aeb"] > 0.5, color="red", alpha=0.25, label="emergency brake")
    a.set_title("Speed [m/s]")
    a.legend()

    a = ax[1, 1]
    a.plot(t, c["cte"], label="cross-track error [m]")
    a.plot(t, c["lattice_target"], label="lattice target offset [m]")
    a.plot(t, c["steer"], alpha=0.6, label="steer cmd")
    if "lane" in c:
        a.step(t, c["lane"] * 3.5, "k", alpha=0.5, where="post", label="lane (-1 = left lane)")
    a.set_title("Lateral / lane changes")
    a.legend()

    a = ax[2, 0]
    a.plot(t, c["throttle"], label="throttle")
    a.plot(t, c["brake"], label="brake")
    a.plot(t, c["a_des"] / 6.0, alpha=0.6, label="a_des / 6")
    a.set_title("Longitudinal commands")
    a.legend()

    a = ax[2, 1]
    for k in ("lidar_ms", "det_ms", "planning_ms", "stack_ms"):
        a.plot(t, c[k], label=k)
    a.set_title("Compute time [ms]")
    a.legend()

    for a in ax.flat[1:]:
        a.set_xlabel("t [s]")
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(d, "report.png")
    fig.savefig(out, dpi=110)

    err = c["pos_err"]
    print("saved", out)
    print("duration %.0f s | mean speed %.1f m/s | |cte| mean %.2f m, max %.2f m" % (
        t[-1] - t[0], np.mean(c["gt_v"]), np.mean(np.abs(c["cte"])), np.max(np.abs(c["cte"]))))
    print("EKF error mean %.2f m, 95%% %.2f m, max %.2f m | collisions %d" % (
        np.mean(err), np.percentile(err, 95), np.max(err), int(c["collisions"][-1])))


if __name__ == "__main__":
    main()
