"""Top-down map view of a Nav2 run: the occupancy map, the driven trail, the robot with its heading and the three goals.
Reads the map and pose log written by run_demo.sh (poses.csv, map.pgm, map.yaml, goals_result.json). CPU only.
    python3 topdown_render.py RUN_DIR OUT.mp4"""
import csv, json, os, subprocess, sys, tempfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from PIL import Image
run, out = sys.argv[1], sys.argv[2]
img = np.array(Image.open(os.path.join(run, "map.pgm")).convert("L")); H, W = img.shape
meta = dict(l.split(": ") for l in open(os.path.join(run, "map.yaml")) if ": " in l)
res = float(meta["resolution"]); ox, oy = [float(v) for v in meta["origin"].strip("[]\n").split(",")[:2]]
ext = [ox, ox + W * res, oy, oy + H * res]
rows = [[float(v) for v in r] for r in list(csv.reader(open(os.path.join(run, "poses.csv"))))[1:]]
t = np.array([r[0] for r in rows]); x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
w, qx, qy, qz = [np.array([r[4 + k] for r in rows]) for k in range(4)]
yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
goals = json.load(open(os.path.join(run, "goals_result.json")))
# the goal times in goals_result.json count from when the goals were sent, not from the start of the pose log, so mark a goal reached by position
reach = []; start = 0
for g in goals:
    d = np.hypot(x[start:] - g["xy"][0], y[start:] - g["xy"][1]); hit = np.nonzero(d < 0.3)[0]
    reach.append(t[start + hit[0]] if len(hit) else np.inf); start = start + hit[0] if len(hit) else start
fr = tempfile.mkdtemp(); dt = 0.5; idx = [int(np.searchsorted(t, s)) for s in np.arange(t[0], t[-1], dt)]
for n, i in enumerate(idx):
    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=100); fig.patch.set_facecolor("#f4f5f7")
    ax.imshow(img, cmap="gray", extent=ext, origin="upper", vmin=0, vmax=255, alpha=0.9)
    ax.plot(x[:i + 1], y[:i + 1], color="#1f77b4", lw=2, solid_capstyle="round")
    for k, g in enumerate(goals):
        reached = t[i] >= reach[k]
        ax.add_patch(Circle(g["xy"], 0.2, color="#2ca02c" if reached else "#ff7f0e", alpha=0.85)); ax.text(g["xy"][0], g["xy"][1], str(k + 1), ha="center", va="center", color="white", fontsize=11, weight="bold")
    c, s = np.cos(yaw[i]), np.sin(yaw[i]); P = np.array([[0.22, 0], [-0.14, 0.13], [-0.14, -0.13]]); R = np.array([[c, -s], [s, c]])
    ax.add_patch(Polygon(P @ R.T + [x[i], y[i]], color="#d62728", zorder=5))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"Nav2 driving in the MuJoCo room   simulated time {t[i]:5.1f} s", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(fr, f"f_{n:05d}.png")); plt.close(fig)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", os.path.join(fr, "f_%05d.png"), "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", out], check=True)
print("wrote", out, os.path.getsize(out) // 1024, "KB", len(idx), "frames")
