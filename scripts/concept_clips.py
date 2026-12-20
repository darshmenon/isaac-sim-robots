"""Short animations of algorithms used in the robot demos, drawn with matplotlib on the CPU (no Isaac): A* path search on a grid, a PID controller step response, and 2-link inverse kinematics.
python concept_clips.py --out DIR     writes astar.webm, pid.webm, ik2.webm (1280x720, VP9, looping)"""
import argparse, os, subprocess, heapq, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--out", default="concepts"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
if os.environ.get("CONCEPT_THEME") == "light": BG, FG, ACC, ACC2, GRID = "#ffffff", "#1a2230", "#1f6feb", "#e07b00", "#d5dbe3"
else: BG, FG, ACC, ACC2, GRID = "#10151c", "#e8edf2", "#2f9bff", "#ffb020", "#2a3340"
def writer(name, fps=20):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(fps), "-i", "-", "-c:v", "libvpx-vp9", "-b:v", "650k", "-pix_fmt", "yuv420p", "-an", os.path.join(a.out, name)], stdin=subprocess.PIPE)
def grab(fig, w):
    fig.canvas.draw(); w.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())
def fig_():
    f = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG); return f
# 1 A* on an obstacle grid like the Jetbot arena
N = 24; occ = np.zeros((N, N), bool); occ[5:7, 3:16] = 1; occ[10:20, 11:13] = 1; occ[14:16, 3:10] = 1; occ[3:9, 18:20] = 1; occ[17:19, 15:22] = 1
S, G = (1, 1), (22, 22)
def astar():
    pq = [(0, S)]; came = {S: None}; cost = {S: 0}; order = []
    while pq:
        _, u = heapq.heappop(pq); order.append(u)
        if u == G: break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            v = (u[0] + dx, u[1] + dy)
            if 0 <= v[0] < N and 0 <= v[1] < N and not occ[v] and not (dx and dy and (occ[u[0] + dx, u[1]] or occ[u[0], u[1] + dy])):
                c = cost[u] + np.hypot(dx, dy)
                if v not in cost or c < cost[v]: cost[v] = c; came[v] = u; heapq.heappush(pq, (c + np.hypot(G[0] - v[0], G[1] - v[1]), v))
    path = []; u = G
    while u is not None: path.append(u); u = came[u]
    return order, path[::-1]
order, path = astar(); f = fig_(); ax = f.add_axes([0.04, 0.06, 0.58, 0.88], facecolor=BG); tx = f.add_axes([0.66, 0.06, 0.32, 0.88], facecolor=BG); tx.axis("off")
w = writer("astar.webm")
for fr in range(0, len(order) + 40, max(1, len(order) // 90)):
    ax.clear(); ax.set_facecolor(BG); ax.imshow(np.where(occ, 1, 0).T, origin="lower", cmap="Greys", alpha=0.9, vmin=0, vmax=2, extent=(-.5, N - .5, -.5, N - .5))
    seen = order[:fr]
    if seen: ax.scatter([s[0] for s in seen], [s[1] for s in seen], s=34, c=ACC, marker="s", alpha=0.55)
    if fr >= len(order): ax.plot([q[0] for q in path], [q[1] for q in path], c=ACC2, lw=4)
    ax.scatter(*S, c="#3ddc84", s=140, zorder=5); ax.scatter(*G, c="#ff4d4d", s=140, zorder=5); ax.set_xlim(-.5, N - .5); ax.set_ylim(-.5, N - .5); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    tx.clear(); tx.axis("off"); tx.text(0, .93, "A* path search", color=FG, fontsize=30, weight="bold"); tx.text(0, .80, "Cost so far + straight-line\ndistance to the goal decides\nwhich cell to try next.", color=FG, fontsize=17, va="top")
    tx.text(0, .46, f"cells searched: {min(fr, len(order))}", color=ACC, fontsize=20); tx.text(0, .38, "path found" if fr >= len(order) else "searching...", color=ACC2 if fr >= len(order) else FG, fontsize=20)
    tx.text(0, .08, "Concept animation, plotted on the CPU.\nThe Jetbot demos use this planner.", color="#6b7787", fontsize=13); grab(f, w)
for _ in range(25): grab(f, w)
w.stdin.close(); w.wait(); plt.close(f)
# 2 PID step response: three gain settings
dt = 0.01; T = 6.0; t = np.arange(0, T, dt)
def sim(kp, ki, kd):
    x = v = 0.0; ie = 0.0; pe = 1.0; xs = []
    for _ in t:
        e = 1.0 - x; ie += e * dt; u = kp * e + ki * ie + kd * (e - pe) / dt; pe = e; v += (u - 1.2 * v) * dt; x += v * dt; xs.append(x)
    return np.array(xs)
cfg = [("P only (kp 6)", (6, 0, 0), ACC), ("PD (kp 6, kd 2)", (6, 0, 2), "#3ddc84"), ("PID (kp 6, ki 5, kd 2)", (6, 5, 2), ACC2)]; runs = [sim(*c[1]) for c in cfg]
f = fig_(); ax = f.add_axes([0.07, 0.1, 0.9, 0.78], facecolor=BG); w = writer("pid.webm")
for fr in range(0, len(t) + 60, 4):
    k = min(fr, len(t)); ax.clear(); ax.set_facecolor(BG); ax.axhline(1, c="#ff4d4d", ls="--", lw=2); ax.text(0.05, 1.03, "target", color="#ff4d4d", fontsize=15)
    for (lab, _, col), r in zip(cfg, runs): ax.plot(t[:k], r[:k], c=col, lw=3.5, label=lab)
    ax.set_xlim(0, T); ax.set_ylim(0, 1.6); ax.tick_params(colors=FG, labelsize=13); [sp.set_color(GRID) for sp in ax.spines.values()]; ax.grid(c=GRID); ax.set_xlabel("time (s)", color=FG, fontsize=15); ax.set_ylabel("position", color=FG, fontsize=15)
    ax.legend(loc="lower right", facecolor=BG, labelcolor=FG, fontsize=15, edgecolor=GRID); f.suptitle("PID control: the same target, three controllers", color=FG, fontsize=26, weight="bold", y=0.96); grab(f, w)
for _ in range(25): grab(f, w)
w.stdin.close(); w.wait(); plt.close(f)
# 3 two-link inverse kinematics following a circle
L1, L2 = 1.0, 0.8; f = fig_(); ax = f.add_axes([0.2, 0.06, 0.6, 0.84], facecolor=BG); w = writer("ik2.webm")
def ik(x, y):
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2); q2 = np.arccos(np.clip(c2, -1, 1)); q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)); return q1, q2
trail = []; lab = f.text(0.5, 0.04, "", color="#6b7787", fontsize=15, ha="center")
for fr in range(140):
    th = 2 * np.pi * fr / 140; tx_, ty_ = 1.0 + 0.45 * np.cos(th), 0.55 + 0.45 * np.sin(th); q1, q2 = ik(tx_, ty_); e1 = (L1 * np.cos(q1), L1 * np.sin(q1)); e2 = (e1[0] + L2 * np.cos(q1 + q2), e1[1] + L2 * np.sin(q1 + q2)); trail.append(e2)
    ax.clear(); ax.set_facecolor(BG); ax.add_patch(plt.Circle((1.0, 0.55), 0.45, fill=False, ec=GRID, lw=2, ls="--")); ax.plot([q[0] for q in trail], [q[1] for q in trail], c=ACC2, lw=3)
    ax.plot([0, e1[0], e2[0]], [0, e1[1], e2[1]], c=ACC, lw=9, solid_capstyle="round"); ax.scatter([0, e1[0]], [0, e1[1]], c=FG, s=170, zorder=5); ax.scatter(*e2, c="#3ddc84", s=200, zorder=6)
    ax.set_xlim(-0.8, 2.2); ax.set_ylim(-1.0, 1.8); ax.set_aspect("equal"); ax.axis("off"); f.suptitle("Inverse kinematics: joint angles from a hand position", color=FG, fontsize=26, weight="bold", y=0.97)
    lab.set_text(f"joint 1 {np.degrees(q1):6.1f} deg    joint 2 {np.degrees(q2):6.1f} deg    two-link arm, plotted on the CPU"); grab(f, w)
for _ in range(20): grab(f, w)
w.stdin.close(); w.wait(); plt.close(f); print("done", a.out)
