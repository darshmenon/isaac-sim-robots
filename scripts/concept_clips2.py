"""More concept animations drawn on the CPU with matplotlib (no Isaac): RRT, Kalman filter, particle filter, occupancy grid from lidar, DWA obstacle avoidance, gradient descent.
CONCEPT_THEME=light python concept_clips2.py --out DIR     1280x720 VP9 WebM each, looping"""
import argparse, os, subprocess, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--out", default="concepts2"); p.add_argument("--only", default=""); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
if os.environ.get("CONCEPT_THEME") == "light": BG, FG, ACC, ACC2, GRID, MUTE = "#ffffff", "#1a2230", "#1f6feb", "#e07b00", "#d5dbe3", "#6b7787"
else: BG, FG, ACC, ACC2, GRID, MUTE = "#10151c", "#e8edf2", "#2f9bff", "#ffb020", "#2a3340", "#8896a6"
GREEN, RED = "#1f9d55", "#d93030"; rng = np.random.default_rng(3)
def writer(name, fps=20): return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(fps), "-i", "-", "-c:v", "libvpx-vp9", "-b:v", "650k", "-pix_fmt", "yuv420p", "-an", os.path.join(a.out, name)], stdin=subprocess.PIPE)
def grab(f, w): f.canvas.draw(); w.stdin.write(np.asarray(f.canvas.buffer_rgba())[:, :, :3].tobytes())
def new(title):
    f = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG); f.suptitle(title, color=FG, fontsize=26, weight="bold", y=0.96); return f
def style(ax):
    ax.set_facecolor(BG); ax.tick_params(colors=FG, labelsize=12); [s.set_color(GRID) for s in ax.spines.values()]
def foot(f, t): f.text(0.5, 0.025, t, color=MUTE, fontsize=14, ha="center")
def done(f, w, hold=25):
    for _ in range(hold): grab(f, w)
    w.stdin.close(); w.wait(); plt.close(f)
want = lambda n: not a.only or n in a.only.split(",")
# RRT
if want("rrt"):
    obst = [(3, 2, 2, 5), (6.5, 5, 2.5, 4), (3, 7.5, 4, 1.4)]; start, goal = np.array([0.8, 0.8]), np.array([9.2, 9.0]); nodes = [start]; par = [-1]
    free = lambda q: not any(x <= q[0] <= x + w_ and y <= q[1] <= y + h for x, y, w_, h in obst) and 0 <= q[0] <= 10 and 0 <= q[1] <= 10
    def seg_free(p0, p1): return all(free(p0 + (p1 - p0) * t) for t in np.linspace(0, 1, 12))
    path = None
    for it in range(3000):
        q = goal if rng.random() < 0.08 else rng.uniform(0, 10, 2); i = int(np.argmin([np.linalg.norm(n - q) for n in nodes])); d = q - nodes[i]; new_ = nodes[i] + d / (np.linalg.norm(d) + 1e-9) * min(0.6, np.linalg.norm(d))
        if seg_free(nodes[i], new_):
            nodes.append(new_); par.append(i)
            if np.linalg.norm(new_ - goal) < 0.5: path = [len(nodes) - 1]; break
    while path and par[path[-1]] != -1: path.append(par[path[-1]])
    f = new("RRT: grow a random tree until it reaches the goal"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("rrt.webm"); step = max(1, len(nodes) // 90)
    for fr in range(0, len(nodes) + step, step):
        ax.clear(); style(ax); [ax.add_patch(plt.Rectangle((x, y), w_, h, color="#8a94a3")) for x, y, w_, h in obst]
        for k in range(1, min(fr, len(nodes))): ax.plot(*zip(nodes[par[k]], nodes[k]), c=ACC, lw=1.6)
        ax.scatter(*start, c=GREEN, s=150, zorder=5); ax.scatter(*goal, c=RED, s=150, zorder=5)
        if fr >= len(nodes) and path: ax.plot(*zip(*[nodes[k] for k in path]), c=ACC2, lw=4.5)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Rapidly-exploring random tree, simple 2D version."); done(f, w)
# Kalman
if want("kalman"):
    T = 120; t = np.arange(T); truth = 2.0 + 1.5 * np.sin(t / 22.0); z = truth + rng.normal(0, 0.7, T); x = 0.0; P = 4.0; est = []; Q = 0.01; R = 0.49
    for k in range(T): P += Q; K = P / (P + R); x += K * (z[k] - x); P *= (1 - K); est.append(x)
    f = new("Kalman filter: a clean estimate from noisy measurements"); ax = f.add_axes([0.07, 0.12, 0.9, 0.74]); w = writer("kalman.webm")
    for k in range(1, T + 1, 2):
        ax.clear(); style(ax); ax.plot(t, truth, c=GREEN, lw=3, label="true value"); ax.scatter(t[:k], z[:k], c=MUTE, s=22, label="noisy measurement"); ax.plot(t[:k], est[:k], c=ACC2, lw=4, label="Kalman estimate")
        ax.set_xlim(0, T); ax.set_ylim(-1, 5.5); ax.grid(c=GRID); ax.legend(loc="lower right", facecolor=BG, labelcolor=FG, fontsize=15, edgecolor=GRID); ax.set_xlabel("time step", color=FG, fontsize=14); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. One-dimensional filter with made-up noise."); done(f, w)
# Particle filter
if want("particle"):
    lm = np.array([[1, 1], [9, 2], [5, 9], [1.5, 7.5]]); N = 400; pts = rng.uniform(0, 10, (N, 2)); wts = np.ones(N) / N; pos = np.array([2.0, 3.0]); trail = [pos.copy()]
    f = new("Particle filter: where is the robot? Keep the guesses that fit"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("particle.webm")
    for k in range(110):
        v = np.array([0.065, 0.03 * np.cos(k / 14)]); pos = pos + v; trail.append(pos.copy()); pts += v + rng.normal(0, 0.05, (N, 2)); pts = np.clip(pts, 0, 10)
        dz = np.linalg.norm(lm - pos, axis=1) + rng.normal(0, 0.15, 4); err = sum((np.linalg.norm(pts - l, axis=1) - d) ** 2 for l, d in zip(lm, dz)); wts = np.exp(-err / (2 * 0.3 ** 2)) + 1e-12; wts /= wts.sum()
        if 1 / np.sum(wts ** 2) < N / 2: idx = rng.choice(N, N, p=wts); pts = pts[idx] + rng.normal(0, 0.03, (N, 2)); wts = np.ones(N) / N
        ax.clear(); style(ax); ax.scatter(*lm.T, marker="^", c=RED, s=150, label="landmarks", zorder=4); ax.scatter(*pts.T, c=ACC, s=10, alpha=0.5, label="particles"); ax.plot(*zip(*trail), c=GREEN, lw=2.5, label="true path"); ax.scatter(*pos, c=GREEN, s=180, zorder=5)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="upper right", facecolor=BG, labelcolor=FG, fontsize=13, edgecolor=GRID); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. 400 particles, range measurements to four known landmarks."); done(f, w)
# Occupancy grid
if want("occupancy"):
    N = 60; world = np.zeros((N, N), bool); world[0, :] = world[-1, :] = world[:, 0] = world[:, -1] = 1; world[15:40, 25] = 1; world[30, 25:50] = 1; world[10:18, 42:50] = 1
    logo = np.zeros((N, N)); f = new("Occupancy grid: a map built from lidar scans"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("occupancy.webm"); steps = 100
    for k in range(steps):
        th = 2 * np.pi * k / steps; rp = np.array([30 + 17 * np.cos(th), 30 + 17 * np.sin(th)]) * 1.0; rp = np.clip(rp, 5, 54); rp = rp + 0.01
        if world[int(rp[0]), int(rp[1])]: rp = np.array([12.0, 12.0])
        for ang in np.linspace(0, 2 * np.pi, 90, endpoint=False):
            d = np.array([np.cos(ang), np.sin(ang)]); hit = None
            for r in np.arange(0.5, 28, 0.5):
                c = (rp + d * r).astype(int)
                if not (0 <= c[0] < N and 0 <= c[1] < N): break
                if world[c[0], c[1]]: hit = r; break
                logo[c[0], c[1]] -= 0.25
            if hit: c = (rp + d * hit).astype(int); logo[c[0], c[1]] += 0.9
        logo = np.clip(logo, -4, 4); ax.clear(); style(ax); ax.imshow((1 / (1 + np.exp(-logo))).T, origin="lower", cmap="Greys", vmin=0, vmax=1); ax.scatter(*rp, c=ACC2, s=170, zorder=5); ax.set_xticks([]); ax.set_yticks([]); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Made-up room, 2D lidar: dark = wall, white = free, grey = unknown."); done(f, w)
# DWA
if want("dwa"):
    obs = np.array([[4.0, 3.2], [5.5, 5.4], [3.0, 6.0], [7.0, 3.0], [6.5, 7.5]]); goal = np.array([9.0, 9.0]); x = np.array([1.0, 1.0, 0.7]); path = [x[:2].copy()]; v0, w0 = 0.6, 0.0
    f = new("Dynamic window approach: try curves, keep the safest one"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("dwa.webm")
    def roll(x, v, om, T=2.0, dt=0.2):
        s = x.copy(); out = [s[:2].copy()]
        for _ in range(int(T / dt)): s = np.array([s[0] + v * np.cos(s[2]) * dt, s[1] + v * np.sin(s[2]) * dt, s[2] + om * dt]); out.append(s[:2].copy())
        return np.array(out)
    for k in range(180):
        cands = []; 
        for v in (0.4, 0.6, 0.8):
            for om in np.linspace(-1.2, 1.2, 13):
                tr = roll(x, v, om); dmin = min(np.min(np.linalg.norm(tr[:, None] - obs[None], axis=2)), 5.0); score = -np.linalg.norm(tr[-1] - goal) + 1.2 * min(dmin, 1.2) if dmin > 0.55 else -99; cands.append((score, tr, v, om))
        best = max(cands, key=lambda c: c[0]); x = np.array([x[0] + best[2] * np.cos(x[2]) * 0.1, x[1] + best[2] * np.sin(x[2]) * 0.1, x[2] + best[3] * 0.1]); path.append(x[:2].copy())
        ax.clear(); style(ax)
        for c in cands:
            if c[0] > -99: ax.plot(*c[1].T, c=MUTE, lw=1, alpha=0.5)
        ax.plot(*best[1].T, c=ACC2, lw=4); ax.plot(*zip(*path), c=ACC, lw=2.5); [ax.add_patch(plt.Circle(o, 0.4, color="#8a94a3")) for o in obs]; ax.scatter(*goal, c=RED, s=170, zorder=5); ax.scatter(*x[:2], c=GREEN, s=190, zorder=6)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); grab(f, w)
        if np.linalg.norm(x[:2] - goal) < 0.4: break
    foot(f, "Concept animation, plotted on the CPU. Grey: candidate curves, orange: the one chosen, blue: the path so far."); done(f, w)
# Gradient descent
if want("gradient"):
    fn = lambda p: (p[0] ** 2 + 3 * p[1] ** 2) / 2 + 0.6 * np.sin(2.2 * p[0]) * np.sin(2.2 * p[1]); gr = lambda p: np.array([p[0] + 1.32 * np.cos(2.2 * p[0]) * np.sin(2.2 * p[1]), 3 * p[1] + 1.32 * np.sin(2.2 * p[0]) * np.cos(2.2 * p[1])])
    X, Y = np.meshgrid(np.linspace(-3, 3, 160), np.linspace(-2, 2, 110)); Z = np.array([[fn((x_, y_)) for x_ in X[0]] for y_ in Y[:, 0]])
    runs = {}
    for lr, col in ((0.05, ACC), (0.24, ACC2)):
        p_ = np.array([2.6, 1.6]); tr = [p_.copy()]
        for _ in range(60): p_ = p_ - lr * gr(p_); tr.append(p_.copy())
        runs[lr] = (np.array(tr), col)
    f = new("Gradient descent: step downhill on a loss surface"); ax = f.add_axes([0.07, 0.1, 0.62, 0.8]); tx = f.add_axes([0.72, 0.1, 0.26, 0.8]); tx.axis("off"); w = writer("gradient.webm")
    for k in range(1, 61):
        ax.clear(); style(ax); ax.contourf(X, Y, Z, 22, cmap="Blues" if BG == "#ffffff" else "viridis", alpha=0.9); ax.contour(X, Y, Z, 22, colors=GRID, linewidths=0.4)
        for lr, (tr, col) in runs.items(): ax.plot(*tr[:k].T, c=col, lw=3, marker="o", ms=4, label=f"step size {lr}"); ax.scatter(*tr[k - 1], c=col, s=120, zorder=5, edgecolor=FG)
        ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="lower left", facecolor=BG, labelcolor=FG, fontsize=13, edgecolor=GRID)
        tx.clear(); tx.axis("off"); tx.text(0, .85, f"step {k}", color=FG, fontsize=22, weight="bold"); [tx.text(0, .7 - .12 * i, f"loss ({lr}): {fn(tr[k - 1]):.2f}", color=col, fontsize=16) for i, (lr, (tr, col)) in enumerate(runs.items())]
        tx.text(0, .35, "Small steps are slow.\nLarge steps move fast\nbut can overshoot.", color=FG, fontsize=15, va="top"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. A made-up two-variable loss, two step sizes."); done(f, w)
print("done", a.out)
