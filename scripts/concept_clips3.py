"""Ten more concept animations drawn on the CPU with matplotlib (no Isaac): forward kinematics, differential-drive odometry, costmap inflation, pure pursuit, velocity profiles, EKF vs odometry, sensor fusion, a Q-learning loop, a visual SLAM sketch, convolution.
python concept_clips3.py --out DIR [--only fk,odom,...]   light background, 1280x720 VP9 WebM"""
import argparse, os, subprocess, heapq, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--out", default="concepts3"); p.add_argument("--only", default=""); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
BG, FG, ACC, ACC2, GRID, MUTE, GREEN, RED, OBS = "#ffffff", "#1a2230", "#1f6feb", "#e07b00", "#d5dbe3", "#6b7787", "#1f9d55", "#d93030", "#8a94a3"; rng = np.random.default_rng(5)
def writer(name, fps=20): return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(fps), "-i", "-", "-c:v", "libvpx-vp9", "-b:v", "650k", "-pix_fmt", "yuv420p", "-an", os.path.join(a.out, name)], stdin=subprocess.PIPE)
def grab(f, w): f.canvas.draw(); w.stdin.write(np.asarray(f.canvas.buffer_rgba())[:, :, :3].tobytes())
def new(title): f = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG); f.suptitle(title, color=FG, fontsize=25, weight="bold", y=0.96); f._foot = f.text(0.5, 0.02, "", color=MUTE, fontsize=13, ha="center"); return f
def st(ax): ax.set_facecolor(BG); ax.tick_params(colors=FG, labelsize=12); [s.set_color(GRID) for s in ax.spines.values()]
def foot(f, t): f._foot.set_text(t)
def done(f, w, hold=25):
    for _ in range(hold): grab(f, w)
    w.stdin.close(); w.wait(); plt.close(f)
want = lambda n: not a.only or n in a.only.split(",")
def leg(ax, **k): ax.legend(facecolor=BG, labelcolor=FG, fontsize=13, edgecolor=GRID, **k)
# 1 forward kinematics, joint space vs task space
if want("fk"):
    L1, L2 = 1.0, 0.8; f = new("Forward kinematics: joint space and task space"); ax1 = f.add_axes([0.06, 0.12, 0.36, 0.72]); ax2 = f.add_axes([0.5, 0.1, 0.46, 0.76]); w = writer("fk.webm"); trail = []
    for k in range(150):
        s = k / 150 * 2 * np.pi; q1 = 0.9 * np.sin(s) + 0.5; q2 = 1.3 * np.sin(2 * s + 0.6) + 1.2; e1 = np.array([L1 * np.cos(q1), L1 * np.sin(q1)]); e2 = e1 + L2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)]); trail.append(e2)
        ax1.clear(); st(ax1); ax1.set_xlim(-1.3, 2.2); ax1.set_ylim(-0.3, 2.9); ax1.set_xlabel("joint 1 angle (rad)", color=FG, fontsize=13); ax1.set_ylabel("joint 2 angle (rad)", color=FG, fontsize=13); ax1.set_title("joint space", color=FG, fontsize=18); ax1.grid(c=GRID)
        ax1.scatter(*zip(*[(0.9 * np.sin(2 * np.pi * i / 150) + 0.5, 1.3 * np.sin(2 * (2 * np.pi * i / 150) + 0.6) + 1.2) for i in range(k + 1)]), s=6, c=ACC2); ax1.scatter(q1, q2, s=150, c=ACC2, zorder=5)
        ax2.clear(); st(ax2); th = np.linspace(0, 2 * np.pi, 200); ax2.fill(np.r_[(L1 + L2) * np.cos(th), (L1 - L2) * np.cos(th[::-1])], np.r_[(L1 + L2) * np.sin(th), (L1 - L2) * np.sin(th[::-1])], color="#dbe8fb"); ax2.plot(*zip(*trail), c=ACC2, lw=2.5)
        ax2.plot([0, e1[0], e2[0]], [0, e1[1], e2[1]], c=ACC, lw=8, solid_capstyle="round"); ax2.scatter([0, e1[0]], [0, e1[1]], c=FG, s=130, zorder=5); ax2.scatter(*e2, c=GREEN, s=170, zorder=6); ax2.set_xlim(-2.1, 2.1); ax2.set_ylim(-2.1, 2.1); ax2.set_aspect("equal"); ax2.set_title("task space (shaded: reachable area)", color=FG, fontsize=18); ax2.axis("off"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Two-link arm: the two joint angles on the left decide where the hand is on the right."); done(f, w)
# 2 differential-drive odometry
if want("odom"):
    dt = 0.1; T = 600; r, Lb = 0.05, 0.3; x = np.array([0.0, 0.0, 0.0]); xo = x.copy(); tr, od = [x[:2].copy()], [xo[:2].copy()]; wl, wr = [], []
    for k in range(T):
        v = 0.5; om = 0.45 * np.sin(k / 55.0) + 0.12; wL, wR = (v - om * Lb / 2) / r, (v + om * Lb / 2) / r
        x = x + dt * np.array([r * (wL + wR) / 2 * np.cos(x[2]), r * (wL + wR) / 2 * np.sin(x[2]), r * (wR - wL) / Lb]); tr.append(x[:2].copy())
        wLm, wRm = wL * 1.015, wR * 0.99 + rng.normal(0, 0.15); xo = xo + dt * np.array([r * (wLm + wRm) / 2 * np.cos(xo[2]), r * (wLm + wRm) / 2 * np.sin(xo[2]), r * (wRm - wLm) / Lb]); od.append(xo[:2].copy()); wl.append(wL); wr.append(wR)
    f = new("Wheel odometry: speeds give a pose, errors add up"); ax = f.add_axes([0.05, 0.09, 0.55, 0.8]); bx = f.add_axes([0.66, 0.5, 0.31, 0.34]); w = writer("odometry.webm"); tr, od = np.array(tr), np.array(od); allp = np.vstack([tr, od])
    for k in range(2, T, 6):
        ax.clear(); st(ax); ax.plot(*tr[:k].T, c=GREEN, lw=3, label="true path"); ax.plot(*od[:k].T, c=ACC2, lw=3, label="odometry estimate"); ax.scatter(*tr[k], c=GREEN, s=120); ax.scatter(*od[k], c=ACC2, s=120); ax.set_xlim(allp[:, 0].min() - .5, allp[:, 0].max() + .5); ax.set_ylim(allp[:, 1].min() - .5, allp[:, 1].max() + .5); ax.set_aspect("equal"); ax.grid(c=GRID); leg(ax, loc="upper left")
        bx.clear(); st(bx); bx.plot(wl[max(0, k - 150):k], c=ACC, label="left wheel"); bx.plot(wr[max(0, k - 150):k], c=RED, label="right wheel"); bx.set_title("wheel speeds (rad/s)", color=FG, fontsize=14); leg(bx, loc="lower left"); f.texts[-2].set_text("") if False else None
        if k == 2: dtx = f.text(0.66, 0.34, "", color=ACC2, fontsize=20)
        dtx.set_text(f"drift now: {np.linalg.norm(tr[k] - od[k]):.2f} m"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Made-up wheel noise and a small wheel size error cause the drift."); done(f, w)
# 3 costmap inflation
if want("costmap"):
    N = 30; occ = np.zeros((N, N), bool); occ[8:22, 14:16] = 1; occ[20:22, 4:15] = 1; occ[4:6, 5:12] = 1
    dist = np.full((N, N), 99.0); ys, xs = np.nonzero(occ); gx, gy = np.meshgrid(range(N), range(N), indexing="ij")
    for oy, ox in zip(ys, xs): dist = np.minimum(dist, np.hypot(gx - oy, gy - ox))
    S_, G_ = (2, 2), (27, 27)
    def plan(infl):
        cost = np.where(occ, 1e9, 1 + (np.maximum(0, infl - dist) * 6 if infl else 0)); pq = [(0, S_)]; came = {S_: None}; g = {S_: 0}
        while pq:
            _, u = heapq.heappop(pq)
            if u == G_: break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (u[0] + dx, u[1] + dy)
                if 0 <= v[0] < N and 0 <= v[1] < N and cost[v] < 1e8:
                    c = g[u] + cost[v]
                    if v not in g or c < g[v]: g[v] = c; came[v] = u; heapq.heappush(pq, (c + abs(G_[0] - v[0]) + abs(G_[1] - v[1]), v))
        path = []; u = G_
        while u is not None: path.append(u); u = came[u]
        return np.array(path[::-1]), cost
    p0, _ = plan(0); p1, cost1 = plan(4)
    f = new("Costmap inflation: keep the robot away from obstacles"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("costmap.webm")
    for k in range(0, 100, 2):
        infl = min(4.0, k / 18); ax.clear(); st(ax); infc = np.where(occ, np.nan, np.maximum(0, infl - dist)); ax.imshow(infc.T, origin="lower", cmap="Oranges", vmin=0, vmax=4.2, alpha=0.9); ax.imshow(np.where(occ, 1, np.nan).T, origin="lower", cmap="Greys", vmin=0, vmax=1.6)
        if k > 40: ax.plot(*p0.T, c=RED, lw=2.5, ls="--", label="path with no inflation")
        if k > 70: ax.plot(*p1.T, c=ACC, lw=4, label="path with inflation")
        ax.scatter(*S_, c=GREEN, s=150, zorder=5); ax.scatter(*G_, c=RED, s=150, zorder=5); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-.5, N - .5); ax.set_ylim(-.5, N - .5)
        if k > 40: leg(ax, loc="upper left")
        grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Grey: obstacles, orange: inflated cells where the robot is kept out."); done(f, w)
# 4 pure pursuit
if want("pursuit"):
    s = np.linspace(0, 1, 400); path = np.c_[9 * s, 4 + 2.5 * np.sin(2 * np.pi * s * 1.2)]; pos = np.array([0.2, 1.2]); th = 0.8; Ld = 1.2; v = 0.12; trail = []
    f = new("Pure pursuit: steer toward a point on the path ahead"); ax = f.add_axes([0.06, 0.08, 0.88, 0.8]); w = writer("pure_pursuit.webm")
    for k in range(190):
        d = np.linalg.norm(path - pos, axis=1); i0 = int(np.argmin(d)); idx = next((i for i in range(i0, len(path)) if d[i] >= Ld), len(path) - 1); tgt = path[idx]
        dx = tgt - pos; alpha = np.arctan2(dx[1], dx[0]) - th; alpha = (alpha + np.pi) % (2 * np.pi) - np.pi; kappa = 2 * np.sin(alpha) / Ld; th += v * kappa; pos = pos + v * np.array([np.cos(th), np.sin(th)]); trail.append(pos.copy())
        ax.clear(); st(ax); ax.plot(*path.T, c=MUTE, lw=3, label="path"); ax.plot(*zip(*trail), c=ACC, lw=3, label="robot track"); ax.add_patch(plt.Circle(pos, Ld, fill=False, ec=ACC2, ls="--", lw=2)); ax.plot([pos[0], tgt[0]], [pos[1], tgt[1]], c=ACC2, lw=2)
        ax.scatter(*tgt, c=ACC2, s=170, zorder=5, label="look-ahead point"); ax.scatter(*pos, c=GREEN, s=200, zorder=6); ax.set_xlim(-0.5, 9.8); ax.set_ylim(0.3, 7.7); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); leg(ax, loc="lower right"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. The dashed circle is the look-ahead distance."); done(f, w)
# 5 velocity profiles
if want("profiles"):
    T = 4.0; t = np.linspace(0, T, 400); vm = 1.0; ta = 1.0
    vt = np.where(t < ta, vm * t / ta, np.where(t < T - ta, vm, vm * (T - t) / ta)); Tj = 0.5
    def scurve():
        j = np.zeros_like(t); a_m = 1.0 / (ta)  # simple smoothstep ramps
        v = np.where(t < ta, vm * (3 * (t / ta) ** 2 - 2 * (t / ta) ** 3), np.where(t < T - ta, vm, vm * (3 * ((T - t) / ta) ** 2 - 2 * ((T - t) / ta) ** 3))); return v
    vs = scurve(); dtt = t[1] - t[0]; at, as_ = np.gradient(vt, dtt), np.gradient(vs, dtt)
    f = new("Trapezoidal vs smooth (S-curve) velocity profile"); axs = [f.add_axes([0.07, 0.09 + 0.3 * i, 0.9, 0.24]) for i in (2, 1, 0)]; w = writer("profiles.webm")
    for k in range(5, 401, 8):
        for ax, (yt, ys_, nm) in zip(axs, ((np.cumsum(vt) * dtt, np.cumsum(vs) * dtt, "position (m)"), (vt, vs, "velocity (m/s)"), (at, as_, "acceleration (m/s^2)"))):
            ax.clear(); st(ax); ax.plot(t[:k], yt[:k], c=ACC, lw=3.5, label="trapezoidal"); ax.plot(t[:k], ys_[:k], c=ACC2, lw=3.5, label="S-curve"); ax.set_xlim(0, T); ax.set_ylim(min(yt.min(), ys_.min()) - .2, max(yt.max(), ys_.max()) + .2); ax.set_ylabel(nm, color=FG, fontsize=12); ax.grid(c=GRID)
        leg(axs[0], loc="lower right"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. The S-curve has no sudden jump in acceleration, so the motion is gentler."); done(f, w)
# 6 EKF vs odometry
if want("ekf"):
    T = 220; th = np.linspace(0, 2 * np.pi, T); truth = np.c_[4 * np.cos(th), 3 * np.sin(th)]; x = truth[0].copy(); od = [x.copy()]; ekf = [x.copy()]; P = 0.05; est = x.copy(); fixes = []
    for k in range(1, T):
        u = truth[k] - truth[k - 1]; x = x + u * 1.03 + rng.normal(0, 0.03, 2) + np.array([0.012, -0.008]); od.append(x.copy()); est = est + u * 1.03 + rng.normal(0, 0.0, 2) + np.array([0.012, -0.008]); P += 0.01
        if k % 25 == 0: zf = truth[k] + rng.normal(0, 0.18, 2); K = P / (P + 0.18 ** 2); est = est + K * (zf - est); P *= 1 - K; fixes.append(zf)
        ekf.append(est.copy())
    od, ekf = np.array(od), np.array(ekf); f = new("Filtering odometry with occasional position fixes"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("ekf.webm")
    for k in range(2, T, 3):
        ax.clear(); st(ax); ax.plot(*truth.T, c=GREEN, lw=2.5, label="true loop"); ax.plot(*od[:k].T, c=ACC2, lw=3, label="odometry only"); ax.plot(*ekf[:k].T, c=ACC, lw=3, label="filtered estimate")
        nf = sum(1 for q in range(1, k) if q % 25 == 0); 
        if nf: ax.scatter(*np.array(fixes[:nf]).T, c=RED, marker="x", s=90, label="position fix")
        ax.set_xlim(-5.5, 6); ax.set_ylim(-4.2, 4.2); ax.set_aspect("equal"); ax.grid(c=GRID); leg(ax, loc="upper right"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Simple 2D filter with made-up drift and noise, in the spirit of an EKF."); done(f, w)
# 7 sensor fusion
if want("fusion"):
    T = 120; t = np.arange(T); truth = 1.0 + 0.6 * np.sin(t / 14.0); sa = truth + rng.normal(0, 0.45, T); sb = truth + rng.normal(0, 0.15, T) + 0.0; va, vb = 0.45 ** 2, 0.15 ** 2
    fu = (sa / va + sb / vb) / (1 / va + 1 / vb); f = new("Sensor fusion: two noisy sensors, one better estimate"); ax = f.add_axes([0.07, 0.12, 0.9, 0.74]); w = writer("fusion.webm")
    for k in range(2, T + 1, 2):
        ax.clear(); st(ax); ax.plot(t, truth, c=GREEN, lw=3, label="true value"); ax.scatter(t[:k], sa[:k], c=MUTE, s=20, label="sensor A (very noisy)"); ax.scatter(t[:k], sb[:k], c=ACC, s=20, label="sensor B (less noisy)"); ax.plot(t[:k], fu[:k], c=ACC2, lw=4, label="fused estimate")
        ax.set_xlim(0, T); ax.set_ylim(-0.5, 2.5); ax.grid(c=GRID); leg(ax, loc="upper right"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Fusion weights each sensor by how much it can be trusted (inverse variance)."); done(f, w)
# 8 Q-learning loop
if want("rl"):
    N = 6; goal = (5, 5); pit = {(2, 3), (3, 1), (1, 4)}; Q = np.zeros((N, N, 4)); mv = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    def step(s, a_):
        n = (min(max(s[0] + mv[a_][0], 0), N - 1), min(max(s[1] + mv[a_][1], 0), N - 1)); 
        if n in pit: return (0, 0), -1.0, False
        if n == goal: return n, 1.0, True
        return n, -0.02, False
    rets = []; snaps = {}
    for ep in range(300):
        s = (0, 0); R = 0; eps = max(0.05, 1 - ep / 150)
        for _ in range(60):
            a_ = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s])); n, r_, d = step(s, a_); Q[s][a_] += 0.3 * (r_ + 0.95 * np.max(Q[n]) * (not d) - Q[s][a_]); s = n; R += r_
            if d: break
        rets.append(R)
        if ep % 10 == 9: snaps[ep] = Q.copy()
    sm = np.convolve(rets, np.ones(10) / 10, mode="same"); f = new("Reinforcement learning loop: reward rises with practice"); ax = f.add_axes([0.05, 0.1, 0.4, 0.74]); bx = f.add_axes([0.52, 0.12, 0.44, 0.7]); w = writer("rl.webm")
    for ep in sorted(snaps)[::1]:
        q = snaps[ep]; ax.clear(); st(ax); [ax.add_patch(plt.Rectangle(c, 1, 1, color="#f2b8b8")) for c in pit]; ax.add_patch(plt.Rectangle(goal, 1, 1, color="#b8e6c6")); s = (0, 0); path = [s]
        for _ in range(20):
            a_ = int(np.argmax(q[s])); s2 = (min(max(s[0] + mv[a_][0], 0), N - 1), min(max(s[1] + mv[a_][1], 0), N - 1)); path.append(s2); s = s2
            if s == goal or s in pit: break
        ax.plot([c[0] + .5 for c in path], [c[1] + .5 for c in path], c=ACC, lw=4, marker="o"); ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_aspect("equal"); ax.set_xticks(range(N + 1)); ax.set_yticks(range(N + 1)); ax.grid(c=GRID); ax.set_title(f"best route after {ep + 1} episodes", color=FG, fontsize=15)
        bx.clear(); st(bx); bx.plot(range(ep + 1), rets[:ep + 1], c=GRID, lw=1.5); bx.plot(range(ep + 1), sm[:ep + 1], c=ACC2, lw=4); bx.set_xlim(0, 300); bx.set_ylim(-1.6, 1.2); bx.set_xlabel("episode", color=FG, fontsize=13); bx.set_ylabel("reward per episode", color=FG, fontsize=13); bx.grid(c=GRID); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. A real tiny Q-learning run on a 6 x 6 grid with three pits (red) and a goal (green)."); done(f, w)
# 9 visual SLAM sketch
if want("vslam"):
    lm = rng.uniform([0, 0], [10, 8], (45, 2)); T = 120; th = np.linspace(0, 1.5 * np.pi, T); cp = np.c_[5 + 3.5 * np.cos(th - 1.2), 4 + 2.8 * np.sin(th - 1.2)]; hd = th - 1.2 + np.pi / 2; seen = set(); est = []; drift = np.zeros(2)
    f = new("Visual SLAM idea: features, a map and a camera path"); ax = f.add_axes([0.2, 0.09, 0.6, 0.8]); w = writer("vslam.webm")
    for k in range(T):
        drift += rng.normal(0, 0.006, 2); est.append(cp[k] + drift); ax.clear(); st(ax); ax.scatter(*lm.T, c=GRID, s=25)
        vis = [i for i, l in enumerate(lm) if np.linalg.norm(l - cp[k]) < 3.2 and abs((np.arctan2(*(l - cp[k])[::-1]) - hd[k] + np.pi) % (2 * np.pi) - np.pi) < 0.55]; seen.update(vis)
        if seen: ax.scatter(*lm[sorted(seen)].T, c=ACC, s=50, label="mapped feature points")
        for i in vis: ax.plot([cp[k][0], lm[i][0]], [cp[k][1], lm[i][1]], c=ACC2, lw=1, alpha=0.7)
        ax.plot(*np.array(est).T, c=GREEN, lw=3, label="estimated camera path"); ax.scatter(*est[-1], c=GREEN, s=170, zorder=5); ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 8.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); leg(ax, loc="lower left"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. A 2D sketch with made-up feature points, not a real SLAM system."); done(f, w)
# 10 convolution
if want("conv"):
    img = np.zeros((10, 10)); img[:, 5:] = 1; img[2:5, 2:4] = 0.7; img += rng.normal(0, 0.03, img.shape); ker = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]); out = np.zeros((8, 8))
    f = new("Convolution: slide a small filter over an image"); a1 = f.add_axes([0.04, 0.18, 0.34, 0.62]); a2 = f.add_axes([0.42, 0.18, 0.12, 0.62]); a3 = f.add_axes([0.6, 0.18, 0.34, 0.62]); w = writer("convolution.webm")
    for k in range(64):
        r_, c_ = divmod(k, 8); out[r_, c_] = float(np.sum(img[r_:r_ + 3, c_:c_ + 3] * ker))
        a1.clear(); a1.imshow(img, cmap="gray", vmin=0, vmax=1); a1.add_patch(plt.Rectangle((c_ - .5, r_ - .5), 3, 3, fill=False, ec=ACC2, lw=4)); a1.set_title("image", color=FG, fontsize=16); a1.axis("off")
        a2.clear(); a2.imshow(ker, cmap="RdBu_r", vmin=-2, vmax=2); [a2.text(j, i, str(int(ker[i, j])), ha="center", va="center", color=FG, fontsize=15) for i in range(3) for j in range(3)]; a2.set_title("filter", color=FG, fontsize=16); a2.axis("off")
        a3.clear(); a3.imshow(np.where(np.arange(64).reshape(8, 8) <= k, out, 0), cmap="RdBu_r", vmin=-4, vmax=4); a3.set_title("result: vertical edges", color=FG, fontsize=16); a3.axis("off"); a3.add_patch(plt.Rectangle((c_ - .5, r_ - .5), 1, 1, fill=False, ec=ACC2, lw=3)); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. A 3 x 3 edge filter on a made-up 10 x 10 image."); done(f, w, 30)
print("done", a.out)
