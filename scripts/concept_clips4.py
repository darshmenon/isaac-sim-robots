"""Seven more concept animations drawn on the CPU with matplotlib (no Isaac): SLAM loop closure, Bayes filter, MPC horizon, A* vs Dijkstra, backpropagation, a TF tree, ROS 2 QoS.
python concept_clips4.py --out DIR [--only slamloop,bayes,...]   light background, 1280x720 VP9 WebM"""
import argparse, os, subprocess, heapq, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--out", default="concepts4"); p.add_argument("--only", default=""); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
BG, FG, ACC, ACC2, GRID, MUTE, GREEN, RED, OBS = "#ffffff", "#1a2230", "#1f6feb", "#e07b00", "#d5dbe3", "#6b7787", "#1f9d55", "#d93030", "#8a94a3"; rng = np.random.default_rng(5); ORANGE = ACC2
def writer(name, fps=20): return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(fps), "-i", "-", "-c:v", "libvpx-vp9", "-b:v", "650k", "-pix_fmt", "yuv420p", "-an", os.path.join(a.out, name)], stdin=subprocess.PIPE)
def grab(f, w): f.canvas.draw(); w.stdin.write(np.asarray(f.canvas.buffer_rgba())[:, :, :3].tobytes())
def new(title): f = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG); f.suptitle(title, color=FG, fontsize=25, weight="bold", y=0.96); f._foot = f.text(0.5, 0.02, "", color=MUTE, fontsize=13, ha="center"); return f
def st(ax): ax.set_facecolor(BG); ax.tick_params(colors=FG, labelsize=12); [s.set_color(GRID) for s in ax.spines.values()]
def foot(f, t): f._foot.set_text(t)
def done(f, w, hold=25):
    for _ in range(hold): grab(f, w)
    w.stdin.close(); w.wait(); plt.close(f)
want = lambda n: not a.only or n in a.only.split(",")
def leg(ax, **k): k.setdefault("fontsize", 13); ax.legend(facecolor=BG, labelcolor=FG, edgecolor=GRID, **k)

sm = lambda x: x * x * (3 - 2 * x)
# 1 SLAM loop closure
if want("slamloop"):
    n = 300; th = np.linspace(0, 2 * np.pi, n); tp = np.c_[4.2 * np.cos(th - np.pi / 2), 3.2 * np.sin(th - np.pi / 2) + 0.4 * np.sin(3 * th)]
    inc = np.diff(tp, axis=0); od = [tp[0].copy()]; ang = 0.0
    for i, d in enumerate(inc):
        ang += 0.011; c, s_ = np.cos(ang), np.sin(ang); od.append(od[-1] + 1.02 * np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]]) + rng.normal(0, 0.012, 2))
    od = np.array(od); e = od[-1] - od[0]; cor = od - e * (np.arange(n) / (n - 1))[:, None]
    f = new("SLAM loop closure: revisiting a place fixes the map"); ax = f.add_axes([0.2, 0.15, 0.6, 0.73]); w = writer("slam_loop_closure.webm"); lim = np.vstack([od, tp, cor])
    txt = f.text(0.5, 0.07, "", color=ACC2, fontsize=18, ha="center", weight="bold")
    def fr(path, k, msg, closure=False, lab="estimated path"):
        ax.clear(); st(ax); ax.plot(*tp.T, c=GRID, lw=6, label="true path (unknown to the robot)"); ax.plot(*path[:k].T, c=ACC, lw=3, label=lab); ax.scatter(*path[k - 1], c=ACC, s=160, zorder=5); ax.scatter(*tp[0], c=GREEN, s=200, marker="*", zorder=6, label="start")
        if closure: ax.plot([path[-1][0], path[0][0]], [path[-1][1], path[0][1]], c=RED, lw=3, ls="--", label="loop-closure constraint")
        ax.set_xlim(lim[:, 0].min() - .5, lim[:, 0].max() + .5); ax.set_ylim(lim[:, 1].min() - .6, lim[:, 1].max() + .6); ax.set_aspect("equal"); ax.grid(c=GRID); leg(ax, loc="upper left", fontsize=11); txt.set_text(msg); grab(f, w)
    for k in range(3, n + 1, 3): fr(od, k, f"drive: drift grows, gap to start {np.linalg.norm(od[k - 1] - tp[0]):.2f} m")
    for _ in range(18): fr(od, n, f"same place seen again: gap {np.linalg.norm(e):.2f} m", True)
    for j in range(1, 41):
        al = sm(j / 40); P = od * (1 - al) + cor * al; fr(P, n, f"constraint pulls the whole path back: gap {np.linalg.norm(P[-1] - P[0]):.2f} m", True)
    foot(f, "Concept animation, plotted on the CPU. Drift and correction are simulated, with the error spread linearly.")
    for _ in range(10): fr(cor, n, "corrected map: gap closed", False, "corrected path")
    done(f, w)
# 2 Bayes filter
if want("bayes"):
    N = 40; doors = np.zeros(N, bool); doors[[3, 9, 14, 27, 33]] = 1; bel = np.ones(N) / N; pos = 0; steps = 9
    f = new("Bayes filter: where am I in the corridor?"); ax = f.add_axes([0.07, 0.15, 0.9, 0.66]); w = writer("bayes_filter.webm"); tx = f.text(0.5, 0.86, "", color=ACC2, fontsize=20, ha="center", weight="bold")
    def draw(b, pos, msg, col):
        top = max(0.12, b.max() * 1.25); ax.clear(); st(ax); ax.bar(range(N), b, color=col, width=0.85); ax.set_xlim(-.7, N - .3); ax.set_ylim(-0.1 * top, top); ax.set_ylabel("belief", color=FG, fontsize=14); ax.set_xlabel("corridor cell", color=FG, fontsize=14)
        for i in np.nonzero(doors)[0]: ax.add_patch(plt.Rectangle((i - .4, -0.085 * top), .8, .07 * top, color=OBS))
        ax.scatter(pos, top * 0.93, marker="v", s=300, c=GREEN, zorder=6); ax.text(pos + 0.8, top * 0.93, "robot", color=GREEN, va="center", fontsize=13)
        ax.text(N - .5, top * 0.93, "grey boxes: doors", color=OBS, ha="right", fontsize=13); tx.set_text(msg); grab(f, w)
    draw(bel, pos, "start: no idea, belief is flat", ACC)
    for _ in range(8): draw(bel, pos, "start: no idea, belief is flat", ACC)
    for s_ in range(steps):
        pos += 3; k = np.array([0.2, 0.6, 0.2]); sh = np.roll(bel, 3); pr = np.convolve(sh, k, mode="same"); pr /= pr.sum()
        for _ in range(6): draw(pr, pos, f"step {s_ + 1} predict: robot moves 3 cells, belief shifts and blurs", ACC2)
        z = doors[pos]; lik = np.where(doors == z, 0.9, 0.1); bel = pr * lik; bel /= bel.sum()
        for _ in range(7): draw(bel, pos, f"step {s_ + 1} measure: sensor says {'door' if z else 'wall'}, belief sharpens", ACC)
    foot(f, "Concept animation, plotted on the CPU. A made-up corridor and noisy door sensor; the belief is a plain histogram.")
    for _ in range(10): draw(bel, pos, f"after {steps} steps: belief peaks near the robot", ACC)
    done(f, w)
# 3 MPC horizon
if want("mpc"):
    dt, dp, H, T = 0.1, 0.25, 10, 110; ref = lambda t: 1.2 * np.sin(0.9 * t) + 0.35 * np.sin(2.3 * t)
    Phi = np.array([[1, (i + 1) * dp] for i in range(H)]); G = np.zeros((H, H))
    for i in range(H):
        for j in range(i + 1): G[i, j] = 0.5 * dp * dp + (i - j) * dp * dp
    lam = 0.05; Kx = np.linalg.solve(G.T @ G + lam * np.eye(H), G.T); y, v = 0.0, 0.0; hy, hu, ht = [y], [], [0.0]
    f = new("MPC: plan a horizon, apply only the first control"); ax = f.add_axes([0.07, 0.42, 0.9, 0.44]); bx = f.add_axes([0.07, 0.18, 0.9, 0.16]); w = writer("mpc_horizon.webm"); tt = np.linspace(0, T * dt + 3, 400)
    for k in range(T):
        t = k * dt; rr = np.array([ref(t + (i + 1) * dp) for i in range(H)]); U = np.clip(Kx @ (rr - Phi @ np.array([y, v])), -3, 3); pred = Phi @ np.array([y, v]) + G @ U; pt = t + dp * np.arange(1, H + 1)
        ax.clear(); st(ax); ax.plot(tt, ref(tt), c=GRID, lw=5, label="reference"); ax.plot(ht, hy, c=ACC, lw=3, label="robot so far"); ax.plot(np.r_[t, pt], np.r_[y, pred], c=ACC2, lw=3, marker="o", ms=6, label="predicted horizon"); ax.scatter(t, y, c=GREEN, s=200, zorder=6)
        ax.set_xlim(0, T * dt + 3); ax.set_ylim(-2.2, 2.2); ax.set_ylabel("position", color=FG, fontsize=13); ax.grid(c=GRID); leg(ax, loc="upper right", ncol=3, fontsize=11)
        bx.clear(); st(bx); bx.step(ht[:-1], hu, where="post", c=ACC, lw=2.5); bx.step(np.r_[t, pt[:-1]] if False else t + dp * np.arange(H), U, where="post", c=ACC2, lw=2.5); bx.plot([t, t + dt], [U[0]] * 2, c=GREEN, lw=7, label="applied (first control only)")
        bx.set_xlim(0, T * dt + 3); bx.set_ylim(-3.6, 3.6); bx.set_ylabel("control", color=FG, fontsize=13); bx.set_xlabel("time (s)", color=FG, fontsize=13); bx.grid(c=GRID); leg(bx, loc="upper right", fontsize=11); grab(f, w)
        v += U[0] * dt; y += v * dt + 0.5 * U[0] * dt * dt; hy.append(y); hu.append(U[0]); ht.append(t + dt)
    foot(f, "Concept animation, plotted on the CPU. A 1D double-integrator with a least-squares planner; no solver, constraints are just clipped.")
    done(f, w)
# 4 A* vs Dijkstra
if want("astar_dijkstra"):
    M = 28; wall = np.zeros((M, M), bool); wall[0:21, 14] = 1; wall[17, 2:13] = 1; wall[4:14, 20] = 1; S0, G0 = (3, 17), (24, 5)
    def search(use_h):
        h = lambda c: abs(c[0] - G0[0]) + abs(c[1] - G0[1]) if use_h else 0; pq = [(h(S0), 0, S0)]; g = {S0: 0}; came = {S0: None}; order = []; seen = set()
        while pq:
            _, gc, u = heapq.heappop(pq)
            if u in seen: continue
            seen.add(u); order.append(u)
            if u == G0: break
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (u[0] + d[0], u[1] + d[1])
                if 0 <= q[0] < M and 0 <= q[1] < M and not wall[q] and gc + 1 < g.get(q, 1e9): g[q] = gc + 1; came[q] = u; heapq.heappush(pq, (gc + 1 + h(q), gc + 1, q))
        pth = []; u = G0
        while u is not None: pth.append(u); u = came[u]
        return order, pth
    oD, pD = search(False); oA, pA = search(True); per = int(np.ceil(len(oD) / 120))
    f = new("A* vs Dijkstra: same grid, same path length"); axs = [f.add_axes([0.04, 0.1, 0.44, 0.7]), f.add_axes([0.52, 0.1, 0.44, 0.7])]; w = writer("astar_vs_dijkstra.webm"); cols = [np.array([0.99, 0.82, 0.55]), np.array([0.62, 0.78, 0.97])]
    def img(order, pth, k, col, showp):
        im = np.ones((M, M, 3)); im[wall] = [0.54, 0.58, 0.64]
        for c in order[:k]: im[c] = col
        if showp:
            for c in pth: im[c] = [0.12, 0.62, 0.33]
        im[S0] = [0.12, 0.62, 0.33]; im[G0] = [0.85, 0.19, 0.19]; return im
    for fi in range(0, 130):
        k = fi * per
        for ax, o, pth, col, nm in zip(axs, (oD, oA), (pD, pA), cols, ("Dijkstra", "A* (Manhattan heuristic)")):
            kk = min(k, len(o)); ax.clear(); st(ax); ax.imshow(img(o, pth, kk, col, kk >= len(o) and fi > 105).transpose(1, 0, 2), origin="lower"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{nm}: expanded {kk} cells", color=FG, fontsize=17)
        grab(f, w)
    foot(f, f"Concept animation, plotted on the CPU. Green start, red goal, path {len(pD) - 1} steps in both; A* expanded {len(oA)} cells, Dijkstra {len(oD)} on this one grid.")
    done(f, w)
# 5 backprop
if want("backprop"):
    x = np.array([0.5, -1.0]); W1 = np.array([[0.8, -0.4], [0.3, 0.9]]); W2 = np.array([0.7, -0.6]); t_ = 1.0
    z = W1 @ x; h = np.tanh(z); yv = W2 @ h; L = 0.5 * (yv - t_) ** 2
    dy = yv - t_; dW2 = dy * h; dh = dy * W2; dz = dh * (1 - h ** 2); dW1 = np.outer(dz, x)
    P = {"x1": (0, 1.1), "x2": (0, -1.1), "h1": (2.9, 1.1), "h2": (2.9, -1.1), "y": (5.4, 0)}
    E1 = [("x1", "h1", W1[0, 0], dW1[0, 0], 0.5), ("x2", "h1", W1[0, 1], dW1[0, 1], 0.3), ("x1", "h2", W1[1, 0], dW1[1, 0], 0.7), ("x2", "h2", W1[1, 1], dW1[1, 1], 0.5), ("h1", "y", W2[0], dW2[0], 0.5), ("h2", "y", W2[1], dW2[1], 0.5)]
    vals = {"x1": x[0], "x2": x[1], "h1": h[0], "h2": h[1], "y": yv}; grads = {"h1": dz[0], "h2": dz[1], "y": dy}
    f = new("Backpropagation in a tiny 2-layer network"); ax = f.add_axes([0.03, 0.12, 0.94, 0.7]); w = writer("backprop.webm"); info = f.text(0.5, 0.875, "", color=ACC2, fontsize=18, ha="center", weight="bold")
    msgs = ["inputs x1, x2 (target t = 1.0)", "forward: hidden = tanh(w . x)", "forward: output y = w . hidden", f"loss = 1/2 (y - t)^2 = {L:.3f}", f"backward: dL/dy = y - t = {dy:.3f}", "backward: dL/dw for the output weights = dL/dy * hidden", "backward: through tanh, then dL/dw for the first layer"]
    def frame(stage, pulse):
        ax.clear(); ax.axis("off"); ax.set_xlim(-0.9, 6.9); ax.set_ylim(-2.3, 2.1); info.set_text(f"{stage + 1}/7  " + msgs[stage])
        for i, (a_, b_, wv, gw, tpos) in enumerate(E1):
            (xa, ya), (xb, yb) = P[a_], P[b_]; layer = 0 if i < 4 else 1; act = (stage in (1,) and layer == 0) or (stage == 2 and layer == 1); bk = (stage == 5 and layer == 1) or (stage == 6 and layer == 0)
            ax.plot([xa, xb], [ya, yb], c=ACC if act else (RED if bk else GRID), lw=3.5 if (act or bk) else 2, zorder=1)
            if act or bk:
                q = pulse if act else 1 - pulse; ax.scatter(xa + (xb - xa) * q, ya + (yb - ya) * q, c=ACC if act else RED, s=90, zorder=3)
            xm, ym = xa + (xb - xa) * tpos, ya + (yb - ya) * tpos; lab = f"w={wv:.2f}" + (f"\ndL/dw={gw:.3f}" if (stage >= 5 and layer == 1) or (stage >= 6) else "")
            ax.text(xm, ym, lab, color=FG, fontsize=11, ha="center", va="center", bbox=dict(fc=BG, ec="none", pad=1.5), zorder=2)
        sh = {"x1": 0, "x2": 0, "h1": 1, "h2": 1, "y": 2}
        for nme, (px, py) in P.items():
            show = sh[nme] == 0 or stage >= sh[nme] + (0 if sh[nme] == 1 else 1) - (0 if sh[nme] == 1 else 0); show = (sh[nme] == 0) or (sh[nme] == 1 and stage >= 1) or (sh[nme] == 2 and stage >= 2)
            ax.add_patch(plt.Circle((px, py), 0.42, fc="#dbe8fb" if show else BG, ec=ACC if show else GRID, lw=3, zorder=4))
            ax.text(px, py + 0.62, nme if nme != "y" else "y (out)", color=MUTE, fontsize=12, ha="center", zorder=5)
            if show: ax.text(px, py, f"{vals[nme]:.3f}", color=FG, fontsize=14, ha="center", va="center", weight="bold", zorder=5)
            gshow = nme in grads and ((nme == "y" and stage >= 4) or (nme != "y" and stage >= 6))
            if gshow: ax.text(px, py - 0.72, f"dL/dz = {grads[nme]:.3f}" if nme != "y" else f"dL/dy = {grads[nme]:.3f}", color=RED, fontsize=13, ha="center", weight="bold", zorder=5)
        if stage >= 3: ax.text(6.4, 0, f"loss\n{L:.3f}", color=RED, fontsize=17, ha="center", va="center", weight="bold")
        grab(f, w)
    for stage in range(7):
        for j in range(22): frame(stage, (j % 22) / 21)
    foot(f, "Concept animation, plotted on the CPU. Blue: forward values, red: gradients, with made-up weights.")
    done(f, w)
# 6 TF tree
if want("tftree"):
    chain = ["map", "odom", "base_link", "arm_link1", "arm_link2", "camera"]; T = 140
    f = new("A TF tree: chaining transforms from map to camera"); tx_ = f.add_axes([0.02, 0.1, 0.24, 0.76]); ax = f.add_axes([0.3, 0.12, 0.68, 0.72]); w = writer("tf_tree.webm"); eq = f.text(0.64, 0.875, "", color=ACC2, fontsize=15, ha="center", weight="bold")
    R = lambda a_: np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]])
    for k in range(T):
        s = k / T; mo_a = 0.05 + 0.03 * np.sin(2 * np.pi * s); mo_p = np.array([0.4 + 0.15 * s, -0.3 + 0.1 * np.sin(2 * np.pi * s)])
        ob_p = np.array([2.0 + 4.8 * s, 0.9 + 0.7 * np.sin(2 * np.pi * s)]); ob_a = 0.5 * np.cos(2 * np.pi * s)
        a1 = 0.9 + 0.5 * np.sin(4 * np.pi * s); a2 = -0.4 + 0.8 * np.sin(6 * np.pi * s + 1)
        frames = {"map": (np.zeros(2), 0.0)}; frames["odom"] = (mo_p, mo_a); p_b = mo_p + R(mo_a) @ ob_p; th_b = mo_a + ob_a; frames["base_link"] = (p_b, th_b)
        p1 = p_b + R(th_b) @ np.array([0.6, 0.0]); th1 = th_b + a1; frames["arm_link1"] = (p1, th1); p2 = p1 + R(th1) @ np.array([1.3, 0.0]); th2 = th1 + a2; frames["arm_link2"] = (p2, th2); pc = p2 + R(th2) @ np.array([1.0, 0.0]); frames["camera"] = (pc, th2)
        hi = 1 + (k // 12) % 7 if k < T - 24 else 6; hi = min(hi, 5)
        ax.clear(); st(ax); ax.set_xlim(-0.8, 9.2); ax.set_ylim(-1.0, 5.2); ax.set_aspect("equal"); ax.grid(c=GRID); ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(plt.Polygon([p_b + R(th_b) @ q for q in ([-0.5, -0.4], [0.5, -0.4], [0.5, 0.4], [-0.5, 0.4])], fc="#dbe8fb", ec=ACC, lw=2.5, zorder=2))
        for i in range(len(chain) - 1):
            a_, b_ = chain[i], chain[i + 1]; on = i < hi; ax.plot([frames[a_][0][0], frames[b_][0][0]], [frames[a_][0][1], frames[b_][0][1]], c=ACC2 if on else GRID, lw=5 if on else 2, ls="-" if a_ not in ("map", "odom") else "--", zorder=3)
        for nme, (p_, a_) in frames.items():
            for ang, c in ((0, RED), (np.pi / 2, GREEN)): d = R(a_) @ np.array([np.cos(ang), np.sin(ang)]) * 0.5; ax.plot([p_[0], p_[0] + d[0]], [p_[1], p_[1] + d[1]], c=c, lw=3, zorder=4)
            off = {"map": (-0.15, -0.6), "odom": (0.15, 0.25), "base_link": (-0.6, -0.8), "arm_link1": (0.3, -0.2), "arm_link2": (-1.45, 0.1), "camera": (0.15, 0.3)}[nme]; ax.text(p_[0] + off[0], p_[1] + off[1], nme, color=FG, fontsize=12, weight="bold", zorder=5)
        fa = pc + R(th2) @ np.array([0.9, 0.0]); ax.plot([pc[0], fa[0]], [pc[1], fa[1]], c=ACC, lw=1.5, ls=":")
        tx_.clear(); tx_.axis("off"); tx_.set_xlim(0, 1); tx_.set_ylim(-0.6, len(chain) - 0.4)
        for i, n_ in enumerate(chain):
            y_ = len(chain) - 1 - i; on = i <= hi; tx_.add_patch(plt.Rectangle((0.14, y_ - 0.3), 0.72, 0.6, fc="#fdebd0" if on else BG, ec=ACC2 if on else GRID, lw=2.5)); tx_.text(0.5, y_, n_, color=FG, fontsize=14, ha="center", va="center", weight="bold")
            if i: tx_.annotate("", xy=(0.5, y_ + 0.3), xytext=(0.5, y_ + 0.7), arrowprops=dict(arrowstyle="-|>", color=ACC2 if i <= hi else GRID, lw=2.5))
        eq.set_text("map -> " + " -> ".join(chain[1:hi + 1]) if hi else ""); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. Made-up poses; each highlighted link is one transform in the chain.")
    done(f, w)
# 7 ROS 2 QoS
if want("qos"):
    f = new("ROS 2 QoS: best effort, reliable, transient local"); ax = f.add_axes([0.02, 0.08, 0.96, 0.78]); w = writer("ros2_qos.webm"); lanes = [(7.4, "best_effort: lost messages stay lost"), (4.4, "reliable: lost messages are sent again"), (1.4, "transient_local: a late subscriber gets the last message")]
    XP, XS = 1.3, 8.7; TR = 1.4; msgs = []
    for i in range(7):
        ts = 0.05 + i * 0.85; drop = i in (2, 4); msgs.append((0, i + 1, ts, drop, False)); msgs.append((1, i + 1, ts, drop, False))
        if drop: msgs.append((1, i + 1, ts + 0.5 + TR, False, True))
    pub3 = [(i + 1, 0.05 + i * 0.85) for i in range(4)] + [(5, 5.2), (6, 6.05)]; tj = 4.4; lastn = 4
    msgs.append((2, lastn, tj, False, True)); msgs += [(2, 5, 5.2, False, False), (2, 6, 6.05, False, False)]
    for fi in range(172):
        t = fi * 0.05; ax.clear(); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.1, 9.1)
        got = {0: [], 1: [], 2: []}
        for li, (ln, y0) in enumerate(lanes):
            ax.text(0.2, ln + 1.25, y0, color=FG, fontsize=15, weight="bold")
            ax.add_patch(plt.Rectangle((XP - .55, ln - .5), 1.1, 1, fc="#dbe8fb", ec=ACC, lw=2.5)); ax.text(XP, ln, "publisher", ha="center", va="center", color=FG, fontsize=12)
            joined = li != 2 or t >= tj; ax.add_patch(plt.Rectangle((XS - .6, ln - .5), 1.2, 1, fc="#e0f3e8" if joined else BG, ec=GREEN if joined else GRID, lw=2.5, ls="-" if joined else ":")); ax.text(XS, ln, "subscriber" if joined else "(not started)", ha="center", va="center", color=FG if joined else MUTE, fontsize=12)
            ax.plot([XP + .6, XS - .65], [ln, ln], c=GRID, lw=2, ls="--", zorder=0)
        for (li, num, ts, drop, retr) in msgs:
            ln = lanes[li][0]; XA, XB = XP + .7, XS - .75
            if li == 2 and not retr and num <= 4: continue
            if t < ts: continue
            q = (t - ts) / TR; xm = lambda qq: XA + (XB - XA) * qq; col = ORANGE if retr else ACC
            if drop:
                if q < 0.5: ax.add_patch(plt.Rectangle((xm(q) - .22, ln - .22), .44, .44, fc=col, ec=FG, zorder=5)); ax.text(xm(q), ln, str(num), color="white", ha="center", va="center", fontsize=11, weight="bold", zorder=6)
                elif q < 1.0: ax.text(xm(0.5), ln, "X", color=RED, fontsize=26, ha="center", va="center", weight="bold", zorder=6); ax.text(xm(0.5), ln - .65, f"#{num} lost", color=RED, fontsize=11, ha="center")
                else: ax.text(xm(0.5), ln, "X", color=RED, fontsize=26, ha="center", va="center", weight="bold", zorder=6)
            elif q < 1.0: ax.add_patch(plt.Rectangle((xm(q) - .22, ln - .22), .44, .44, fc=col, ec=FG, zorder=5)); ax.text(xm(q), ln, str(num), color="white", ha="center", va="center", fontsize=11, weight="bold", zorder=6)
            else: got[li].append(num)
        for li, (ln, _) in enumerate(lanes):
            ax.text(XS, ln - 0.85, "got: " + " ".join(str(n_) for n_ in sorted(got[li])), color=GREEN, fontsize=13, ha="center", weight="bold")
        nst = max([n for n, tt in pub3 if tt <= t] or [0]); ax.text(XP, 1.4 - 0.85, f"stored: #{nst}" if nst else "", color=MUTE, fontsize=13, ha="center", weight="bold")
        ax.text(5, 0.1, "orange = sent again by the reliable policy" if t > 3 else "", color=ORANGE, fontsize=13, ha="center"); grab(f, w)
    foot(f, "Concept animation, plotted on the CPU. A scripted link with two fixed drops; real QoS has more settings (depth, deadlines).")
    done(f, w)
