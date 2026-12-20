"""A fleet of different mobile robots (Jackal, Dingo, Create 3, TurtleBot3 and a Jetbot) cross an open floor with box obstacles, each on its own A* path to its own goal,
slowing down to let a neighbour pass. Robots are moved along the paths (poses set directly, the wheels do not turn), scripted planner, not Nav2.
Run with the Isaac Sim python:  HERO_LOOK=warehouse python fleet_mixed.py --out ~/isaac_demos/fleet_mixed"""
import argparse, os, subprocess, heapq
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=2); p.add_argument("--max-steps", type=int, default=3000)
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
import omni.usd
from pxr import Usd, UsdGeom, Gf
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
import hero_look
from nv_assets import resolve
from framing import hide_lidar
from camera_rig import look_at
import robot_lists as rl
rl.ROBOTS["jetbot"] = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd"
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset(); stage = omni.usd.get_context().get_stage()
FLEET = [("jackal", (-3.6, -3.4), (0.0, 3.8)), ("dingo", (4.0, 0.0), (3.6, -3.4)), ("create3", (3.6, -3.4), (-3.6, 3.4)), ("turtlebot3", (0.0, 3.8), (4.0, 0.0)), ("limo", (0.0, -3.8), (3.6, 3.4))]  # start and goal pairs chosen on the CPU so no two paths come closer than 1.3 m
cols = [(0.9, 0.2, 0.2), (0.2, 0.5, 0.9), (0.9, 0.7, 0.1), (0.2, 0.8, 0.4), (0.8, 0.3, 0.8)]
obst = [(-1.6, -0.8, 0.8, 2.4), (1.6, 0.8, 0.8, 2.4), (0.0, 0.0, 1.2, 0.6), (-2.6, 2.2, 1.6, 0.6), (2.6, -2.2, 1.6, 0.6)]
for i, (x, y, w, d) in enumerate(obst): world.scene.add(FixedCuboid(prim_path=f"/World/obs{i}", name=f"obs{i}", position=np.array([x, y, 0.2]), scale=np.array([w, d, 0.4]), color=np.array([0.25, 0.35, 0.6])))
for i, (_, _, g) in enumerate(FLEET): world.scene.add(VisualCuboid(prim_path=f"/World/goal{i}", name=f"goal{i}", position=np.array([*g, 0.005]), scale=np.array([0.5, 0.5, 0.01]), color=np.array(cols[i])))
def bounds(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
bots = []
for i, (name, st, g) in enumerate(FLEET):
    path = f"/World/bot{i}"; add_reference_to_stage(usd_path=resolve(rl.ROBOTS[name]), prim_path=path)
    for _ in range(400):
        app.update(); lo, hi = bounds(path)
        if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path)); xf.ClearXformOpOrder(); tr = xf.AddTranslateOp(); rz = xf.AddRotateZOp()
    off = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]); bots.append(dict(tr=tr, rz=rz, z=-lo[2] + 0.01, off=off, size=hi - lo, name=name))
hide_lidar(stage)
R = 0.1; N = 90; ox = -4.5; grid = np.zeros((N, N), bool)
for (x, y, w, d) in obst:
    for i in range(N):
        for j in range(N):
            gx, gy = ox + (i + .5) * R, ox + (j + .5) * R
            if abs(gx - x) < w / 2 + 0.55 and abs(gy - y) < d / 2 + 0.55: grid[i, j] = True
cell = lambda q: (min(N - 1, max(0, int((q[0] - ox) / R))), min(N - 1, max(0, int((q[1] - ox) / R))))
def astar(a, b):
    s, g = cell(a), cell(b); pq = [(0, s)]; came = {s: None}; cost = {s: 0}
    while pq:
        _, u = heapq.heappop(pq)
        if u == g: break
        for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < N and 0 <= v[1] < N) or grid[v]: continue
            c = cost[u] + (1.414 if di and dj else 1)
            if v not in cost or c < cost[v]: cost[v] = c; came[v] = u; heapq.heappush(pq, (c + np.hypot(g[0] - v[0], g[1] - v[1]), v))
    out = []; u = g
    while u is not None: out.append(np.array([ox + (u[0] + .5) * R, ox + (u[1] + .5) * R])); u = came.get(u)
    return out[::-1]
paths = [astar(np.array(st), np.array(g)) for (_, st, g) in FLEET]
for gi, pa in enumerate(paths):
    for k, q in enumerate(pa[::4]): world.scene.add(VisualCuboid(prim_path=f"/World/path{gi}_{k}", name=f"path{gi}_{k}", position=np.array([*q, 0.004]), scale=np.array([0.06, 0.06, 0.008]), color=np.array(cols[gi])))
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.05, 1000.0)
cam.set_focal_length(cam.get_horizontal_aperture() / 2 / np.tan(np.radians(62) / 2))
eye = np.array([0.0, -5.6, 6.0]); pitch, yw = look_at(eye, np.array([0.0, 0.0, 0.0]))
cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True)); [app.update() for _ in range(20)]
fdir = os.path.join(args.out, "frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
minrr, minrb = 9.0, 9.0
pos = [np.array(st, float) for (_, st, _) in FLEET]; yaw = [0.0] * 5; wi = [0] * 5; done = set(); speed = [0.06] * 5; wrote = 0
for n in range(args.max_steps):
    if len(done) == 5: break
    for i in range(5):
        if i in done: continue
        pa = paths[i]
        while wi[i] < len(pa) - 1 and np.linalg.norm(pa[wi[i]] - pos[i]) < 0.2: wi[i] += 1
        d = pa[min(wi[i], len(pa) - 1)] - pos[i]; tgt = np.degrees(np.arctan2(d[1], d[0])); dy_ = (tgt - yaw[i] + 180) % 360 - 180; yaw[i] += np.clip(dy_, -6, 6)
        s = speed[i] * (1.0 if abs(dy_) < 40 else 0.2)
        for j in range(i):  # lower index has priority
            if j not in done and np.linalg.norm(pos[j] - pos[i]) < 1.1: s = 0.0
        pos[i] = pos[i] + s * np.array([np.cos(np.radians(yaw[i])), np.sin(np.radians(yaw[i]))])
        if np.linalg.norm(pos[i] - np.array(FLEET[i][2])) < 0.3: done.add(i); print("robot", i, FLEET[i][0], "at goal, step", n, flush=True)
        b = bots[i]; b["tr"].Set(Gf.Vec3d(pos[i][0] - b["off"][0], pos[i][1] - b["off"][1], b["z"])); b["rz"].Set(float(yaw[i]))
    for a_ in range(5):
        for b_ in range(a_):
            minrr = min(minrr, float(np.linalg.norm(pos[a_] - pos[b_])))
        for (x, y, w, d) in obst:
            minrb = min(minrb, float(np.hypot(max(abs(pos[a_][0] - x) - w / 2, 0), max(abs(pos[a_][1] - y) - d / 2, 0))))
    app.update()
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
print("CLEARANCE min robot-robot centre distance", round(minrr, 2), "m, min robot centre to block edge", round(minrb, 2), "m", flush=True)
print("RESULTS at goal", sorted(done), "of 5, steps", n, "frames", wrote, flush=True)
os.makedirs(args.out, exist_ok=True)
fl = sorted(os.listdir(fdir)); K = 12
if len(fl) > 3 * K:
    for k in range(K):
        a_ = (k + 1) / K; im0 = Image.open(os.path.join(fdir, fl[len(fl) - K + k])).convert("RGB"); im1 = Image.open(os.path.join(fdir, fl[k])).convert("RGB"); Image.blend(im0, im1, a_).save(os.path.join(fdir, fl[len(fl) - K + k]))
    for f_ in fl[:K]: os.remove(os.path.join(fdir, f_))
    fl = sorted(os.listdir(fdir))
    for q, f_ in enumerate(fl): os.rename(os.path.join(fdir, f_), os.path.join(fdir, f"g_{q:05d}.png"))
    for f_ in os.listdir(fdir):
        if f_.startswith("g_"): os.rename(os.path.join(fdir, f_), os.path.join(fdir, "f_" + f_[2:]))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libvpx-vp9", "-b:v", "1500k", "-pix_fmt", "yuv420p", os.path.join(args.out, "fleet_mixed_topdown.webm")])
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", os.path.join(args.out, "fleet_mixed_topdown.gif")])
print("FLEET_DONE", flush=True); app.close()
