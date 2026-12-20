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
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset(); stage = omni.usd.get_context().get_stage()
FLEET = [("jackal", (-3.6, -3.0), (3.6, 3.0)), ("dingo", (3.6, -3.0), (-3.6, 3.0)), ("create3", (-3.6, 3.0), (3.6, -3.0)), ("turtlebot3", (3.6, 3.0), (-3.6, -3.0)), ("limo", (0.0, -3.6), (0.0, 3.6))]
cols = [(0.9, 0.2, 0.2), (0.2, 0.5, 0.9), (0.9, 0.7, 0.1), (0.2, 0.8, 0.4), (0.8, 0.3, 0.8)]
obst = [(-1.6, -0.8, 0.8, 2.4), (1.6, 0.8, 0.8, 2.4), (0.0, 0.0, 1.2, 0.6), (-2.6, 2.2, 1.6, 0.6), (2.6, -2.2, 1.6, 0.6)]
for i, (x, y, w, d) in enumerate(obst): world.scene.add(FixedCuboid(prim_path=f"/World/obs{i}", name=f"obs{i}", position=np.array([x, y, 0.2]), scale=np.array([w, d, 0.4]), color=np.array([0.78, 0.55, 0.32])))
for i, (_, _, g) in enumerate(FLEET): world.scene.add(VisualCuboid(prim_path=f"/World/goal{i}", name=f"goal{i}", position=np.array([*g, 0.005]), scale=np.array([0.5, 0.5, 0.01]), color=np.array(cols[i])))
def bounds(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
bots = []
for i, (name, st, g) in enumerate(FLEET):
    path = f"/World/bot{i}"; add_reference_to_stage(usd_path=resolve(rl.ROBOTS[name]), prim_path=path)
    for _ in range(400):
        app.update(); lo, hi = bounds(path)
        if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    if not (np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3) or np.max(hi - lo) > 1.6:  # asset missing, half loaded or an arm sticking out: use a plain Jackal instead
        print("fleet: swapping", name, "for jackal, size", np.round(hi - lo, 2), flush=True); stage.RemovePrim(path); name = "jackal"; add_reference_to_stage(usd_path=resolve(rl.ROBOTS[name]), prim_path=path)
        for _ in range(400):
            app.update(); lo, hi = bounds(path)
            if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    from pxr import UsdPhysics, PhysxSchema  # the robots are moved by hand every step: with physics left on, every link body writes its own world pose under the moved parent, so the parts fly off. Strip all physics from the robot and keep only the meshes.
    _prims = list(Usd.PrimRange(stage.GetPrimAtPath(path)))
    for _q in _prims:
        if _q.IsA(UsdPhysics.Joint): stage.RemovePrim(_q.GetPath()); continue
    for _q in [q for q in Usd.PrimRange(stage.GetPrimAtPath(path))]:
        for _api in (UsdPhysics.RigidBodyAPI, UsdPhysics.ArticulationRootAPI, UsdPhysics.MassAPI, UsdPhysics.CollisionAPI, PhysxSchema.PhysxRigidBodyAPI, PhysxSchema.PhysxArticulationAPI):
            if _q.HasAPI(_api): _q.RemoveAPI(_api)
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
cam.set_focal_length(cam.get_horizontal_aperture() / 2 / np.tan(np.radians(60) / 2))
eye = np.array([0.0, -6.4, 5.6]); pitch, yw = look_at(eye, np.array([0.0, 0.0, 0.0]))
cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True)); [app.update() for _ in range(20)]
fdir = os.path.join(args.out, "frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
pos = [np.array(st, float) for (_, st, _) in FLEET]; yaw = [0.0] * 5; wi = [0] * 5; done = set(); speed = [0.035, 0.035, 0.03, 0.025, 0.03]; wrote = 0
for n in range(args.max_steps):
    if len(done) == 5: break
    for i in range(5):
        if i in done: continue
        pa = paths[i]
        while wi[i] < len(pa) - 1 and np.linalg.norm(pa[wi[i]] - pos[i]) < 0.2: wi[i] += 1
        d = pa[min(wi[i], len(pa) - 1)] - pos[i]; tgt = np.degrees(np.arctan2(d[1], d[0])); dy_ = (tgt - yaw[i] + 180) % 360 - 180; yaw[i] += np.clip(dy_, -6, 6)
        s = speed[i] * (1.0 if abs(dy_) < 40 else 0.2)
        for j in range(i):  # lower index has priority
            if j not in done and np.linalg.norm(pos[j] - pos[i]) < 1.0: s *= 0.2
        pos[i] = pos[i] + s * np.array([np.cos(np.radians(yaw[i])), np.sin(np.radians(yaw[i]))])
        if np.linalg.norm(pos[i] - np.array(FLEET[i][2])) < 0.3: done.add(i); print("robot", i, FLEET[i][0], "at goal, step", n, flush=True)
        b = bots[i]; b["tr"].Set(Gf.Vec3d(pos[i][0] - b["off"][0], pos[i][1] - b["off"][1], b["z"])); b["rz"].Set(float(yaw[i]))
    _cm = os.environ.get("FLEET_CAM", "")
    if _cm:  # FLEET_CAM=orbit: slow orbit round the fleet centre (under 90 degrees); FLEET_CAM=follow:N: chase camera behind robot N; FLEET_CAM=close:N: low close-up beside robot N
        _live = [pos[k] for k in range(5) if k not in done] or [pos[0]]
        if _cm == "orbit":
            _a = np.radians(-100 + 80 * (lambda u: u * u * (3 - 2 * u))(min(n / 1500.0, 1.0))); _c = np.mean(_live, axis=0); _e = np.array([_c[0] + 7.0 * np.cos(_a), _c[1] + 7.0 * np.sin(_a), 4.2]); _t = np.array([_c[0], _c[1], 0.1])
        elif _cm == "top":  # straight down over the fleet centre, very slow zoom out
            _c = np.mean(_live, axis=0); _e = np.array([_c[0], _c[1] - 0.01, 8.0 + 2.0 * (lambda u: u * u * (3 - 2 * u))(min(n / 1500.0, 1.0))]); _t = np.array([_c[0], _c[1], 0.0])
        elif _cm == "drift":  # low wide shot drifting slowly sideways across the floor
            _u = (lambda u: u * u * (3 - 2 * u))(min(n / 1500.0, 1.0)); _e = np.array([-4.0 + 8.0 * _u, -6.5, 1.8]); _t = np.array([0.0, 0.0, 0.2])
        elif _cm.startswith("pull"):  # slow dolly back from a close view of one robot to a wide view
            _k = int(_cm.split(":")[1]) if ":" in _cm else 0; _p = pos[_k]; _u = (lambda u: u * u * (3 - 2 * u))(min(n / 1200.0, 1.0)); _d = 1.2 + 5.0 * _u; _e = np.array([_p[0] + _d * 0.7, _p[1] - _d, 0.6 + 2.6 * _u]); _t = np.array([_p[0], _p[1], 0.15])
        else:
            _k = int(_cm.split(":")[1]) if ":" in _cm else 0; _p = pos[_k]; _y = np.radians(yaw[_k]); _d = 2.2 if _cm.startswith("follow") else 1.3; _h = 1.4 if _cm.startswith("follow") else 0.7
            _e = np.array([_p[0] - _d * np.cos(_y) - 0.4 * np.sin(_y), _p[1] - _d * np.sin(_y) + 0.4 * np.cos(_y), _h]); _t = np.array([_p[0], _p[1], 0.15])
        _al = 0.06 if _cm.startswith(("follow", "close")) else 0.12  # low-pass the camera so it glides: no jumps from the robots' turning steps
        _SM = globals().setdefault("_SM", {}); _SM["e"] = _e if "e" not in _SM else (1 - _al) * _SM["e"] + _al * _e; _SM["t"] = _t if "t" not in _SM else (1 - _al) * _SM["t"] + _al * _t; _e, _t = _SM["e"], _SM["t"]
        _pi, _yw = look_at(_e, _t); cam.set_world_pose(position=_e, orientation=euler_angles_to_quat(np.array([0.0, _pi, _yw]), degrees=True))
    app.update()
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
print("RESULTS at goal", sorted(done), "of 5, steps", n, "frames", wrote, flush=True)
os.makedirs(args.out, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libvpx-vp9", "-b:v", "1500k", "-pix_fmt", "yuv420p", os.path.join(args.out, "fleet_mixed.webm")])
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", os.path.join(args.out, "fleet_mixed.gif")])
print("FLEET_DONE", flush=True); app.close()
