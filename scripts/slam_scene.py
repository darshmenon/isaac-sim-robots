"""SLAM-style view: a Jetbot drives round a cluttered room while a simulated 2D lidar (ray casts against the room boxes) sweeps, the hit points stay on the floor and an occupancy map builds up in a corner inset.
Scripted planner, lidar is numpy ray casting, not a sensor plugin and not a SLAM package. 1920x1080, wide fixed camera.
python slam_scene.py [--out DIR]"""
import argparse, os, subprocess, time, heapq
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=3); p.add_argument("--max-steps", type=int, default=16000)
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles
from isaacsim.core.utils.nucleus import get_assets_root_path
from isaacsim.robot.wheeled_robots.robots import WheeledRobot
from isaacsim.robot.wheeled_robots.controllers.differential_controller import DifferentialController
from isaacsim.sensors.camera import Camera

import hero_look
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
root = get_assets_root_path()
bot = world.scene.add(WheeledRobot(prim_path="/World/Jetbot", name="jetbot", wheel_dof_names=["left_wheel_joint", "right_wheel_joint"], create_robot=True,
                                   usd_path=root + "/Isaac/Robots/Jetbot/jetbot.usd", position=np.array([-3.2, -3.2, 0.03])))
# room 8x8 m, walls + clutter (x, y, w, d)
obst = [(0, 4.05, 8.2, .1), (0, -4.05, 8.2, .1), (4.05, 0, .1, 8.2), (-4.05, 0, .1, 8.2), (-1.5, -1.2, 0.5, 2.6), (1.4, 1.0, 2.6, 0.5), (1.8, -2.3, 0.9, 0.9), (-2.6, 2.4, 1.6, 0.5), (0.2, -3.0, 0.5, 0.9)]
for i, (x, y, w, d) in enumerate(obst):
    world.scene.add(FixedCuboid(prim_path=f"/World/obs{i}", name=f"obs{i}", position=np.array([x, y, 0.15]), scale=np.array([w, d, 0.3]), color=np.array([0.55, 0.5, 0.45] if i < 4 else [0.25, 0.35, 0.6])))
goals = [(3.2, -3.2), (3.2, 3.2), (-3.2, 3.2)]
for i, g in enumerate(goals):
    world.scene.add(VisualCuboid(prim_path=f"/World/goal{i}", name=f"goal{i}", position=np.array([*g, 0.005]), scale=np.array([0.4, 0.4, 0.01]), color=np.array([0.1, 0.8, 0.2])))
world.reset()
# A* on a 0.1 m grid, obstacles inflated by 0.25 m
R = 0.1; N = 82; ox = -4.1
grid = np.zeros((N, N), bool)
for (x, y, w, d) in obst:
    for i in range(N):
        for j in range(N):
            gx, gy = ox + (i + .5) * R, ox + (j + .5) * R
            if abs(gx - x) < w / 2 + 0.25 and abs(gy - y) < d / 2 + 0.25: grid[i, j] = True
cell = lambda q: (int((q[0] - ox) / R), int((q[1] - ox) / R))
def astar(a, b):
    s, g = cell(a), cell(b); pq = [(0, s)]; came = {s: None}; cost = {s: 0}
    while pq:
        _, u = heapq.heappop(pq)
        if u == g: break
        for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < N and 0 <= v[1] < N) or grid[v]: continue
            c = cost[u] + (1.414 if di and dj else 1)
            if v not in cost or c < cost[v]:
                cost[v] = c; came[v] = u; heapq.heappush(pq, (c + np.hypot(g[0] - v[0], g[1] - v[1]), v))
    path = []; u = g
    while u is not None: path.append(np.array([ox + (u[0] + .5) * R, ox + (u[1] + .5) * R])); u = came.get(u)
    return path[::-1]
ctrl = DifferentialController(name="dc", wheel_radius=0.03, wheel_base=0.1125)
cam = Camera(prim_path="/World/CineCam", resolution=(W, H), position=np.array([0.0, -9.5, 8.5]), orientation=euler_angles_to_quat(np.array([0.0, 42, 90]), degrees=True))
cam.initialize(); cam.set_clipping_range(0.02, 1000.0); cam.set_focal_length(cam.get_horizontal_aperture() / 2 / np.tan(np.radians(70) / 2))
cam.set_focal_length(1.6) if hasattr(cam, "set_focal_length") else None
cam.initialize(); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "nav_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
drawn = []
NR = 36; RMAX = 3.5
rays = [VisualCuboid(prim_path=f"/World/ray{i}", name=f"ray{i}", position=np.array([0, 0, 0.12]), scale=np.array([0.01, 0.01, 0.01]), color=np.array([1.0, 0.15, 0.1])) for i in range(NR)]
occ = np.full((N, N), 0.5); seen = set(); hit_n = 0
def cast(o, ang):
    d = np.array([np.cos(ang), np.sin(ang)]); best = RMAX
    for (x, y, w, h) in obst:
        lo = np.array([x - w / 2, y - h / 2]) - o; hi = np.array([x + w / 2, y + h / 2]) - o; t0, t1 = -1e9, 1e9
        for k in range(2):
            if abs(d[k]) < 1e-9:
                if lo[k] > 0 or hi[k] < 0: t0, t1 = 1, 0
            else:
                a, b = lo[k] / d[k], hi[k] / d[k]; t0 = max(t0, min(a, b)); t1 = min(t1, max(a, b))
        if t0 <= t1 and t1 > 0: best = min(best, max(t0, 0.0))
    return best
def lidar(pos, yaw):
    global hit_n
    o = np.array(pos[:2])
    for i in range(NR):
        a = yaw + 2 * np.pi * i / NR; r = cast(o, a); e = o + r * np.array([np.cos(a), np.sin(a)])
        m = (o + e) / 2
        rays[i].set_world_pose(position=np.array([m[0], m[1], 0.12]), orientation=euler_angles_to_quat(np.array([0, 0, a]), degrees=False)); rays[i].set_local_scale(np.array([max(r, 0.01), 0.012, 0.012]))
        for t in np.arange(0, r, R):
            c = cell(o + t * np.array([np.cos(a), np.sin(a)]))
            if 0 <= c[0] < N and 0 <= c[1] < N and occ[c] > 0.5 - 1e-9 and occ[c] != 0.0: occ[c] = 0.0 if occ[c] == 0.5 else occ[c]
        if r < RMAX - 1e-3:
            c = cell(e)
            if 0 <= c[0] < N and 0 <= c[1] < N:
                occ[c] = 1.0
                if c not in seen:
                    seen.add(c); world.scene.add(VisualCuboid(prim_path=f"/World/hit{hit_n}", name=f"hit{hit_n}", position=np.array([e[0], e[1], 0.32]), scale=np.array([0.07, 0.07, 0.02]), color=np.array([1.0, 0.8, 0.0]))); hit_n += 1
def inset():
    im = np.zeros((N, N, 3), np.uint8); im[occ == 0.5] = (40, 40, 46); im[occ == 0.0] = (225, 228, 232); im[occ == 1.0] = (15, 15, 18)
    return Image.fromarray(np.transpose(im, (1, 0, 2))[::-1]).resize((330, 330), Image.NEAREST)
def draw(path, gi):
    for i, q in enumerate(path[::4]):
        world.scene.add(VisualCuboid(prim_path=f"/World/path{gi}_{i}", name=f"path{gi}_{i}", position=np.array([*q, 0.004]), scale=np.array([0.05, 0.05, 0.008]), color=np.array([1.0, 0.85, 0.1])))
pos0, _ = bot.get_world_pose(); path = astar(pos0[:2], goals[0]); gi = 0; wi = 0; draw(path, 0)
n = 0; wrote = 0; t0 = time.time(); reached = []
while app.is_running() and gi < len(goals) and n < args.max_steps:
    world.step(render=True)
    if not world.is_playing(): continue
    pos, quat = bot.get_world_pose(); yaw = quat_to_euler_angles(quat)[2]
    while wi < len(path) - 1 and np.linalg.norm(path[wi] - pos[:2]) < 0.25: wi += 1
    tgt = path[min(wi, len(path) - 1)]; dx, dy = tgt - pos[:2]
    err = (np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi
    fwd = 0.30 * max(0.0, np.cos(err)) ** 2 if abs(err) < 1.2 else 0.0
    bot.apply_wheel_actions(ctrl.forward(command=[fwd, np.clip(2.5 * err, -2.0, 2.0)]))
    if np.linalg.norm(np.array(goals[gi]) - pos[:2]) < 0.3:
        reached.append(gi); print(f"goal {gi} reached at step {n}", flush=True); gi += 1; wi = 0
        if gi < len(goals): path = astar(pos[:2], goals[gi]); draw(path, gi)
    if False:  # close camera that keeps the Jetbot in view; set JETBOT_FIXED_CAM=1 for the wide fixed view
        import camera_rig
        _eye = (pos[0], pos[1] - 2.6, 2.0); _p, _y = camera_rig.look_at(_eye, (pos[0], pos[1] + 0.4, 0.1))
        if os.environ.get("JETBOT_TOP"):  # high view straight above the robot so no wall hides it and the planned path dots are visible
            _eye = (pos[0] + 0.01, pos[1] - 0.6, 3.2); _p, _y = camera_rig.look_at(_eye, (pos[0], pos[1] + 0.5, 0.0))
        cam.set_world_pose(position=np.array(_eye), orientation=euler_angles_to_quat(np.array([0.0, _p, _y]), degrees=True))
    if n % 2 == 0: lidar(pos, yaw)
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            _im = Image.fromarray(rgb[..., :3]); _ins = inset(); _im.paste(_ins, (40, H - 370)); _im.save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    n += 1
print("RESULTS goals reached", reached, "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every); os.makedirs(args.out, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", os.path.join(args.out, "slam_scene_1080p.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, "slam_scene_hd.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("NAV_DONE", flush=True); app.close()
