"""Three Jetbots cross a cluttered room at the same time, each on its own A* path to its own goal, and slow down to let a neighbour pass (idea from the rosnav multi-robot fleet). Scripted planner, not Nav2. 1920x1080, chase camera.
python jetbot_fleet_nav.py [--out DIR]"""
import argparse, os, subprocess, time, heapq
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=3); p.add_argument("--max-steps", type=int, default=16000)
p.add_argument("--yield-rule", choices=["on", "off"], default="on", help="off: robots ignore each other (jam/collision baseline)")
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
starts = [(-3.2, -3.2), (3.2, -3.2), (-3.2, 3.2)]; cols = [(0.9, 0.2, 0.2), (0.2, 0.5, 0.9), (0.9, 0.7, 0.1)]
bots = [world.scene.add(WheeledRobot(prim_path=f"/World/Jetbot{i}", name=f"jetbot{i}", wheel_dof_names=["left_wheel_joint", "right_wheel_joint"], create_robot=True,
                                     usd_path=root + "/Isaac/Robots/Jetbot/jetbot.usd", position=np.array([*st, 0.03]))) for i, st in enumerate(starts)]
# room 8x8 m, walls + clutter (x, y, w, d)
obst = [(0, 4.05, 8.2, .1), (0, -4.05, 8.2, .1), (4.05, 0, .1, 8.2), (-4.05, 0, .1, 8.2), (-1.5, -1.2, 0.5, 2.6), (1.4, 1.0, 2.6, 0.5), (1.8, -2.3, 0.9, 0.9), (-2.6, 2.4, 1.6, 0.5), (0.2, -3.0, 0.5, 0.9)]
for i, (x, y, w, d) in enumerate(obst):
    world.scene.add(FixedCuboid(prim_path=f"/World/obs{i}", name=f"obs{i}", position=np.array([x, y, 0.15]), scale=np.array([w, d, 0.3]), color=np.array([0.55, 0.5, 0.45] if i < 4 else [0.25, 0.35, 0.6])))
goals = [(3.2, 3.2), (-3.2, 3.2), (3.2, -3.2)]  # one goal per robot (each crosses the room)
for i, g in enumerate(goals):
    world.scene.add(VisualCuboid(prim_path=f"/World/goal{i}", name=f"goal{i}", position=np.array([*g, 0.005]), scale=np.array([0.4, 0.4, 0.01]), color=np.array(cols[i])))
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
cam.set_focal_length(1.6) if hasattr(cam, "set_focal_length") else None
cam.initialize(); cam.set_clipping_range(0.02, 1000.0); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "nav_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
drawn = []
def draw(path, gi):
    for i, q in enumerate(path[::4]):
        world.scene.add(VisualCuboid(prim_path=f"/World/path{gi}_{i}", name=f"path{gi}_{i}", position=np.array([*q, 0.004]), scale=np.array([0.05, 0.05, 0.008]), color=np.array([1.0, 0.85, 0.1])))
paths = []
for i, b_ in enumerate(bots):
    p0, _ = b_.get_world_pose(); paths.append(astar(p0[:2], goals[i])); draw(paths[i], i)
wi = [0, 0, 0]; ctrls = [DifferentialController(name=f"dc{i}", wheel_radius=0.03, wheel_base=0.1125) for i in range(3)]
n = 0; wrote = 0; t0 = time.time(); reached = set()
while app.is_running() and len(reached) < 3 and n < args.max_steps:
    world.step(render=True)
    if not world.is_playing(): continue
    poses = [b_.get_world_pose() for b_ in bots]; P = [q[0][:2] for q in poses]
    for i, b_ in enumerate(bots):
        if i in reached: b_.apply_wheel_actions(ctrls[i].forward(command=[0.0, 0.0])); continue
        pos = poses[i][0]; yaw = quat_to_euler_angles(poses[i][1])[2]; path = paths[i]
        while wi[i] < len(path) - 1 and np.linalg.norm(path[wi[i]] - pos[:2]) < 0.25: wi[i] += 1
        dx, dy = path[min(wi[i], len(path) - 1)] - pos[:2]
        err = (np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi
        fwd = 0.30 * max(0.0, np.cos(err)) ** 2 if abs(err) < 1.2 else 0.0
        for j in range(3):  # yield: lower index has priority, so higher index slows near a neighbour ahead of it
            if args.yield_rule == "on" and j != i and i > j and j not in reached and np.linalg.norm(P[j] - P[i]) < 0.7: fwd *= 0.25
        b_.apply_wheel_actions(ctrls[i].forward(command=[fwd, np.clip(2.5 * err, -2.0, 2.0)]))
        if np.linalg.norm(np.array(goals[i]) - pos[:2]) < 0.3: reached.add(i); print(f"robot {i} reached goal at step {n}", flush=True)
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    n += 1
print("RESULTS robots at goal", sorted(reached), "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every); os.makedirs(args.out, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", os.path.join(args.out, f"jetbot_fleet_{args.yield_rule}_1080p.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, f"jetbot_fleet_{args.yield_rule}_hd.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("NAV_DONE", flush=True); app.close()
