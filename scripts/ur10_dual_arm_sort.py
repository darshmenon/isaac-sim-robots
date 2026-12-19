"""Two UR10 arms work at the same time and sort four coloured cubes into bins between them (idea from the UR3 dual-arm coordination package).
Each arm owns two cubes; scripted pick-and-place, headless, 1920x1080. python ur10_dual_arm_sort.py [--out DIR]"""
import argparse, os, subprocess, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=3); p.add_argument("--max-steps", type=int, default=12000)
p.add_argument("--cam", default="0.0,-2.1,1.5,26.6,90.0"); p.add_argument("--focal", type=float, default=1.5)
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.universal_robots import UR10
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
from isaacsim.sensors.camera import Camera

import hero_look
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
home = np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0])
A = world.scene.add(UR10(prim_path="/World/UR10_A", name="ur10_a", position=np.array([-0.8, 0.0, 0.0]), attach_gripper=True))
B = world.scene.add(UR10(prim_path="/World/UR10_B", name="ur10_b", position=np.array([0.8, 0.0, 0.0]), attach_gripper=True))
for r, x in ((A, -0.8), (B, 0.8)):
    r.set_joints_default_state(positions=home); r.set_world_pose(position=np.array([x, 0.0, 0.0])); r.set_default_state(position=np.array([x, 0.0, 0.0]))  # without the default state the reset at start puts both arms back at the origin
S = 0.0515
colors = {"green": (0, 0.8, 0), "blue": (0, 0.2, 1), "yellow": (1, 0.85, 0), "orange": (1, 0.25, 0)}
# (arm, pick x, pick y, bin x, bin y); bins sit in the middle strip both arms can reach
jobs = {"green": (A, -0.45, 0.45, -0.05, 0.50), "yellow": (A, -0.40, 0.70, -0.05, 0.70), "blue": (B, 0.45, 0.45, 0.05, 0.60), "orange": (B, 0.40, 0.70, 0.05, 0.80)}
cubes = {}
for c, (r, px, py, bx, by) in jobs.items():
    cubes[c] = world.scene.add(DynamicCuboid(prim_path=f"/World/cube_{c}", name=f"cube_{c}", position=np.array([px, py, S / 2]), scale=np.array([S, S, S]), color=np.array(colors[c])))
    world.scene.add(VisualCuboid(prim_path=f"/World/bin_{c}", name=f"bin_{c}", position=np.array([bx, by, 0.003]), scale=np.array([0.09, 0.09, 0.006]), color=np.array(colors[c]) * 0.6))
world.reset()
ctl = {r.name: PickPlaceController(name=f"pp_{r.name}", gripper=r.gripper, robot_articulation=r) for r in (A, B)}
queue = {A.name: ["green", "yellow"], B.name: ["blue", "orange"]}
cx, cy, cz, cp_, cyw = [float(v) for v in args.cam.split(",")]
cam = Camera(prim_path="/World/CineCam", resolution=(W, H), position=np.array([cx, cy, cz]), orientation=euler_angles_to_quat(np.array([0.0, cp_, cyw]), degrees=True))
try: cam.set_focal_length(args.focal)
except Exception as e: print("focal", e)
cam.initialize(); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "dual_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
done = {}; n = 0; wrote = 0; t0 = time.time()
while app.is_running() and len(done) < 4 and n < args.max_steps:
    for r in (A, B): r.gripper.update()
    world.step(render=True)
    if not world.is_playing(): continue
    for r in (A, B):
        q = [c for c in queue[r.name] if c not in done]
        if not q: continue
        c = q[0]; _, px, py, bx, by = jobs[c]; cp, _ = cubes[c].get_world_pose()
        r.get_articulation_controller().apply_action(ctl[r.name].forward(picking_position=cp, placing_position=np.array([bx, by, S / 2 + 0.006]), current_joint_positions=r.get_joint_positions(), end_effector_offset=np.array([0, 0, 0.025])))
        if ctl[r.name].is_done():
            cp, _ = cubes[c].get_world_pose(); done[c] = round(float(np.linalg.norm(cp[:2] - np.array([bx, by]))), 3)
            print(f"{r.name} placed {c}, error {done[c]} m at step {n}", flush=True); ctl[r.name].reset()
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    n += 1
print("RESULTS", done, "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every); os.makedirs(args.out, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", os.path.join(args.out, "ur10_dual_arm_sort_1080p.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, "ur10_dual_arm_sort_hd.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("DUAL_DONE", flush=True); app.close()
