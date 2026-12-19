"""UR10 picks coloured cubes off a moving belt and sorts them into colour bins (idea from the UR3 conveyor + colour-pick project).
The belt is scripted: cubes are driven along it until they reach the pick station, then held there. Headless, 1920x1080.
python ur10_conveyor_sort.py [--out DIR]"""
import argparse, os, subprocess, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=3); p.add_argument("--max-steps", type=int, default=14000)
p.add_argument("--cam", default="1.9,-1.4,1.25,21.6,135.0"); p.add_argument("--focal", type=float, default=1.7)
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.universal_robots import UR10
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
from isaacsim.sensors.camera import Camera

import hero_look
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
ur10 = world.scene.add(UR10(prim_path="/World/UR10", name="ur10", attach_gripper=True))
ur10.set_joints_default_state(positions=np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0]))
S = 0.0515; STATION = np.array([0.55, 0.25]); BELT_Y0 = -0.9
# belt: a long dark slab along +y ending at the pick station, with side rails
world.scene.add(VisualCuboid(prim_path="/World/belt", name="belt", position=np.array([STATION[0], (BELT_Y0 + STATION[1]) / 2 + 0.1, 0.01]), scale=np.array([0.22, STATION[1] - BELT_Y0 + 0.5, 0.02]), color=np.array([0.12, 0.12, 0.14])))
for i, sx in enumerate((-0.12, 0.12)):
    world.scene.add(VisualCuboid(prim_path=f"/World/rail{i}", name=f"rail{i}", position=np.array([STATION[0] + sx, (BELT_Y0 + STATION[1]) / 2 + 0.1, 0.03]), scale=np.array([0.02, STATION[1] - BELT_Y0 + 0.5, 0.05]), color=np.array([0.6, 0.6, 0.65])))
colors = {"green": (0, 0.8, 0), "blue": (0, 0.2, 1), "yellow": (1, 0.85, 0), "orange": (1, 0.25, 0)}
bins = {"green": (-0.45, 0.45), "blue": (-0.45, 0.62), "yellow": (-0.45, 0.79), "orange": (-0.45, 0.96)}
for c, (bx, by) in bins.items():  # coloured bin pads
    world.scene.add(VisualCuboid(prim_path=f"/World/bin_{c}", name=f"bin_{c}", position=np.array([bx, by, 0.003]), scale=np.array([0.13, 0.13, 0.006]), color=np.array(colors[c])))
order = ["orange", "green", "yellow", "blue"]
cubes = {c: world.scene.add(DynamicCuboid(prim_path=f"/World/cube_{c}", name=f"cube_{c}", position=np.array([STATION[0], BELT_Y0 - 0.5 * i, 0.02 + S / 2]), scale=np.array([S, S, S]), color=np.array(colors[c]), mass=0.05)) for i, c in enumerate(order)}
world.reset()
ctrl = PickPlaceController(name="pp", gripper=ur10.gripper, robot_articulation=ur10); art = ur10.get_articulation_controller()
cx, cy, cz, cp_, cyw = [float(v) for v in args.cam.split(",")]
cam = Camera(prim_path="/World/CineCam", resolution=(W, H), position=np.array([cx, cy, cz]), orientation=euler_angles_to_quat(np.array([0.0, cp_, cyw]), degrees=True))
try: cam.set_focal_length(args.focal)
except Exception as e: print("focal", e)
cam.initialize(); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "conv_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
SPEED = 0.18; dt = 1 / 60; k = 0; n = 0; wrote = 0; t0 = time.time(); results = {}; phase = "wait"; ctrl.reset()
def belt_step(active):
    """drive every not-yet-picked cube along +y; hold the active one at the station"""
    for i, c in enumerate(order):
        if i < k: continue
        pos, _ = cubes[c].get_world_pose()
        if i == k and pos[1] >= STATION[1]:
            cubes[c].set_linear_velocity(np.zeros(3)); continue
        if i > k and pos[1] >= STATION[1] - 0.35 * (i - k): cubes[c].set_linear_velocity(np.zeros(3)); continue
        cubes[c].set_linear_velocity(np.array([0, SPEED, 0]))
while app.is_running() and k < len(order) and n < args.max_steps:
    ur10.gripper.update(); world.step(render=True)
    if not world.is_playing(): continue
    c = order[k]; pos, _ = cubes[c].get_world_pose()
    if phase == "wait":
        belt_step(True)
        if pos[1] >= STATION[1] - 0.005 and abs(pos[0] - STATION[0]) < 0.03: phase = "pick"; ctrl.reset()
    else:
        for j in range(k + 1, len(order)): cubes[order[j]].set_linear_velocity(np.array([0, SPEED, 0]) if cubes[order[j]].get_world_pose()[0][1] < STATION[1] - 0.35 * (j - k) else np.zeros(3))
        jp = ur10.get_joint_positions()
        art.apply_action(ctrl.forward(picking_position=pos, placing_position=np.array([*bins[c], S / 2 + 0.006]), current_joint_positions=jp, end_effector_offset=np.array([0, 0, 0.025])))
        if ctrl.is_done():
            cp, _ = cubes[c].get_world_pose(); err = float(np.linalg.norm(cp[:2] - np.array(bins[c])))
            results[c] = round(err, 3); print(f"{c}: sorted, error {err:.3f} m at step {n}", flush=True); k += 1; phase = "wait"; ctrl.reset()
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    n += 1
print("RESULTS", results, "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every)
os.makedirs(args.out, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", os.path.join(args.out, "ur10_conveyor_sort_1080p.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, "ur10_conveyor_sort_hd.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("CONV_DONE", flush=True); app.close()
