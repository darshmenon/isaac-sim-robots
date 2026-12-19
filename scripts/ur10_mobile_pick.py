"""Mobile manipulator: a UR10 on a driving base visits three cubes that are out of reach from the start, picks each and places it on a tray on the base
(idea from the pickplace-rl-mobile-manipulator project). The base is a scripted kinematic platform. Headless, 1920x1080. python ur10_mobile_pick.py [--out DIR]"""
import argparse, os, subprocess, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=3); p.add_argument("--max-steps", type=int, default=14000)
p.add_argument("--cam", default="1.6,-4.2,2.6,30,90"); p.add_argument("--focal", type=float, default=1.7)
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid, VisualCylinder
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.universal_robots import UR10
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
from isaacsim.sensors.camera import Camera

import hero_look
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
ur10 = world.scene.add(UR10(prim_path="/World/UR10", name="ur10", attach_gripper=True, position=np.array([0.0, 0.0, 0.0])))
ur10.set_joints_default_state(positions=np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0]))
S = 0.0515
colors = {"green": (0, 0.8, 0), "blue": (0, 0.2, 1), "orange": (1, 0.25, 0)}
cube_x = {"green": 1.5, "blue": 3.0, "orange": 4.5}; PY = 0.55
for c, x in cube_x.items():
    world.scene.add(VisualCuboid(prim_path=f"/World/table_{c}", name=f"table_{c}", position=np.array([x, PY, 0.2]), scale=np.array([0.4, 0.4, 0.4]), color=np.array([0.55, 0.5, 0.45])))
cubes = {c: world.scene.add(DynamicCuboid(prim_path=f"/World/cube_{c}", name=f"cube_{c}", position=np.array([x, PY, 0.4 + S / 2]), scale=np.array([S, S, S]), color=np.array(colors[c]))) for c, x in cube_x.items()}
base = world.scene.add(VisualCuboid(prim_path="/World/base", name="base", position=np.array([0.0, 0.0, 0.03]), scale=np.array([0.75, 0.5, 0.04]), color=np.array([0.15, 0.15, 0.2])))
WHEEL_R = 0.06; WHEEL_POS = [(sx * 0.28, sy * 0.30) for sx in (-1, 1) for sy in (-1, 1)]  # visual wheels only: nothing here is driven by them
wheels = [world.scene.add(VisualCylinder(prim_path=f"/World/wheel_{i}", name=f"wheel_{i}", position=np.array([wx, wy, WHEEL_R]), orientation=euler_angles_to_quat(np.array([90.0, 0.0, 0.0]), degrees=True), radius=WHEEL_R, height=0.07, color=np.array([0.05, 0.05, 0.05]))) for i, (wx, wy) in enumerate(WHEEL_POS)]
world.reset()
ctrl = PickPlaceController(name="pp", gripper=ur10.gripper, robot_articulation=ur10); art = ur10.get_articulation_controller()
cx, cy, cz, cp_, cyw = [float(v) for v in args.cam.split(",")]
cam = Camera(prim_path="/World/CineCam", resolution=(W, H), position=np.array([cx, cy, cz]), orientation=euler_angles_to_quat(np.array([0.0, cp_, cyw]), degrees=True))
try: cam.set_focal_length(args.focal)
except Exception as e: print("focal", e)
cam.initialize(); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "mobile_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
order = list(colors); k = 0; n = 0; wrote = 0; t0 = time.time(); results = {}; bx = 0.0; phase = "drive"; ctrl.reset(); SPEED = 0.012
tray = lambda i: np.array([bx - 0.28, -0.12 + 0.12 * i, S / 2 + 0.03])  # tray slots behind the arm, in base frame
import camera_rig
def move_base(x):
    ur10.set_world_pose(position=np.array([x, 0.0, 0.0])); base.set_world_pose(position=np.array([x, 0.0, 0.03]))
    for w, (wx, wy) in zip(wheels, WHEEL_POS):  # wheels roll as the base moves
        w.set_world_pose(position=np.array([x + wx, wy, WHEEL_R]), orientation=euler_angles_to_quat(np.array([90.0, np.degrees(x / WHEEL_R), 0.0]), degrees=True))
    if os.environ.get("MOBILE_FIXED_CAM") is None:  # camera travels with the arm; set MOBILE_FIXED_CAM=1 for the fixed view
        eye = (x + 0.9, -2.5, 1.5); pi, ya = camera_rig.look_at(eye, (x + 0.35, 0.0, 0.5))
        cam.set_world_pose(position=np.array(eye), orientation=euler_angles_to_quat(np.array([0.0, pi, ya]), degrees=True))
while app.is_running() and k < len(order) and n < args.max_steps:
    ur10.gripper.update(); world.step(render=True)
    if not world.is_playing(): continue
    c = order[k]
    if phase == "drive":
        target = cube_x[c] - 0.55
        bx = min(bx + SPEED, target); move_base(bx)
        if bx >= target - 1e-6: phase = "pick"; ctrl.reset()
    else:
        move_base(bx)
        cp, _ = cubes[c].get_world_pose()
        art.apply_action(ctrl.forward(picking_position=cp, placing_position=tray(k), current_joint_positions=ur10.get_joint_positions(), end_effector_offset=np.array([0, 0, 0.025])))
        if ctrl.is_done():
            cp, _ = cubes[c].get_world_pose(); results[c] = round(float(np.linalg.norm(cp[:2] - tray(k)[:2])), 3)
            print(f"{c}: on tray, error {results[c]} m at step {n}", flush=True); k += 1; phase = "drive"; ctrl.reset()
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    n += 1
print("RESULTS", results, "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every)
os.makedirs(args.out, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", os.path.join(args.out, "ur10_mobile_pick_1080p.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, "ur10_mobile_pick_hd.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("MOBILE_DONE", flush=True); app.close()
