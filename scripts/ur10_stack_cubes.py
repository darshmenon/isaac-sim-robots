"""UR10 stacks four coloured cubes into one tower (pick-and-place idea from the UR3 project). Scripted, headless, 1920x1080. python ur10_stack_cubes.py [--out DIR]"""
import argparse, os, subprocess, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=4); p.add_argument("--max-steps", type=int, default=9000)
p.add_argument("--focal", type=float, default=1.4, help="camera focal length; smaller is wider (the pick and place script uses 1.3)")
p.add_argument("--cam", default="1.3,-0.9,1.1,28.3,127.7", help="camera x,y,z,pitch_deg,yaw_deg (default frames all cubes and slots)")
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 1920, "height": 1080})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.universal_robots import UR10
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
from isaacsim.sensors.camera import Camera

import hero_look
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
ur10 = world.scene.add(UR10(prim_path="/World/UR10", name="ur10", attach_gripper=True))
ur10.set_joints_default_state(positions=np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0]))
S = 0.0515
colors = {"green": (0, 0.8, 0), "blue": (0, 0.2, 1), "yellow": (1, 0.85, 0), "orange": (1, 0.25, 0)}
pick = {"green": (0.45, 0.30), "blue": (0.62, 0.12), "yellow": (0.40, 0.55), "orange": (0.62, 0.40)}
TOWER = (-0.35, 0.6)
cubes = {}
for c, rgb in colors.items():
    cubes[c] = world.scene.add(DynamicCuboid(prim_path=f"/World/cube_{c}", name=f"cube_{c}", position=np.array([*pick[c], S / 2]), scale=np.array([S, S, S]), color=np.array(rgb)))
world.reset()
ur10.gripper.set_direction(value="x") if False else None
ctrl = PickPlaceController(name="pp", gripper=ur10.gripper, robot_articulation=ur10); art = ur10.get_articulation_controller()
cx, cy, cz, cpitch, cyaw = [float(v) for v in args.cam.split(",")]
cam = Camera(prim_path="/World/CineCam", resolution=(1920, 1080), position=np.array([cx, cy, cz]), orientation=euler_angles_to_quat(np.array([0.0, cpitch, cyaw]), degrees=True))
try: cam.set_focal_length(args.focal)
except Exception as e: print("focal", e)
cam.initialize(); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "stack_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
order = list(colors); k = 0; n = 0; wrote = 0; t0 = time.time(); ctrl.reset(); results = {}
while app.is_running() and k < len(order) and n < args.max_steps:
    ur10.gripper.update(); world.step(render=True)
    if not world.is_playing(): continue
    c = order[k]; cp, _ = cubes[c].get_world_pose(); jp = ur10.get_joint_positions()
    art.apply_action(ctrl.forward(picking_position=cp, placing_position=np.array([*TOWER, S / 2 + k * S]), current_joint_positions=jp, end_effector_offset=np.array([0, 0, 0.025])))
    if os.environ.get("GRIPPER_CAM") == "1":  # close view that follows the gripper (smoothed so it does not jitter)
        import camera_rig
        ee = np.array(ur10.end_effector.get_world_pose()[0]); sm = ee if "sm" not in globals() else 0.9 * sm + 0.1 * ee
        eye = sm + np.array([0.5, -0.55, 0.35]); gp, gy = camera_rig.look_at(eye, sm)
        cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, gp, gy]), degrees=True)); world.step(render=True)  # one more render so the frame matches the new camera pose (the first try gave black bands)
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    if ctrl.is_done():
        cp, _ = cubes[c].get_world_pose(); err = float(np.linalg.norm(cp - np.array([*TOWER, S / 2 + k * S])))
        results[c] = round(err, 3); print(f"{c}: placed, error {err:.3f} m at step {n}", flush=True); k += 1; ctrl.reset()
    n += 1
print("RESULTS", results, "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", os.path.join(args.out, "ur10_stack_cubes.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse", os.path.join(args.out, "ur10_stack_cubes.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("STACK_DONE", flush=True); app.close()
