"""Franka pick and place in an Isaac Sim room with the two-finger gripper. Scripted with Isaac's stock PickPlaceController (no learning). Saves an MP4 and a GIF.
Run with the Isaac Sim python:  HERO_LOOK=room python franka_pick_place.py --out out/franka_pp"""
import argparse, os, subprocess, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out/franka_pp"); p.add_argument("--max-steps", type=int, default=3500); p.add_argument("--every", type=int, default=3); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.franka.controllers import PickPlaceController
from isaacsim.robot.manipulators.examples.franka.tasks import PickPlace
from isaacsim.sensors.camera import Camera
import hero_look
from camera_rig import look_at
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
task = PickPlace(name="franka_pp", target_position=np.array([0.5, -0.3, 0.0258])) if os.environ.get("STOCK_TASK") else PickPlace(name="franka_pp", cube_initial_position=np.array([0.45, 0.2, 0.0258]), target_position=np.array([0.40, -0.3, 0.0258]), cube_size=np.array([0.0515, 0.0515, 0.0515]))
world.add_task(task); world.reset()
params = task.get_params(); franka = world.scene.get_object(params["robot_name"]["value"]); cube_name = params["cube_name"]["value"]
ctrl = PickPlaceController(name="pp", gripper=franka.gripper, robot_articulation=franka); art = franka.get_articulation_controller()
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); cam.set_focal_length(cam.get_horizontal_aperture() / 2 / np.tan(np.radians(65) / 2))
eye = np.array([1.9, -1.6, 1.2]); tgt = np.array([0.3, -0.05, 0.2]); pitch, yw = look_at(eye, tgt)
cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
for _ in range(15): world.step(render=True)
fdir = os.path.join(args.out, "frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
ctrl.reset(); n = 0; wrote = 0; done_step = None
sm_eye = None; sm_tgt = None  # smoothed follow camera: it stays close to the gripper and cube, from a three-quarter angle
OFFSET = np.array([0.62, -0.55, 0.32])
while app.is_running() and n < args.max_steps:
    world.step(render=True)
    if not world.is_playing(): continue
    obs = world.get_observations()
    acts = ctrl.forward(picking_position=obs[cube_name]["position"], placing_position=obs[cube_name]["target_position"], current_joint_positions=obs[params["robot_name"]["value"]]["joint_positions"], end_effector_offset=np.array([0, 0, 0.0]))
    art.apply_action(acts)
    ee, _ = franka.end_effector.get_world_pose(); focus = 0.5 * ee + 0.5 * obs[cube_name]["position"] + np.array([0.0, 0.0, 0.06])
    sm_eye = focus + OFFSET if sm_eye is None else 0.96 * sm_eye + 0.04 * (focus + OFFSET); sm_tgt = focus if sm_tgt is None else 0.96 * sm_tgt + 0.04 * focus
    pass  # fixed camera: the whole arm stays in frame
    if n % args.every == 0:
        rgba = cam.get_rgba()
        if rgba is not None and rgba.size: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    if ctrl.is_done() and done_step is None: done_step = n; print("controller done at step", n, flush=True)
    if done_step is not None and n > done_step + 60: break
    if n % 60 == 0: print("step", n, "event", ctrl.get_current_event(), "cube", np.round(obs[cube_name]["position"], 3), flush=True)
    n += 1
cp = obs[cube_name]["position"]; tp = obs[cube_name]["target_position"]
print("cube final", np.round(cp, 3), "target", np.round(tp, 3), "error m", round(float(np.linalg.norm(cp[:2] - tp[:2])), 4), flush=True)
fps = max(1, int(60 / args.every))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", os.path.join(args.out, "franka_pick_place.mp4")])
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, "franka_pick_place.gif")])
print("DONE", wrote, "frames", flush=True); app.close()
