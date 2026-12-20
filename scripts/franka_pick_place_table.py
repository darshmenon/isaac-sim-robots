"""(Table version: robot, cube and target raised 0.75 m onto a plain table with extra cubes.) Franka pick and place in an Isaac Sim room with the two-finger gripper. Scripted with Isaac's stock PickPlaceController (no learning). Saves an MP4 and a GIF.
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
from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
Z0 = 0.75
from camera_rig import look_at
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
world.scene.add(FixedCuboid(prim_path="/World/table_top", name="table_top", position=np.array([0.3, -0.05, Z0 - 0.02]), scale=np.array([1.5, 1.1, 0.04]), color=np.array([0.85, 0.78, 0.65])))
for i, (lx, ly) in enumerate(((-0.4, -0.55), (-0.4, 0.45), (1.0, -0.55), (1.0, 0.45))):
    world.scene.add(FixedCuboid(prim_path=f"/World/table_leg{i}", name=f"table_leg{i}", position=np.array([lx, ly, (Z0 - 0.04) / 2]), scale=np.array([0.06, 0.06, Z0 - 0.04]), color=np.array([0.25, 0.25, 0.27])))
for i, (cx, cy, col) in enumerate(((0.6, 0.35, (0.85, 0.1, 0.1)), (0.7, 0.05, (0.1, 0.6, 0.15)), (0.3, 0.38, (0.95, 0.8, 0.1)))):
    world.scene.add(VisualCuboid(prim_path=f"/World/deco{i}", name=f"deco{i}", position=np.array([cx, cy, Z0 + 0.0258]), scale=np.array([0.0515, 0.0515, 0.0515]), color=np.array(col)))
task = PickPlace(name="franka_pp", target_position=np.array([0.5, -0.3, 0.0258])) if os.environ.get("STOCK_TASK") else PickPlace(name="franka_pp", offset=np.array([0, 0, Z0]), cube_initial_position=np.array([0.45, 0.2, 0.0258]), target_position=np.array([0.40, -0.3, 0.0258]), cube_size=np.array([0.0515, 0.0515, 0.0515]))
world.add_task(task); world.reset()
params = task.get_params(); franka = world.scene.get_object(params["robot_name"]["value"]); cube_name = params["cube_name"]["value"]
ctrl = PickPlaceController(name="pp", gripper=franka.gripper, robot_articulation=franka); art = franka.get_articulation_controller()
def mkcam(path, fov):
    c = Camera(prim_path=path, resolution=(W, H)); c.initialize(); c.set_clipping_range(0.02, 1000.0); c.set_focal_length(c.get_horizontal_aperture() / 2 / np.tan(np.radians(fov) / 2)); return c
def aim(c, eye, tgt):
    pi, yw = look_at(eye, tgt); c.set_world_pose(position=np.array(eye), orientation=euler_angles_to_quat(np.array([0.0, pi, yw]), degrees=True))
RIG = {"wide": mkcam("/World/CamWide", 65), "close": mkcam("/World/CamClose", 55), "side": mkcam("/World/CamSide", 60), "top": mkcam("/World/CamTop", 60)}
FIX = {"wide": ([1.7, -1.4, Z0 + 0.8], [0.35, -0.05, Z0 + 0.15]), "side": ([0.35, -1.9, Z0 + 0.45], [0.35, 0.0, Z0 + 0.15]), "top": ([0.4, -0.02, Z0 + 1.9], [0.4, -0.05, Z0])}
for k, (e, t) in FIX.items(): aim(RIG[k], e, t)
aim(RIG["close"], [0.9, -0.8, Z0 + 0.5], [0.4, 0.0, Z0 + 0.1])
for _ in range(15): world.step(render=True)
fdir = os.path.join(args.out, "frames")
for k in RIG: os.makedirs(os.path.join(fdir, k), exist_ok=True); [os.remove(os.path.join(fdir, k, f)) for f in os.listdir(os.path.join(fdir, k))]
ctrl.reset(); n = 0; wrote = 0; done_step = None
sm_eye = None; sm_tgt = None; Z0_ = Z0  # smoothed follow camera: it stays close to the gripper and cube, from a three-quarter angle
OFFSET = np.array([0.55, -0.5, 0.28])
while app.is_running() and n < args.max_steps:
    world.step(render=True)
    if not world.is_playing(): continue
    obs = world.get_observations()
    acts = ctrl.forward(picking_position=obs[cube_name]["position"], placing_position=obs[cube_name]["target_position"], current_joint_positions=obs[params["robot_name"]["value"]]["joint_positions"], end_effector_offset=np.array([0, 0, 0.0]))
    art.apply_action(acts)
    ee, _ = franka.end_effector.get_world_pose(); focus = 0.5 * ee + 0.5 * obs[cube_name]["position"] + np.array([0.0, 0.0, 0.06])
    sm_eye = focus + OFFSET if sm_eye is None else 0.96 * sm_eye + 0.04 * (focus + OFFSET); sm_tgt = focus if sm_tgt is None else 0.96 * sm_tgt + 0.04 * focus
    _ce = sm_eye + np.array([0.0, 0.0, 0.0]); aim(RIG["close"], _ce, sm_tgt)  # follow camera glides after the gripper and cube
    if n % args.every == 0:
        for k, c in RIG.items():
            rgba = c.get_rgba()
            if rgba is not None and rgba.size: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fdir, k, f"f_{wrote:05d}.png"))
        wrote += 1
    if ctrl.is_done() and done_step is None: done_step = n; print("controller done at step", n, flush=True)
    if done_step is not None and n > done_step + 60: break
    if n % 60 == 0: print("step", n, "event", ctrl.get_current_event(), "cube", np.round(obs[cube_name]["position"], 3), flush=True)
    n += 1
cp = obs[cube_name]["position"]; tp = obs[cube_name]["target_position"]
print("cube final", np.round(cp, 3), "target", np.round(tp, 3), "error m", round(float(np.linalg.norm(cp[:2] - tp[:2])), 4), flush=True)
fps = max(1, int(60 / args.every)); dur = wrote / fps
for k in RIG:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, k, "f_%05d.png"), "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "34", "-row-mt", "1", os.path.join(args.out, f"franka_table_{k}.webm")])
d3 = dur / 3.0  # edited cut: wide -> follow close -> side, same motion in all three, so the cuts are continuous
subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cut_edit.py"), os.path.join(args.out, "franka_table_cut.webm"), "--cut", f"{args.out}/franka_table_wide.webm:0:{d3:.2f}", "--cut", f"{args.out}/franka_table_close.webm:{d3:.2f}:{d3:.2f}", "--cut", f"{args.out}/franka_table_side.webm:{2*d3:.2f}:{d3:.2f}"])
import shutil; shutil.rmtree(fdir, ignore_errors=True)
print("DONE", wrote, "frames", flush=True); app.close()
