"""MoveIt replay: the joint trajectories come from MoveIt 2 (OMPL) planning for the Franka Panda (moveit_plan/plan_panda.py); Isaac replays them on the table and renders. The cube is carried kinematically while the gripper holds it. (Table version: robot, cube and target raised 0.75 m onto a plain table with extra cubes.) Franka pick and place in an Isaac Sim room with the two-finger gripper. Scripted with Isaac's stock PickPlaceController (no learning). Saves an MP4 and a GIF.
Run with the Isaac Sim python:  HERO_LOOK=room python franka_pick_place.py --out out/franka_pp"""
import argparse, os, subprocess, time, json
p = argparse.ArgumentParser(); p.add_argument("--out", default="out/franka_moveit"); p.add_argument("--plan", default=os.path.expanduser("~/isaac_demos/moveit_plan/panda_plan.json")); p.add_argument("--max-steps", type=int, default=3500); p.add_argument("--every", type=int, default=3); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.types import ArticulationAction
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
art = franka.get_articulation_controller(); PLAN = json.load(open(args.plan))["segments"]; V2 = any(sg["goal"] == "descend_to_cube" for sg in PLAN)
GRASP, RELEASE = ("descend_to_cube", "descend_to_bin") if V2 else ("grasp", "release")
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
from scipy.spatial.transform import Rotation as _Rot
cube = world.scene.get_object(cube_name); READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
def hold(q7, grip):
    tgt = np.array(list(q7) + [grip, grip], dtype=float); art.apply_action(ArticulationAction(joint_positions=tgt)); return tgt
def tcp():  # fingertip centre: 0.10 m along the hand z axis
    p, qt = franka.end_effector.get_world_pose(); R = _Rot.from_quat([qt[1], qt[2], qt[3], qt[0]]).as_matrix(); return p + R @ np.array([0.0, 0.0, 0.10])
# find where the plan grasps and releases: put the arm at each pose once, read the fingertip, and place the cube and the bin there
for nm in ("grasp", "release"):
    seg = next(sg for sg in PLAN if sg["goal"] == (GRASP if nm == "grasp" else RELEASE)); q = seg["points"][-1]["q"]
    franka.set_joint_positions(np.array(list(q) + [0.04, 0.04])); [world.step(render=False) for _ in range(30)]; hold(q, 0.04); [world.step(render=False) for _ in range(30)]
    if nm == "grasp": cube_pos = tcp()
    else: bin_pos = tcp()
cube.set_world_pose(position=cube_pos); cube.set_linear_velocity(np.zeros(3)) if hasattr(cube, "set_linear_velocity") else None
world.scene.add(VisualCuboid(prim_path="/World/bin_pad", name="bin_pad", position=np.array([bin_pos[0], bin_pos[1], Z0 + 0.004]), scale=np.array([0.20, 0.20, 0.008]), color=np.array([0.45, 0.2, 0.6])))
if V2:  # the post the planner had to avoid (MoveIt frame: robot base; post box 0.08 x 0.08 x 0.35 at (-0.10, 0.45, 0.17))
    bp = franka.get_world_pose()[0]; world.scene.add(VisualCuboid(prim_path="/World/post", name="post", position=np.array([bp[0] - 0.10, bp[1] + 0.45, bp[2] + 0.17]), scale=np.array([0.08, 0.08, 0.35]), color=np.array([0.85, 0.55, 0.1])))
franka.set_joint_positions(np.array(READY + [0.04, 0.04])); [world.step(render=True) for _ in range(40)]; hold(READY, 0.04)
released = False; n = 0; wrote = 0; carrying = False; grip = 0.04; sm_eye = None; sm_tgt = None; OFFSET = np.array([0.55, -0.5, 0.28]); cur = READY
def play(seg, grip_from, grip_to, extra=0):
    global n, wrote, sm_eye, sm_tgt, cur
    pts = seg["points"]; T = pts[-1]["t"]; steps = max(1, int(T * 60)) + extra
    for k in range(steps):
        t = min(T, k / 60.0); i = max(j for j in range(len(pts)) if pts[j]["t"] <= t); jn = min(i + 1, len(pts) - 1)
        w = 0.0 if jn == i else (t - pts[i]["t"]) / (pts[jn]["t"] - pts[i]["t"]); q = (1 - w) * np.array(pts[i]["q"]) + w * np.array(pts[jn]["q"]); cur = q
        g = grip_from + (grip_to - grip_from) * (k / max(1, steps - 1)); hold(q, g); world.step(render=True)
        ee = tcp()
        if carrying: cube.set_world_pose(position=ee)
        elif not released: cube.set_world_pose(position=cube_pos); cube.set_linear_velocity(np.zeros(3)); cube.set_angular_velocity(np.zeros(3))  # stays on its spot until grasped
        focus = (0.5 * ee + 0.5 * cube.get_world_pose()[0] if carrying or released else ee) + np.array([0.0, 0.0, 0.06]); sm_eye = focus + OFFSET if sm_eye is None else 0.96 * sm_eye + 0.04 * (focus + OFFSET); sm_tgt = focus if sm_tgt is None else 0.96 * sm_tgt + 0.04 * focus
        aim(RIG["close"], sm_eye, sm_tgt)
        if n % args.every == 0:
            for kk, c in RIG.items():
                rgba = c.get_rgba()
                if rgba is not None and rgba.size: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fdir, kk, f"f_{wrote:05d}.png"))
            wrote += 1
        n += 1
def pause(frames, grip_from, grip_to):  # hold the arm still while the gripper opens or closes
    global n
    seg = {"points": [{"t": 0.0, "q": list(cur)}, {"t": frames / 60.0, "q": list(cur)}]}; play(seg, grip_from, grip_to)
for seg in PLAN:
    if seg.get("type") == "event":  # MoveIt attach / detach of the cube in its planning scene
        if seg["goal"] == "attach_cube": pause(40, 0.04, 0.026); grip = 0.026; carrying = True
        else: carrying = False; released = True; pause(40, 0.026, 0.04); grip = 0.04
        print("replayed", seg["goal"], "step", n, flush=True); continue
    play(seg, grip, grip)
    if seg["goal"] == "grasp": pause(40, 0.04, 0.026); grip = 0.026; carrying = True
    if seg["goal"] == "release": carrying = False; released = True; pause(40, 0.026, 0.04); grip = 0.04
    print("replayed", seg["goal"], "step", n, flush=True)
obs = {cube_name: {"position": cube.get_world_pose()[0], "target_position": bin_pos}}
cp = obs[cube_name]["position"]; tp = obs[cube_name]["target_position"]
print("cube final", np.round(cp, 3), "target", np.round(tp, 3), "error m", round(float(np.linalg.norm(cp[:2] - tp[:2])), 4), flush=True)
fps = max(1, int(60 / args.every)); dur = wrote / fps
for k in RIG:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, k, "f_%05d.png"), "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "40", "-row-mt", "1", os.path.join(args.out, f"franka_moveit_{k}.webm")])
d3 = dur / 3.0  # edited cut: wide -> follow close -> side, same motion in all three, so the cuts are continuous
subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cut_edit.py"), os.path.join(args.out, "franka_moveit_cut.webm"), "--cut", f"{args.out}/franka_moveit_wide.webm:0:{d3:.2f}", "--cut", f"{args.out}/franka_moveit_close.webm:{d3:.2f}:{d3:.2f}", "--cut", f"{args.out}/franka_moveit_side.webm:{2*d3:.2f}:{d3:.2f}"])
import shutil; shutil.rmtree(fdir, ignore_errors=True)
print("DONE", wrote, "frames", flush=True); app.close()
