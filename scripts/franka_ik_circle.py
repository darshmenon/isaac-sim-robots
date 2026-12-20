"""Franka arm in an Isaac Sim world: the hand follows a circle, the joint angles come from Isaac's Lula inverse kinematics solver (a real solve each step, no hand-set joints).
Run with the Isaac Sim python:  HERO_LOOK=warehouse python franka_ik_circle.py --out out/franka_ik
Prints how many of the circle points the solver reached and the largest hand position error in metres."""
import argparse, os, subprocess
p = argparse.ArgumentParser(); p.add_argument("--out", default="out/franka_ik"); p.add_argument("--points", type=int, default=120); p.add_argument("--laps", type=int, default=1); a, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np, math
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualSphere
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver, ArticulationKinematicsSolver
from isaacsim.robot_motion.motion_generation import interface_config_loader as icl
from isaacsim.sensors.camera import Camera
import hero_look
from camera_rig import look_at
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka")); world.reset()
cfg = icl.load_supported_lula_kinematics_solver_config("Franka")
solver = LulaKinematicsSolver(**cfg); art_ik = ArticulationKinematicsSolver(franka, solver, "right_gripper")
C = np.array([0.48, 0.0, 0.42]); R = 0.13; pts = [C + R * np.array([0.0, math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi * a.laps, a.points * a.laps, endpoint=False)]
for k in range(0, len(pts), max(1, len(pts) // 36)): world.scene.add(VisualSphere(prim_path=f"/World/pt{k}", name=f"pt{k}", position=pts[k], radius=0.008, color=np.array([0.9, 0.5, 0.05])))
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); cam.set_focal_length(cam.get_horizontal_aperture() / 2 / math.tan(math.radians(60) / 2))
eye = np.array([1.5, -1.3, 0.95]); pitch, yw = look_at(eye, np.array([0.4, 0.0, 0.4])); cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
for _ in range(40): world.step(render=True)
os.makedirs(a.out, exist_ok=True); fd = os.path.join(a.out, "frames"); os.makedirs(fd, exist_ok=True); down = euler_angles_to_quat(np.array([math.pi, 0.0, 0.0]))
base, _ = franka.get_world_pose(); ok = 0; worst = 0.0; wrote = 0
for i, tgt in enumerate(pts):
    act, success = art_ik.compute_inverse_kinematics(target_position=tgt - base, target_orientation=down)
    if success: franka.get_articulation_controller().apply_action(act)
    ok += int(success)
    for _ in range(4): world.step(render=True)
    ee, _ = franka.end_effector.get_world_pose(); worst = max(worst, float(np.linalg.norm(ee - tgt)))
    rgba = cam.get_rgba(); Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fd, f"f_{wrote:04d}.png")); wrote += 1
print("IK solved", ok, "of", len(pts), "worst hand error m", round(worst, 4), flush=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", os.path.join(fd, "f_%04d.png"), "-c:v", "libvpx-vp9", "-b:v", "1100k", "-pix_fmt", "yuv420p", "-an", os.path.join(a.out, "franka_ik_circle.webm")])
print("DONE", flush=True); app.close()
