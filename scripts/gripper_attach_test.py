"""First attach test: UR10e with a Robotiq gripper bolted to its wrist by a fixed joint, rendered from three views so the mounting can be checked.
Env: GRIP=2f140|2f85|hande  GRIP_RPY="r,p,y" degrees (mount rotation relative to wrist_3_link)  GRIP_OFF=metres along the wrist z axis.
Output PNGs in --out. Isaac python."""
import argparse, os
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 1280, "height": 720})
from PIL import Image
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.utils.nucleus import get_assets_root_path
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
from pxr import Gf, UsdGeom, UsdPhysics
import scene_assets as A, camera_rig
GRIPS = {"2f140": A.GRIPPER_ROBOTIQ_2F140, "2f85": A.GRIPPER_ROBOTIQ_2F85, "hande": A.GRIPPER_ROBOTIQ_HAND_E}
g = os.environ.get("GRIP", "2f140"); rpy = [float(v) for v in os.environ.get("GRIP_RPY", "0,0,0").split(",")]; off = float(os.environ.get("GRIP_OFF", "0.0"))
world = World(stage_units_in_meters=1.0); world.scene.add_default_ground_plane(); stage = omni.usd.get_context().get_stage()
root = get_assets_root_path()
add_reference_to_stage(usd_path=root + "/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd", prim_path="/World/ur")
add_reference_to_stage(usd_path=root + GRIPS[g], prim_path="/World/grip")
for _ in range(10): app.update()
wrist = stage.GetPrimAtPath("/World/ur/wrist_3_link"); xf = UsdGeom.Xformable(wrist).ComputeLocalToWorldTransform(0)
grip = UsdGeom.Xformable(stage.GetPrimAtPath("/World/grip")); grip.ClearXformOpOrder()
rot = Gf.Rotation(Gf.Vec3d(1, 0, 0), rpy[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), rpy[1]) * Gf.Rotation(Gf.Vec3d(0, 0, 1), rpy[2])
local = Gf.Matrix4d().SetRotate(rot) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, off))
grip.AddTransformOp().Set(local * xf)
j = UsdPhysics.FixedJoint.Define(stage, "/World/ur/joints/gripper_mount")
j.CreateBody0Rel().SetTargets(["/World/ur/wrist_3_link"]); j.CreateBody1Rel().SetTargets(["/World/grip"])
j.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, off)); j.CreateLocalRot0Attr().Set(Gf.Quatf(rot.GetQuat()))
j.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0)); j.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
os.makedirs(args.out, exist_ok=True)
wp = np.array(xf.ExtractTranslation())
cams = []
for k, (dx, dy, dz) in enumerate([(0.6, -0.6, 0.35), (-0.6, -0.6, 0.35), (0.0, 0.0, 0.8)]):
    eye = wp + np.array([dx, dy, dz]); pi, ya = camera_rig.look_at(eye, wp)
    c = Camera(prim_path=f"/World/cam{k}", resolution=(1280, 720), position=eye, orientation=euler_angles_to_quat(np.array([0.0, pi, ya]), degrees=True)); c.initialize(); cams.append(c)
world.reset()
for _ in range(120): world.step(render=True)
print("wrist world pos", wp, flush=True)
for k, c in enumerate(cams):
    for _ in range(3): world.step(render=True)
    rgb = c.get_rgb()
    if rgb is not None and rgb.size: Image.fromarray(rgb[..., :3]).save(os.path.join(args.out, f"attach_{g}_{k}.png"))
print("ATTACH_DONE", g, flush=True); app.close()
