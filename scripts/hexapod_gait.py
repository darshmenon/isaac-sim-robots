"""A six-legged robot we build from simple shapes in USD (our own plain model, not a vendor robot) walks with a hand-coded tripod gait under real physics: three legs swing while the other three
push the body, then they swap. No learning. Prints how far the body travelled and whether it stayed upright; writes a WebM.
Run with the Isaac Sim python:  HERO_LOOK=warehouse python hexapod_gait.py --out out/hexapod [--seconds 14]"""
import argparse, os, subprocess, math
p = argparse.ArgumentParser(); p.add_argument("--out", default="out/hexapod"); p.add_argument("--seconds", type=float, default=14.0); p.add_argument("--period", type=float, default=1.2); a, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf, Sdf, Vt
from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
import hero_look
from camera_rig import look_at
world = World(stage_units_in_meters=1.0, physics_dt=1 / 240.0, rendering_dt=1 / 30.0); hero_look.apply(world); stage = omni.usd.get_context().get_stage()
UsdPhysics.Scene.Define(stage, "/World/physicsScene") if not stage.GetPrimAtPath("/World/physicsScene") else None
ROOT = "/World/hexapod"; UsdGeom.Xform.Define(stage, ROOT)
def link(path, center, size, rotz, color, mass):
    c = UsdGeom.Cube.Define(stage, path); c.CreateSizeAttr(1.0); x = UsdGeom.Xformable(c); x.AddTranslateOp().Set(Gf.Vec3d(*center)); x.AddOrientOp().Set(Gf.Quatf(math.cos(rotz / 2), 0, 0, math.sin(rotz / 2))); x.AddScaleOp().Set(Gf.Vec3f(*size))
    pr = c.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(pr); UsdPhysics.CollisionAPI.Apply(pr); UsdPhysics.MassAPI.Apply(pr).CreateMassAttr(mass); c.CreateDisplayColorAttr([Gf.Vec3f(*color)]); return pr
def joint(path, parent, child, anchor, rotz, axis, lo, hi):
    j = UsdPhysics.RevoluteJoint.Define(stage, path); j.CreateAxisAttr(axis); j.CreateBody0Rel().SetTargets([parent.GetPath()]); j.CreateBody1Rel().SetTargets([child.GetPath()])
    def rel(body_center, body_rotz):  # joint frame is rotated by rotz about z; express anchor and frame in each body frame
        d = np.array(anchor) - np.array(body_center); cz, sz = math.cos(-body_rotz), math.sin(-body_rotz); return Gf.Vec3f(cz * d[0] - sz * d[1], sz * d[0] + cz * d[1], d[2]), Gf.Quatf(math.cos((rotz - body_rotz) / 2), 0, 0, math.sin((rotz - body_rotz) / 2))
    p0, q0 = rel(CENTERS[parent.GetPath().pathString], ROTS[parent.GetPath().pathString]); p1, q1 = rel(CENTERS[child.GetPath().pathString], ROTS[child.GetPath().pathString])
    j.CreateLocalPos0Attr().Set(p0); j.CreateLocalRot0Attr().Set(q0); j.CreateLocalPos1Attr().Set(p1); j.CreateLocalRot1Attr().Set(q1); j.CreateLowerLimitAttr(lo); j.CreateUpperLimitAttr(hi)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular"); d.CreateTypeAttr("force"); d.CreateStiffnessAttr(80.0); d.CreateDampingAttr(8.0); d.CreateMaxForceAttr(40.0); d.CreateTargetPositionAttr(0.0); return d
CENTERS, ROTS = {}, {}
Z0 = 0.17; body = link(ROOT + "/body", (0, 0, Z0), (0.34, 0.18, 0.05), 0.0, (0.95, 0.5, 0.08), 2.5); CENTERS[ROOT + "/body"] = (0, 0, Z0); ROTS[ROOT + "/body"] = 0.0
UsdPhysics.ArticulationRootAPI.Apply(body); PhysxSchema.PhysxArticulationAPI.Apply(body).CreateSolverPositionIterationCountAttr(16)
LEGS = [("fl", 0.14, 0.07, math.radians(45)), ("ml", 0.0, 0.09, math.radians(90)), ("rl", -0.14, 0.07, math.radians(135)), ("fr", 0.14, -0.07, math.radians(-45)), ("mr", 0.0, -0.09, math.radians(-90)), ("rr", -0.14, -0.07, math.radians(-135))]
L1, L2, L3 = 0.05, 0.09, 0.12; drives = {}; GRAY = (0.15, 0.16, 0.18)
for nm, bx, by, th in LEGS:
    ux, uy = math.cos(th), math.sin(th); hip = np.array([bx, by, Z0]); c = hip + np.array([ux, uy, 0]) * (L1 / 2)
    coxa = link(f"{ROOT}/{nm}_coxa", tuple(c), (L1, 0.03, 0.03), th, GRAY, 0.05); CENTERS[f"{ROOT}/{nm}_coxa"] = tuple(c); ROTS[f"{ROOT}/{nm}_coxa"] = th
    drives[nm + "_c"] = joint(f"{ROOT}/{nm}_j1", body, coxa, hip, 0.0, "Z", -45, 45)
    k = hip + np.array([ux, uy, 0]) * L1; f = k + np.array([ux, uy, 0]) * (L2 / 2)
    fem = link(f"{ROOT}/{nm}_femur", tuple(f), (L2, 0.025, 0.025), th, GRAY, 0.05); CENTERS[f"{ROOT}/{nm}_femur"] = tuple(f); ROTS[f"{ROOT}/{nm}_femur"] = th
    drives[nm + "_f"] = joint(f"{ROOT}/{nm}_j2", coxa, fem, k, th, "Y", -80, 80)
    k2 = k + np.array([ux, uy, 0]) * L2; t = k2 + np.array([ux * 0.5, uy * 0.5, -0.8]) * (L3 / 2) / np.linalg.norm([0.5, 0.8])
    tib = link(f"{ROOT}/{nm}_tibia", tuple(t), (0.02, 0.02, L3), th, (0.9, 0.9, 0.92), 0.05); CENTERS[f"{ROOT}/{nm}_tibia"] = tuple(t); ROTS[f"{ROOT}/{nm}_tibia"] = th
    drives[nm + "_t"] = joint(f"{ROOT}/{nm}_j3", fem, tib, k2, th, "Y", -100, 100)
for q in Usd.PrimRange(stage.GetPrimAtPath(ROOT)):
    if q.HasAPI(UsdPhysics.CollisionAPI): PhysxSchema.PhysxCollisionAPI.Apply(q).CreateContactOffsetAttr(0.004)
world.reset()
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); cam.set_focal_length(cam.get_horizontal_aperture() / 2 / math.tan(math.radians(60) / 2))
def body_pos():
    m = UsdGeom.Xformable(stage.GetPrimAtPath(ROOT + "/body")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()); return np.array(m.ExtractTranslation()), np.array(m.ExtractRotationMatrix())
for _ in range(120): world.step(render=False)  # settle
p0, _ = body_pos(); fd = os.path.join(a.out, "frames"); os.makedirs(fd, exist_ok=True); wrote = 0; steps = int(a.seconds * 240 / 8); upright = True; SG = {"fl": -1, "ml": -1, "rl": -1, "fr": 1, "mr": 1, "rr": 1}; GROUP = {"fl": 0, "mr": 0, "rl": 0, "fr": 1, "ml": 1, "rr": 1}
for i in range(steps * 8):
    t = i / 240.0; 
    for nm, *_ in LEGS:
        ph = 2 * math.pi * (t / a.period + 0.5 * GROUP[nm]); sw = max(0.0, math.sin(ph)); sw_dir = math.cos(ph)  # swing while sin(ph) > 0
        drives[nm + "_c"].GetTargetPositionAttr().Set(SG[nm] * 22.0 * (math.cos(ph) if sw > 0 else math.cos(ph)) * 1.0)
        drives[nm + "_f"].GetTargetPositionAttr().Set(-10.0 - 28.0 * sw)  # lift the foot while swinging
        drives[nm + "_t"].GetTargetPositionAttr().Set(30.0 - 12.0 * sw)
    world.step(render=(i % 8 == 0))
    if i % 8 == 0:
        pb, R = body_pos(); eye = pb + np.array([0.9, -1.1, 0.55]); pitch, yw = look_at(eye, pb); cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
        rgba = cam.get_rgba()
        if rgba is not None and rgba.size: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fd, f"f_{wrote:05d}.png")); wrote += 1
        if R[2, 2] < 0.7: upright = False
p1, _ = body_pos(); print("RESULT distance m", round(float(np.linalg.norm((p1 - p0)[:2])), 3), "forward x m", round(float((p1 - p0)[0]), 3), "height m", round(float(p1[2]), 3), "stayed upright", upright, "frames", wrote, flush=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(fd, "f_%05d.png"), "-c:v", "libvpx-vp9", "-b:v", "1100k", "-pix_fmt", "yuv420p", "-an", os.path.join(a.out, "hexapod_tripod.webm")])
print("DONE", flush=True); app.close()
