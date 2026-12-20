"""Site-ready robot pictures: standing or ready pose from the MuJoCo home keyframe, real-looking colours, robot filling about 55 percent of a 16:9 frame, centred, warehouse floor.
Run with the Isaac Sim python:  HERO_LOOK=warehouse python robot_stills_site.py --only mj_unitree_go2,mj_kuka_iiwa_14 --poses poses.json --out DIR
Frames with large black areas are retried; nothing is simulated except holding the joints at the pose (no gravity)."""
import argparse, json, os, sys
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--only", default=""); p.add_argument("--poses", default=""); p.add_argument("--fill", type=float, default=0.57); p.add_argument("--orbit", type=int, default=0); a, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np, math
from PIL import Image
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, UsdShade, Sdf, Gf
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.prims import SingleArticulation
from isaacsim.sensors.camera import Camera
import hero_look
from nv_assets import resolve
from framing import hide_lidar
from camera_rig import look_at
import robot_lists as rl
POSES = json.load(open(a.poses)) if a.poses else {}
S = lambda c, m=0.5, r=0.4: (c, m, r)
STEEL = [S((0.80, 0.82, 0.86), 0.9, 0.3), S((0.14, 0.15, 0.17), 0.4, 0.45), S((0.95, 0.5, 0.06), 0.2, 0.4)]  # body, joints, accent
PAL = {"mj_universal_robots_ur10e": [S((0.82, 0.84, 0.88), 0.7, 0.3), S((0.08, 0.32, 0.72), 0.3, 0.4), S((0.1, 0.1, 0.12))], "ur5e": [S((0.82, 0.84, 0.88), 0.7, 0.3), S((0.08, 0.32, 0.72), 0.3, 0.4), S((0.1, 0.1, 0.12))],
       "mj_kuka_iiwa_14": [S((0.96, 0.48, 0.05), 0.2, 0.4), S((0.17, 0.17, 0.19), 0.4, 0.45), S((0.9, 0.9, 0.9))], "mj_shadow_hand": [S((0.86, 0.80, 0.74), 0.1, 0.5), S((0.78, 0.10, 0.10), 0.2, 0.4), S((0.15, 0.15, 0.16))],
       "mj_unitree_go2": [S((0.93, 0.94, 0.96), 0.3, 0.35), S((0.12, 0.12, 0.14), 0.4, 0.4), S((0.08, 0.5, 0.9), 0.3, 0.3)], "mj_leap_hand": [S((0.11, 0.11, 0.13), 0.5, 0.35), S((0.95, 0.75, 0.08), 0.3, 0.4), S((0.6, 0.6, 0.62), 0.8, 0.3)],
       "stretch": [S((0.14, 0.14, 0.16), 0.3, 0.5), S((0.84, 0.18, 0.12), 0.3, 0.4), S((0.85, 0.85, 0.85))], "op3": [S((0.07, 0.20, 0.48), 0.1, 0.5), S((0.10, 0.10, 0.12), 0.4, 0.45), S((0.95, 0.62, 0.10), 0.3, 0.4)],
       "create3": [S((0.22, 0.26, 0.32), 0.2, 0.45), S((0.10, 0.10, 0.12), 0.3, 0.5), S((0.05, 0.55, 0.85), 0.3, 0.3)],
       "crazyflie": [S((0.10, 0.10, 0.12), 0.3, 0.5), S((0.95, 0.35, 0.05), 0.3, 0.4), S((0.85, 0.85, 0.88), 0.5, 0.4)],
       "turtlebot3": [S((0.12, 0.12, 0.14), 0.3, 0.5), S((0.90, 0.90, 0.92), 0.2, 0.4), S((0.95, 0.60, 0.08), 0.3, 0.4)],
       "panda": [S((0.93, 0.93, 0.94), 0.3, 0.35), S((0.14, 0.14, 0.15), 0.4, 0.45), S((0.9, 0.5, 0.05))]}
STYLED_PLAIN = {"stretch", "ur5e", "panda", "omx", "tidybot", "op3", "create3", "crazyflie", "turtlebot3"}
EXTRA_POSE = {"op3": {"l_sho_roll": -1.2, "r_sho_roll": 1.2, "l_el": -0.2, "r_el": 0.2}, "quadcopter": {}, "stretch": {"joint_lift": 0.45, "joint_wrist_pitch": -0.4, "joint_head_tilt": -0.3}}
LIFT = {"crazyflie": 0.35}
TOP_ACCENT = {"create3"}  # meshes in the top quarter of the robot get the accent colour (the lid ring)
def style(stage, root, name):
    pal = PAL.get(name, STEEL); made = []
    _r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(root)).ComputeAlignedRange(); _zlo, _zhi = _r.GetMin()[2], _r.GetMax()[2]
    for k, (col, met, rough) in enumerate(pal):
        path = Sdf.Path(f"/World/Looks/{name}_{k}"); mat = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path.AppendChild("shader")); sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col)); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(met); sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); made.append(mat)
    n = 0
    for m in [q for q in Usd.PrimRange(stage.GetPrimAtPath(root)) if q.IsA(UsdGeom.Mesh)]:
        h = abs(hash(str(m.GetParent().GetPath()))) % 12; k = 2 if h == 0 else (1 if h % 3 == 0 else 0)
        if name in TOP_ACCENT:
            r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(m).ComputeAlignedRange(); zc = (r.GetMin()[2] + r.GetMax()[2]) / 2; k = 2 if zc > _zlo + 0.75 * (_zhi - _zlo) else 0
        UsdShade.MaterialBindingAPI.Apply(m).Bind(made[k], UsdShade.Tokens.strongerThanDescendants); n += 1
    return n
def usd_pose(root, pose):
    """Sets joint drive targets straight on the USD joints (works when the articulation view is not available). Revolute targets are in degrees, prismatic in metres."""
    n = 0
    for q in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if q.IsA(UsdPhysics.RevoluteJoint) or q.IsA(UsdPhysics.PrismaticJoint):
            key = next((k for k in pose if q.GetName() == k or q.GetName().endswith(k)), None)
            if key is None:  # hold every other joint at zero so the robot does not fold under its own drives
                kind0 = "angular" if q.IsA(UsdPhysics.RevoluteJoint) else "linear"; d0 = UsdPhysics.DriveAPI.Apply(q, kind0); d0.CreateTargetPositionAttr(0.0); d0.CreateStiffnessAttr(4000.0); d0.CreateDampingAttr(400.0); d0.CreateMaxForceAttr(1e6); continue
            kind = "angular" if q.IsA(UsdPhysics.RevoluteJoint) else "linear"; dr = UsdPhysics.DriveAPI.Apply(q, kind)
            dr.CreateTargetPositionAttr(math.degrees(pose[key]) if kind == "angular" else float(pose[key])); dr.CreateStiffnessAttr(4000.0); dr.CreateDampingAttr(400.0); dr.CreateMaxForceAttr(1e6); n += 1
    return n
def measure(eye, c):
    """Renders with and without the robot and returns the share of the frame it fills and its centre offset (fractions of half width and half height), or None."""
    pitch, yw = look_at(eye, c); cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True)); [world.step(render=True) for _ in range(10)]
    im1 = cam.get_rgba()[:, :, :3].astype(float); img = UsdGeom.Imageable(stage.GetPrimAtPath("/World/robot")); img.MakeInvisible(); [world.step(render=True) for _ in range(6)]; im2 = cam.get_rgba()[:, :, :3].astype(float); img.MakeVisible(); [world.step(render=True) for _ in range(4)]
    ys, xs = np.nonzero(np.abs(im1 - im2).max(axis=2) > 28)
    if len(xs) < 80: return None
    x0, x1, y0, y1 = np.percentile(xs, 0.5), np.percentile(xs, 99.5), np.percentile(ys, 0.5), np.percentile(ys, 99.5)
    return max((x1 - x0) / W, (y1 - y0) / H), ((x0 + x1) / 2 - W / 2) / (W / 2), ((y0 + y1) / 2 - H / 2) / (H / 2)
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset(); stage = omni.usd.get_context().get_stage()
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); cam.set_focal_length(cam.get_horizontal_aperture() / 2 / math.tan(math.radians(55) / 2))
hfov = 2 * math.atan(cam.get_horizontal_aperture() / 2 / cam.get_focal_length()); vfov = 2 * math.atan(math.tan(hfov / 2) * H / W); os.makedirs(a.out, exist_ok=True)
def bounds(path):
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); los, his = [], []
    for q in Usd.PrimRange(stage.GetPrimAtPath(path)):  # union of visible meshes only, so invisible helper shapes do not widen the box
        if q.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(q).ComputeVisibility() != UsdGeom.Tokens.invisible and UsdGeom.Imageable(q).ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            r = bc.ComputeWorldBound(q).ComputeAlignedRange()
            if np.all(np.isfinite(r.GetMin())) and np.all(np.isfinite(r.GetMax())) and r.GetSize()[0] > 0: los.append(np.array(r.GetMin())); his.append(np.array(r.GetMax()))
    if not los:
        r = bc.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
    return np.min(los, axis=0), np.max(his, axis=0)
def fill_of(eye, c, lo, hi):
    f = c - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f); xs, ys = [], []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                d = np.array([x, y, z]) - eye; fd = d @ f; xs.append(d @ r / fd / math.tan(hfov / 2)); ys.append(d @ u / fd / math.tan(vfov / 2))
    return max((max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2)
def solve(c, lo, hi, az, el):
    dirv = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]); lo_d, hi_d = 0.3, 40.0
    for _ in range(40):
        mid = (lo_d + hi_d) / 2
        if fill_of(c + mid * dirv, c, lo, hi) > a.fill: lo_d = mid
        else: hi_d = mid
    return hi_d, dirv
REF = {"ratio": 1.0, "cc": None}
for name in (a.only.split(",") if a.only else list(rl.ROBOTS)):
    usd = rl.ROBOTS.get(name)
    if not usd or not (usd.startswith("http") or os.path.exists(usd)): print("missing", name, flush=True); continue
    add_reference_to_stage(usd_path=resolve(usd), prim_path="/World/robot")
    for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")):
        if q.HasAPI(UsdPhysics.RigidBodyAPI): PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateDisableGravityAttr(True)
    for _ in range(400):
        world.step(render=True); lo, hi = bounds("/World/robot")
        if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    else: print("empty bounds", name, flush=True); stage.RemovePrim("/World/robot"); continue
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot")); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -lo[2] + 0.02))
    if name.startswith("mj_") or name in STYLED_PLAIN:
        for _ in range(6):  # instanced prims ignore material bindings on their meshes: make them ordinary prims first
            changed = False
            for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")):
                if q.IsInstanceable(): q.SetInstanceable(False); changed = True
            if not changed: break
        print("styled meshes", style(stage, "/World/robot", name), flush=True)
    hide_lidar(stage); pose = POSES.get(name[3:], {}) if name.startswith("mj_") else EXTRA_POSE.get(name, {})
    root = next((str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")) if q.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
    applied = 0
    if pose and root:
        try:
            world.play(); [world.step(render=False) for _ in range(5)]; art = SingleArticulation(root); art.initialize()
            qv = np.array(art.get_joint_positions(), dtype=float); idx = {n: i for i, n in enumerate(art.dof_names)}; hit = 0
            print(name, "dof names", list(idx)[:12], flush=True)
            for jn, v in pose.items():
                k = jn if jn in idx else next((d for d in idx if d.endswith(jn) or jn in d), None)
                if k is not None: qv[idx[k]] = v; hit += 1
            art.set_joint_positions(qv); art.apply_action(ArticulationAction(joint_positions=qv)); [world.step(render=True) for _ in range(30)]
            lo, hi = bounds("/World/robot"); pos, quat = art.get_world_pose(); art.set_world_pose(position=pos + np.array([0, 0, -lo[2] + 0.02]), orientation=quat); [world.step(render=True) for _ in range(20)]
            applied = hit; print(name, "pose applied to", hit, "of", len(pose), "joints", flush=True)
        except Exception as ex: print("pose failed", name, ex, flush=True)
    if pose and applied == 0:
        world.play(); n_ = usd_pose("/World/robot", pose); [world.step(render=True) for _ in range(90)]; lo, hi = bounds("/World/robot"); print(name, "usd drive pose on", n_, "of", len(pose), "joints", flush=True)
    lo, hi = bounds("/World/robot")
    if name in LIFT:  # a flying robot hovers above the floor
        xf2 = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot")); [op.Set(op.Get() + Gf.Vec3d(0, 0, LIFT[name])) for op in xf2.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]; [world.step(render=True) for _ in range(10)]; lo, hi = bounds("/World/robot")
    c = (lo + hi) / 2
    for tag, az, el in (("front34", 35, 17), ("side", 90, 8), ("front", 0, 10), ("right34", -35, 17), ("high34", 40, 32)):
        d, dirv = solve(c, lo, hi, math.radians(az), math.radians(el)); d0 = d; cc = c.copy()
        for it in range(3):  # refine from what is really in the picture: set the distance for the wanted fill and put the robot at the centre
            m = measure(cc + d * dirv, cc)
            if m is None: break
            fl, dx, dy = m; f_ = -dirv; r_ = np.cross(f_, [0, 0, 1.0]); r_ /= np.linalg.norm(r_); u_ = np.cross(r_, f_)
            cc = cc + r_ * dx * d * math.tan(hfov / 2) - u_ * dy * d * math.tan(vfov / 2); d = float(np.clip(d * fl / a.fill, 0.3 * d0, 3 * d0))
        REF["ratio"] = d / d0; REF["cc"] = cc; eye = cc + d * dirv; pitch, yw = look_at(eye, cc)
        cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
        for att in range(5):
            [world.step(render=True) for _ in range(6 * (1 + 3 * att))]; rgba = cam.get_rgba()
            if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 25 and float((rgba[:, :, :3].max(axis=2) < 6).mean()) < 0.04: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(a.out, f"{name}_{tag}.png")); print("saved", name, tag, "dist", round(d, 2), flush=True); break
        else: print("rejected", name, tag, flush=True)
    if a.orbit:
        import subprocess, shutil
        fd = os.path.join(a.out, f"orbit_{name}"); os.makedirs(fd, exist_ok=True)
        for k in range(a.orbit):
            d, dirv = solve(c, lo, hi, math.radians(15 + 120 * k / a.orbit), math.radians(17)); d *= REF["ratio"]; ca = REF["cc"] if REF["cc"] is not None else c; eye = ca + d * dirv; pitch, yw = look_at(eye, ca)
            cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True)); [world.step(render=True) for _ in range(4)]
            Image.fromarray(cam.get_rgba()[:, :, :3].astype(np.uint8)).save(os.path.join(fd, f"f_{k:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", os.path.join(fd, "f_%04d.png"), "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libvpx-vp9", "-b:v", "1100k", "-an", os.path.join(a.out, f"{name}_orbit.webm")])
        print("orbit", name, os.path.getsize(os.path.join(a.out, f"{name}_orbit.webm")) // 1024, "KB", flush=True); shutil.rmtree(fd)
    world.stop(); stage.RemovePrim("/World/robot")
print("DONE", flush=True); app.close()
