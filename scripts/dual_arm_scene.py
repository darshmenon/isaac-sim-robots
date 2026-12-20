"""Two arms facing each other across one table (dual-arm layout). Based on lab_scene.py. Pairs like franka+franka,ur5e+ur5e,gen3+tm12.

A lab scene in Isaac Sim: NVIDIA Simple Room, a plain box table with coloured blocks and a bin, and a robot standing on the table.
Nothing is simulated. It takes still pictures from several angles and a slow camera orbit that becomes a GIF.
Run with the Isaac Sim python:  HERO_LOOK=office python lab_scene.py --out ~/isaac_demos/lab_scene [--pt]"""
import argparse, os, subprocess
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/dual_arm")); p.add_argument("--robots", default="franka+franka,ur5e+ur5e,gen3+tm12"); p.add_argument("--pt", action="store_true"); p.add_argument("--frames", type=int, default=48)
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
import omni.usd
from pxr import Usd, UsdGeom, Gf
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
import hero_look
from nv_assets import resolve
from framing import fit_distance
from camera_rig import look_at
B = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Props/"
S = os.path.expanduser("~/isaac_demos/scenes")
ROBOTS = {"franka": S + "/nvidia_robots2/franka/franka.usd", "gen3": S + "/nvidia_robots/Kinova_Gen3_gen3n7_instanceable/gen3n7_instanceable.usd", "tm12": S + "/nvidia_robots/Techman_TM12_tm12/tm12.usd", "ur5e": S + "/usd_ur5e/ur5e.usda", "xarm7": S + "/usd_menagerie/ufactory_xarm7/xarm7.usda"}
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset()
stage = omni.usd.get_context().get_stage()
if args.pt:
    import carb.settings; st = carb.settings.get_settings(); st.set("/rtx/rendermode", "PathTracing"); st.set("/rtx/pathtracing/spp", 1); st.set("/rtx/pathtracing/totalSpp", 96); st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
SETTLE = 110 if args.pt else 8
def bounds(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())
def wait_bounds(path, tries=400):  # the robot files load in the background from local and remote layers, so wait until the bounding box is real
    for _ in range(tries):
        world.step(render=True)
        lo, hi = bounds(path)
        if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.linalg.norm(hi - lo) > 1e-3: return lo, hi
    return lo, hi

import json
_pj = os.path.expanduser(os.environ.get("POSES_JSON", "")); _mp = json.load(open(_pj)) if _pj and os.path.exists(_pj) else {}
POSE_TABLE = {"franka": {"panda_joint1": 0.3, "panda_joint2": 0.65, "panda_joint3": 0.0, "panda_joint4": -1.9, "panda_joint5": 0.0, "panda_joint6": 2.5, "panda_joint7": 0.8, "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
  "tm12": {"shoulder_1_joint": 0.3, "shoulder_2_joint": -0.9, "elbow_joint": 1.9, "wrist_1_joint": -1.0, "wrist_2_joint": 1.57, "wrist_3_joint": 0.0},
  "gen3": {"joint_1": 0.3, "joint_2": 0.9, "joint_3": 0.0, "joint_4": 1.9, "joint_5": 0.0, "joint_6": 0.9, "joint_7": 1.57},
  "xarm7": _mp.get("ufactory_xarm7", {}), "ur5e": {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.3, "elbow_joint": 1.7, "wrist_1_joint": -1.9, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0}}
def put(path, pos, yaw=0.0):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path)); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos])); xf.AddRotateZOp().Set(float(yaw))
from isaacsim.core.api.objects import FixedCuboid  # plain box table, no outside assets
TOPZ = 0.75; tc = np.array([0.0, 0.0, 0.0]); top = TOPZ
world.scene.add(FixedCuboid(prim_path="/World/table_top", name="table_top", position=np.array([0.0, 0.0, TOPZ - 0.02]), scale=np.array([1.8, 0.9, 0.04]), color=np.array([0.55, 0.38, 0.25])))
for i, (lx, ly) in enumerate(((-0.85, -0.4), (-0.85, 0.4), (0.85, -0.4), (0.85, 0.4))):
    world.scene.add(FixedCuboid(prim_path=f"/World/table_leg{i}", name=f"table_leg{i}", position=np.array([lx, ly, (TOPZ - 0.04) / 2]), scale=np.array([0.05, 0.05, TOPZ - 0.04]), color=np.array([0.2, 0.2, 0.22])))
for i, (blk, dx, dy) in enumerate((("red_block", -0.1, -0.15), ("green_block", 0.0, 0.0), ("blue_block", 0.1, 0.15), ("yellow_block", 0.12, -0.12))):
    add_reference_to_stage(usd_path=B + f"Blocks/{blk}.usd", prim_path=f"/World/blk{i}"); [world.step(render=True) for _ in range(2)]
    put(f"/World/blk{i}", (tc[0] + dx, tc[1] + dy, top + 0.026), 20 * i)
add_reference_to_stage(usd_path=B + "KLT_Bin/small_KLT.usd", prim_path="/World/bin"); [world.step(render=True) for _ in range(2)]; put("/World/bin", (tc[0] + 0.0, tc[1] + 0.3, top), 0)
PM = os.path.expanduser("~/isaac_demos/scenes/polyhaven_models3")
def prop(i, folder, height, x, y, z, yaw=0.0):  # robotics-lab furniture and tools, scaled to a real-world height and set on the floor or table
    prim = f"/World/lab{i}"; add_reference_to_stage(usd_path=f"{PM}/{folder}/{folder}_1k.usdc", prim_path=prim); lo, hi = wait_bounds(prim, 300)
    h = max(float(hi[2] - lo[2]), 1e-3); k = height / h; cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(prim)); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(x - cx * k, y - cy * k, z - lo[2] * k)); xf.AddRotateZOp().Set(float(yaw)); xf.AddScaleOp().Set(Gf.Vec3f(k, k, k))
    for _ in range(5): world.step(render=True)
    lo2, hi2 = bounds(prim); got = float(hi2[2] - lo2[2]); print('prop', folder, 'raw height', round(h, 3), 'now', round(got, 3), flush=True)
    if not (0.5 * height < got < 2.0 * height): stage.RemovePrim(prim); print('prop removed, size wrong', folder, flush=True)  # a half-loaded file gave a wrong box: leave the prop out instead of showing a giant one
for i, a in enumerate((("Shelf_01", 1.9, -0.9, 1.6, 90), ("Shelf_01", 1.9, 0.3, 1.6, 90), ("drawer_cabinet", 0.9, 1.4, 1.6, 180))):
    try: prop(i, a[0], a[1], a[2], a[3], (top if a[0] in ("desk_lamp_arm_01", "adjustable_wrench") else 0.0), a[4])
    except Exception as ex: print("prop failed", a[0], ex, flush=True)
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); os.makedirs(args.out, exist_ok=True)
def shot(eye, tgt, path):
    pitch, yw = look_at(np.array(eye), np.array(tgt)); cam.set_world_pose(position=np.array(eye), orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
    for attempt in range(4):  # a dark frame means the materials were still loading: wait longer and take it again
        [world.step(render=True) for _ in range(SETTLE * (1 + 3 * attempt))]; rgba = cam.get_rgba()
        if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 25:
            Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(path); return True
    print("dark frame, not saved", path, flush=True); return False
def free_base(prim):  # some arm files weld the base to the world with a fixed joint at the file's own origin; that keeps the arm on the floor whatever the prim translate says, so switch that joint off (gravity is off while posed)
    from pxr import UsdPhysics
    n = 0
    for q in Usd.PrimRange(stage.GetPrimAtPath(prim)):
        if q.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(q)
            if not j.GetBody0Rel().GetTargets() or not j.GetBody1Rel().GetTargets(): j.CreateJointEnabledAttr().Set(False); n += 1
    print("free_base", prim, "world joints switched off:", n, flush=True)
def place(prim, name, side):
    add_reference_to_stage(usd_path=resolve(ROBOTS[name]), prim_path=prim); free_base(prim) if name in POSE_TABLE else None; lo, hi = wait_bounds(prim)
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    put(prim, (side * 0.6 - cx * (1 if side < 0 else -1), -cy, top - lo[2]), 0 if side < 0 else 180)
    for _ in range(10): world.step(render=True)
    l2, h2 = bounds(prim)  # the file may carry its own offset that the first guess missed, so measure after placing and correct the position once
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(prim)); tr = [o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate][0]; cur = np.array(tr.Get())
    tr.Set(Gf.Vec3d(*(cur + np.array([side * 0.6 - (l2[0] + h2[0]) / 2, -(l2[1] + h2[1]) / 2, top - l2[2]])))); [world.step(render=True) for _ in range(5)]; l2, h2 = bounds(prim); print('arm', name, 'size after placing', np.round(h2 - l2, 2), 'centre', np.round((h2 + l2) / 2, 2), flush=True)
    pose = POSE_TABLE.get(name)
    if pose:  # joint pose through the articulation (gravity off), then put the posed arm back on the table
        try:
            from pxr import UsdPhysics, PhysxSchema
            from isaacsim.core.prims import SingleArticulation
            from isaacsim.core.utils.types import ArticulationAction
            for q in Usd.PrimRange(stage.GetPrimAtPath(prim)):
                if q.HasAPI(UsdPhysics.RigidBodyAPI): PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateDisableGravityAttr(True)
            rootp = next(str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath(prim)) if q.HasAPI(UsdPhysics.ArticulationRootAPI))
            world.play(); [world.step(render=False) for _ in range(5)]; art = SingleArticulation(rootp); art.initialize(); qv = np.array(art.get_joint_positions(), dtype=float); idx = {n: k for k, n in enumerate(art.dof_names)}
            for jn, v in pose.items():
                if jn in idx: qv[idx[jn]] = v
            art.set_joint_positions(qv); art.apply_action(ArticulationAction(joint_positions=qv)); [world.step(render=True) for _ in range(30)]
            from isaacsim.core.utils.rotations import euler_angles_to_quat as _eq
            yq = _eq(np.array([0.0, 0.0, 0.0 if side < 0 else 180.0]), degrees=True)  # the physics body keeps the pose it had when the sim started, so set position and facing through the articulation itself
            pos0, _q0 = art.get_world_pose(); art.set_world_pose(position=pos0, orientation=yq); [world.step(render=True) for _ in range(10)]
            for _it in range(5):  # measure, shift, settle: repeat until the base sits on the table top and the arm is centred on its side
                [world.step(render=True) for _ in range(12)]; pl, ph = wait_bounds(prim); pos1, _q1 = art.get_world_pose()
                dv = np.array([side * 0.6 - (pl[0] + ph[0]) / 2, -(pl[1] + ph[1]) / 2, top - pl[2]])
                if np.abs(dv).max() < 0.01: break
                art.set_world_pose(position=pos1 + dv, orientation=yq); art.set_joint_positions(qv); art.apply_action(ArticulationAction(joint_positions=qv))
                try: art.set_linear_velocity(np.zeros(3)); art.set_angular_velocity(np.zeros(3)); art.set_joint_velocities(np.zeros_like(qv))
                except Exception: pass
            print(name, "posed, bottom z", round(float(bounds(prim)[0][2]), 3), flush=True)
        except Exception as ex: print("pose failed", name, ex, flush=True)
for pair in args.robots.split(","):
    a_, b_ = pair.split("+")
    if not (os.path.exists(ROBOTS[a_]) and os.path.exists(ROBOTS[b_])): print("missing", pair, flush=True); continue
    place("/World/armL", a_, -1); place("/World/armR", b_, 1)
    wait_bounds("/World"); _l1, _h1 = bounds("/World/armL"); _l2, _h2 = bounds("/World/armR"); lo, hi = np.minimum(_l1, _l2), np.maximum(_h1, _h2)
    c = (lo + hi) / 2; base = 1.7 * float(np.linalg.norm(hi - lo)); name = pair.replace("+", "_")
    if float(np.linalg.norm(hi - lo)) > 3.0 or abs(float(lo[2]) - top) > 0.15: print('WARN arms not on the table', name, np.round(lo, 2), np.round(hi, 2), flush=True); c = np.array([0.0, 0.0, top + 0.3]); base = 2.4  # frame both arms: aim at the middle of their joint bounding box, distance from its size
    print(name, "bounds", lo, hi, flush=True)
    for tag, (az, el, dist) in {"front34": (-35, 16, 1.0), "side": (-90, 6, 1.0), "high": (-60, 35, 0.9), "close": (-30, 12, 0.6)}.items():
        a, e = np.radians(az), np.radians(el); eye = c + base * dist * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        print(name, tag, shot(eye, c, os.path.join(args.out, f"{name}_{tag}.png")), flush=True)
    fdir = os.path.join(args.out, f"orbit_{name}"); os.makedirs(fdir, exist_ok=True)
    for k in range(args.frames):
        a = np.radians(-100 + 80 * k / args.frames); e = np.radians(20); eye = c + base * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        shot(eye, c, os.path.join(fdir, f"f_{k:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%04d.png"), "-vf", "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, f"{name}_orbit.gif")])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%04d.png"), "-vf", "scale=1280:720:flags=lanczos", "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "34", "-row-mt", "1", os.path.join(args.out, f"{name}_orbit.webm")])  # 1280x720 VP9 clip next to the GIF
    import shutil; shutil.rmtree(fdir); stage.RemovePrim("/World/armL"); stage.RemovePrim("/World/armR")
print("DONE", flush=True); app.close()
