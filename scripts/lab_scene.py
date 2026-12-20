"""A lab scene in Isaac Sim: NVIDIA Simple Room, a plain box table with coloured blocks and a bin, and a robot standing on the table.
Nothing is simulated. It takes still pictures from several angles and a slow camera orbit that becomes a GIF.
Run with the Isaac Sim python:  HERO_LOOK=office python lab_scene.py --out ~/isaac_demos/lab_scene [--pt]"""
import argparse, os, subprocess
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/lab_scene")); p.add_argument("--robots", default="franka,gen3,tm12"); p.add_argument("--pt", action="store_true"); p.add_argument("--frames", type=int, default=72)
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
POSE_TABLE = {"xarm7": _mp.get("ufactory_xarm7", {}), "ur5e": {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.3, "elbow_joint": 1.7, "wrist_1_joint": -1.9, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0}}
def put(path, pos, yaw=0.0):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path)); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos])); xf.AddRotateZOp().Set(float(yaw))
from isaacsim.core.api.objects import FixedCuboid  # plain box table, no outside assets
TOPZ = 0.75; tc = np.array([0.0, 0.0, 0.0]); top = TOPZ
world.scene.add(FixedCuboid(prim_path="/World/table_top", name="table_top", position=np.array([0.0, 0.0, TOPZ - 0.02]), scale=np.array([1.4, 0.9, 0.04]), color=np.array([0.55, 0.38, 0.25])))
for i, (lx, ly) in enumerate(((-0.65, -0.4), (-0.65, 0.4), (0.65, -0.4), (0.65, 0.4))):
    world.scene.add(FixedCuboid(prim_path=f"/World/table_leg{i}", name=f"table_leg{i}", position=np.array([lx, ly, (TOPZ - 0.04) / 2]), scale=np.array([0.05, 0.05, TOPZ - 0.04]), color=np.array([0.2, 0.2, 0.22])))
for i, (blk, dx, dy) in enumerate((("red_block", 0.28, -0.18), ("green_block", 0.4, 0.0), ("blue_block", 0.28, 0.18), ("yellow_block", 0.5, 0.2))):
    add_reference_to_stage(usd_path=B + f"Blocks/{blk}.usd", prim_path=f"/World/blk{i}"); [world.step(render=True) for _ in range(2)]
    put(f"/World/blk{i}", (tc[0] + dx, tc[1] + dy, top + 0.026), 20 * i)
add_reference_to_stage(usd_path=B + "KLT_Bin/small_KLT.usd", prim_path="/World/bin"); [world.step(render=True) for _ in range(2)]; put("/World/bin", (tc[0] + 0.5, tc[1] - 0.3, top), 0)
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); os.makedirs(args.out, exist_ok=True)
def shot(eye, tgt, path):
    pitch, yw = look_at(np.array(eye), np.array(tgt)); cam.set_world_pose(position=np.array(eye), orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
    for attempt in range(4):  # a dark frame means the materials were still loading: wait longer and take it again
        [world.step(render=True) for _ in range(SETTLE * (1 + 3 * attempt))]; rgba = cam.get_rgba()
        if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 25:
            Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(path); return True
    print("dark frame, not saved", path, flush=True); return False
for name in args.robots.split(","):
    if not os.path.exists(ROBOTS[name]): print("missing", name, flush=True); continue
    add_reference_to_stage(usd_path=resolve(ROBOTS[name]), prim_path="/World/robot")
    rlo, rhi = wait_bounds("/World/robot")
    if not np.all(np.isfinite(rlo)): print("no bounds", name, flush=True); stage.RemovePrim("/World/robot"); continue
    put("/World/robot", (tc[0] - 0.4 - (rlo[0] + rhi[0]) / 2, tc[1] - (rlo[1] + rhi[1]) / 2, top - rlo[2]), 0)  # base centre on the table, bottom on the table top
    pose = POSE_TABLE.get(name)
    if pose:  # ready pose through the articulation, gravity off so nothing falls
        try:
            from pxr import UsdPhysics, PhysxSchema
            from isaacsim.core.prims import SingleArticulation
            from isaacsim.core.utils.types import ArticulationAction
            for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")):
                if q.HasAPI(UsdPhysics.RigidBodyAPI): PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateDisableGravityAttr(True)
            root = next(str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")) if q.HasAPI(UsdPhysics.ArticulationRootAPI))
            world.play(); [world.step(render=False) for _ in range(5)]; art = SingleArticulation(root); art.initialize(); qv = np.array(art.get_joint_positions(), dtype=float); idx = {n: i for i, n in enumerate(art.dof_names)}
            for jn, v in pose.items():
                if jn in idx: qv[idx[jn]] = v
            art.set_joint_positions(qv); art.apply_action(ArticulationAction(joint_positions=qv)); [world.step(render=True) for _ in range(30)]
            plo, phi = wait_bounds("/World/robot"); pos, quat = art.get_world_pose()
            art.set_world_pose(position=pos + np.array([tc[0] - 0.4 - (plo[0] + phi[0]) / 2, tc[1] - (plo[1] + phi[1]) / 2, top - plo[2]]), orientation=quat); [world.step(render=True) for _ in range(20)]
            print(name, "ready pose applied", flush=True)
        except Exception as ex: print("pose failed", name, ex, flush=True)
    rlo, rhi = wait_bounds("/World/robot"); d = float(np.linalg.norm(rhi - rlo)); c = np.array([tc[0] + 0.05, tc[1], (rlo[2] + rhi[2]) / 2 - 0.05]); print(name, "robot bounds", rlo, rhi, flush=True)
    base = fit_distance(cam, rhi - rlo); print(name, 'frame distance', round(base, 2), flush=True)
    for tag, (az, el, dist) in {"front34": (-35, 18, 1.9), "side": (-90, 10, 1.9), "high": (-55, 38, 1.7), "close": (-25, 14, 1.2)}.items():
        a, e = np.radians(az), np.radians(el); eye = c + base * (dist / 1.9) * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])  # distance follows the robot size
        print(name, tag, shot(eye, c, os.path.join(args.out, f"{name}_{tag}.png")), flush=True)
    fdir = os.path.join(args.out, f"orbit_{name}"); os.makedirs(fdir, exist_ok=True)
    for k in range(args.frames):  # slow camera orbit around the table
        a = np.radians(-100 + 80 * k / args.frames); e = np.radians(20); eye = c + base * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        shot(eye, c, os.path.join(fdir, f"f_{k:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%04d.png"), "-vf", "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, f"{name}_orbit.gif")])
    import shutil; shutil.rmtree(fdir); world.stop(); stage.RemovePrim("/World/robot")
print("DONE", flush=True); app.close()
