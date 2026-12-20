"""One robot at a time in an Isaac Sim world, its joints moving through a slow scripted sweep while the camera circles it, saved as a GIF.
The motion is a sine sweep around the default pose, not a walking or learned controller.
Run with the Isaac Sim python:  HERO_LOOK=warehouse python robot_motion.py --only franka,go2 --out ~/isaac_demos/robot_motion"""
import argparse, os, glob, sys
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/robot_motion")); p.add_argument("--only", default="franka"); p.add_argument("--frames", type=int, default=60)
p.add_argument("--amp", type=float, default=0.35, help="sweep size as a fraction of each joint range"); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf, PhysxSchema
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
from isaacsim.core.prims import SingleArticulation
import hero_look
from nv_assets import resolve
from framing import fit_distance, hide_lidar
from camera_rig import look_at
sys.argv = sys.argv[:1]
import importlib.util
spec = importlib.util.spec_from_file_location("rs_lists", os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_lists.py")); rl = importlib.util.module_from_spec(spec); spec.loader.exec_module(rl)
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset(); stage = omni.usd.get_context().get_stage()
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0); os.makedirs(args.out, exist_ok=True)
def bounds(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
for name in args.only.split(","):
    usd = rl.ROBOTS.get(name)
    if not usd or not os.path.exists(usd): print("missing", name, flush=True); continue
    add_reference_to_stage(usd_path=resolve(usd), prim_path="/World/robot")
    for _ in range(400):
        world.step(render=True); lo, hi = bounds("/World/robot")
        if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    else: print("empty bounds", name, flush=True); stage.RemovePrim("/World/robot"); continue
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot")); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -lo[2] + 0.02))
    hide_lidar(stage); size = hi - lo; c = (lo + hi) / 2 + np.array([0, 0, -lo[2]]); dist = fit_distance(cam, size)
    for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")):  # no gravity: legged bodies stay standing while the joints move
        if q.HasAPI(UsdPhysics.RigidBodyAPI): PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateDisableGravityAttr(True)
    root = next((str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")) if q.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
    art = None
    if root:
        try:
            world.reset(); art = SingleArticulation(root); art.initialize(); world.play()
        except Exception as ex: print("no articulation", name, ex, flush=True); art = None
    if art is not None and art.num_dof:
        q0 = np.array(art.get_joint_positions(), dtype=float); lim = art.get_dof_limits() if hasattr(art, "get_dof_limits") else None
        span = np.clip((lim[:, 1] - lim[:, 0]) if lim is not None else np.full(art.num_dof, 2.0), 0.0, 2.0)
        if max(size) < 1.3 or name in ('h1', 'g1'): span = np.minimum(span, 0.52)  # legs and humanoids: about plus or minus 15 degrees around standing
        phase = np.linspace(0, np.pi, art.num_dof); print(name, "dof", art.num_dof, flush=True)
    else: print(name, "no joints, camera only", flush=True)
    frames = []
    for k in range(args.frames):
        t = 2 * np.pi * k / args.frames
        if art is not None and art.num_dof:
            from isaacsim.core.utils.types import ArticulationAction
            art.apply_action(ArticulationAction(joint_positions=q0 + args.amp * span / 2 * np.sin(t + phase)))
        if art is not None:  # keep the body where it is: no drift while the legs move
            try: art.set_linear_velocity(np.zeros(3)); art.set_angular_velocity(np.zeros(3))
            except Exception: pass
        a, e = np.radians(-110 + 70 * k / args.frames), np.radians(22 if max(size) > 1.0 else 38)
        eye = c + dist * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); pitch, yw = look_at(eye, c)
        cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
        for _ in range(4):
            world.step(render=True)
            if art is not None:
                try: art.set_linear_velocity(np.zeros(3)); art.set_angular_velocity(np.zeros(3))
                except Exception: pass
        rgba = cam.get_rgba()
        if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 25: frames.append(Image.fromarray(rgba[:, :, :3].astype(np.uint8)))
    if len(frames) > 10:
        import subprocess, shutil
        fd = os.path.join(args.out, f"_{name}_frames"); os.makedirs(fd, exist_ok=True)
        for i, fr in enumerate(frames): fr.save(os.path.join(fd, f"f_{i:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", os.path.join(fd, "f_%04d.png"), "-c:v", "libvpx-vp9", "-b:v", "1500k", "-pix_fmt", "yuv420p", os.path.join(args.out, f"{name}_motion.webm")]); shutil.rmtree(fd)
        small = [fr.resize((640, 360)).convert("P", palette=Image.ADAPTIVE, colors=128) for fr in frames]
        small[0].save(os.path.join(args.out, f"{name}_motion.gif"), save_all=True, append_images=small[1:], duration=83, loop=0); print("saved", name, len(frames), flush=True)
        frames[len(frames) // 2].save(os.path.join(args.out, f"{name}_motion_mid.png"))
    else: print("too few frames", name, len(frames), flush=True)
    world.stop(); stage.RemovePrim("/World/robot")
print("DONE", flush=True); app.close()
