"""One Isaac Sim RTX picture with robots of every kind standing together in a room: biped, quadruped, mobile base and arm. Nothing is simulated, the robots are only placed.
Run with the Isaac Sim python:  HERO_LOOK=room python robot_lineup.py --out ~/isaac_demos/lineup [--pt]"""
import argparse, os
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/lineup")); p.add_argument("--pt", action="store_true"); args, _ = p.parse_known_args()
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
from framing import fit_distance, hide_lidar
from camera_rig import look_at
S = os.path.expanduser("~/isaac_demos/scenes")
LINEUP = [("g1", "/nvidia_robots2/g1/g1.usd"), ("h1", "/nvidia_robots2/h1/h1.usd"), ("spot", "/nvidia_robots/BostonDynamics_spot_spot/spot.usd"), ("go2", "/nvidia_robots/Unitree_Go2_go2/go2.usd"),
          ("jackal", "/nvidia_robots2/jackal/jackal.usd"), ("dingo", "/nvidia_robots2/dingo/dingo.usd"), ("franka", "/nvidia_robots2/franka/franka.usd"), ("gen3", "/nvidia_robots/Kinova_Gen3_gen3n7_instanceable/gen3n7_instanceable.usd")]
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset()
stage = omni.usd.get_context().get_stage()
if args.pt:
    import carb.settings; st = carb.settings.get_settings(); st.set("/rtx/rendermode", "PathTracing"); st.set("/rtx/pathtracing/spp", 1); st.set("/rtx/pathtracing/totalSpp", 128); st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
def bounds(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
def wait_bounds(path):
    for _ in range(400):
        world.step(render=True); lo, hi = bounds(path)
        if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    return lo, hi
ROWS = {0: [], 1: []}  # back row: legged robots, front row: mobile bases and arms
for i, (name, rel) in enumerate(LINEUP): ROWS[0 if i < 4 else 1].append((name, rel))
ROW_Y = {0: 0.9, 1: -0.9}; widths = []; placed = []
for r in (0, 1):
    x = 0.0
    for name, rel in ROWS[r]:
        path = f"/World/{name}"; add_reference_to_stage(usd_path=resolve(S + rel), prim_path=path)
        lo, hi = wait_bounds(path)
        if not np.all(np.isfinite(lo)): print("no bounds", name, flush=True); stage.RemovePrim(path); continue
        w = max(hi[0] - lo[0], hi[1] - lo[1], 0.5); xf = UsdGeom.Xformable(stage.GetPrimAtPath(path)); xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(x + w / 2 - (lo[0] + hi[0]) / 2, ROW_Y[r] - (lo[1] + hi[1]) / 2, -lo[2])); xf.AddRotateZOp().Set(0.0)
        placed.append((name, x + w / 2, hi[2] - lo[2])); print("placed", name, round(w, 2), round(hi[2] - lo[2], 2), flush=True); x += w + 0.35
    widths.append(x)
total = max(widths); hide_lidar(stage)
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); os.makedirs(args.out, exist_ok=True)
SETTLE = 120 if args.pt else 10
for tag, (dz, dist, el) in {"wide": (0.0, 1.35, 12), "high": (0.0, 1.45, 28)}.items():
    c = np.array([total / 2, 0.0, 0.5]); a, e = np.radians(-90 + (15 if tag == "high" else 0)), np.radians(el)
    eye = c + fit_distance(cam, (total, 2.4, 2.0)) * (dist / 1.4) * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    pitch, yw = look_at(eye, c); cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
    [world.step(render=True) for _ in range(SETTLE)]; rgba = cam.get_rgba()
    if rgba is not None and rgba.size: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(args.out, f"lineup_{tag}.png")); print("saved", tag, flush=True)
import subprocess, shutil  # slow camera orbit around the group, then a GIF
fdir = os.path.join(args.out, "orbit_frames"); os.makedirs(fdir, exist_ok=True); NF = 60; c = np.array([total / 2, 0.0, 0.5])
for k in range(NF):
    a, e = np.radians(-125 + 70 * k / NF), np.radians(16); eye = c + fit_distance(cam, (total, 2.4, 2.0)) * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    pitch, yw = look_at(eye, c); cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
    for attempt in range(3):
        [world.step(render=True) for _ in range(SETTLE * (1 + 2 * attempt))]; rgba = cam.get_rgba()
        if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 25: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fdir, f"f_{k:04d}.png")); break
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fdir, "f_%04d.png"), "-vf", "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", os.path.join(args.out, "lineup_orbit.gif")])
shutil.rmtree(fdir); print("saved orbit gif", flush=True)
print("DONE", flush=True); app.close()
