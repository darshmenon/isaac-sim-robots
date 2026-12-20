"""Still pictures of legged robots standing on box stairs and rough blocks in Isaac Sim. Nothing is simulated: the robot is only placed, so these pictures say nothing about climbing.
Run with the Isaac Sim python:  HERO_LOOK=outdoor python stairs_scene.py --out ~/isaac_demos/stairs_scene [--pt]"""
import argparse, os
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/stairs_scene")); p.add_argument("--pt", action="store_true"); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
import omni.usd
from pxr import Usd, UsdGeom, Gf
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
import hero_look
from nv_assets import resolve
from framing import fit_distance
from camera_rig import look_at
S = os.path.expanduser("~/isaac_demos/scenes")
ROBOTS = {"go2": S + "/nvidia_robots/Unitree_Go2_go2/go2.usd", "spot": S + "/nvidia_robots/BostonDynamics_spot_spot/spot.usd", "a1": S + "/nvidia_robots2/a1/a1.usd"}
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset()
stage = omni.usd.get_context().get_stage()
if args.pt:
    import carb.settings; st = carb.settings.get_settings(); st.set("/rtx/rendermode", "PathTracing"); st.set("/rtx/pathtracing/spp", 1); st.set("/rtx/pathtracing/totalSpp", 96); st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
SETTLE = 110 if args.pt else 8
STEP_H, STEP_D, N = 0.12, 0.35, 6  # step height 12 cm, depth 35 cm, six steps up
for i in range(N):
    world.scene.add(FixedCuboid(prim_path=f"/World/step{i}", name=f"step{i}", position=np.array([1.0 + STEP_D * (i + 0.5), 0.0, STEP_H * (i + 1) / 2]), scale=np.array([STEP_D, 1.8, STEP_H * (i + 1)]), color=np.array([0.62, 0.6, 0.57])))
world.scene.add(FixedCuboid(prim_path="/World/landing", name="landing", position=np.array([1.0 + STEP_D * N + 0.6, 0.0, STEP_H * N / 2]), scale=np.array([1.2, 1.8, STEP_H * N]), color=np.array([0.62, 0.6, 0.57])))
rng = np.random.default_rng(0)
for i in range(18):  # rough blocks on the left side
    x, y = rng.uniform(-0.2, 2.6), rng.uniform(-2.6, -0.8); h = rng.uniform(0.03, 0.14)
    world.scene.add(FixedCuboid(prim_path=f"/World/rough{i}", name=f"rough{i}", position=np.array([x, y, h / 2]), scale=np.array([rng.uniform(0.25, 0.5), rng.uniform(0.25, 0.5), h]), color=np.array([0.5, 0.47, 0.44]), orientation=euler_angles_to_quat(np.array([0, 0, rng.uniform(0, 90)]), degrees=True)))
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); os.makedirs(args.out, exist_ok=True)
def bounds(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
def shot(eye, tgt, path):
    pitch, yw = look_at(np.array(eye), np.array(tgt)); cam.set_world_pose(position=np.array(eye), orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
    [world.step(render=True) for _ in range(SETTLE)]; rgba = cam.get_rgba()
    if rgba is not None and rgba.size: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(path); return True
    return False
for name, usd in ROBOTS.items():
    if not os.path.exists(usd): print("missing", name, flush=True); continue
    add_reference_to_stage(usd_path=resolve(usd), prim_path="/World/robot")
    for _ in range(400):
        world.step(render=True); lo, hi = bounds("/World/robot")
        if np.all(np.isfinite(lo)) and np.linalg.norm(hi - lo) > 1e-3: break
    if not np.all(np.isfinite(lo)): print("no bounds", name, flush=True); stage.RemovePrim("/World/robot"); continue
    for spot, (x, z0) in {"foot": (0.5, 0.0), "step3": (1.0 + STEP_D * 2.5, STEP_H * 3)}.items():
        xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot")); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(x, 0, z0 - lo[2]))
        c = np.array([x + 0.4, 0.0, z0 + (hi[2] - lo[2]) / 2]); d = float(np.linalg.norm(hi - lo))
        for tag, (az, el) in {"front34": (-40, 14), "side": (-90, 8)}.items():
            a, e = np.radians(az), np.radians(el); eye = c + fit_distance(cam, hi - lo) * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            print(name, spot, tag, shot(eye, c, os.path.join(args.out, f"{name}_{spot}_{tag}.png")), flush=True)
    stage.RemovePrim("/World/robot")
print("DONE", flush=True); app.close()
