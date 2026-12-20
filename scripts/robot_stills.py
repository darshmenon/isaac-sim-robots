"""Takes still pictures of robot USD files from good angles inside an Isaac Sim room. Nothing is simulated, the robot is only drawn.
Run with the Isaac Sim python:  HERO_LOOK=room python robot_stills.py --out ~/isaac_demos/robot_stills  [--only spot,go2]"""
import argparse, os, glob
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/robot_stills")); p.add_argument("--only", default=""); p.add_argument("--pt", action="store_true", help="path traced render, slow but with real global illumination"); args, _ = p.parse_known_args()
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
from framing import fit_distance, hide_lidar, style_robot
from camera_rig import look_at
S = os.path.expanduser("~/isaac_demos/scenes")
ROBOTS = {  # name: usd file
    "op3": S + "/usd_op3/robotis_op3.usda", "omx": S + "/usd_omx/omx_f.usda",
    "spot": S + "/nvidia_robots/BostonDynamics_spot_spot/spot.usd", "go2": S + "/nvidia_robots/Unitree_Go2_go2/go2.usd",
    "ridgeback_ur5": S + "/nvidia_robots/Clearpath_RidgebackUr_ridgeback_ur5/ridgeback_ur5.usd",
    "gen3": S + "/nvidia_robots/Kinova_Gen3_gen3n7_instanceable/gen3n7_instanceable.usd", "tm12": S + "/nvidia_robots/Techman_TM12_tm12/tm12.usd",
    "h1": S + "/nvidia_robots2/h1/h1.usd", "g1": S + "/nvidia_robots2/g1/g1.usd", "a1": S + "/nvidia_robots2/a1/a1.usd", "franka": S + "/nvidia_robots2/franka/franka.usd",
    "jackal": S + "/nvidia_robots2/jackal/jackal.usd", "dingo": S + "/nvidia_robots2/dingo/dingo.usd", "rizon4": S + "/nvidia_robots2/flexiv_rizon4/flexiv_rizon4.usd",
    "crx10": S + "/nvidia_robots2/crx10ial/crx10ial.usd", "shadow_hand": S + "/nvidia_robots2/shadow_hand/shadow_hand.usd",
    "tidybot": S + "/tidybot_usd/tidybot.usda", "ur5e": S + "/usd_ur5e/ur5e.usda", "panda": S + "/usd_panda/panda.usda", "stretch": S + "/usd_stretch/stretch.usda",
    "festo": S + "/nvidia_robots2/festo_cobot/festo_cobot.usd", "create3": S + "/nvidia_robots2/create_3/create_3.usd", "turtlebot3": S + "/nvidia_robots2/turtlebot3_burger/turtlebot3_burger.usd",
    "crazyflie": S + "/nvidia_robots2/cf2x/cf2x.usd", "allegro": S + "/nvidia_robots2/allegro_hand/allegro_hand.usd", "robotiq85": S + "/nvidia_robots2/Robotiq_2F_85_flattened/Robotiq_2F_85_flattened.usd",
}
def _b(path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange(); return np.array(r.GetMin()), np.array(r.GetMax())
for _d in sorted(glob.glob(S + "/usd_menagerie/*/")):  # robots converted from MuJoCo Menagerie
    _f = sorted(glob.glob(_d + "*.usda"))
    if _f: ROBOTS["mj_" + os.path.basename(_d.rstrip("/"))] = _f[0]
world = World(stage_units_in_meters=1.0); hero_look.apply(world); world.reset()
import carb.settings
if args.pt:  # path tracing: many samples per pixel, then the denoiser cleans the picture
    st = carb.settings.get_settings(); st.set("/rtx/rendermode", "PathTracing"); st.set("/rtx/pathtracing/spp", 1); st.set("/rtx/pathtracing/totalSpp", 96); st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
SETTLE = 110 if args.pt else 6  # frames to wait so the path tracer can collect samples
stage = omni.usd.get_context().get_stage()
cam = Camera(prim_path="/World/CineCam", resolution=(W, H)); cam.initialize(); cam.set_clipping_range(0.02, 1000.0)
os.makedirs(args.out, exist_ok=True)
ANGLES = {"front34": (35, 18), "side": (90, 10), "back34": (-145, 22)}  # azimuth, elevation in degrees
for name, usd in ROBOTS.items():
    if args.only and name not in args.only.split(","): continue
    if not os.path.exists(usd): print("missing", name, flush=True); continue
    add_reference_to_stage(usd_path=resolve(usd), prim_path="/World/robot")
    for _ in range(400):  # the files load in the background, wait until the bounding box is real
        world.step(render=True); _lo, _hi = _b("/World/robot")
        if np.all(np.isfinite(_lo)) and np.linalg.norm(_hi - _lo) > 1e-3: break
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath("/World/robot")).ComputeAlignedRange()
    lo, hi = np.array(bb.GetMin()), np.array(bb.GetMax())
    if not np.all(np.isfinite(lo)) or np.linalg.norm(hi - lo) < 1e-3: print("empty bounds", name, flush=True); stage.RemovePrim("/World/robot"); continue
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot")); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -lo[2]))  # stand on the floor
    c = (lo + hi) / 2 + np.array([0, 0, -lo[2]]); d = float(np.linalg.norm(hi - lo))
    if os.environ.get('ROBOT_STYLE'): style_robot(stage, '/World/robot')
    hide_lidar(stage); dist = fit_distance(cam, hi - lo); print(name, 'frame distance', round(dist, 2), 'size', np.round(hi - lo, 2), flush=True)
    for tag, (az, el) in ANGLES.items():
        if max(hi - lo) < 1.0: el = max(el, 40)  # small robots: look down so the table slab in the room does not hide them
        a, e = np.radians(az), np.radians(el); eye = c + dist * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        pitch, yw = look_at(eye, c)
        cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
        for attempt in range(5):  # a dark frame means the materials were still loading: wait longer and take it again
            [world.step(render=True) for _ in range(SETTLE * (1 + 3 * attempt))]; rgba = cam.get_rgba()
            if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 25 and float((rgba[:, :, :3].max(axis=2) < 6).mean()) < 0.04: Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(args.out, f"{name}_{tag}.png")); break
        else: print("dark frame, not saved", name, tag, flush=True)
    print("done", name, "size", round(d, 2), flush=True); stage.RemovePrim("/World/robot")
print("DONE", flush=True); app.close()
