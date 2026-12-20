"""Replays a MuJoCo motion log of the TidyBot (USD made from the Menagerie model with mujoco-usd-converter) inside an Isaac Sim environment and renders it with the RTX renderer.
The joint angles come from the MuJoCo log; Isaac does not simulate the robot, it only draws it. Run with the Isaac Sim python:
  HERO_LOOK=room python mujoco_replay_isaac.py --usd ~/isaac_demos/scenes/tidybot_usd/tidybot.usda --log ~/isaac_demos/scenes/tidybot_usd/qpos_log.csv --out out"""
import argparse, os, subprocess
p = argparse.ArgumentParser(); p.add_argument("--usd", required=True); p.add_argument("--log", required=True); p.add_argument("--poses", default="~/isaac_demos/scenes/tidybot_usd/link_poses.npz"); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=2)
p.add_argument("--max-frames", type=int, default=900); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
W, H = 1920, 1080
app = SimulationApp({"headless": True, "create_new_stage": False, "width": W, "height": H})
import numpy as np
from PIL import Image
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualCuboid, FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.prims import SingleArticulation
from isaacsim.sensors.camera import Camera
import hero_look
from camera_rig import look_at
world = World(stage_units_in_meters=1.0); hero_look.apply(world)
add_reference_to_stage(usd_path=os.path.expanduser(args.usd), prim_path="/tidybot")  # same path as the default prim, so the joint body paths inside the file still resolve
TOP = 0.46
world.scene.add(FixedCuboid(prim_path="/World/table", name="table", position=np.array([1.3, 0.0, TOP - 0.02]), scale=np.array([0.9, 1.4, 0.04]), color=np.array([0.55, 0.4, 0.28])))
cube = world.scene.add(VisualCuboid(prim_path="/World/cube", name="cube", position=np.array([1.05, 0.0, TOP + 0.03]), scale=np.array([0.056, 0.056, 0.056]), color=np.array([0.85, 0.12, 0.1])))
world.reset()
from pxr import Gf, UsdGeom
stage = omni.usd.get_context().get_stage()
poses = np.load(os.path.expanduser(args.poses), allow_pickle=False); bnames = list(poses["names"]); parent = poses["parent"]
prims = {}
for pr in stage.Traverse():
    if pr.IsA(UsdGeom.Xform) and not pr.IsA(UsdGeom.Mesh):
        nm = pr.GetName(); nm = "gen3/base_link" if "gen3base_link" in nm else nm
        if nm in bnames and nm not in prims and pr.GetPath().pathString.startswith("/tidybot"): prims[nm] = pr
print("matched", len(prims), "of", len(bnames) - 1, flush=True)  # every body except the world
def quat_mat(q):
    w, x, y, z = q; return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def draw(r):  # set each link's local transform from the world poses of this log row
    W = {}
    for i, nm in enumerate(bnames):
        T = np.eye(4); T[:3, :3] = quat_mat(poses["Q"][r, i]); T[:3, 3] = poses["P"][r, i]; W[i] = T
    for i, nm in enumerate(bnames):
        if nm not in prims: continue
        L = np.linalg.inv(W[int(parent[i])]) @ W[i] if prims[nm].GetParent().GetName() != "Geometry" else W[i]
        # the base link sits under Geometry (identity), the others sit under their parent link
        xf = UsdGeom.Xformable(prims[nm]); ops = {o.GetOpName(): o for o in xf.GetOrderedXformOps()}
        q = Gf.Matrix3d(*L[:3, :3].T.flatten()).ExtractRotation().GetQuat()  # USD matrices use the row-vector convention, so transpose
        tq = ops["xformOp:orient"]; tq.Set((Gf.Quatf if tq.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else Gf.Quatd)(q))
        tt = ops["xformOp:translate"]; tt.Set((Gf.Vec3f if tt.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else Gf.Vec3d)(*[float(v) for v in L[:3, 3]]))
log = np.loadtxt(os.path.expanduser(args.log), delimiter=",")
cam = Camera(prim_path="/World/CineCam", resolution=(W, H), position=np.array([-0.4, -2.2, 1.4]), orientation=euler_angles_to_quat(np.array([0.0, 20, 62]), degrees=True))
cam.initialize(); os.makedirs(args.out, exist_ok=True); fdir = os.path.join(args.out, "frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
[world.step(render=True) for _ in range(15)]  # warm-up so the first frames are not empty
wrote = 0
for rows_i, row in list(enumerate(log))[::args.every][:args.max_frames]:
    draw(rows_i); cube.set_world_pose(position=row[19:22], orientation=row[22:26])
    tx = 0.5 * row[1] + 0.5; pitch, yw = look_at(np.array([tx - 1.8, -1.9, 1.4]), np.array([tx, 0.0, 0.5]))
    cam.set_world_pose(position=np.array([tx - 1.8, -1.9, 1.4]), orientation=euler_angles_to_quat(np.array([0.0, pitch, yw]), degrees=True))
    world.step(render=False); draw(rows_i); world.render()
    rgba = cam.get_rgba()
    if rgba is not None and rgba.size:
        Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
print("frames written", wrote, flush=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", os.path.join(args.out, "tidybot_isaac_room.mp4")], check=True)
import shutil
for tag, frac in (("a", 0.30), ("b", 0.45), ("c", 0.60)):  # full resolution stills for blog images
    shutil.copy(os.path.join(fdir, f"f_{int(wrote * frac):05d}.png"), os.path.join(args.out, f"tidybot_isaac_still_{tag}.png"))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", os.path.join(args.out, "tidybot_isaac_room.gif")], check=True)
print("DONE", flush=True); app.close()
