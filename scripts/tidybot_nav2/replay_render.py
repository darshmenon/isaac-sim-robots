"""Renders the logged Nav2 + arm run (poses.csv from bridge_tidybot.py) with MuJoCo on the CPU. The camera follows the base and moves in close when the arm starts.
Run: MUJOCO_GL=osmesa python3 replay_render.py --poses poses.csv --out DIR [--every 2] [--size 1280 720]"""
import argparse, os, shutil, subprocess, sys
import numpy as np, mujoco
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tidybot_scene as S
ap = argparse.ArgumentParser(); ap.add_argument("--poses", required=True); ap.add_argument("--out", required=True); ap.add_argument("--every", type=int, default=2); ap.add_argument("--size", type=int, nargs=2, default=(1280, 720)); a = ap.parse_args()
m = S.build(tuple(a.size)); d = mujoco.MjData(m); log = np.loadtxt(a.poses, delimiter=","); r = mujoco.Renderer(m, a.size[1], a.size[0])
cq = m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")]]
mv = np.where(np.linalg.norm(np.diff(log[:, 1:3], axis=0), axis=1) > 1e-4)[0]; start = max(int(mv[0]) - 10, 0) if len(mv) else 0  # skip the idle seconds at the start
rows = log[start::a.every]; fd = os.path.join(a.out, "frames"); shutil.rmtree(fd, ignore_errors=True); os.makedirs(fd)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; look = np.array([0.0, -0.8, 0.4]); dist = 5.2; elev = -38.0
for i, row in enumerate(rows):
    d.qpos[:18] = row[1:19]; d.qpos[cq:cq + 7] = row[19:26]; mujoco.mj_forward(m, d)
    x, y = row[1], row[2]; near = float(np.clip((1.2 - np.hypot(x - 0.4, y)) / 1.0, 0, 1)); s = near * near * (3 - 2 * near)  # 0 far from the table, 1 at the table
    tl = np.array([0.5 * x + 0.5 * 0.5, 0.5 * y + 0.1, 0.45]) * (1 - s) + np.array([0.8, 0.1, 0.55]) * s
    look = look + 0.15 * (tl - look); dist = dist + 0.15 * ((5.2 * (1 - s) + 2.5 * s) - dist); elev = elev + 0.15 * ((-38 * (1 - s) + -22 * s) - elev)
    cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, 118, elev
    r.update_scene(d, cam); Image.fromarray(r.render()).save(os.path.join(fd, f"f_{i:05d}.jpg"), quality=92)
    if i % 50 == 0: print("frame", i, "of", len(rows), flush=True)
mp4 = os.path.join(a.out, "tidybot_nav2_pick_place.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", os.path.join(fd, "f_%05d.jpg"), "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", mp4], check=True)
gif = os.path.join(a.out, "tidybot_nav2_pick_place.gif")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf", "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=3", gif], check=True)
print("wrote", mp4, os.path.getsize(mp4) // 1024, "KB;", gif, os.path.getsize(gif) // 1024, "KB; frames", len(rows))
