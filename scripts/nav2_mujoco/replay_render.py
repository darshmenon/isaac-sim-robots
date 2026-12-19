"""Replays a pose log from bridge.py in MuJoCo and renders it with a following camera into an MP4 (720p). No ROS needed; run with MUJOCO_GL=osmesa."""
import argparse, csv, os, subprocess
import numpy as np, mujoco
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--poses"); ap.add_argument("--out"); ap.add_argument("--fps", type=int, default=20); ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
ap.add_argument("--every", type=int, default=1); ap.add_argument("--dist", type=float, default=3.6); ap.add_argument("--elev", type=float, default=-40); a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(a.model); d = mujoco.MjData(m); rows = list(csv.reader(open(a.poses)))[1:]
base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base"); r = mujoco.Renderer(m, a.size[1], a.size[0])
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = base; cam.distance, cam.elevation, cam.azimuth = a.dist, a.elev, 90
step = a.every * max(1, int(round(0.05 / (float(rows[1][0]) - float(rows[0][0]))))); fd = os.path.join(a.out, "replay_frames"); os.makedirs(fd, exist_ok=True)
for i, row in enumerate(rows[::step]):
    vals = [float(v) for v in row[1:]]; d.qpos[:] = vals[:m.nq]
    for k in range(m.nmocap): d.mocap_pos[k][:2] = vals[m.nq + 2 * k: m.nq + 2 * k + 2]
    mujoco.mj_forward(m, d); r.update_scene(d, cam)
    Image.fromarray(r.render()).save(os.path.join(fd, f"f_{i:05d}.jpg"), quality=90)
mp4 = os.path.join(a.out, "nav2_mujoco.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(fd, "f_%05d.jpg"), "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", mp4], check=True)
print("wrote", mp4, os.path.getsize(mp4) // 1024, "KB")
