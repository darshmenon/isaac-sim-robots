"""Scripted-expert Meta-World clips on the CPU (MIT licence, Farama Foundation). No learning: the policies are the hand-coded experts that ship with Meta-World.
Run:  MUJOCO_GL=osmesa python metaworld_clip.py --task pick-place-v3 --seed 0 --episodes 20 --out OUT"""
import argparse, os, numpy as np, gymnasium as gym, metaworld, imageio.v2 as imageio
from metaworld.policies import SawyerPickPlaceV3Policy, SawyerDrawerOpenV3Policy
P = {"pick-place-v3": SawyerPickPlaceV3Policy, "drawer-open-v3": SawyerDrawerOpenV3Policy}
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="pick-place-v3"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--out", default=os.path.expanduser("~/isaac_demos/metaworld")); ap.add_argument("--size", type=int, nargs=2, default=(1280, 720)); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
env = gym.make("Meta-World/MT1", env_name=a.task, seed=a.seed, render_mode="rgb_array", width=a.size[0], height=a.size[1], camera_name="corner2")
pol = P[a.task](); ok = 0; frames = []
for ep in range(a.episodes):
    obs, _ = env.reset(seed=a.seed + ep); success = False; rec = []
    for t in range(200):
        act = np.clip(pol.get_action(obs), -1, 1); obs, r, term, trunc, info = env.step(act)
        if ep == 0: rec.append(np.flipud(env.render()).copy())  # this camera comes out upside down
        success = success or bool(info.get("success", 0))
        if info.get("success", 0) and ep > 0: break
        if term or trunc: break
    ok += int(success)
    if ep == 0: frames = rec
    print("episode", ep, "success", success, flush=True)
print(f"{a.task} seed {a.seed}: {ok} successes out of {a.episodes} episodes", flush=True)
import subprocess, tempfile
with tempfile.TemporaryDirectory() as td:  # write the frames as pictures, then let ffmpeg make the mp4
    for i, f in enumerate(frames): imageio.imwrite(os.path.join(td, f"f_{i:05d}.png"), f)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(td, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", os.path.join(a.out, f"{a.task}.mp4")], check=True)
open(os.path.join(a.out, f"{a.task}_eval.txt"), "w").write(f"{a.task} seed {a.seed}: {ok} successes out of {a.episodes} episodes\n")
