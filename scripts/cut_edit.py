"""Cut one video from several camera takes of the same scripted run (same motion, different camera).
python cut_edit.py OUT.webm --cut clipA.webm:0:3 --cut clipB.webm:3:3 --cut clipC.webm:6:4 [--fade 0.4] [--slow 1.0]
Each cut is FILE:START_SECONDS:LENGTH_SECONDS; taking each cut at the time it was in the run keeps the motion continuous across the cuts.
Output 1280x720 VP9, no audio. --slow 1.5 slows the finished video by that factor."""
import argparse, subprocess, sys
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--cut", action="append", required=True); p.add_argument("--fade", type=float, default=0.4); p.add_argument("--slow", type=float, default=1.0); a = p.parse_args()
cuts = [c.rsplit(":", 2) for c in a.cut]; inp = []; flt = []; fps = 24
for i, (f, s, l) in enumerate(cuts):
    inp += ["-ss", s, "-t", str(float(l) + a.fade), "-i", f]
    flt.append(f"[{i}:v]scale=1280:720,fps={fps},setpts=PTS-STARTPTS,format=yuv420p[v{i}]")
cur = "v0"; off = 0.0
for i in range(1, len(cuts)):
    off += float(cuts[i - 1][2]); nxt = f"x{i}"
    flt.append(f"[{cur}][v{i}]xfade=transition=fade:duration={a.fade}:offset={off:.3f}[{nxt}]"); cur = nxt
if a.slow != 1.0: flt.append(f"[{cur}]setpts={a.slow}*PTS[vs]"); cur = "vs"
cmd = ["ffmpeg", "-y", "-loglevel", "error", *inp, "-filter_complex", ";".join(flt), "-map", f"[{cur}]", "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "40", "-row-mt", "1", a.out]
r = subprocess.run(cmd); sys.exit(r.returncode)
