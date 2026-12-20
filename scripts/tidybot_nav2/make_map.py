"""Writes the Nav2 map (map.pgm and map.yaml) for the TidyBot room from the obstacle list in tidybot_scene.py. Run: python3 make_map.py --out DIR"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tidybot_scene as S
RES, HALF = 0.05, 4.5
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
n = int(2 * HALF / RES); img = np.full((n, n), 254, np.uint8)
for _, x, y, w, d, _h in S.OBST:
    x0, x1 = int((x - w / 2 + HALF) / RES), int((x + w / 2 + HALF) / RES) + 1; y0, y1 = int((y - d / 2 + HALF) / RES), int((y + d / 2 + HALF) / RES) + 1
    img[max(y0, 0):y1, max(x0, 0):x1] = 0
img = img[::-1]
with open(os.path.join(a.out, "map.pgm"), "wb") as f: f.write(f"P5\n{n} {n}\n255\n".encode()); f.write(img.tobytes())
open(os.path.join(a.out, "map.yaml"), "w").write(f"image: map.pgm\nmode: trinary\nresolution: {RES}\norigin: [{-HALF}, {-HALF}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
print("wrote map in", a.out)
