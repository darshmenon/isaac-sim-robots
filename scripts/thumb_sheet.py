"""Contact sheet and automatic check for thumbnail candidates (CPU only).
python thumb_sheet.py DIR [--out sheet.png] [--cols 6]
Makes every image 16:9 at 320 px wide in a grid with the file name under it, and prints a PASS or CHECK line per image:
CHECK when the picture is mostly dark or mostly one flat colour, or when the subject (pixels that differ from the border colour) fills under 25 percent of the frame. Always look at the sheet as well: the check cannot judge colour or cut-off limbs."""
import argparse, glob, os, numpy as np
from PIL import Image, ImageDraw
p = argparse.ArgumentParser(); p.add_argument("dir"); p.add_argument("--out", default="sheet.png"); p.add_argument("--cols", type=int, default=6); a = p.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, "*.png")) + glob.glob(os.path.join(a.dir, "*.jpg")) + glob.glob(os.path.join(a.dir, "*.webp")))
W, H, LAB = 320, 180, 18; rows = (len(files) + a.cols - 1) // a.cols; sheet = Image.new("RGB", (a.cols * W, rows * (H + LAB)), "white"); d = ImageDraw.Draw(sheet)
for i, f in enumerate(files):
    im = Image.open(f).convert("RGB"); sm = im.resize((W, H), Image.LANCZOS); arr = np.asarray(sm).astype(float)
    border = np.concatenate([arr[:6].reshape(-1, 3), arr[-6:].reshape(-1, 3), arr[:, :6].reshape(-1, 3), arr[:, -6:].reshape(-1, 3)]); bg = np.median(border, axis=0)
    diff = np.abs(arr - bg).max(axis=2) > 55; ys, xs = np.nonzero(diff); notes = []
    if arr.mean() < 40: notes.append("dark")
    if arr.std() < 12: notes.append("flat")
    if len(xs) == 0: notes.append("no subject")
    else:
        x0, x1, y0, y1 = np.percentile(xs, 1), np.percentile(xs, 99), np.percentile(ys, 1), np.percentile(ys, 99); fill = max((x1 - x0 + 1) / W, (y1 - y0 + 1) / H)
        if fill < 0.25: notes.append(f"small {fill:.0%}")
    r, c = divmod(i, a.cols); sheet.paste(sm, (c * W, r * (H + LAB))); d.text((c * W + 3, r * (H + LAB) + H + 2), os.path.basename(f)[:46] + ("  CHECK " + ",".join(notes) if notes else ""), fill=(200, 30, 30) if notes else (30, 30, 30))
    print(("CHECK " + ",".join(notes) if notes else "PASS"), os.path.basename(f))
sheet.save(a.out); print("sheet", a.out, len(files), "images")
