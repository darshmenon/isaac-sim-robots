"""Camera distance from the real field of view, so the whole robot fits with a margin."""
import math
def fit_distance(cam, size, margin=1.35, floor=1.6):
    """size = (x, y, z) extents of the thing to frame. Returns the distance in metres from its centre. At least `floor` times the largest side."""
    try:  # wide lens (about 70 degrees) so tall robots fit without the camera leaving the room
        ap = float(cam.get_horizontal_aperture()); cam.set_focal_length(ap / 2 / math.tan(math.radians(70) / 2))
    except Exception: pass
    try: hfov = float(cam.get_horizontal_fov())
    except Exception: hfov = math.radians(47.0)
    if not (0.1 < hfov < 3.0): hfov = math.radians(47.0)
    w, h = cam.get_resolution(); vfov = 2 * math.atan(math.tan(hfov / 2) * h / w)
    width = max(size[0], size[1]) * 1.15; height = size[2]
    d = max(height * margin / 2 / math.tan(vfov / 2), width * margin / 2 / math.tan(hfov / 2)) + max(size[0], size[1]) / 2
    return max(d, floor * max(size))

def hide_lidar(stage):
    """Switch off lidar prims so their debug ray drawing does not cover the picture."""
    n = 0
    for p in stage.Traverse():
        if "lidar" in str(p.GetPath()).lower() or "lidar" in p.GetTypeName().lower():
            if p.IsActive(): p.SetActive(False); n += 1
    print("lidar prims switched off", n, flush=True)

def style_robot(stage, root_path, force=False):
    """Gives plain white or unpainted robots a simple look: graphite and brushed steel parts with an orange accent on some links.
    Only runs when most meshes are white or have no material, so robots that already have real colours are left alone."""
    from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf
    root = stage.GetPrimAtPath(root_path); meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
    def plain(m):
        try:
            mat = UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial()[0]
            if not mat: return True
            for ch in mat.GetPrim().GetChildren():
                inp = UsdShade.Shader(ch).GetInput("diffuseColor")
                if inp and inp.Get() is not None:
                    c = inp.Get(); return min(c) > 0.8 or max(c) < 0.02 and False
            return False
        except Exception: return False
    flags = [plain(m) for m in meshes]
    if not meshes or (sum(flags) < 0.6 * len(meshes) and not force): print("style skipped", sum(flags), "of", len(meshes), flush=True); return 0
    looks = [((0.10, 0.10, 0.12), 0.35, 0.45), ((0.72, 0.74, 0.78), 0.95, 0.28), ((0.55, 0.57, 0.60), 0.9, 0.35), ((0.95, 0.45, 0.08), 0.2, 0.4)]
    made = {}
    for k, (col, met, rough) in enumerate(looks):
        path = Sdf.Path(f"/World/Looks/robot_look_{k}")
        mat = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path.AppendChild("shader")); sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col)); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(met); sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); made[k] = mat
    n = 0
    for m, f in zip(meshes, flags):
        if not (f or force): continue
        h = abs(hash(str(m.GetParent().GetPath()))) % 12; k = 3 if h == 0 else (0 if h % 3 == 0 else (1 if h % 3 == 1 else 2))
        UsdShade.MaterialBindingAPI.Apply(m).Bind(made[k], UsdShade.Tokens.strongerThanDescendants); n += 1
    print("styled meshes", n, "of", len(meshes), flush=True); return n
