"""Print the size and position of the NVIDIA table and gripper assets so scenes can be built to match. Run with the Isaac python: python asset_probe.py"""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 320, "height": 240})
import numpy as np
from isaacsim.core.utils.nucleus import get_assets_root_path
from isaacsim.core.utils.stage import add_reference_to_stage
import omni.usd
from pxr import Usd, UsdGeom
import scene_assets as A
root = get_assets_root_path(); stage = omni.usd.get_context().get_stage()
for name, suffix in [("table", A.TABLE), ("lab_table", A.LAB_TABLE), ("low_table", A.LOW_TABLE), ("robotiq_2f85", A.GRIPPER_ROBOTIQ_2F85)]:
    path = f"/World/probe_{name}"
    try:
        add_reference_to_stage(usd_path=root + suffix, prim_path=path)
        for _ in range(5): app.update()
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        lo, hi = r.GetMin(), r.GetMax()
        print("PROBE", name, "size", [round(hi[i] - lo[i], 3) for i in range(3)], "min", [round(lo[i], 3) for i in range(3)], "max", [round(hi[i], 3) for i in range(3)], flush=True)
    except Exception as e:
        print("PROBE", name, "failed", e, flush=True)
print("PROBE_DONE", flush=True)
app.close()
