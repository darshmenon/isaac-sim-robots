"""Lists the links, joints and root prims of the NVIDIA UR10e and Robotiq grippers so a gripper can be attached to the wrist correctly. Isaac python."""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 320, "height": 240})
import omni.usd
from isaacsim.core.utils.nucleus import get_assets_root_path
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Usd, UsdPhysics, UsdGeom
import scene_assets as A
root = get_assets_root_path(); stage = omni.usd.get_context().get_stage()
items = [("ur10e", "/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd"), ("g2f140", A.GRIPPER_ROBOTIQ_2F140), ("g2f85", A.GRIPPER_ROBOTIQ_2F85), ("hand_e", A.GRIPPER_ROBOTIQ_HAND_E)]
for name, suffix in items:
    path = f"/World/{name}"
    try:
        add_reference_to_stage(usd_path=root + suffix, prim_path=path)
        for _ in range(5): app.update()
        top = [c.GetName() for c in stage.GetPrimAtPath(path).GetChildren()]
        joints = [(p.GetName(), p.GetTypeName(), str(p.GetPath())[len(path):]) for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.IsA(UsdPhysics.Joint)]
        links = [str(p.GetPath())[len(path):] for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        print("PROBE", name, "children", top[:12], flush=True)
        print("PROBE", name, "articulation roots", links[:4], flush=True)
        print("PROBE", name, "joints", joints[:40], flush=True)
    except Exception as e:
        print("PROBE", name, "failed", e, flush=True)
print("PROBE_DONE", flush=True); app.close()
