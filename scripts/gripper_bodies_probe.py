"""Lists rigid bodies and the joint targets inside each gripper asset, so the fixed mount joint can use the right base body. Isaac python."""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 320, "height": 240})
import omni.usd
from isaacsim.core.utils.nucleus import get_assets_root_path
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Usd, UsdPhysics
import scene_assets as A
root = get_assets_root_path(); stage = omni.usd.get_context().get_stage()
for name, suffix in [("g2f140", A.GRIPPER_ROBOTIQ_2F140), ("g2f85", A.GRIPPER_ROBOTIQ_2F85), ("hande", A.GRIPPER_ROBOTIQ_HAND_E)]:
    path = f"/World/{name}"; add_reference_to_stage(usd_path=root + suffix, prim_path=path)
    for _ in range(5): app.update()
    bodies = [str(p.GetPath())[len(path):] for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    fixed = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if p.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(p); fixed.append((p.GetName(), [str(t)[len(path):] for t in j.GetBody0Rel().GetTargets()], [str(t)[len(path):] for t in j.GetBody1Rel().GetTargets()]))
    print("BODIES", name, bodies[:14], flush=True); print("FIXEDJ", name, fixed[:6], flush=True)
ur = "/World/ur"; add_reference_to_stage(usd_path=root + "/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd", prim_path=ur)
for _ in range(5): app.update()
w = stage.GetPrimAtPath(ur + "/wrist_3_link"); print("BODIES ur wrist_3 rigid:", w.HasAPI(UsdPhysics.RigidBodyAPI), "children", [c.GetName() for c in w.GetChildren()][:8], flush=True)
g = stage.GetPrimAtPath(ur + "/gripper"); print("BODIES ur gripper prim valid", g.IsValid(), [c.GetName() for c in g.GetChildren()][:8] if g.IsValid() else None, flush=True)
print("PROBE_DONE", flush=True); app.close()
