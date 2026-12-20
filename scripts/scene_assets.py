"""Optional props from NVIDIA's own Isaac asset server (the same source the UR10 and Jetbot come from).
Paths below returned HTTP 200 on the 4.5 asset server; they have not been placed in a scene yet.
Use inside a running SimulationApp:  from scene_assets import add_prop, TABLE
  add_prop("/World/Table", TABLE, position=(0.45, 0.0, 0.0))
A table is about 0.75 m tall, so cubes and the arm base must be raised to its top before it is used."""
import numpy as np

TABLE = "/Isaac/Props/PackingTable/packing_table.usd"
LAB_TABLE = "/Isaac/Props/Mounts/SeattleLabTable/table_instanceable.usd"
LOW_TABLE = "/Isaac/Environments/Simple_Room/Props/table_low.usd"
GRIPPER_ROBOTIQ_2F85 = "/Isaac/Robots/Robotiq/2F-85/Robotiq_2F_85_flattened.usd"
GRIPPER_ROBOTIQ_2F140 = "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd"  # wide parallel gripper
GRIPPER_ROBOTIQ_HAND_E = "/Isaac/Robots/Robotiq/Hand-E/Robotiq_Hand_E_base.usd"  # short-stroke parallel gripper
HAND_ALLEGRO = "/Isaac/Robots/AllegroHand/allegro_hand_instanceable.usd"  # four-finger hand
ROBOT_FRANKA = "/Isaac/Robots/Franka/franka.usd"  # arm with its own parallel hand
# all of the above returned HTTP 200 on the 4.5 asset server; none has been placed in a scene yet

def add_prop(prim_path, usd_suffix, position=(0.0, 0.0, 0.0)):
    from isaacsim.core.utils.nucleus import get_assets_root_path
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.prims import SingleXFormPrim
    add_reference_to_stage(usd_path=get_assets_root_path() + usd_suffix, prim_path=prim_path)
    prop = SingleXFormPrim(prim_path)
    prop.set_world_pose(position=np.array(position, dtype=float))
    return prop
