"""Hero look for the scripted scenes: Isaac Lab's own clear-sky dome light (the one behind the nice Go2 frames) and a light matte floor
instead of the blue dev grid. Off unless HERO_LOOK=1, so existing scenes are unchanged.
Use in a scene:  import hero_look; hero_look.apply(world)   (replaces world.scene.add_default_ground_plane())"""
import os


def apply(world, intensity=750.0, floor_rgb=(0.80, 0.80, 0.78)):
    world.scene.add_default_ground_plane()
    if os.environ.get("HERO_LOOK", "0") != "1":
        return
    try:
        import numpy as np
        import omni.usd
        from isaacsim.core.api.objects import VisualCuboid
        from isaacsim.core.utils.nucleus import get_assets_root_path
        from pxr import Gf, UsdGeom, UsdLux
        stage = omni.usd.get_context().get_stage()
        env = stage.GetPrimAtPath("/World/defaultGroundPlane/Environment")   # the grid look
        if env and env.IsValid():
            UsdGeom.Imageable(env).MakeInvisible()
        sky = UsdLux.DomeLight.Define(stage, "/World/HeroSky")
        sky.CreateIntensityAttr(float(intensity))
        sky.CreateTextureFileAttr(get_assets_root_path() + "/Isaac/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr")
        world.scene.add(VisualCuboid(prim_path="/World/HeroFloor", name="hero_floor", position=np.array([0.0, 0.0, -0.006]),
                                     scale=np.array([60.0, 60.0, 0.01]), color=np.array(floor_rgb)))
        print("[hero_look] sky + floor applied", flush=True)
    except Exception as e:
        print(f"[hero_look] not applied: {e}", flush=True)
