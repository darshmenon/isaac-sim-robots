"""Hero look for the scripted scenes: Isaac Lab's own clear-sky dome light (the one behind the nice Go2 frames) and a light matte floor
instead of the blue dev grid. Off unless HERO_LOOK=1, so existing scenes are unchanged. HERO_LOOK=dark uses a dark floor, HERO_LOOK=outdoor a grass-coloured one under the same sky. HERO_LOOK=room, warehouse or office loads that indoor environment from NVIDIA's Isaac asset server.
Use in a scene:  import hero_look; hero_look.apply(world)   (replaces world.scene.add_default_ground_plane())"""
import os


def apply(world, intensity=750.0, floor_rgb=(0.80, 0.80, 0.78)):
    try:  # load every texture at full size right away: with streaming on, walls and floors can come out blurry or half loaded in the first frames
        import carb.settings; _st = carb.settings.get_settings(); _st.set("/rtx-transient/resourcemanager/enableTextureStreaming", False); _st.set("/rtx-transient/resourcemanager/maxMipLevel", 0)
    except Exception as _e: print("[hero_look] texture streaming setting not applied:", _e, flush=True)
    world.scene.add_default_ground_plane()
    look = os.environ.get("HERO_LOOK", "0")
    if look in ("room", "warehouse", "office", "hospital", "full_warehouse", "shelves", "forklifts", "rivermark"):  # a real indoor environment from NVIDIA's Isaac asset server instead of the plain floor
        try:
            from isaacsim.core.utils.nucleus import get_assets_root_path
            from isaacsim.core.utils.stage import add_reference_to_stage
            import omni.usd
            from pxr import UsdGeom
            suffix = {"room": "/Isaac/Environments/Simple_Room/simple_room.usd", "warehouse": "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
                      "office": "/Isaac/Environments/Office/office.usd", "hospital": "/Isaac/Environments/Hospital/hospital.usd",
                      "full_warehouse": "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd", "shelves": "/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
                      "forklifts": "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd", "rivermark": "/Isaac/Environments/Outdoor/Rivermark/rivermark.usd"}[look]
            stage = omni.usd.get_context().get_stage()
            grid = stage.GetPrimAtPath("/World/defaultGroundPlane/Environment")
            if grid and grid.IsValid():
                UsdGeom.Imageable(grid).MakeInvisible()
            add_reference_to_stage(usd_path=get_assets_root_path() + suffix, prim_path="/World/HeroEnv")
            print(f"[hero_look] environment {look} added", flush=True)
        except Exception as e:
            print(f"[hero_look] environment not applied: {e}", flush=True)
        return
    if look not in ("1", "dark", "outdoor", "studio", "field"):
        return
    if look == "dark":  # the first try (floor 0.10, sky 750) came out light grey: the sky overexposes a dark floor, so lower both
        floor_rgb = (0.05, 0.05, 0.06); intensity = 220.0
    if look == "outdoor":  # first try came out pale mint for the same reason
        floor_rgb = (0.14, 0.28, 0.09); intensity = 420.0
    hdr = None
    if look == "studio":  # light matte floor under a photo-studio sky (Poly Haven, CC0) so robots read clearly at small sizes
        floor_rgb = (0.42, 0.48, 0.56); intensity = 520.0; hdr = os.path.expanduser("~/isaac_demos/scenes/polyhaven_hdris3/brown_photostudio_01_2k.hdr")
    if look == "field":  # dry ground under a dawn sky (Poly Haven, CC0)
        floor_rgb = (0.36, 0.30, 0.22); intensity = 900.0; hdr = os.path.expanduser("~/isaac_demos/scenes/polyhaven_hdris3/aarfontein_dawn_2k.hdr")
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
        sky.CreateTextureFileAttr(hdr if hdr and os.path.exists(hdr) else get_assets_root_path() + "/Isaac/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr")
        world.scene.add(VisualCuboid(prim_path="/World/HeroFloor", name="hero_floor", position=np.array([0.0, 0.0, -0.006]),
                                     scale=np.array([60.0, 60.0, 0.01]), color=np.array(floor_rgb)))
        print("[hero_look] sky + floor applied", flush=True)
    except Exception as e:
        print(f"[hero_look] not applied: {e}", flush=True)
