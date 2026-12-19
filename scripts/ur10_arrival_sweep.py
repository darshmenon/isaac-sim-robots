"""Arrival tolerance sweep (idea from the mobile-manipulator notes): the UR10 plans its suction pick for a cube at the nominal spot, but
the cube is really displaced by the base's stopping error. Success rate against error -> CSV and plot. Headless, no rendering.
This is a blind pick (no vision correction), so it measures the grasp's own tolerance, not a real base-and-camera system.
python ur10_arrival_sweep.py [--trials 4] [--out DIR]"""
import argparse, csv, os
p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/isaac_demos/sweeps")); p.add_argument("--trials", type=int, default=4); p.add_argument("--max-steps", type=int, default=2500)
args, _ = p.parse_known_args(); os.makedirs(args.out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False})
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.robot.manipulators.examples.universal_robots import UR10
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
S = 0.0515; NOM = np.array([0.5, 0.3]); PLACE = np.array([-0.35, 0.6]); errs = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]; results = []
world = World(stage_units_in_meters=1.0); world.scene.add_default_ground_plane()
ur10 = world.scene.add(UR10(prim_path="/World/UR10", name="ur10", attach_gripper=True))
cube = world.scene.add(DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([*NOM, S / 2]), scale=np.array([S, S, S]), color=np.array([0, 0.8, 0])))
world.reset(); ctrl = PickPlaceController(name="pp", gripper=ur10.gripper, robot_articulation=ur10); art = ur10.get_articulation_controller()
home = np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0])
for e in errs:
    for t in range(args.trials):
        ang = 2 * np.pi * t / args.trials; real = NOM + e * np.array([np.cos(ang), np.sin(ang)])
        world.reset(); ur10.set_joint_positions(home); ctrl.reset(); cube.set_world_pose(position=np.array([*real, S / 2])); cube.set_linear_velocity(np.zeros(3))
        for _ in range(20): world.step(render=False)
        n = 0
        while n < args.max_steps:
            ur10.gripper.update(); world.step(render=False)
            art.apply_action(ctrl.forward(picking_position=np.array([*NOM, S / 2]), placing_position=np.array([*PLACE, S / 2]), current_joint_positions=ur10.get_joint_positions(), end_effector_offset=np.array([0, 0, 0.025])))
            n += 1
            if ctrl.is_done(): break
        cp, _ = cube.get_world_pose(); d = float(np.linalg.norm(cp[:2] - PLACE)); ok = bool(d < 0.03 and ctrl.is_done())
        results.append((e, t, ok, round(d, 3), n)); print(f"error {e*100:.0f} cm trial {t}: {'ok' if ok else 'FAIL'} end distance {d:.3f} m", flush=True)
with open(os.path.join(args.out, "arrival_sweep.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["stop_error_m", "trial", "success", "end_distance_m", "steps"]); w.writerows(results)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rate = [np.mean([r[2] for r in results if r[0] == e]) for e in errs]
fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=200); ax.plot([e * 100 for e in errs], [r * 100 for r in rate], "o-", lw=2)
ax.set_xlabel("base stopping error (cm)"); ax.set_ylabel("pick-and-place success (%)"); ax.set_ylim(-5, 105); ax.grid(alpha=0.3)
ax.set_title(f"UR10 blind suction pick vs cube displacement ({args.trials} trials per point)"); fig.tight_layout(); fig.savefig(os.path.join(args.out, "arrival_sweep.png"))
print("ARRIVAL_DONE", flush=True); app.close()
