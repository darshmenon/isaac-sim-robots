<div align="center">

# isaac-sim-robots

### Isaac Sim 4.5 · Isaac Lab 2.1 · UR10 and Franka arms · legged robots · on one laptop

![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.5.0-76b900?logo=nvidia)
![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.1.0-76b900?logo=nvidia)
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Status](https://img.shields.io/badge/status-quick%20demos%2C%20not%20a%20benchmark-orange)

</div>

---

**Isaac Sim and Isaac Lab on one laptop (RTX 3500 Ada 12 GB, 15 GB RAM, pip install, no display needed): install steps, the fixes it took, scripted arm demos, short trained policies and a list of robots that load.** Everything is simulation, one seed, minutes of training. It is not a benchmark, not tuned, and nothing was run on hardware. Robots render in Isaac RTX.

## Demos at a glance

| Demo | What it really shows | Measured result (from logs) |
|---|---|---|
| UR10 pick and place | Scripted suction pick of one cube (Isaac's `PickPlaceController`), no learning | Cube ends within 1 mm of the target, one run |
| UR10 colour pick | Scripted, four coloured cubes each to its own slot | All four placed, 0.000 m error after each pick, one run |
| Franka pick cube | Scripted two-finger pick and place with `PickPlaceController`, no learning | Cube ends 0.2 mm from the target in the log, one run |
| Franka IK circle | Hand follows a circle, joint angles from Isaac's Lula inverse kinematics | 120 of 120 steps solved, worst hand error 0.081 m |
| MoveIt 2 to Isaac Franka | MoveIt plans, the Franka in Isaac follows (code in [isaac-arms](https://github.com/darshmenon/isaac-arms)) | 5 of 5 trajectory segments executed (`SUCCEEDED` in the MoveIt log) |
| UR10 reach (trained, 200 it) | PPO policy, short evaluation | Position error 4.2 cm, orientation error 0.17 rad |
| Franka lift cube (trained, 300 it) | PPO policy, short evaluation | Cube is lifted but ends 0.50 m from its goal on average |
| Franka open drawer, Shadow hand (trained) | PPO policies | No success rate; drawer logs reward terms only, Shadow hand not evaluated |
| ANYmal-D, Go2, Spot, H1, G1, Cassie, Go2 rough (trained) | PPO locomotion policies played back | Training-log numbers only (section 3.2); no success count out of N, so no walking claim |
| Nav2 in a small room (MuJoCo) | Real Nav2 stack, CPU only, not Isaac | 3 of 3 goals in the replayed run (section 3.6) |
| Conveyor, dual-arm, mobile pick, Jetbot navigation scenes | Scripted scenes | In progress, no finished run |

Nothing here is a hardware result. Details and limits are in section 3.

#### Scripted arm demos

| UR10 pick and place | UR10 colour pick |
|:-:|:-:|
| <img src="docs/ur10_pick_place.gif" width="280"> | <img src="docs/ur10_pick_by_color.gif" width="280"> |
| scripted controller | scripted controller |

#### Trained locomotion policies

| ANYmal-D | Go2 | Spot |
|:-:|:-:|:-:|
| <img src="docs/anymal_d_walk.gif" width="280"> | <img src="docs/go2_flat_walk.gif" width="280"> | <img src="docs/spot_flat_walk.gif" width="280"> |
| trained, PPO | trained, PPO | trained, PPO, 500 it (weakest) |

| H1 | G1 | Cassie | Go2 rough terrain |
|:-:|:-:|:-:|:-:|
| <img src="docs/h1_flat_walk.gif" width="210"> | <img src="docs/g1_flat_walk.gif" width="210"> | <img src="docs/cassie_flat_walk.gif" width="210"> | <img src="docs/go2_rough_walk.gif" width="210"> |
| trained, PPO | trained, PPO, 1500 it | trained, PPO, 400 it | trained, PPO, 400 it, random rough ground |

#### Stills

Single frames at 720p. The Go2 frames come from the pretrained rough-terrain policy on Isaac Lab's uneven terrain; the colour pick is the scripted demo; the Shadow hand run was trained but not evaluated.

| Go2 on blocks next to stairs | Go2 at the foot of stairs |
|:-:|:-:|
| <img src="docs/images/go2_blocks_and_stairs.png" width="420"> | <img src="docs/images/go2_pyramid_stairs.png" width="420"> |

| Go2 on a field of boxes | UR10 colour pick (scripted) | Shadow hand repose |
|:-:|:-:|:-:|
| <img src="docs/images/go2_boxes.png" width="280"> | <img src="docs/images/ur10_colour_pick.png" width="280"> | <img src="docs/images/shadow_hand_closeup.png" width="280"> |

#### Trained arm and hand tasks

| UR10 reach | Franka lift cube | Franka open drawer | Shadow hand repose |
|:-:|:-:|:-:|:-:|
| <img src="docs/ur10_reach.gif" width="210"> | <img src="docs/franka_lift_cube.gif" width="210"> | <img src="docs/franka_open_drawer.gif" width="210"> | <img src="docs/shadow_hand_repose.gif" width="210"> |
| trained, PPO, 200 it | trained, PPO, 300 it | trained, PPO, 300 it | trained, PPO, 400 it |

#### Architecture

![Architecture: scripted scenes and trained Isaac Lab tasks run in Isaac Sim; trained tasks are played back from a saved checkpoint](docs/architecture.svg)

<details>
<summary><strong>Contents</strong></summary>

- [1. Install](#1-install)
- [2. Run a demo](#2-run-a-demo): launch command, scripted scenes, trained tasks
- [3. Results, read honestly](#3-results-read-honestly): [scripted](#31-scripted-scenes), [locomotion](#32-trained-locomotion), [arms](#33-trained-arms), [how to read it](#34-how-to-read-it), [Nav2 in MuJoCo](#36-nav2-in-mujoco-cpu-only), [realistic worlds](#37-realistic-worlds), [robot list](#38-robots-in-isaac-rtx)
- [4. Problems met and fixes](#4-problems-met-and-fixes)
- [5. Limits and not done yet](#5-limits-and-not-done-yet)
- [6. Related repos](#6-related-repos)

</details>

---

## 1. Install

Works on Ubuntu 22.04 with an NVIDIA GPU and a recent driver.

```bash
python3 -m venv env && . env/bin/activate
pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118   # Isaac Lab 2.1 wants torch 2.5.1
pip install "setuptools<70" wheel toml "numpy==1.26.4"; pip install --no-build-isolation flatdict==4.0.1
git clone --branch v2.1.0 https://github.com/isaac-sim/IsaacLab.git && ./IsaacLab/isaaclab.sh --install rsl_rl
```

One Isaac job needs about 7 GB of RAM, and the first camera run compiles shaders for several minutes. Run jobs one at a time, capped:
`systemd-run --user -p MemoryMax=6500M -p RuntimeMaxSec=3600 <command>`

## 2. Run a demo

### Launch with one command

`launch_isaac.sh` runs any script in `scripts/` with the Isaac Sim python, accepts the licence prompt, caps memory at 6.5 GB and refuses to start when less than 5 GB of disk is free.

```bash
. env/bin/activate                                   # the venv from section 1
./launch_isaac.sh ur10_pick_place.py --out out       # one demo
HERO_LOOK=room ./launch_isaac.sh franka_pick_place.py --out out/franka_pp
HERO_LOOK=warehouse ./launch_isaac.sh franka_ik_circle.py --out out/franka_ik
HERO_LOOK=warehouse ./launch_isaac.sh robot_lineup.py --out out/lineup
ROS=1 ./launch_isaac.sh SCRIPT.py                   # sets up ROS 2 Humble and the ROS 2 bridge; the ROS demos live in isaac-arms and isaac-navigation
```

The first start compiles shaders and can take several minutes. If a window opens or a script waits for input, check that `OMNI_KIT_ACCEPT_EULA=YES` is set. Run one Isaac job at a time.

All scripts run without a window from `scripts/` with the Isaac Sim python, one at a time (see section 1). Results are written to `--out`.

**Scripted scenes** (no learning)

| Scene | Command | Idea from |
|---|---|---|
| UR10 pick and place | `python scripts/ur10_pick_place.py --out out` | Isaac's stock controller |
| UR10 colour pick | `python scripts/ur10_pick_by_color.py --out out` (camera: `--cam x,y,z,pitch,yaw`, `--focal`) | UR3 colour-pick demo |
| Franka pick and place | `python scripts/franka_pick_place.py --out out` | Isaac's stock controller |
| Franka IK circle | `python scripts/franka_ik_circle.py --out out` | Isaac's Lula solver |
| UR10 conveyor sort | `python scripts/ur10_conveyor_sort.py --out out` (1920x1080) | UR3 conveyor package |
| UR10 dual-arm sort | `python scripts/ur10_dual_arm_sort.py --out out` | UR3 dual-arm package |
| UR10 mobile pick | `python scripts/ur10_mobile_pick.py --out out` | mobile manipulator project |
| Jetbot planned navigation | `python scripts/jetbot_planned_nav.py --out out` | rosnav (A* path, goals) |
| Jetbot fleet navigation | `python scripts/jetbot_fleet_nav.py --out out` | rosnav (multi-robot) |

**Trained tasks**

| Task | Command |
|---|---|
| Train an Isaac Lab locomotion task | from the `IsaacLab/` clone: `./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Unitree-Go2-v0 --num_envs 2048 --max_iterations 300` |
| Evaluate a trained policy | copy `scripts/eval_policy.py` into `IsaacLab/scripts/reinforcement_learning/rsl_rl/`, then run it with `--task <Play task> --num_envs 256` |

Training the Go2 flat task takes about 4 minutes on this laptop.

## 3. Results, read honestly

### 3.1 Scripted scenes

| Demo | Scripted or trained | Evaluated? |
|---|---|---|
| UR10 pick and place, UR10 colour pick | Scripted (`PickPlaceController`, suction) | End position error only, one run |
| ANYmal-D, Go2, Spot, H1, G1, Cassie, Go2 rough | Trained, PPO | Training-log numbers only |
| UR10 reach, Franka lift cube, Franka open drawer | Trained, PPO | Short evaluation (section 3 table below) |
| Shadow hand repose | Trained, PPO | No |


**Scripted arm demos: no learning.** They use Isaac's built-in `PickPlaceController` and a suction gripper. The controller does the work.

| Robot | What | Result (one run, fixed cube positions, no randomisation) |
|---|---|---|
| UR10 | Suction pick and place of one cube (`scripts/ur10_pick_place.py`) | Cube ends within 1 mm of the target |
| UR10 | Four coloured cubes, one after another, each to its own slot (`scripts/ur10_pick_by_color.py`) | All four placed, 0.000 m error at the end of each pick |

**Newer scripted scenes (ideas from my UR3 pick-and-place and rosnav projects): framing checked, no results yet.** `ur10_conveyor_sort.py`, `ur10_dual_arm_sort.py`, `ur10_mobile_pick.py`, `ur10_stack_cubes.py`, `jetbot_planned_nav.py` and `jetbot_fleet_nav.py` are all scripted: the belt, the base motion and the planner are hand-written, not learned, and the navigation planner is a simple A* script, not Nav2. Their first full runs were unusable: the views pointed at empty floor, and in the dual-arm scene both arms sat on top of each other. The views are now aimed from the target position (`scripts/camera_rig.py`) and the arms are placed correctly. Only short runs of 300 to 600 steps have been checked by eye since. The mobile base has visual wheels that roll as it moves, but the base is moved directly, not driven by them. None of these has a finished run or a result number here yet.

### 3.2 Trained locomotion

PPO, Isaac Lab's stock `Isaac-Velocity-Flat-*` tasks, rsl_rl, 2048 envs, flat ground, seed 1. Numbers are the last training iteration, read from the logs.

| Robot | Iterations (wall time) | Mean reward | Velocity error xy (m/s) | Yaw error (rad/s) | Falls at the end (`base_contact` terminations per reset step; a log value, not a fall rate) |
|---|---|---|---|---|---|
| ANYmal-D | 250 (6 min 40 s) | 11.7 | 0.53 | 0.32 | 0.375, the highest of all runs |
| Unitree Go2 | 300 (4 min) | 29.0 | 0.28 | 0.45 | none |
| Unitree H1 | 400 (19 min) | 29.4 | 0.20 | 0.47 | none |
| Spot | 500 (resumed from 150 after a reboot) | 229.8 | **1.28** | 0.21 | not logged; mean episode 886 of 1000 steps, so some falls |
| Unitree G1 | 1500 (54 min) | 25.9 | 0.26 | 0.53 | none (full 1000-step episodes) |
| Cassie | 400 (16 min) | 27.0 | 0.35 | **1.04** | 0.125 (mean episode 918 of 1000 steps, so some episodes end early) |
| Go2 rough terrain (1024 envs) | 400 | 9.8 | **1.33** | 0.55 | none at the end; average terrain level only 0.27 |
| Go2 rough terrain, resumed from iteration 399 (1024 envs) | 1177 (stopped by a 90 min cap) | 12.1 | **1.09** | 0.58 | 0.33 at the last logged iteration (single value, noisy); average terrain level 2.27; mean episode 875 of 1000 steps |

<p align="center"><img src="docs/tracking_errors.png" alt="Command tracking errors per robot" width="640"></p>

### 3.3 Trained arms

Isaac Lab stock tasks, rsl_rl PPO, 1024 training environments, one seed. Evaluation: the `Play` version of each task, 256 environments, 1500 steps (`scripts/eval_policy.py`), reading metrics only on steps where an episode ended.

| Task | Training iterations | What the evaluation shows |
|---|---|---|
| UR10 reach (`Isaac-Reach-UR10-v0`) | 200 | End-effector position error **4.2 cm**, orientation error 0.17 rad. All 256 environments ran to the time limit, none failed early. |
| Franka lift cube (`Isaac-Lift-Cube-Franka-v0`) | 300 | The cube is lifted (lifting reward 4.27) but ends **0.50 m** from its goal on average, so goal tracking is weak. About a quarter of episode ends are drops (0.61 drop terminations against 1.77 time-outs per reset step). |
| Franka open drawer (`Isaac-Open-Drawer-Franka-v0`) | 300 | **No success rate available**: the task only logs reward terms. The handle approach term is 3.96 and the open-drawer bonus 5.61, which are reward units, not a fraction of drawers opened. |

These runs are short (the stock tasks are normally trained much longer), so read them as a floor. The reward values are per-episode sums from Isaac Lab, not probabilities.

<p align="center"><img src="docs/training_curves.png" alt="Mean training reward per iteration for each run" width="760"></p>

Training curves (`scripts/plot_training_curves.py`). Cassie, Go2 rough and Franka lift cube are still rising at the last iteration, so they are undertrained; UR10 reach falls in its last few iterations. Mean reward averages finished episodes only, so any run reads low for its first ~40 iterations. That is the likely reason the resumed Spot leg starts near 0 although it loaded the iteration-150 checkpoint (not verified).

### 3.4 How to read it

Without fooling yourself:
- **Rewards cannot be compared between robots.** Each task has its own reward terms and scales. Spot's 230 does not mean it walks better than Go2's 29.
- **Spot is still the weakest result.** The second run (500 iterations, up from 300) cut the velocity error from 1.79 to 1.28 m/s, which is still poor, and episodes now end early on average (886 of 1000 steps). It needs more iterations or tuning.
- **ANYmal-D was stopped early.** At 250 iterations it had the most `base_contact` terminations of all runs (0.375 per reset step; a log count, not a per-episode fall rate). Go2 and H1 logged none, but their yaw tracking (about 0.45 rad/s) is poor.
- **No evaluation was run.** These are training-log statistics, not a held-out test. One seed each, no confidence intervals, no baseline.
- **Flat ground only.** No slopes, stairs or pushes beyond the task defaults, and nothing is transferred to a real robot.

### 3.6 Nav2 in MuJoCo (CPU only)

`scripts/nav2_mujoco/` drives a small two-wheeled robot through the same room as the Jetbot scene with the real Nav2 stack (ROS 2 Humble, NavFn planner, DWB controller, static map). MuJoCo simulates the robot and a laser scan, and a small bridge (`bridge.py`) publishes the scan, odometry and transforms and takes velocity commands. This is not Isaac: it needs no GPU, and it is not connected to Isaac's ROS 2 bridge.

| Run | Goals reached (of 3) | Note |
|---|---|---|
| Default settings, tight inflation | 1 | Two goals failed ("plan of zero length", "failed to make progress"); the CPU was also busy |
| Looser inflation, CPU free | 3 (33.7, 58.3 and 75.3 simulated s) | |
| Same, with the video drawn live | 1 | Drawing frames slowed the simulation and broke Nav2's timing, so the video is now replayed from a pose log |
| Replayed video run | 3 (32.5, 57.7 and 75.1 simulated s) | `scripts/nav2_mujoco/run_demo.sh OUTDIR --frames` |

One room, one robot, three goals. Odometry is the simulator's true pose, and there is no localisation (the map to odom link is fixed). The settings come from Humble's defaults with a smaller robot radius, lower obstacle inflation, a longer progress allowance and a larger local window, using the rosnav settings as a guide. A variant with two patrolling boxes (`DYNAMIC=1`) is written but does not work yet: one run reached 1 of 3 goals, and a second, slower run was stopped after 240 simulated seconds without reaching the first goal (the robot ended up at the wall next to a moving box).

### 3.7 Realistic worlds

The scripted scenes use Isaac's plain grid floor unless told otherwise. `scripts/hero_look.py` switches the look with one environment variable, so no scene code changes:

| `HERO_LOOK` | What you get |
|---|---|
| unset | Isaac's default grid floor |
| `1`, `dark`, `outdoor` | clear-sky light with a light, dark or grass-coloured floor |
| `room`, `warehouse`, `office` | an indoor environment from NVIDIA's Isaac asset server, loaded at run time |

```bash
HERO_LOOK=room python scripts/ur10_stack_cubes.py --out out
```

Status: the `room` look is checked on the stacking and mobile pick scenes (wood floor, walls, window, soft light). The `warehouse` and `office` looks are not checked yet. Full-length runs in the room are still to do. One thing to check there: the room has a large piece of furniture near the origin, so the arm and cubes may overlap it.

For the Nav2 run in section 3.6, two more scripts work from the saved pose log and need no Isaac and no GPU:

- `scripts/nav2_mujoco/topdown_render.py RUN_DIR OUT.mp4` draws the occupancy map, the robot with its heading, the trail it drove and the three goals, with a simulated-time label. The trail is where the robot went, not the path the planner chose.
- `scripts/nav2_mujoco/dress_room.py RUN_DIR` writes `room_real.xml`, a copy of the room with furniture meshes of the same footprint as the obstacle boxes and a textured floor. It is visual only, so the same pose log replays on it.

Asset sources: furniture models and textures are CC0 from [Poly Haven](https://polyhaven.com) (Wooden Table 01, Shelf 01, School Desk 01, Metal Office Desk, Drawer Cabinet, Concrete Floor 02, Wood Table 001). The Isaac rooms are not copied into this repo; NVIDIA's own asset licence applies to them.

### 3.8 Robots in Isaac RTX

Robots render in Isaac RTX. `scripts/robot_lists.py` lists 82 robot files (name: USD file) that the scene scripts load:

<p align="center"><img src="docs/robot_gallery.jpg" alt="Twelve robots rendered in Isaac RTX: Go2, A1, Spot, Jackal, Dingo, Create 3, CRX-10iA, Festo cobot, Crazyflie, Allegro hand, OP3, OpenMANIPULATOR-X" width="90%"/></p>

<details>
<summary><b>Robot names in <code>robot_lists.py</code></b></summary>

NVIDIA and ROBOTIS models: op3, omx, spot, go2, ridgeback_ur5, gen3, tm12, h1, g1, a1, franka, jackal, dingo, rizon4, crx10, shadow_hand, tidybot, ur5e, panda, stretch, festo, create3, turtlebot3, crazyflie, allegro, robotiq85, neo, digit, gr1, star1, phoenix, tienkung, px5, h1_hand, g1_hand, quadcopter, ingenuity, anymal_b, anymal_c, anymal_d, spot_arm, b2, go1, aliengo, laikago, jaco2, rs007l, kr210, nex10, limo, festo_cobot.

Converted from MuJoCo Menagerie (names start with `mj_`): agilex_piper, agility_cassie, aloha, anybotics_anymal_c, apptronik_apollo, berkeley_humanoid, bitcraze_crazyflie_2, boston_dynamics_spot, google_barkour_vb, kinova_gen3, kuka_iiwa_14, leap_hand, pal_tiago, rainbow_robotics_rby1, rethink_robotics_sawyer, robotiq_2f85, robotiq_2f85_v4, shadow_dexee, shadow_hand, sharpa_wave, skydio_x2, tetheria_aero_hand_open, trossen_vx300s, ufactory_xarm7, umi_gripper, unitree_a1, unitree_go1, unitree_go2, unitree_h1, universal_robots_ur10e, wonik_allegro.

Some of these are only loaded for pictures (no motion). Listing a robot here does not mean it has a working policy or task.

</details>

Joints moved by a hand-coded sine sweep with gravity off. No learned policy, and the robots do not walk.

<p align="center">
<img src="docs/motion/spot_motion.gif" width="32%"/> <img src="docs/motion/a1_motion.gif" width="32%"/> <img src="docs/motion/go2_motion.gif" width="32%"/><br/>
<img src="docs/motion/h1_motion.gif" width="32%"/> <img src="docs/motion/g1_motion.gif" width="32%"/> <img src="docs/motion/franka_motion.gif" width="32%"/>
</p>

```bash
HERO_LOOK=room python scripts/lab_scene.py --robots franka,gen3,tm12 --out out/lab     # robot on a table with blocks
HERO_LOOK=room python scripts/robot_stills.py --only spot,go2 --out out/stills         # three angles per robot
HERO_LOOK=room python scripts/robot_lineup.py --out out/lineup                         # biped, quadruped, mobile base and arms together
HERO_LOOK=outdoor python scripts/stairs_scene.py --out out/stairs                      # legged robots placed on box stairs (placed, not climbing)
```

Add `--pt` to any of them for path tracing (slower, cleaner light). On the CPU, with no Isaac: `MUJOCO_GL=osmesa python scripts/mujoco_stills.py`, `scripts/metaworld_clip.py` (Meta-World scripted experts, needs `pip install` of Meta-World, MIT) and `scripts/mujoco_tidybot.py`.

Credits: worlds (Simple Room, Simple Warehouse, warehouse with forklifts, warehouse with shelves, Office, Hospital, Rivermark) and the Jackal, Dingo, Create 3, Go2, A1, Spot, CRX-10iA, Festo cobot, Crazyflie, Allegro hand, Franka, G1, H1, TM12 and Gen3 robots are NVIDIA Isaac Sim 4.5 assets, used under NVIDIA's asset terms; the USD files are not republished here. OP3 and OpenMANIPULATOR-X are ROBOTIS (Apache-2.0). Props and skies are Poly Haven (CC0). Robots converted from MuJoCo Menagerie keep their original licences.

### 3.9 MoveIt 2 planning for the Franka Panda

`scripts/moveit_plan/plan_panda2.py` plans a pick and place with MoveIt 2.5.10 (ROS 2 Humble, OMPL RRTConnect) on the Panda. The planning scene holds a table, a cube and a post that the arm has to go around. `run_plan2.sh` starts `move_group` on its own, plans, saves the trajectories as JSON and stops it.

| Segment | Type | Result |
|---|---|---|
| Above the cube | joint space, collision checked | solved |
| Down to the cube | straight line (Cartesian) | solved, 100% of the path |
| Lift with the cube | straight line, cube attached to the hand | solved, 100% |
| Over the bin, around the post | joint space, cube attached | solved |
| Down to the bin | straight line, cube attached | solved, 100% |
| Retreat, then back to ready | straight line, joint space | solved |

9 of 9 segments solved in one run. The trajectories were then played on the Franka in Isaac; the cube is carried by script, not by a physical grasp. Straight-line speed is set to a fixed 0.08 m/s because MoveIt gives no timing for those paths. One arm, one scene, one run.

![Franka placing the cube, trajectory planned by MoveIt 2](docs/franka_moveit_plan.jpg)

A frame from the collision-aware plan played on the Franka in Isaac RTX: the cube is carried over the post (yellow) and lowered onto the pad, and the log shows it ending 1 mm from the target. The cube is moved by script while carried, not by a physical grasp. One run, in one room.

## 4. Problems met and fixes

All of these were hit on this machine.

| Problem | Fix |
|---|---|
| **Startup hangs forever** after "app ready" | Start `SimulationApp` in its no-window mode and pass `"create_new_stage": False`. The default waits for a viewport frame that never comes. |
| **Isaac Lab core package fails to build** | `flatdict` needs `pkg_resources`: old setuptools and `--no-build-isolation`. The core package also needs `toml`. Keep numpy below 2. |
| **Newest torch does not match Isaac Lab 2.1** | Use torch 2.5.1 (cu118). |
| **UR10 suction never grips** | `end_effector_offset` is the height of the cup above the cube centre. 0.20 m leaves the cup 0.2 m up; 0.025 m works. |
| **Two jobs at once run out of memory** | One job needs about 7 GB. Run one at a time as capped services. |

## 5. Limits and not done yet

- **Cassie:** the first run hit the 25-minute cap at iteration 248 and was played back from iteration 200. It was re-run for the full 400 iterations once the GPU was free. Forward speed tracking is fair (0.35 m/s) but yaw tracking is poor (1.04 rad/s) and some episodes end early (mean episode 918 of 1000 steps).
- **Go2 on rough terrain, second run:** resumed from iteration 399 and stopped at 1177 by a time cap, so it is not converged. Velocity error fell from 1.33 to 1.09 m/s (still poor) and the terrain level rose from 0.27 to 2.27, but the last iteration logged some `base_contact` terminations and the figures come from one iteration of one seed. No held-out evaluation.
- **Go2 on rough terrain:** the first run was cut short and a GPU fault (NVIDIA Xid, reboot needed) killed the next attempt, so this is the third run. It completed 400 iterations: mean reward 9.8, velocity error xy 1.33 m/s (poor), average terrain level only 0.27, 1024 environments. The GIF follows one of 8 robots on random rough ground. It stands and moves, but tracking is weak, and other robots in the same run sprawled flat or stayed on stairs, so this is the best of four I looked at, not typical.
- **Arm tasks:** UR10 reach, Franka lift and Franka drawer now have a short evaluation (see section 3); the drawer has no success measure, and the Shadow hand is trained but not evaluated. No arm task has a real success rate.
- **G1:** the full run finished and it stays up, but yaw tracking is poor (0.53 rad/s) and the reward is not comparable to other robots.
- **OP3 in Isaac:** not possible on this install. The [OP3 repo](https://github.com/darshmenon/op3-bipedal-rl) needs Isaac Sim 5.x / Isaac Lab 2.3.
- **ROS 2 link through Isaac's bridge:** MoveIt 2 to the Franka in Isaac ran 5 of 5 trajectory segments (code in isaac-arms). Nav2 for the quadruped is not connected to Isaac; Nav2 has been run against MuJoCo instead (section 3.6). Planned but not yet played in Isaac: a Cartesian path and collision objects for the Franka (section 3.9). Not tried: MoveIt for the UR10.
- **A parallel-jaw gripper (Robotiq 2F-140 or 2F-85) on the UR10 is not working.** The suction gripper in the UR10 demos attaches a joint when the cup is near the cube, so it is not a physical grasp. A first attempt to bolt the 2F-140 to the UR10e wrist with a fixed joint gave PhysX errors and an unusable render; the likely cause is that the joint targeted the wrong body. My UR3 project also never got a Robotiq to hold a cube reliably in Gazebo. Unverified.

## 6. Related repos

| Repo | What it has |
|---|---|
| [isaacsim-ur-rl](https://github.com/darshmenon/isaacsim-ur-rl) | UR10 reach with SAC, impedance and force-aware control in Isaac Sim |
| [isaacsim-quadruped-terrain](https://github.com/darshmenon/isaacsim-quadruped-terrain) | ANYmal quadruped PPO across terrains in Isaac Sim |
| [rl-bipedal-walking](https://github.com/darshmenon/rl-bipedal-walking) | Unitree H1 in MuJoCo, Gazebo and Isaac Lab |
| [op3-bipedal-rl](https://github.com/darshmenon/op3-bipedal-rl) | ROBOTIS OP3 biped: MuJoCo, plus an Isaac Lab track |
| [UR3_ROS2_PICK_AND_PLACE](https://github.com/darshmenon/UR3_ROS2_PICK_AND_PLACE) | UR3 pick and place with MoveIt 2 (the ROS 2 side of the arm demo) |
| [rosnav](https://github.com/darshmenon/rosnav) | Nav2, SLAM and multi-robot navigation (the ROS 2 side of the quadruped and mobile robot ideas) |
| [quadruped-robotics-stack](https://github.com/darshmenon/quadruped-robotics-stack) | Unitree Go2 stack: PPO in MuJoCo and Gazebo |

Credits: NVIDIA Isaac Sim and Isaac Lab, ROBOTIS (OP3, OpenMANIPULATOR-X), MuJoCo and MuJoCo Menagerie, Poly Haven (CC0). Code is MIT licensed (`LICENSE`).

## Works well with

| Repo | How |
|---|---|
| [isaac-arms](https://github.com/darshmenon/isaac-arms) | arms |
| [isaac-legged](https://github.com/darshmenon/isaac-legged) | legged |
| [isaac-navigation](https://github.com/darshmenon/isaac-navigation) | navigation |
| [isaac-worlds](https://github.com/darshmenon/isaac-worlds) | worlds |

More robotics tools and stacks: [github.com/darshmenon](https://github.com/darshmenon?tab=repositories). If this helps you, a star on the repos you use is appreciated.
