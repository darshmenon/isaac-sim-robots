<div align="center">

# isaac-sim-robots

### Isaac Sim 4.5 · Isaac Lab 2.1 · UR10 arm · legged robots · headless on one laptop

![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.5.0-76b900?logo=nvidia)
![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.1.0-76b900?logo=nvidia)
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Status](https://img.shields.io/badge/status-quick%20demos%2C%20not%20a%20benchmark-orange)

</div>

---

**A working Isaac Sim / Isaac Lab setup that runs headless on a laptop (RTX 3500 Ada 12 GB, 15 GB RAM, pip install), the fixes it took to get there, and short recorded demos.** Everything is simulation, one seed, minutes of training. It is not a benchmark, not tuned, and nothing was tested on hardware.

| UR10 pick and place | UR10 colour pick | ANYmal-D walking |
|:-:|:-:|:-:|
| <img src="docs/ur10_pick_place.gif" width="280"> | <img src="docs/ur10_pick_by_color.gif" width="280"> | <img src="docs/anymal_d_walk.gif" width="280"> |
| scripted controller | scripted controller | trained, PPO |

| Go2 walking | Spot walking | H1 walking |
|:-:|:-:|:-:|
| <img src="docs/go2_flat_walk.gif" width="280"> | <img src="docs/spot_flat_walk.gif" width="280"> | <img src="docs/h1_flat_walk.gif" width="280"> |
| trained, PPO | trained, PPO (weakest) | trained, PPO |

| G1 walking | Cassie walking | Go2 rough terrain |
|:-:|:-:|:-:|
| <img src="docs/g1_flat_walk.gif" width="280"> | <img src="docs/cassie_flat_walk.gif" width="280"> | <img src="docs/go2_rough_walk.gif" width="280"> |
| trained, PPO, 1500 it | trained, PPO, 400 it | trained, PPO, 400 it, random rough ground |

| UR10 reach | Franka lift cube | Franka open drawer | Shadow hand repose |
|:-:|:-:|:-:|:-:|
| <img src="docs/ur10_reach.gif" width="210"> | <img src="docs/franka_lift_cube.gif" width="210"> | <img src="docs/franka_open_drawer.gif" width="210"> | <img src="docs/shadow_hand_repose.gif" width="210"> |
| trained, PPO, 200 it | trained, PPO | trained, PPO | trained, PPO, 400 it |

**Start here**
- [1. Install](#1-install)
- [2. Run a demo](#2-run-a-demo)
- [3. Results, read honestly](#3-results-read-honestly)
- [4. Problems met and fixes](#4-problems-met-and-fixes)
- [5. Not done yet](#5-not-done-yet)
- [6. Related repos](#6-related-repos)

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

| Demo | Command | Output |
|---|---|---|
| UR10 pick and place | `python scripts/ur10_pick_place.py --out out` | MP4 and GIF in `out/` |
| UR10 colour pick | `python scripts/ur10_pick_by_color.py --out out` | MP4 and GIF in `out/` |
| Any Isaac Lab walking task | from the `IsaacLab/` clone: `scripts/train_play_record.sh NAME TRAIN_TASK PLAY_TASK 2048 300` | MP4 and GIF in `~/isaac_demos/` |

Walking example (about 4 minutes on this laptop):
```bash
scripts/train_play_record.sh go2_flat Isaac-Velocity-Flat-Unitree-Go2-v0 Isaac-Velocity-Flat-Unitree-Go2-Play-v0 2048 300
```

## 3. Results, read honestly

**Scripted arm demos: no learning.** They use Isaac's built-in `PickPlaceController` and a suction gripper. The controller does the work.

| Robot | What | Result (one run, fixed cube positions, no randomisation) |
|---|---|---|
| UR10 | Suction pick and place of one cube (`scripts/ur10_pick_place.py`) | Cube ends within 1 mm of the target |
| UR10 | Four coloured cubes, one after another, each to its own slot (`scripts/ur10_pick_by_color.py`) | All four placed, 0.000 m error at the end of each pick |

**Trained walking policies.** PPO, Isaac Lab's stock `Isaac-Velocity-Flat-*` tasks, rsl_rl, 2048 envs, flat ground, seed 1. Numbers are the last training iteration, read from the logs.

| Robot | Iterations (wall time) | Mean reward | Velocity error xy (m/s) | Yaw error (rad/s) | Falls at the end (`base_contact` terminations per reset step; a log value, not a fall rate) |
|---|---|---|---|---|---|
| ANYmal-D | 250 (6 min 40 s) | 11.7 | 0.53 | 0.32 | 0.375, the highest of all runs |
| Unitree Go2 | 300 (4 min) | 29.0 | 0.28 | 0.45 | none |
| Unitree H1 | 400 (19 min) | 29.4 | 0.20 | 0.47 | none |
| Spot | 500 (resumed from 150 after a reboot) | 229.8 | **1.28** | 0.21 | not logged; mean episode 886 of 1000 steps, so some falls |
| Unitree G1 | 1500 (54 min) | 25.9 | 0.26 | 0.53 | none (full 1000-step episodes) |
| Cassie | 400 (16 min) | 27.0 | 0.35 | **1.04** | 0.125 (mean episode 918 of 1000 steps, so some episodes end early) |
| Go2 rough terrain (1024 envs) | 400 | 9.8 | **1.33** | 0.55 | none at the end; average terrain level only 0.27 |

<p align="center"><img src="docs/tracking_errors.png" alt="Command tracking errors per robot" width="640"></p>

**Arm policies, evaluated.** Isaac Lab stock tasks, rsl_rl PPO, 1024 training environments, one seed. Evaluation: the `Play` version of each task, 256 environments, 1500 steps (`scripts/eval_policy.py`), reading metrics only on steps where an episode ended.

| Task | Training iterations | What the evaluation shows |
|---|---|---|
| UR10 reach (`Isaac-Reach-UR10-v0`) | 200 | End-effector position error **4.2 cm**, orientation error 0.17 rad. All 256 environments ran to the time limit, none failed early. |
| Franka lift cube (`Isaac-Lift-Cube-Franka-v0`) | 300 | The cube is lifted (lifting reward 4.27) but ends **0.50 m** from its goal on average, so goal tracking is weak. About a quarter of episode ends are drops (0.61 drop terminations against 1.77 time-outs per reset step). |
| Franka open drawer (`Isaac-Open-Drawer-Franka-v0`) | 300 | **No success rate available**: the task only logs reward terms. The handle approach term is 3.96 and the open-drawer bonus 5.61, which are reward units, not a fraction of drawers opened. |

These runs are short (the stock tasks are normally trained much longer), so read them as a floor. The reward values are per-episode sums from Isaac Lab, not probabilities.

How to read it without fooling yourself:
- **Rewards cannot be compared between robots.** Each task has its own reward terms and scales. Spot's 230 does not mean it walks better than Go2's 29.
- **Spot is still the weakest result.** The second run (500 iterations, up from 300) cut the velocity error from 1.79 to 1.28 m/s, which is still poor, and episodes now end early on average (886 of 1000 steps). It needs more iterations or tuning.
- **ANYmal-D was stopped early.** At 250 iterations it had the most `base_contact` terminations of all runs (0.375 per reset step; a log count, not a per-episode fall rate). Go2 and H1 logged none, but their yaw tracking (about 0.45 rad/s) is poor.
- **No evaluation was run.** These are training-log statistics, not a held-out test. One seed each, no confidence intervals, no baseline.
- **Flat ground only.** No slopes, stairs or pushes beyond the task defaults, and nothing is transferred to a real robot.

**Problems with the recordings themselves**
- The ANYmal-D, Go2 flat, H1 and G1 GIFs show 16 robots at once from a distance, with command arrows on top. They are hard to judge by eye.
- The Spot GIF was re-recorded close up with one robot in frame.
- The colour pick GIF now shows the whole workspace (all four cubes and slots) and plays at 6x speed. The slots are empty floor, not marked, so you only see them once a cube lands.

## 4. Problems met and fixes

All of these were hit on this machine.

| Problem | Fix |
|---|---|
| **Startup hangs forever** after "app ready" | `SimulationApp({"headless": True, "create_new_stage": False})`. The default waits for a viewport frame that never comes. |
| **Isaac Lab core package fails to build** | `flatdict` needs `pkg_resources`: old setuptools and `--no-build-isolation`. The core package also needs `toml`. Keep numpy below 2. |
| **Newest torch does not match Isaac Lab 2.1** | Use torch 2.5.1 (cu118). |
| **UR10 suction never grips** | `end_effector_offset` is the height of the cup above the cube centre. 0.20 m leaves the cup 0.2 m up; 0.025 m works. |
| **Two jobs at once run out of memory** | One job needs about 7 GB. Run one at a time as capped services. |

## 5. Not done yet

- **Cassie:** the first run hit the 25-minute cap at iteration 248 and was recorded from iteration 200. It was re-run for the full 400 iterations once the GPU was free. Forward speed tracking is fair (0.35 m/s) but yaw tracking is poor (1.04 rad/s) and some episodes end early (mean episode 918 of 1000 steps).
- **Go2 on rough terrain:** the first run was cut short and a GPU fault (NVIDIA Xid, reboot needed) killed the next attempt, so this is the third run. It completed 400 iterations: mean reward 9.8, velocity error xy 1.33 m/s (poor), average terrain level only 0.27, 1024 environments. The clip follows one of 8 robots on random rough ground. It stands and moves, but tracking is weak, and other robots in the same run sprawled flat or stayed on stairs, so this is the best of four I looked at, not typical.
- **Arm tasks:** UR10 reach, Franka lift and Franka drawer now have a short evaluation (see section 3); the drawer has no success measure, and the Shadow hand is still recorded but not evaluated. No arm task has a real success rate.
- **G1:** the full run finished and it stays up, but yaw tracking is poor (0.53 rad/s) and the reward is not comparable to other robots.
- **OP3 in Isaac:** not possible on this install. The [OP3 repo](https://github.com/darshmenon/op3-bipedal-rl) needs Isaac Sim 5.x / Isaac Lab 2.3.
- **ROS 2 link** (UR3 MoveIt pick and place, quadruped Nav2) through Isaac's ROS 2 bridge: the extension is installed, but nothing is connected or tested.
- **No licence file yet.**

## 6. Related repos

| Repo | What it has |
|---|---|
| [isaacsim-ur-rl](https://github.com/darshmenon/isaacsim-ur-rl) | UR10 reach with SAC, impedance and force-aware control in Isaac Sim |
| [isaacsim-quadruped-terrain](https://github.com/darshmenon/isaacsim-quadruped-terrain) | ANYmal quadruped PPO across terrains in Isaac Sim |
| [rl-bipedal-walking](https://github.com/darshmenon/rl-bipedal-walking) | Unitree H1 walking: MuJoCo, Gazebo and an Isaac Lab clip |
| [op3-bipedal-rl](https://github.com/darshmenon/op3-bipedal-rl) | ROBOTIS OP3 biped: MuJoCo, plus an Isaac Lab track |
| [UR3_ROS2_PICK_AND_PLACE](https://github.com/darshmenon/UR3_ROS2_PICK_AND_PLACE) | UR3 pick and place with MoveIt 2 (the ROS 2 side of the arm demo) |
| [rosnav](https://github.com/darshmenon/rosnav) | Nav2, SLAM and multi-robot navigation (the ROS 2 side of the quadruped and mobile robot ideas) |
| [quadruped-robotics-stack](https://github.com/darshmenon/quadruped-robotics-stack) | Unitree Go2 stack: PPO in MuJoCo and Gazebo |

Scripts: `scripts/ur10_pick_place.py`, `scripts/ur10_pick_by_color.py`, `scripts/train_play_record.sh`.
