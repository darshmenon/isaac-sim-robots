# isaac-sim-robots

Quick, honest Isaac Sim 4.5 / Isaac Lab 2.1 experiments run headless on one laptop (RTX 3500 Ada 12 GB, 15 GB RAM, pip install, Python 3.10). Each script or task writes an MP4 and a GIF.

**What this is:** a working setup, the fixes it took to get there, and short demos. **What this is not:** a benchmark, a tuned result, or anything tested on hardware. Everything is simulation, one seed, a few minutes of training.

## Results

Two kinds of demos, and they are not the same thing:

**Scripted arm demos (no learning).** These use Isaac's built-in `PickPlaceController` and a suction gripper. The controller does the work; nothing is trained.

| Robot | What | Result (one run, fixed cube positions, no randomisation) |
|---|---|---|
| UR10 | Suction pick and place of one cube (`scripts/ur10_pick_place.py`) | Cube ends within 1 mm of the target |
| UR10 | Four coloured cubes, one after another, each to its own slot (`scripts/ur10_pick_by_color.py`) | All four placed, 0.000 m error at the end of each pick |

**Trained walking policies (PPO, Isaac Lab's stock `Isaac-Velocity-Flat-*` tasks, rsl_rl, 2048 envs, flat ground, seed 1).** The numbers are the last training iteration, read from the logs.

| Robot | Iterations (wall time) | Mean reward | Velocity error xy (m/s) | Yaw error (rad/s) | Falls at the end (`base_contact` rate) |
|---|---|---|---|---|---|
| ANYmal-D | 250 (6 min 40 s) | 11.7 | 0.53 | 0.32 | still falling (0.375) |
| Unitree Go2 | 300 (4 min) | 29.0 | 0.28 | 0.45 | none |
| Unitree H1 | 400 (19 min) | 29.4 | 0.20 | 0.47 | none |
| Spot | 300 (14 min) | 217.6 | **1.79** | 0.26 | not logged for this task |

How to read this without fooling yourself:
- **Rewards cannot be compared between robots.** Each task has its own reward terms and scales. Spot's 217 does not mean it walks better than Go2's 29.
- **Spot is the weakest result here.** A velocity error of 1.79 m/s means it does not follow the commanded speed well. It stays up (episodes run to the time limit), but I would not call it walking well. It needs more iterations or tuning.
- **ANYmal-D was stopped early.** At 250 iterations it still falls in about a third of episodes. Go2 and H1 survive the full 20 s episodes, but their yaw tracking (about 0.45 rad/s) is poor.
- **No evaluation was run.** These are training-log statistics from the last iteration, not a held-out test. One seed each, no confidence intervals, no comparison to a baseline.
- **Flat ground only.** No slopes, stairs, pushes or noise beyond the task defaults, and nothing is transferred to a real robot.

![UR10 pick and place](docs/ur10_pick_place.gif)
![UR10 colour pick](docs/ur10_pick_by_color.gif)
![ANYmal-D walking](docs/anymal_d_walk.gif)
![Go2 walking](docs/go2_flat_walk.gif)
![Spot walking](docs/spot_flat_walk.gif)
![H1 walking](docs/h1_flat_walk.gif)

Known problems with the recordings themselves:
- The legged GIFs show 16 robots at once from a distance, with command arrows on top. They are hard to judge by eye.
- The Spot GIF has a low camera and the robots are tiny at the horizon. It is the worst of the set and should be re-recorded.
- The colour pick GIF is zoomed in on the arm; the four cubes are not all in frame at once.

## Not done yet
- Cassie, UR10 reach, Franka lift cube, Franka open drawer, Shadow hand, Go2 on rough terrain: queued, not recorded.
- Unitree G1: a first run was stopped after 93 of 600 iterations while it was still improving. A full 1500-iteration run is queued. G1 is slow to learn, so expect it to need that.
- OP3 in Isaac: not possible on this install (the OP3 repo needs Isaac Sim 5.x / Isaac Lab 2.3).
- Link to ROS 2 (UR3 MoveIt pick and place, quadruped Nav2) through Isaac's ROS 2 bridge: the bridge extension is installed, but nothing has been connected or tested.
- No licence file yet.

## Setup that worked
```bash
python3 -m venv env && . env/bin/activate
pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118   # Isaac Lab 2.1 wants torch 2.5.1
pip install "setuptools<70" wheel toml "numpy==1.26.4"; pip install --no-build-isolation flatdict==4.0.1
git clone --branch v2.1.0 https://github.com/isaac-sim/IsaacLab.git && ./IsaacLab/isaaclab.sh --install rsl_rl
```

## Problems met and fixes (all hit on this machine)
- **Startup hangs forever** after "app ready": use `SimulationApp({"headless": True, "create_new_stage": False})`. The default waits for a viewport frame that never comes.
- **Isaac Lab core package fails to build**: `flatdict` needs `pkg_resources` (old setuptools, `--no-build-isolation`) and the core package needs `toml`. Also keep numpy below 2.
- **The newest torch does not match Isaac Lab 2.1**: use torch 2.5.1 (cu118).
- **UR10 suction never grips**: `end_effector_offset` is the height of the cup above the cube centre. 0.20 m leaves the cup 0.2 m up; 0.025 m works.
- **Memory**: one Isaac job needs about 7 GB RAM and the first camera run compiles shaders for several minutes. Run jobs one at a time as capped services: `systemd-run --user -p MemoryMax=6500M ...`.

## Scripts
- `scripts/ur10_pick_place.py`: UR10 + Isaac's `PickPlaceController`, records MP4 and GIF.
- `scripts/ur10_pick_by_color.py`: UR10 picks four coloured cubes in turn, records MP4 and GIF.
- `scripts/train_play_record.sh`: train any Isaac Lab rsl_rl task, play it back, write MP4 and GIF.
