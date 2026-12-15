# dex-cap-rl

Single-turn GRPO training for VLM code-generation policies in dexterous manipulation.

The policy receives a **simulator-rendered camera view** plus a **task instruction**, and generates a **Python program** that composes perception and control primitives. The program is executed in MuJoCo, and a **dense reward** is computed from the final simulator state.

## What is included

- **uv project** with `mujoco` and `unsloth` dependencies (`pyproject.toml`).
- **MuJoCo in-hand cube reorientation** environment (`inhand_cube_reorientation`).
- **MuJoCo Franka Panda cube-lift** environment (`panda_cube_lift`) using robot/scene assets from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Franka Emika Panda, parallel-jaw gripper).
- **Perception API**: native tasks read simulator state; robosuite tasks use **SAM3 (4-bit) instance masks** lifted to 3D with camera depth by default (ground-truth modes are still available for debugging).
- **Control API** (robot-adaptable): direct joint control, fingertip IK (hands), and end-effector IK + gripper control (arms).
- **Single-turn GRPO training** scaffold using Unsloth + TRL for a Qwen3.5 4B VLM.

## Project layout

```
src/dex_cap_rl/
  api/            # perception/control primitives exposed to generated programs
  envs/           # task environments (inhand cube reorientation)
  reward/         # dense reward functions
  robots/         # robot adapters (simple hand; extend for other robots)
  sim/            # MuJoCo wrapper + rendering
  training/       # prompt construction, dataset builder, GRPO reward/training
  scripts/        # train/rollout entry points
```

## Setup

This project uses [uv](https://github.com/astral-sh/uv).

```bash
# from the repo root
uv sync
```

Notes:
- `unsloth` is installed as a Linux dependency and will pull a compatible PyTorch build.
- MuJoCo rendering requires an offscreen GL backend on headless machines (e.g. `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`).

## Quick rollout (no model)

In-hand cube reorientation:

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.rollout --task inhand_cube_reorientation --use-example --save-image outputs/rollout.png
```

Panda cube lift (Franka Panda from MuJoCo Menagerie):

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.rollout --task panda_cube_lift --use-example --save-image outputs/panda_lift.png
```

This will:
1. Reset the in-hand cube reorientation task.
2. Save the camera observation image.
3. Execute a sample Python program against the perception/control APIs.
4. Print the dense reward and task metrics.

To run your own program:

```bash
uv run python -m dex_cap_rl.scripts.rollout --program-file my_program.py
```

## Training (single-turn GRPO)

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.train \
  --task inhand_cube_reorientation \
  --model Qwen/Qwen3.5-4B \
  --num-samples 64 \
  --num-generations 4 \
  --max-steps 100 \
  --output-dir outputs/dex-cap-rl-grpo
```

For the Panda cube-lift task:

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.train --task panda_cube_lift --model Qwen/Qwen3.5-4B
```

### Multi-task training

Pass a comma-separated list to `--task` to train on several tasks at once. The
`--num-samples` prompts are distributed evenly across tasks and interleaved, so
each training batch sees a mix of environments. Each prompt carries its own task
metadata, so the reward and multi-turn rollout reset the correct environment.

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.train \
  --task panda_cube_lift,robosuite_Lift,robosuite_Stack \
  --model Qwen/Qwen3.5-4B \
  --num-samples 96
```

Use the `all_robosuite` preset to train on every single-arm robosuite task
(`TwoArm*` tasks are excluded because they require bimanual robots):

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.train \
  --preset all_robosuite \
  --model Qwen/Qwen3.5-4B \
  --num-samples 150
```

The preset can also be combined with additional tasks:

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.train \
  --preset all_robosuite \
  --task panda_cube_lift,panda_cube_stack
```

### Robosuite rendering and GUI

Robosuite environments are rendered through the project's MuJoCo adapter, not
robosuite's own camera sensors. To match robosuite's default look, only visual
meshes are drawn (`render_visual_mesh=True`, `render_collision_mesh=False`);
collision meshes otherwise overdraw the visuals with their own colors. These can
be overridden on `RobosuiteTaskEnv`. `gui=True` opens an interactive MuJoCo viewer
with the same visual-mesh settings.

### Logging rollout videos to wandb

Add `--report-to wandb --log-videos` to capture the program execution for selected
rollouts and log the videos to the active wandb run:

```bash
MUJOCO_GL=osmesa uv run python -m dex_cap_rl.scripts.train \
  --task panda_cube_lift \
  --model Qwen/Qwen3.5-4B \
  --report-to wandb \
  --log-videos \
  --video-log-every 10 \
  --video-max-per-log 1 \
  --video-stride 5 \
  --video-max-frames 240 \
  --video-size 320
```

- `--video-log-every`: capture videos every N reward calls (roughly training steps).
- `--video-max-per-log`: how many rollouts to record per logging batch.
- `--video-stride`: record a frame every N simulation steps.
- `--video-max-frames`: cap frames per video.
- `--video-size`: square render size (pixels).
- `--video-camera`: override the camera used for videos (defaults to the task camera).

Videos appear in wandb under `rollout/video_*`. They are encoded to mp4 when an
ffmpeg backend is available, otherwise to GIF. Only the main process logs videos
in distributed runs.

Important:
- The default `--model` is set to `Qwen/Qwen3.5-4B-Instruct` as the requested target. Depending on the exact Hugging Face model name available in your environment, you may need to override it (for example, a Qwen3.5 VL checkpoint ID).
- Training requires a CUDA GPU for practical use.
- The reward is computed by executing the generated program in MuJoCo and scoring the final cube orientation (dense reward: progress + closeness + success bonus + drop penalty).

## Task: in-hand cube reorientation

- **Observation**: rendered hand camera image + instruction.
- **Instruction example**: rotate the cube to a target yaw angle (radians/degrees given).
- **Success**: final yaw error < 10 degrees while keeping the cube in-hand.

## Perception API (simulated SAM3 + depth lifting)

The perception API simulates a real perception stack by reading simulator state:

- `get_object_pose(name="cube")` -> `{"position": [x,y,z], "yaw": float, "quat_wxyz": [w,x,y,z]}`
- `get_object_position(name="cube")` -> `[x, y, z]`
- `get_object_yaw(name="cube")` -> yaw angle in radians
- `list_objects()` -> available object names

## Control API (robot-adaptable)

Starting control modes:

- **Direct joint control**: `set_joint_position`, `set_joint_positions`, `get_joint_positions`
- **Fingertip IK control**: `move_fingertip(finger, target_pos, steps=20)`, `get_fingertip_position(finger)`

Common utilities: `step(n)`, `hold(steps)`, `get_time()`, `get_joint_names()`, `get_finger_names()`.

The control layer is separated from the robot adapter (`src/dex_cap_rl/robots/`) so new robots can be added by implementing the `Robot` interface.

## Extending

- **New tasks**: add an env under `src/dex_cap_rl/envs/` inheriting `BaseEnv`.
- **New robots**: add a robot under `src/dex_cap_rl/robots/` implementing `Robot`.
- **Real perception**: replace `PerceptionAPI` with a SAM3+depth backend while keeping the same method signatures.
