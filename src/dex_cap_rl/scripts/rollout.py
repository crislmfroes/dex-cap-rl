from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from dex_cap_rl.envs.inhand_cube import InHandCubeReorientationEnv
from dex_cap_rl.envs.panda_cube_lift import PandaCubeLiftEnv
from dex_cap_rl.envs.panda_cube_stack import PandaCubeStackEnv
from dex_cap_rl.training.prompt import build_messages


EXAMPLE_PROGRAMS = {
    "inhand_cube_reorientation": """\
# Simple baseline: read target, then wiggle fingers to rotate cube.
pose = get_object_pose("cube")
target_yaw = {target}
print("start pose:", pose)

set_joint_positions({{
    "finger1_joint1": 0.7, "finger1_joint2": 0.5,
    "finger2_joint1": 0.7, "finger2_joint2": 0.5,
    "thumb_joint1": 0.7, "thumb_joint2": 0.5,
}})
hold(100)

for i in range(30):
    yaw = get_object_yaw("cube")
    err = target_yaw - yaw
    while err > 3.14159: err -= 6.28318
    while err < -3.14159: err += 6.28318
    if abs(err) < 0.05:
        break
    s = 1.0 if err > 0 else -1.0
    set_joint_position("finger1_joint2", 0.4 + 0.4 * s)
    set_joint_position("finger2_joint2", 0.4 - 0.4 * s)
    set_joint_position("thumb_joint2", 0.5 + 0.2 * s)
    step(40)

hold(100)
final = get_object_pose("cube")
print("final pose:", final)
""",
    "panda_cube_lift": """\
# Simple baseline: move above cube, descend, close gripper, lift.
cube = get_object_position("cube")
print("cube:", cube)

# Open gripper
set_gripper(1.0)
hold(50)

# Move above cube
above = [cube[0], cube[1], cube[2] + 0.15]
move_end_effector("gripper", above, steps=40)
hold(50)

# Descend to grasp
grasp = [cube[0], cube[1], cube[2] + 0.02]
move_end_effector("gripper", grasp, steps=40)
hold(30)

# Close gripper
set_gripper(0.0)
hold(80)

# Lift (aim EE above target so cube clears threshold)
lift = [cube[0], cube[1], max({target} + 0.06, cube[2] + 0.20)]
move_end_effector("gripper", lift, steps=60)
hold(100)

print("final cube:", get_object_position("cube"))
""",
    "panda_cube_stack": """\
# Simple baseline: place green on red, then blue on green.
def pick_and_place(obj_name, place_xyz):
    obj = get_object_position(obj_name)
    set_gripper(1.0); hold(60)
    move_end_effector("gripper", [obj[0], obj[1], obj[2] + 0.18], steps=50); hold(40)
    move_end_effector("gripper", [obj[0], obj[1], obj[2] + 0.01], steps=40); hold(30)
    set_gripper(0.0); hold(100)
    move_end_effector("gripper", [obj[0], obj[1], obj[2] + 0.20], steps=50); hold(40)
    move_end_effector("gripper", [place_xyz[0], place_xyz[1], place_xyz[2] + 0.20], steps=60); hold(40)
    move_end_effector("gripper", [place_xyz[0], place_xyz[1], place_xyz[2]], steps=50); hold(30)
    set_gripper(1.0); hold(80)
    move_end_effector("gripper", [place_xyz[0], place_xyz[1], place_xyz[2] + 0.20], steps=40); hold(30)

red = get_object_position("cube_red")
green = get_object_position("cube_green")
blue = get_object_position("cube_blue")
print("start:", red, green, blue)

# Place green on red
pick_and_place("cube_green", [red[0], red[1], red[2] + 0.05])
# Refresh positions and place blue on green
green2 = get_object_position("cube_green")
pick_and_place("cube_blue", [green2[0], green2[1], green2[2] + 0.05])

print("final:", get_object_position("cube_red"), get_object_position("cube_green"), get_object_position("cube_blue"))
""",
    "robosuite_Lift": """\
# Simple baseline for robosuite Lift using visual perception (SAM3 + depth).
name = list_objects()[0]
print("objects:", list_objects(), "using", name)
obj = get_object_position(name)
bbox = get_object_bbox_3d(name)
print("cube position (base frame):", obj)
print("cube 3D bbox:", bbox)

set_gripper(1.0)
hold(50)
move_end_effector("gripper", [obj[0], obj[1], obj[2] + 0.15], steps=40)
hold(50)
move_end_effector("gripper", [obj[0], obj[1], obj[2] + 0.02], steps=40)
hold(30)
set_gripper(0.0)
hold(80)
move_end_effector("gripper", [obj[0], obj[1], obj[2] + 0.25], steps=60)
hold(100)
""",
    "robosuite_Stack": """\
# Simple baseline for robosuite Stack: place the red cube on the green cube.
red = get_object_position("cube_red")
green = get_object_position("cube_green")
print("red:", red, "green:", green)
print("red bbox:", get_object_bbox_3d("cube_red"))
print("green bbox:", get_object_bbox_3d("cube_green"))

set_gripper(1.0); hold(60)
move_end_effector("gripper", [red[0], red[1], red[2] + 0.16], steps=50); hold(40)
move_end_effector("gripper", [red[0], red[1], red[2] + 0.01], steps=40); hold(30)
set_gripper(0.0); hold(100)
move_end_effector("gripper", [red[0], red[1], red[2] + 0.20], steps=50); hold(40)
move_end_effector("gripper", [green[0], green[1], green[2] + 0.15], steps=60); hold(40)
move_end_effector("gripper", [green[0], green[1], green[2] + 0.05], steps=50); hold(30)
set_gripper(1.0); hold(100)
move_end_effector("gripper", [green[0], green[1], green[2] + 0.20], steps=40); hold(30)
""",
}


def make_env(
    task: str,
    image_size: int,
    max_episode_steps: int,
    reward_mode: str = "dense",
    gui: bool = False,
    realtime: bool = False,
    *,
    perception_mode: str = "sam3",
    sam3_model: str = "unsloth/sam3.1",
    sam3_4bit: bool = True,
    sam3_device: str | None = None,
    sam3_threshold: float = 0.3,
    sam3_mask_threshold: float = 0.5,
    sam3_resolution: int = 256,
):
    if task == "inhand_cube_reorientation":
        return InHandCubeReorientationEnv(image_size=image_size, max_episode_steps=max_episode_steps, gui=gui, realtime=realtime)
    if task == "panda_cube_lift":
        return PandaCubeLiftEnv(image_size=image_size, max_episode_steps=max_episode_steps, reward_mode=reward_mode, gui=gui, realtime=realtime)
    if task == "panda_cube_stack":
        return PandaCubeStackEnv(image_size=image_size, max_episode_steps=max_episode_steps, reward_mode=reward_mode, gui=gui, realtime=realtime)
    if task.startswith("robosuite_"):
        from dex_cap_rl.envs.robosuite_env import RobosuiteTaskEnv
        env_name = task[len("robosuite_"):]
        return RobosuiteTaskEnv(
            env_name=env_name,
            image_size=image_size,
            max_episode_steps=max_episode_steps,
            reward_mode=reward_mode,
            gui=gui,
            realtime=realtime,
            perception_mode=perception_mode,
            sam3_model=sam3_model,
            sam3_4bit=sam3_4bit,
            sam3_device=sam3_device,
            sam3_threshold=sam3_threshold,
            sam3_mask_threshold=sam3_mask_threshold,
            sam3_resolution=sam3_resolution,
        )
    raise ValueError(f"Unknown task: {task}")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a Bernoulli proportion."""
    if n == 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def save_video(frames: list[np.ndarray], path: Path, fps: int = 20) -> Path | None:
    """Save frames as mp4 when ffmpeg is available, otherwise GIF."""
    if not frames:
        return None
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = imageio.get_writer(str(path), fps=fps)
        try:
            for frame in frames:
                writer.append_data(frame)
        finally:
            writer.close()
        return path
    except Exception:
        # Fallback for environments without ffmpeg backend.
        gif_path = path.with_suffix(".gif")
        try:
            imageio.mimsave(str(gif_path), frames, fps=fps)
            return gif_path
        except Exception as e:
            print(f"Warning: could not save video ({e})")
            return None


def load_vlm(model_name: str, adapter: str | None = None, max_seq_length: int = 4096, load_in_4bit: bool = True):
    """Load base or finetuned VLM for inference.

    - model_name only: loads that model (base or merged finetuned model).
    - model_name + adapter: loads base model then applies LoRA adapter.
    - adapter only: tries to load adapter path directly.
    """
    from unsloth import FastVisionModel
    from functools import partial

    base = model_name or adapter
    if base is None:
        raise ValueError("Provide --model and/or --adapter")

    model, tokenizer = FastVisionModel.from_pretrained(
        base,
        load_in_4bit=load_in_4bit,
        max_seq_length=max_seq_length,
    )

    '''# Force enable_thinking=False on the tokenizer
    tokenizer.apply_chat_template = partial(
        tokenizer.apply_chat_template, enable_thinking=False
    )

    # If you pass a multimodal processor to GRPOTrainer instead of tokenizer:
    if hasattr(tokenizer, "tokenizer"):
        tokenizer.tokenizer.apply_chat_template = partial(
            tokenizer.tokenizer.apply_chat_template, enable_thinking=False
        )'''

    if adapter and model_name and adapter != model_name:
        # Base model loaded; attach finetuned adapter.
        try:
            model.load_adapter(adapter)
        except Exception:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)

    FastVisionModel.for_inference(model)
    return model, tokenizer


def generate_program(
    model: Any,
    tokenizer: Any,
    instruction: str,
    image: Any,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> str:
    """Generate a program from the VLM given an instruction + image."""
    from PIL import Image

    messages = build_messages(instruction, image)

    # Try processor-style multimodal input first.
    try:
        processor = tokenizer
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True,
        )
    except Exception:
        # Fallback: tokenizer-only path.
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text=[text], return_tensors="pt", padding=True)

    # Move tensors to model device.
    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = "cpu"
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    import torch

    do_sample = temperature is not None and float(temperature) > 0
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=float(temperature) if do_sample else None,
            do_sample=do_sample,
            top_p=0.95 if do_sample else None,
        )

    prompt_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
    generated = outputs[0][prompt_len:]
    text_out = tokenizer.decode(generated, skip_special_tokens=True)
    return text_out.strip()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Roll out / evaluate dex-cap-rl policies.")
    p.add_argument("--task", default="inhand_cube_reorientation",
                   help="Task name (inhand_cube_reorientation, panda_cube_lift, panda_cube_stack, or robosuite_<EnvName> e.g. robosuite_Lift).")
    p.add_argument("--seed", type=int, default=0, help="Base random seed.")
    p.add_argument("--episodes", type=int, default=1, help="Number of evaluation episodes.")
    p.add_argument("--image-size", type=int, default=480)
    p.add_argument("--max-episode-steps", type=int, default=None)
    p.add_argument("--reward-mode", default="dense", choices=["dense", "sparse"], help="Reward mode (panda_cube_lift).")
    p.add_argument(
        "--perception",
        default="sam3",
        choices=["sam3", "sim_segmentation", "ground_truth"],
        help=(
            "Robosuite perception backend: 'sam3' (default; 4-bit SAM3 masks + depth lifting), "
            "'sim_segmentation' (ground-truth masks + depth lifting), or 'ground_truth' (exact body pose)."
        ),
    )
    p.add_argument("--sam3-model", default="unsloth/sam3.1", help="SAM3 model id/path (must match transformers Sam3Model).")
    p.add_argument("--sam3-4bit", action=argparse.BooleanOptionalAction, default=True, help="Load SAM3 in 4-bit NF4 (CUDA only).")
    p.add_argument("--sam3-device", default=None, help="Device for SAM3 (default: cuda when available, else cpu).")
    p.add_argument("--sam3-threshold", type=float, default=0.3, help="SAM3 detection score threshold.")
    p.add_argument("--sam3-mask-threshold", type=float, default=0.5, help="SAM3 mask binarization threshold.")
    p.add_argument("--sam3-resolution", type=int, default=256, help="Square render size used for SAM3 + depth perception.")
    p.add_argument("--max-loop-iterations", type=int, default=100000, help="Max consecutive iterations allowed per for/while loop in generated programs.")

    # Program sources (priority: program-file > model > example)
    p.add_argument("--program-file", default=None, help="Path to a Python file containing the program to run.")
    p.add_argument("--use-example", action="store_true", help="Run the built-in naive baseline program.")

    # Model evaluation
    p.add_argument("--model", default=None, help="Base VLM model name/path (HF id or local path).")
    p.add_argument("--adapter", default=None, help="Optional finetuned LoRA adapter path to load on top of --model (or directly if --model omitted).")
    p.add_argument("--base-model", default=None, help="Base model to use when --adapter is provided and adapter loading needs an explicit base.")
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--load-in-4bit", action="store_true", default=True)
    p.add_argument("--no-4bit", action="store_false", dest="load_in_4bit")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.2)

    # Output / video
    p.add_argument("--output-dir", default="outputs/eval", help="Directory for logs, images, and videos.")
    p.add_argument("--save-image", default=None, help="(Deprecated) Single-image path; use --output-dir for multi-episode eval.")
    p.add_argument("--video", action="store_true", default=True, help="Save rollout videos.")
    p.add_argument("--no-video", action="store_false", dest="video")
    p.add_argument("--video-fps", type=int, default=20)
    p.add_argument("--video-stride", type=int, default=5, help="Capture every N sim steps.")
    p.add_argument("--camera", default=None, help="Camera name for video/observation (defaults to task camera).")

    # GUI
    p.add_argument("--gui", action="store_true", help="Open MuJoCo passive viewer during rollout.")
    p.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=None,
                   help="Pace GUI to real time (default: on when --gui is set).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_steps = args.max_episode_steps
    if max_steps is None:
        if args.task == "panda_cube_lift":
            max_steps = 4000
        elif args.task == "panda_cube_stack":
            max_steps = 6000
        else:
            max_steps = 3000

    env = make_env(
        args.task,
        image_size=args.image_size,
        max_episode_steps=max_steps,
        reward_mode=args.reward_mode,
        gui=args.gui,
        realtime=args.realtime,
        perception_mode=args.perception,
        sam3_model=args.sam3_model,
        sam3_4bit=args.sam3_4bit,
        sam3_device=args.sam3_device,
        sam3_threshold=args.sam3_threshold,
        sam3_mask_threshold=args.sam3_mask_threshold,
        sam3_resolution=args.sam3_resolution,
    )
    env.max_loop_iterations = int(args.max_loop_iterations)

    # Load VLM if requested.
    model = tokenizer = None
    if args.model or args.adapter:
        base = args.base_model or args.model
        adapter = args.adapter
        model_name = base or adapter
        print(f"Loading model: {model_name}" + (f" (adapter={adapter})" if adapter else ""))
        model, tokenizer = load_vlm(
            model_name=model_name,
            adapter=adapter,
            max_seq_length=args.max_seq_length,
            load_in_4bit=args.load_in_4bit,
        )

    results: list[dict[str, Any]] = []
    successes = 0

    for ep in range(args.episodes):
        ep_seed = args.seed + ep
        obs = env.reset(seed=ep_seed)

        # Pick program.
        code = None
        generated_text = None
        if args.program_file:
            code = Path(args.program_file).read_text()
        elif model is not None:
            generated_text = generate_program(
                model,
                tokenizer,
                obs.instruction,
                obs.image,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            from dex_cap_rl.training.grpo import extract_python_code

            code = extract_python_code(generated_text)
        elif args.use_example:
            if args.task not in EXAMPLE_PROGRAMS:
                raise SystemExit(
                    f"No example program for task {args.task!r}. "
                    f"Available: {sorted(EXAMPLE_PROGRAMS)}. Use --program-file instead."
                )
            target = obs.info["task"].get(
                "target_yaw_rad", obs.info["task"].get("target_height", 0.0)
            )
            template = EXAMPLE_PROGRAMS[args.task]
            code = template.format(target=target) if "{target}" in template else template
        else:
            # No program source; save observation and skip execution.
            img_path = out_dir / f"episode_{ep:03d}_obs.png"
            obs.image.save(img_path)
            print(f"Episode {ep}: saved observation to {img_path} (no program/model provided)")
            continue

        # Video capture hook.
        frames: list[np.ndarray] = []
        camera = args.camera or env.camera_name
        if args.video:
            frames.append(env.sim.render(camera=camera, width=args.image_size, height=args.image_size).rgb.copy())
            orig_step = env.sim.step
            step_count = {"n": 0}

            def step_record(n: int = 1) -> None:
                orig_step(n)
                step_count["n"] += max(1, int(n))
                if step_count["n"] % max(1, args.video_stride) == 0:
                    frames.append(env.sim.render(camera=camera, width=args.image_size, height=args.image_size).rgb.copy())

            env.sim.step = step_record  # type: ignore[method-assign]

        print(f"\n=== Episode {ep} (seed={ep_seed}) ===")
        print("Task:", json.dumps(obs.info["task"]))

        try:
            result = env.run_program(code)
        finally:
            if args.video:
                env.sim.step = orig_step  # type: ignore[method-assign]

        video_path = None
        if args.video:
            # Capture final frame.
            frames.append(env.sim.render(camera=camera, width=args.image_size, height=args.image_size).rgb.copy())
            video_path = save_video(frames, out_dir / f"episode_{ep:03d}.mp4", fps=args.video_fps)

        obs_path = out_dir / f"episode_{ep:03d}_obs.png"
        final_path = out_dir / f"episode_{ep:03d}_final.png"
        obs.image.save(obs_path)
        result.observation.image.save(final_path)

        if generated_text is not None:
            (out_dir / f"episode_{ep:03d}_generated.txt").write_text(generated_text)
        (out_dir / f"episode_{ep:03d}_program.py").write_text(code)

        success = bool(result.success)
        successes += int(success)
        ep_result = {
            "episode": ep,
            "seed": ep_seed,
            "task": args.task,
            "reward": float(result.reward),
            "success": success,
            "steps_used": result.info.get("steps_used"),
            "program_success": result.info.get("program_success"),
            "error": result.info.get("program_error"),
            "info": result.info,
            "video": str(video_path) if video_path else None,
        }
        results.append(ep_result)
        (out_dir / f"episode_{ep:03d}_result.json").write_text(json.dumps(ep_result, indent=2))

        print(f"reward={result.reward:.4f} success={success} steps_used={result.info.get('steps_used')} ever_success={result.info.get('ever_success')} lift_m={result.info.get('lift_m')}")
        if result.program_result and result.program_result.error:
            err = result.program_result.error.strip().splitlines()[-1]
            print(f"program_error={err}")

    n = len(results)
    success_rate = (successes / n) if n else 0.0
    ci_low, ci_high = wilson_interval(successes, n)
    summary = {
        "task": args.task,
        "model": args.model,
        "adapter": args.adapter,
        "base_model": args.base_model,
        "episodes": n,
        "successes": successes,
        "success_rate": success_rate,
        "success_rate_ci95_low": ci_low,
        "success_rate_ci95_high": ci_high,
        "mean_reward": float(np.mean([r["reward"] for r in results])) if results else None,
        "std_reward": float(np.std([r["reward"] for r in results])) if results else None,
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Evaluation summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"Saved outputs to {out_dir}")

    if args.gui:
        input("GUI open. Press Enter to close...")
    # RobosuiteTaskEnv.close() also frees robosuite's MjSim/render context.
    try:
        env.close()
    except Exception:
        pass
    try:
        env.sim.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
