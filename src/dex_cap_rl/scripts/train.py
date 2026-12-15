from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a VLM with GRPO for dex-cap-rl.")
    p.add_argument(
        "--task",
        default=None,
        help=(
            "Task/environment(s) to train on. Either a single task, a comma-separated list "
            "(e.g. 'panda_cube_lift,robosuite_Lift'), or a preset name. "
            "Available tasks: inhand_cube_reorientation, panda_cube_lift, panda_cube_stack, "
            "or robosuite_<EnvName>. Defaults to inhand_cube_reorientation."
        ),
    )
    p.add_argument(
        "--preset",
        default=None,
        help="Named task group to train on. Use 'all_robosuite' for every single-arm robosuite task.",
    )
    p.add_argument(
        "--curriculum",
        action="store_true",
        help=(
            "Order tasks by difficulty (easiest to hardest) and build a staged dataset: "
            "early samples contain easy tasks, later stages progressively add harder tasks. "
            "Useful with --preset all_robosuite."
        ),
    )
    p.add_argument(
        "--model",
        default="Qwen/Qwen3.5-4B",
        help="Base VLM model name/path. Default targets Qwen3.5 4B; override if your local/HF name differs.",
    )
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--load-in-4bit", action="store_true", default=True)
    p.add_argument("--no-4bit", action="store_false", dest="load_in_4bit")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--num-samples", type=int, default=64, help="Number of task prompts in the training dataset.")
    p.add_argument("--image-size", type=int, default=480)
    p.add_argument("--max-episode-steps", type=int, default=3000)
    p.add_argument("--max-loop-iterations", type=int, default=100000, help="Max consecutive iterations allowed per for/while loop in generated programs.")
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
    p.add_argument("--output-dir", default="outputs/dex-cap-rl-grpo")
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--save-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-completion-length", type=int, default=512)
    p.add_argument("--max-turns", type=int, default=1, help="Max multi-turn GRPO turns (1 = single-turn).")
    p.add_argument("--report-to", default="none", help="e.g. 'wandb' or 'none'")
    p.add_argument("--gui", action="store_true", help="Open MuJoCo passive viewer for reward rollouts (debug only; slows training).")

    # Rollout video logging (wandb)
    p.add_argument(
        "--log-videos",
        action="store_true",
        help="Capture rollout videos and log them to wandb (requires --report-to wandb).",
    )
    p.add_argument("--video-log-every", type=int, default=10, help="Capture videos every N reward calls (~training steps).")
    p.add_argument("--video-max-per-log", type=int, default=1, help="Max rollout videos captured per logging batch.")
    p.add_argument("--video-stride", type=int, default=5, help="Capture a video frame every N simulation steps.")
    p.add_argument("--video-max-frames", type=int, default=240, help="Max frames per rollout video.")
    p.add_argument("--video-fps", type=int, default=20, help="FPS for logged rollout videos.")
    p.add_argument("--video-size", type=int, default=320, help="Square render size (pixels) for logged videos.")
    p.add_argument("--video-camera", default=None, help="Camera name for video capture (defaults to task camera).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from dex_cap_rl.training.tasks import resolve_tasks, sort_tasks_by_difficulty

    tasks = resolve_tasks(args.task, args.preset)
    if args.curriculum:
        tasks = sort_tasks_by_difficulty(tasks)
        print("[dex-cap-rl] Curriculum enabled (easiest -> hardest).")
    if len(tasks) == 1:
        print(f"[dex-cap-rl] Training on task: {tasks[0]}")
    else:
        mode = "curriculum stages" if args.curriculum else "round-robin"
        print(
            f"[dex-cap-rl] Multi-task training on {len(tasks)} tasks "
            f"({args.num_samples} prompts, {mode}): {', '.join(tasks)}"
        )

    # Import unsloth first (required by unsloth for patching).
    from unsloth import FastVisionModel  # type: ignore

    import torch
    from trl import GRPOConfig, GRPOTrainer
    from functools import partial

    from dex_cap_rl.training.dataset import make_multi_task_dataset
    from dex_cap_rl.training.grpo import RewardConfig, make_reward_fn, make_multi_turn_rollout_func
    from dex_cap_rl.training.video import make_wandb_video_callback

    model, tokenizer = FastVisionModel.from_pretrained(
        args.model,
        load_in_4bit=args.load_in_4bit,
        max_seq_length=args.max_seq_length,
        #gguf_file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        #gguf_packed=True,
        #offload_layers=24, # GPU first, then system RAM, then the SSD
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
    model = FastVisionModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        #target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
        #              "gate_proj", "up_proj", "down_proj",
        #              "in_proj_qkv", "in_proj_z", "out_proj",], # Qwen3.5 gated delta net layers
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    dataset = make_multi_task_dataset(
        tasks=tasks,
        num_samples=args.num_samples,
        seed=args.seed,
        image_size=args.image_size,
        reward_mode=args.reward_mode,
        gui=args.gui,
        perception_mode=args.perception,
        sam3_model=args.sam3_model,
        sam3_4bit=args.sam3_4bit,
        sam3_device=args.sam3_device,
        sam3_threshold=args.sam3_threshold,
        sam3_mask_threshold=args.sam3_mask_threshold,
        sam3_resolution=args.sam3_resolution,
        curriculum=args.curriculum,
    )

    reward_config = RewardConfig(
        # Per-sample routing uses each row's task_json; this is only a fallback.
        task=tasks[0],
        image_size=args.image_size,
        max_episode_steps=args.max_episode_steps,
        reward_mode=args.reward_mode,
        gui=args.gui,
        max_loop_iterations=args.max_loop_iterations,
        max_turns=args.max_turns,
        log_videos=args.log_videos and args.report_to == "wandb",
        video_log_every=args.video_log_every,
        video_max_per_log=args.video_max_per_log,
        video_stride=args.video_stride,
        video_max_frames=args.video_max_frames,
        video_fps=args.video_fps,
        video_size=args.video_size,
        video_camera=args.video_camera,
        perception_mode=args.perception,
        sam3_model=args.sam3_model,
        sam3_4bit=args.sam3_4bit,
        sam3_device=args.sam3_device,
        sam3_threshold=args.sam3_threshold,
        sam3_mask_threshold=args.sam3_mask_threshold,
        sam3_resolution=args.sam3_resolution,
    )
    reward_fn = make_reward_fn(reward_config)

    rollout_func = None
    if args.max_turns > 1:
        rollout_func = make_multi_turn_rollout_func(reward_config, dataset=dataset)
        print(f"[dex-cap-rl] Multi-turn GRPO enabled: max_turns={args.max_turns}")

    bf16_supported = bool(torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    use_fp16 = bool(torch.cuda.is_available() and not bf16_supported)
    print(f"[dex-cap-rl] precision: bf16={bf16_supported} fp16={use_fp16}")
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        generation_batch_size=args.num_generations,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        temperature=args.temperature,
        max_completion_length=args.max_completion_length,
        remove_unused_columns=False,  # keep task_json/image for reward fn
        report_to="none" if args.report_to == "none" else args.report_to,
        bf16=bf16_supported,
        fp16=use_fp16,
    )

    callbacks = []
    if args.log_videos:
        if args.report_to != "wandb":
            print("[dex-cap-rl] --log-videos requires --report-to wandb; videos will not be logged.")
        else:
            callbacks.append(make_wandb_video_callback(reward_fn))
            print(
                f"[dex-cap-rl] Rollout video logging enabled: every {args.video_log_every} reward calls, "
                f"max {args.video_max_per_log} video(s), size={args.video_size}px"
            )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=training_args,
        train_dataset=dataset,
        rollout_func=rollout_func,
        callbacks=callbacks or None,
    )

    trainer.train()

    # Release simulator envs and their render contexts before saving.
    try:
        reward_fn.close()
    except Exception:
        pass
    try:
        if rollout_func is not None:
            rollout_func.close()
    except Exception:
        pass

    # Save LoRA adapter
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()
