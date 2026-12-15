from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    # Default target model. The exact Hugging Face ID for Qwen3.5 4B VLM may
    # vary by release naming; override via CLI as needed.
    model_name: str = "Qwen/Qwen3.5-4B"
    max_seq_length: int = 4096
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0


@dataclass
class EnvConfig:
    task: str = "inhand_cube_reorientation"
    image_size: int = 480
    camera_name: str = "hand_cam"
    max_episode_steps: int = 3000


@dataclass
class GRPOConfigDefaults:
    num_samples: int = 64
    num_generations: int = 4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-6
    max_steps: int = 100
    temperature: float = 0.8
    max_completion_length: int = 512
    output_dir: str = "outputs/dex-cap-rl-grpo"
    seed: int = 0
