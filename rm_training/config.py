"""
Experiment configuration file.
Manages domain combinations, model settings, LoRA hyperparameters, and more.
"""
import os
from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path
from dotenv import load_dotenv

# Find the repo root directory (this file lives one level under it, in rm_training/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load the .env file (from the project root)
env_path = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=env_path, override=True)


@dataclass
class LoRAConfig:
    """LoRA settings"""
    r: int = 8  # LoRA rank
    alpha: int = 16  # LoRA alpha
    target_modules: List[str] = None  # modules to apply LoRA to
    dropout: float = 0.1  # LoRA dropout
    bias: str = "none"  # LoRA bias setting

    def __post_init__(self):
        if self.target_modules is None:
            # Default attention modules for Llama models
            self.target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]


@dataclass
class TrainingConfig:
    """Training settings"""
    learning_rate: float = 1e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: int = 10  # Reward models are usually trained for 1-3 epochs (to avoid overfitting)
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 10
    fp16: bool = False  # Avoid conflicts between FP16 and gradient scaling
    bf16: bool = True   # Use BF16 (more stable, recommended on Ampere+ GPUs)
    gradient_checkpointing: bool = True  # Saves memory
    max_length: int = 2048  # Maximum sequence length
    max_steps: Optional[int] = None  # Maximum training steps (for smoke tests)

    # Margin regularization settings
    lambda_reg: float = 0.01  # Regularization strength
    delta_reg: float = 1.0    # Margin tolerance
    tau: float = 1.0          # Threshold for applying regularization (|m_ref| < tau)


@dataclass
class BoNConfig:
    """Best-of-N experiment settings"""
    n_values: List[int] = None  # N values to test
    generator_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    generator_temperature: float = 0.7
    judge_model: str = "gpt-5-mini"  # OpenAI model ID (e.g. "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo")
    judge_api_key: Optional[str] = None  # OpenAI API key (loaded from .env)
    max_samples_per_domain: int = 200  # Max samples per domain (100-200 recommended)
    use_random_baseline: bool = True
    use_vllm: bool = True  # Whether to use vLLM (uses HuggingFace Transformers if False)
    n_bootstrap_samples: int = 3  # Number of random-sampling repeats per prompt
    bootstrap_seeds: List[int] = None  # List of random seeds to use for each bootstrap repeat

    def __post_init__(self):
        if self.n_values is None:
            self.n_values = [4, 16, 64]
        if self.judge_api_key is None:
            # Load the OpenAI API key from the environment
            self.judge_api_key = os.getenv("OPENAI_API_KEY")
        if self.bootstrap_seeds is None:
            # Default: [42, 123, 456] (as many as n_bootstrap_samples)
            self.bootstrap_seeds = [42 + i * 100 for i in range(self.n_bootstrap_samples)]
        if self.bootstrap_seeds is None:
            # Default: [42, 123, 456] (as many as n_bootstrap_samples)
            self.bootstrap_seeds = [42 + i * 100 for i in range(self.n_bootstrap_samples)]


@dataclass
class PPOTrainingConfig:
    """PPO training settings"""
    # Learning rate
    learning_rate: float = 1e-5

    # Batch settings
    batch_size: int = 4  # Overall batch size
    mini_batch_size: int = 1  # Mini-batch size
    gradient_accumulation_steps: int = 4

    # PPO hyperparameters
    ppo_epochs: int = 4  # Number of internal PPO update passes
    kl_coef: float = 0.1  # KL penalty coefficient (0.1 recommended; 0.05 is too small)
    clip_range: float = 0.2  # PPO clipping range
    vf_coef: float = 0.1  # Value-function coefficient

    # Generation settings
    max_new_tokens: int = 512  # Maximum number of generated tokens
    temperature: float = 0.7  # Generation temperature
    top_k: int = 50
    top_p: float = 0.95

    # LoRA settings (for the policy model)
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = None

    # Training settings
    num_train_epochs: int = 1  # Number of PPO training epochs
    max_steps: int = -1  # Max steps (-1 means epoch-based)
    logging_steps: int = 10
    save_steps: int = 100

    # Memory optimization
    bf16: bool = True
    gradient_checkpointing: bool = True

    # Input length limits
    max_prompt_length: int = 512
    max_length: int = 1024  # Max length of prompt + response

    def __post_init__(self):
        if self.lora_target_modules is None:
            # Default attention modules for Llama models
            self.lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]


@dataclass
class ExperimentConfig:
    """Overall experiment configuration"""
    # Project path
    project_root: str = os.environ.get("RM_PROJECT_ROOT", str(PROJECT_ROOT))

    # Base model
    base_model_name: str = os.getenv("BASE_MODEL_PATH", "Qwen/Qwen3-8B")

    # Experiment type settings
    experiment_type: str = "ood"  # "ood", "in_domain", "validation"
    is_smoke_test: bool = os.getenv("SMOKE_TEST", "False").lower() == "true"

    # Domain settings
    train_domains: List[str] = None  # List of training domains
    test_domains: List[str] = None   # List of test domains (for OOD experiments)
    validation_domains: List[str] = None  # List of validation domains (for validation experiments)

    # Dataset settings
    dataset_name: str = "nvidia/HelpSteer3"
    dataset_subset: str = "preference"  # Use HelpSteer3's preference subset
    use_custom_dataset: bool = os.getenv("USE_CUSTOM_DATASET", "False").lower() == "true"  # Whether to use a local custom dataset
    custom_dataset_path: Optional[str] = os.getenv("CUSTOM_DATASET_PATH", "data/helpsteer3_custom")  # Custom dataset path (relative or absolute)

    # LoRA settings
    lora: LoRAConfig = None

    # Quantization settings (for 70B models)
    use_quantization_8bit: bool = False  # Applied automatically only for 70B models (uses 4-bit quantization)

    # Training settings
    training: TrainingConfig = None

    # Evaluation settings
    eval_batch_size: int = 4
    compute_score_distribution: bool = True
    evaluate_before_training: bool = os.getenv("EVALUATE_BEFORE_TRAINING", "False").lower() == "true"  # Evaluate the base model before training
    eval_rm_bench_per_epoch: bool = False  # Whether to run an extra RM-Bench evaluation at the end of every epoch

    # Best-of-N experiment settings
    bon: BoNConfig = None

    # PPO training settings
    ppo: PPOTrainingConfig = None

    # Random seed for reproducibility
    seed: int = int(os.getenv("RANDOM_SEED", "42"))  # Default 42, overridable via environment variable

    # Result output paths
    output_dir: str = None
    checkpoint_dir: str = None
    metrics_dir: str = None
    plots_dir: str = None

    # Logging settings
    use_wandb: bool = os.getenv("USE_WANDB", "False").lower() == "true"
    wandb_project: str = os.getenv("WANDB_PROJECT", "reward-model-ood-robustness")
    wandb_entity: Optional[str] = os.getenv("WANDB_ENTITY", None)
    wandb_api_key: Optional[str] = os.getenv("WANDB_API_KEY", None)

    def __post_init__(self):
        # Default domains per experiment type
        # HelpSteer3 domains: general, stem, code, multilingual (lowercase)

        if self.experiment_type == "ood":
            # OOD experiment: train on general -> test on stem/code
            if self.train_domains is None:
                self.train_domains = ["general"]
            if self.test_domains is None:
                self.test_domains = ["stem", "code"]

        elif self.experiment_type == "in_domain":
            # In-domain experiment: train on general + stem -> test on stem
            if self.train_domains is None:
                self.train_domains = ["general", "stem"]
            if self.test_domains is None:
                self.test_domains = ["stem"]  # Test on a domain included in training

        elif self.experiment_type == "validation":
            # Validation experiment: train on general + stem -> evaluate on the validation set
            if self.train_domains is None:
                self.train_domains = ["general", "stem"]
            if self.validation_domains is None:
                self.validation_domains = ["general", "stem"]  # Validation evaluation over the training domains
            if self.test_domains is None:
                self.test_domains = []  # test_domains is unused for validation experiments
        else:
            raise ValueError(f"Unknown experiment_type: {self.experiment_type}. "
                           f"Must be one of: 'ood', 'in_domain', 'validation'")

        # Defaults (if not already set above)
        if self.train_domains is None:
            self.train_domains = ["general"]
        if self.test_domains is None:
            self.test_domains = ["stem", "code"]

        # Initialize LoRA settings
        if self.lora is None:
            self.lora = LoRAConfig()

        # Initialize training settings
        if self.training is None:
            self.training = TrainingConfig()

        # Initialize Best-of-N settings
        if self.bon is None:
            self.bon = BoNConfig()

        # Initialize PPO settings
        if self.ppo is None:
            self.ppo = PPOTrainingConfig()

        # Set result output paths
        if self.output_dir is None:
            self.output_dir = os.path.join(self.project_root, "results")
        if self.checkpoint_dir is None:
            self.checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        if self.metrics_dir is None:
            self.metrics_dir = os.path.join(self.output_dir, "metrics")
        if self.plots_dir is None:
            self.plots_dir = os.path.join(self.output_dir, "plots")

        # Create directories
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.metrics_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)

    def to_dict(self):
        """Convert the config to a dict (for saving results)"""
        result = {
            "experiment_type": self.experiment_type,
            "base_model": self.base_model_name,
            "train_domains": self.train_domains,
            "test_domains": self.test_domains,
            "lora_r": self.lora.r,
            "lora_alpha": self.lora.alpha,
            "lora_target_modules": self.lora.target_modules,
            "learning_rate": self.training.learning_rate,
            "batch_size": self.training.batch_size,
            "num_epochs": self.training.num_epochs,
            "seed": self.seed,
        }
        if self.validation_domains:
            result["validation_domains"] = self.validation_domains
        return result


# Global config instance
config = ExperimentConfig()
