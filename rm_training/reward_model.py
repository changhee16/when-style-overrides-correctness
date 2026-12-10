"""
Reward model implementation.
Applies LoRA to a base model and adds a reward head.
"""
import os
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from typing import Optional
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rm_training.config import ExperimentConfig


class RewardModel(nn.Module):
    """
    Reward model class.
    Base model + LoRA + reward head.
    """

    def __init__(
        self,
        base_model_name: str,
        lora_config: LoraConfig,
        device: Optional[str] = None,
        use_quantization_8bit: bool = False
    ):
        """
        Args:
            base_model_name: Base model name or path
            lora_config: LoRA configuration
            device: Device to use (auto-detected if None)
            use_quantization_8bit: Whether to use quantization (recommended only for 70B models; uses 4-bit)
        """
        super().__init__()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve the HuggingFace token (only needed for gated models)
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

        # Load the tokenizer (needed to set pad_token_id)
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            token=hf_token if hf_token else None
        )
        # Set the pad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Load the base model (for sequence classification)
        # The reward model uses num_labels=1 for a single scalar output
        print(f"Loading base model: {base_model_name}")

        # Quantization setting (applied when use_quantization_8bit is True)
        should_use_quantization = use_quantization_8bit

        if should_use_quantization:
            print(f"⚠️  Applying 4-bit quantization for {base_model_name} for memory efficiency...")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,  # extra compression
                bnb_4bit_quant_type="nf4",  # NormalFloat4 quantization
            )
        else:
            quantization_config = None

        # ArmoRM (multi-objective RM) uses its own modeling class; we must:
        #  - load via trust_remote_code so the custom LlamaForRewardModelWithGating runs
        #  - NOT pass num_labels=1 (it would clobber the 19-attribute regression head)
        #  - shim LLAMA_INPUTS_DOCSTRING (removed in transformers>=4.45) before loading
        is_armorm = "armorm" in base_model_name.lower()
        if is_armorm:
            import transformers.models.llama.modeling_llama as _llama_mod
            if not hasattr(_llama_mod, "LLAMA_INPUTS_DOCSTRING"):
                _llama_mod.LLAMA_INPUTS_DOCSTRING = ""
        model_kwargs = {
            # Use BF16 (more stable on Ampere+ GPUs, avoids FP16 gradient-scaling issues)
            # dtype is ignored when quantization is used
            "dtype": torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported() and not should_use_quantization) else torch.float32,
            "token": hf_token if hf_token else None,
            "low_cpu_mem_usage": True,
        }
        if is_armorm:
            model_kwargs["trust_remote_code"] = True
        else:
            model_kwargs["num_labels"] = 1  # The reward score is a single scalar

        # Add the quantization config
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config

            # Set max_memory only when quantization is not used (managed automatically otherwise)
            if not should_use_quantization:
                # Memory limit per GPU in a multi-GPU setup (Pro6000: 95GB)
                pass
                # Offload the state dict to CPU to reduce memory usage
                model_kwargs["offload_state_dict"] = True

            # device_map removed to avoid accelerate hooks
            # We will manually move to device later
        self.base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            **model_kwargs
        )

        # Set pad_token_id on the model config (required!)
        # Sequence-classification models need pad_token_id for batched processing
        self.base_model.config.pad_token_id = tokenizer.pad_token_id

        # Apply LoRA (r=0 means the base model is used without LoRA)
        if lora_config.r == 0:
            print("Using base model only (no LoRA adapters, r=0)")
            self.model = self.base_model
        else:
            print("Applying LoRA adapters...")
            self.model = get_peft_model(self.base_model, lora_config)

            # The base model's parameters are frozen (only LoRA is trained)
            self.model.print_trainable_parameters()

        # Move to the device (only when device_map was not used)
        if self.device != "cuda" or "device_map" not in model_kwargs:
            self.model = self.model.to(self.device)

    @property
    def config(self):
        """Expose underlying model config for TRL compatibility"""
        return self.model.config

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict: bool = True,
        output_hidden_states: bool = False,
        **kwargs,
    ):
        """
        Forward pass.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            return_dict: Whether to use the HuggingFace output format
            output_hidden_states: Whether to return hidden states
            **kwargs: Additional HuggingFace forward arguments

        Returns:
            SequenceClassifierOutput with logits attribute (for TRL compatibility)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=return_dict,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )

        # TRL OnlineDPOTrainer expects .logits attribute, so return full output object
        return outputs

    def save_pretrained(self, save_directory: str):
        """Save only the LoRA adapter"""
        self.model.save_pretrained(save_directory)
        print(f"LoRA adapters saved to: {save_directory}")

    @classmethod
    def get_base_model_from_checkpoint(
        cls,
        lora_path: str,
        base_model_name: Optional[str] = None
    ) -> str:
        """
        Read the base model name from a checkpoint.

        Args:
            lora_path: LoRA adapter path
            base_model_name: Fallback base model name

        Returns:
            The base model name
        """
        import json

        adapter_config_path = os.path.join(lora_path, "adapter_config.json")
        if os.path.exists(adapter_config_path):
            with open(adapter_config_path, "r", encoding="utf-8") as f:
                adapter_config = json.load(f)

            checkpoint_base_model = adapter_config.get("base_model_name_or_path")
            if checkpoint_base_model:
                print(f"Found base model in checkpoint: {checkpoint_base_model}")
                return checkpoint_base_model

        if base_model_name:
            print(f"Using provided base model: {base_model_name}")
            return base_model_name

        raise ValueError(
            "base_model_name not found in checkpoint and not provided. "
            "Please provide base_model_name argument."
        )

    @classmethod
    def from_pretrained(
        cls,
        base_model_name: Optional[str] = None,
        lora_path: str = None,
        lora_config: Optional[LoraConfig] = None,
        device: Optional[str] = None,
        use_quantization_8bit: bool = False
    ):
        """
        Load a model from a saved LoRA adapter.

        Args:
            base_model_name: Base model name (required when lora_path is None)
            lora_path: LoRA adapter path (loads only the base model if None)
            lora_config: LoRA configuration (optional; can be omitted if readable from the checkpoint)
            device: Device to use
            use_quantization_8bit: Whether to use quantization (recommended only for 70B models; uses 4-bit)
        """
        import json

        # Loading only the base model (before training)
        if lora_path is None:
            if base_model_name is None:
                raise ValueError("base_model_name must be provided when lora_path is None")

            print(f"Loading base model only (no LoRA): {base_model_name}")
            # Create a dummy LoRA config so only the base model is loaded
            # r=0 makes __init__ skip applying LoRA and use the base model only
            dummy_lora_config = LoraConfig(
                r=0,  # r=0 means __init__ does not apply LoRA
                lora_alpha=1,
                target_modules=["q_proj", "v_proj"],  # target modules (unused when r=0)
                lora_dropout=0.0,
                bias="none",
                task_type=TaskType.SEQ_CLS,
            )

            instance = cls(
                base_model_name=base_model_name,
                lora_config=dummy_lora_config,
                device=device,
                use_quantization_8bit=use_quantization_8bit
            )
            return instance

        # Resolve the HuggingFace token (only needed for gated models)
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

        # Device setting
        instance_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Read the base model name from the checkpoint
        actual_base_model_name = cls.get_base_model_from_checkpoint(lora_path, base_model_name)

        # Quantization setting
        should_use_quantization = use_quantization_8bit

        # Read adapter_config.json from the checkpoint
        adapter_config_path = os.path.join(lora_path, "adapter_config.json")
        if os.path.exists(adapter_config_path):
            # Read the LoRA config from the checkpoint (if not provided)
            if lora_config is None:
                print("Loading LoRA config from checkpoint...")
                lora_config = LoraConfig.from_pretrained(lora_path)
        else:
            if lora_config is None:
                raise ValueError(
                    "adapter_config.json not found in checkpoint and lora_config not provided. "
                    "Please provide lora_config argument."
                )

        # Load the tokenizer (needed to set pad_token_id)
        tokenizer = AutoTokenizer.from_pretrained(
            actual_base_model_name,
            token=hf_token if hf_token else None
        )
        # Set the pad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Load the base model
        # Use BF16 (more stable on Ampere+ GPUs, avoids FP16 gradient-scaling issues)
        dtype = torch.bfloat16 if (instance_device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        # ArmoRM multi-objective RM: same caveats as __init__ above.
        is_armorm = "armorm" in actual_base_model_name.lower()
        if is_armorm:
            import transformers.models.llama.modeling_llama as _llama_mod
            if not hasattr(_llama_mod, "LLAMA_INPUTS_DOCSTRING"):
                _llama_mod.LLAMA_INPUTS_DOCSTRING = ""
        model_kwargs = {
            "dtype": dtype,
            "token": hf_token if hf_token else None,
            "low_cpu_mem_usage": True,
        }
        if is_armorm:
            model_kwargs["trust_remote_code"] = True
        else:
            model_kwargs["num_labels"] = 1

        # Quantization setting (check for a 70B model and configure quantization)
        if should_use_quantization:
            print(f"⚠️  Applying 4-bit quantization for {actual_base_model_name} for memory efficiency...")
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,  # extra compression
                bnb_4bit_quant_type="nf4",  # NormalFloat4 quantization
            )
            model_kwargs["quantization_config"] = quantization_config
        # elif "cuda" in instance_device: block removed to avoid device_map usage
        # We will use .to() manually
        if "cuda" in instance_device and not should_use_quantization:
             print(f"  Using manual device placement for {instance_device}")
        elif should_use_quantization:
             # Quantization requires device_map="auto" usually, but let's stick to auto if needed
             model_kwargs["device_map"] = "auto"

        base_model = AutoModelForSequenceClassification.from_pretrained(
            actual_base_model_name,
            **model_kwargs
        )

        # Set pad_token_id on the model config (required!)
        # Sequence-classification models need pad_token_id for batched processing
        base_model.config.pad_token_id = tokenizer.pad_token_id

        # Apply LoRA
        model = get_peft_model(base_model, lora_config)

        # Load the saved LoRA weights (an adapter_name must be given)
        model.load_adapter(lora_path, adapter_name="default")

        # Create the instance (must invoke __init__-equivalent setup)
        instance = cls.__new__(cls)
        # Call nn.Module.__init__() (required before assigning attributes)
        nn.Module.__init__(instance)
        # Set attributes
        instance.model = model
        instance.base_model = base_model
        instance.device = instance_device

        if instance_device != "cpu" and not should_use_quantization:
            print(f"  Moving RewardModel to {instance_device}...")
            instance.model = instance.model.to(instance_device)

        # If device_map had been used the model would already be on GPU -> NO, we removed device_map so we must move it manually
        return instance


def setup_lora(config: ExperimentConfig) -> LoraConfig:
    """
    Build the LoRA configuration.

    Args:
        config: Experiment configuration

    Returns:
        The LoRA config object
    """
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,  # Sequence Classification
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        target_modules=config.lora.target_modules,
        lora_dropout=config.lora.dropout,
        bias=config.lora.bias,
    )

    return lora_config


def freeze_score_head(peft_model) -> int:
    """Freeze the score head (modules_to_save) that PEFT force-injects for task_type=SEQ_CLS.

    ModulesToSaveWrapper's trainable copy is created as a deepcopy of the base
    (original_module) at construction time, so simply freezing it with
    requires_grad=False keeps it permanently identical to the base (dW=0).
    -> At eval time, lambda=0 then matches the base exactly, and +lambda/-lambda
       cancel out exactly (this removes the score-head mismatch at its root).

    Caution: this is only valid when the base model's head is *already
    trained* (i.e. an RM checkpoint / a pretrained RM such as Skywork). Never
    use this when training an RM head from scratch on a backbone (random
    init) -- the head would then never be trained at all.

    Returns: the number of head wrappers frozen.
    """
    n = 0
    for m in peft_model.modules():
        # Duck-typing: same identification approach as eval_compose_lora.py (independent of PEFT version)
        if hasattr(m, "modules_to_save") and hasattr(m, "original_module"):
            for p in m.modules_to_save.parameters():
                p.requires_grad_(False)
            n += 1
    print(f"[freeze_score_head] froze {n} head wrapper(s) (dW=0).")
    return n


def load_base_model_and_tokenizer(
    base_model_name: str,
    device: Optional[str] = None
):
    """
    Load the base model and tokenizer.

    Args:
        base_model_name: Base model name
        device: Device to use

    Returns:
        A (model, tokenizer) tuple
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve the HuggingFace token (only needed for gated models)
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    print(f"Loading tokenizer: {base_model_name}")
    # Qwen3-8B is not a gated repo, so a token is not required
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        token=hf_token if hf_token else None  # Pass the token if present, otherwise None
    )

    # Set the pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def get_reward_model(
    config: ExperimentConfig,
    device: Optional[str] = None
) -> tuple[RewardModel, AutoTokenizer]:
    """
    Build a reward model and tokenizer.

    Args:
        config: Experiment configuration
        device: Device to use

    Returns:
        A (reward_model, tokenizer) tuple
    """
    # LoRA config
    lora_config = setup_lora(config)

    # Load the tokenizer
    tokenizer = load_base_model_and_tokenizer(config.base_model_name, device)

    # Build the reward model
    reward_model = RewardModel(
        base_model_name=config.base_model_name,
        lora_config=lora_config,
        device=device,
        use_quantization_8bit=config.use_quantization_8bit
    )

    return reward_model, tokenizer
