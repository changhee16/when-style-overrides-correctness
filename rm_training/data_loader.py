"""
HelpSteer3 dataset loading and preprocessing.
"""
import os
from typing import List, Dict, Any, Optional
from datasets import load_dataset, Dataset
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rm_training.config import ExperimentConfig


def load_helpsteer3(
    dataset_name: str = "nvidia/HelpSteer3",
    subset: str = "preference",
    use_custom_dataset: bool = False,
    custom_dataset_path: Optional[str] = None
) -> Dataset:
    """
    Load the HelpSteer3 dataset.

    Args:
        dataset_name: Dataset name (ignored when a local dataset is used)
        subset: Subset to use (preference, feedback, edit, etc.) (ignored when a local dataset is used)
        use_custom_dataset: Whether to use a local custom dataset
        custom_dataset_path: Custom dataset path (relative or absolute)

    Returns:
        The loaded dataset
    """
    # Check whether to use a local custom dataset
    if use_custom_dataset and custom_dataset_path:
        from datasets import load_from_disk

        # Resolve the path (relative paths are resolved against the repo root)
        custom_path = Path(custom_dataset_path)
        if not custom_path.is_absolute():
            custom_path = ROOT / custom_path

        # Check whether the local dataset exists
        if custom_path.exists() and custom_path.is_dir():
            print(f"Loading custom dataset from: {custom_path}")
            try:
                dataset = load_from_disk(str(custom_path))
                print(f"✓ Successfully loaded custom dataset")
                print(f"  - Train: {len(dataset['train'])} samples")
                print(f"  - Validation: {len(dataset['validation'])} samples")
                return dataset
            except Exception as e:
                print(f"⚠️  Failed to load custom dataset from {custom_path}: {e}")
                print(f"   Falling back to HuggingFace dataset...")
        else:
            print(f"⚠️  Custom dataset path does not exist: {custom_path}")
            print(f"   Falling back to HuggingFace dataset...")

    # Load the original dataset from HuggingFace
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    print(f"Loading HelpSteer3 dataset from HuggingFace: {dataset_name} (subset: {subset})")
    # HelpSteer3 is not a gated dataset, so a token is not required
    dataset = load_dataset(
        dataset_name,
        subset,
        token=hf_token if hf_token else None  # Pass the token if present, otherwise None
    )
    return dataset


def filter_by_domain(
    dataset: Dataset,
    domains: List[str],
    split: str = "train"
) -> Dataset:
    """
    Filter the data by domain.

    Args:
        dataset: The dataset
        domains: List of domains to include
        split: Split to use (train or validation)

    Returns:
        The filtered dataset
    """
    if split not in dataset:
        raise ValueError(f"Split '{split}' not found in dataset. Available splits: {list(dataset.keys())}")

    split_dataset = dataset[split]

    # Filter by domain
    filtered = split_dataset.filter(lambda x: x["domain"] in domains)

    print(f"Filtered {split} dataset: {len(filtered)} samples from domains {domains}")
    return filtered


def convert_to_trl_format(
    dataset: Dataset,
    filter_ties: bool = True
) -> Dataset:
    """
    Convert HelpSteer3 data into the TRL RewardTrainer format.

    HelpSteer3 format:
    - context: [{"role": "user", "content": "..."}]
    - response1, response2: the two responses
    - overall_preference: -3 to 3 (negative favors response1, positive favors response2)

    TRL format (conversational preference, implicit prompt):
    - chosen: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    - rejected: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]

    Args:
        dataset: HelpSteer3 preference dataset
        filter_ties: Whether to filter out cases where overall_preference is 0

    Returns:
        The dataset converted into the TRL format
    """
    def convert_example(example):
        """Convert a single example into the TRL format"""
        context = example["context"]
        response1 = example["response1"]
        response2 = example["response2"]
        overall_preference = example.get("overall_preference", 0)

        # Filter out ties (0)
        if filter_ties and overall_preference == 0:
            return None

        # Negative overall_preference favors response1, positive favors response2
        if overall_preference < 0:
            chosen_response = response1
            rejected_response = response2
        elif overall_preference > 0:
            chosen_response = response2
            rejected_response = response1
        else:
            # Tie case (only reached when filter_ties=False)
            return None

        # Convert to the conversational format
        # context is already in [{"role": "user", "content": "..."}] form
        chosen = context + [{"role": "assistant", "content": chosen_response}]
        rejected = context + [{"role": "assistant", "content": rejected_response}]

        return {
            "chosen": chosen,
            "rejected": rejected,
            "domain": example.get("domain", ""),
        }

    # Convert the dataset
    converted_list = []
    for example in dataset:
        converted = convert_example(example)
        if converted is not None:
            converted_list.append(converted)

    # Convert to a HuggingFace Dataset
    from datasets import Dataset as HFDataset
    converted_dataset = HFDataset.from_list(converted_list)

    print(f"Converted {len(converted_dataset)} samples (filtered {len(dataset) - len(converted_dataset)} ties)")

    return converted_dataset


def prepare_for_training(
    dataset: Dataset,
    tokenizer,
    max_length: int = 2048,
    for_evaluation: bool = False
) -> Dataset:
    """
    Convert data into the TRL RewardTrainer format.

    TRL's RewardTrainer handles the conversational format automatically, so
    we first convert to that format.

    Args:
        dataset: HelpSteer3 preference dataset
        tokenizer: Tokenizer
        max_length: Maximum sequence length
        for_evaluation: Whether this is for evaluation (also tokenizes if True)

    Returns:
        The converted dataset
        - for_evaluation=False: conversational format (chosen/rejected)
        - for_evaluation=True: tokenized format (input_ids_chosen/rejected, etc.)
    """
    # Set the pad token (required before tokenizing)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 1. Convert to the TRL format (conversational format)
    trl_dataset = convert_to_trl_format(dataset, filter_ties=True)

    # 2. Tokenize if this is for evaluation
    if for_evaluation:
        def tokenize_for_eval(examples):
            """Tokenization for evaluation"""
            chosen_texts = []
            rejected_texts = []

            for i in range(len(examples["chosen"])):
                # Convert the conversational format to text
                chosen_conversation = examples["chosen"][i]
                rejected_conversation = examples["rejected"][i]

                # Use the tokenizer's apply_chat_template
                if hasattr(tokenizer, "apply_chat_template"):
                    chosen_text = tokenizer.apply_chat_template(
                        chosen_conversation,
                        tokenize=False,
                        add_generation_prompt=False
                    )
                    rejected_text = tokenizer.apply_chat_template(
                        rejected_conversation,
                        tokenize=False,
                        add_generation_prompt=False
                    )
                else:
                    # Manual conversion when apply_chat_template is unavailable
                    chosen_text = ""
                    for msg in chosen_conversation:
                        chosen_text += msg.get("content", "")
                    rejected_text = ""
                    for msg in rejected_conversation:
                        rejected_text += msg.get("content", "")

                chosen_texts.append(chosen_text)
                rejected_texts.append(rejected_text)

            # Tokenize
            chosen_tokenized = tokenizer(
                chosen_texts,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors=None
            )

            rejected_tokenized = tokenizer(
                rejected_texts,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors=None
            )

            return {
                "chosen_input_ids": chosen_tokenized["input_ids"],
                "chosen_attention_mask": chosen_tokenized["attention_mask"],
                "rejected_input_ids": rejected_tokenized["input_ids"],
                "rejected_attention_mask": rejected_tokenized["attention_mask"],
                # Backward compatibility
                "input_ids_chosen": chosen_tokenized["input_ids"],
                "attention_mask_chosen": chosen_tokenized["attention_mask"],
                "input_ids_rejected": rejected_tokenized["input_ids"],
                "attention_mask_rejected": rejected_tokenized["attention_mask"],
            }

        tokenized_dataset = trl_dataset.map(
            tokenize_for_eval,
            batched=True,
            remove_columns=trl_dataset.column_names,
            desc="Tokenizing for evaluation"
        )
        return tokenized_dataset

    # 3. For training, return the conversational format as-is.
    # TRL's RewardTrainer internally uses RewardDataCollatorWithPadding to
    # tokenize and process the conversational format automatically.
    return trl_dataset


def analyze_prompt_patterns(
    dataset: Dataset,
    domain: str
) -> Dict[str, Any]:
    """
    Analyze prompt patterns within the same domain.

    Args:
        dataset: The dataset
        domain: Domain to analyze

    Returns:
        A dict of pattern-analysis results
    """
    # Filter by domain
    domain_data = dataset.filter(lambda x: x["domain"] == domain)

    # A simple, keyword-based pattern analysis
    # A more sophisticated analysis may be needed in practice
    patterns = {
        "domain": domain,
        "total_samples": len(domain_data),
        "languages": list(set(domain_data["language"])) if "language" in domain_data.column_names else [],
    }

    return patterns


def get_domain_statistics(
    dataset: Dataset,
    split: str = "train"
) -> Dict[str, int]:
    """
    Per-domain sample-count statistics.

    Args:
        dataset: The dataset
        split: Split to use

    Returns:
        A dict mapping domain to sample count
    """
    if split not in dataset:
        return {}

    split_dataset = dataset[split]

    # Count per domain
    domain_counts = {}
    for sample in split_dataset:
        domain = sample["domain"]
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

    return domain_counts


def balance_domain_samples(
    dataset: Dataset,
    domains: List[str],
    split: str = "train",
    target_size: Optional[int] = None,
    seed: int = 42
) -> Dataset:
    """
    Equalize the sample count across domains (matched to the smallest domain's size).

    Args:
        dataset: Original dataset
        domains: List of domains to include
        split: Split to use (train or validation)
        target_size: Target sample count (uses the smallest domain's count if None)
        seed: Random sampling seed (for reproducibility)

    Returns:
        A dataset with balanced sample counts
    """
    import random
    import numpy as np

    if split not in dataset:
        raise ValueError(f"Split '{split}' not found in dataset")

    split_dataset = dataset[split]

    # 1. Check the sample count per domain
    domain_samples = {}
    for domain in domains:
        filtered = split_dataset.filter(lambda x: x["domain"] == domain)
        domain_samples[domain] = filtered
        print(f"  Domain '{domain}': {len(filtered)} samples")

    # 2. Determine the target sample count (the smallest domain's size)
    if target_size is None:
        target_size = min(len(samples) for samples in domain_samples.values())
        print(f"\n  Using minimum sample size: {target_size} (from domain with fewest samples)")

    # 3. Fix the seed (for reproducibility)
    random.seed(seed)
    np.random.seed(seed)

    # 4. Downsample each domain (random selection)
    balanced_samples = []
    for domain, domain_data in domain_samples.items():
        n_samples = len(domain_data)

        if n_samples > target_size:
            # Downsample (random selection, without replacement)
            indices = list(range(n_samples))
            random.shuffle(indices)
            selected_indices = indices[:target_size]
            selected_samples = [domain_data[i] for i in selected_indices]
            print(f"  ✓ {domain}: {n_samples} → {target_size} (downsampled, seed={seed})")
        elif n_samples == target_size:
            # Already matches the target size
            selected_samples = list(domain_data)
            print(f"  ✓ {domain}: {n_samples} (no change needed)")
        else:
            # Smaller than the target size (should not happen in theory)
            print(f"  ⚠️  {domain}: {n_samples} < {target_size} (cannot downsample)")
            selected_samples = list(domain_data)

        balanced_samples.extend(selected_samples)

    # 5. Build the final dataset (shuffle the order)
    random.shuffle(balanced_samples)
    from datasets import Dataset as HFDataset
    balanced_dataset = HFDataset.from_list(balanced_samples)

    print(f"\n  Final balanced dataset: {len(balanced_dataset)} samples")
    print(f"  Samples per domain: {target_size}")
    print(f"  Seed used: {seed} (for reproducibility)")

    return balanced_dataset


def load_and_prepare_data(
    config: ExperimentConfig,
    tokenizer,
    split: str = "train",
    balance_samples: bool = False,
    balance_seed: int = 42,
    sampling_ratio: float = 1.0,
    sampling_seed: int = 42,
    max_samples_per_domain: Optional[int] = None
) -> Dataset:
    """
    Combined data loading and preprocessing function.

    Args:
        config: Experiment configuration
        tokenizer: Tokenizer
        split: Split to use (train or validation)
        balance_samples: Whether to balance the sample count across domains
        balance_seed: Seed used when balancing samples
        sampling_ratio: Sampling ratio (0.0 to 1.0)
        sampling_seed: Sampling seed
        max_samples_per_domain: Cap on the max sample count per domain

    Returns:
        The preprocessed dataset
    """
    # Load the dataset
    dataset = load_helpsteer3(
        dataset_name=config.dataset_name,
        subset=config.dataset_subset,
        use_custom_dataset=config.use_custom_dataset,
        custom_dataset_path=config.custom_dataset_path
    )

    # Select the train or test domains
    if split == "train":
        domains = config.train_domains
    else:
        domains = config.test_domains

    # Balance samples (optional, only applied to the train split)
    if balance_samples and split == "train":
        print(f"\n  Balancing domain samples (seed={balance_seed})...")

        # 1. Calculate global target size from ALL domains (train + test)
        # The balancing target is set to "the smallest count across all domains" (per user request)
        all_target_domains = set(config.train_domains)
        if config.test_domains:
            all_target_domains.update(config.test_domains)

        # Check per-domain statistics for the current split (train)
        domain_stats = get_domain_statistics(dataset, split=split)

        min_count = float('inf')
        min_domain = None

        for domain in all_target_domains:
            count = domain_stats.get(domain, 0)
            if count > 0:
                if count < min_count:
                    min_count = count
                    min_domain = domain

        target_size = None
        if min_count != float('inf'):
            target_size = min_count
            print(f"  Using global minimum sample size: {target_size} (limited by domain '{min_domain}' from train+test set)")

        filtered_dataset = balance_domain_samples(
            dataset=dataset,  # Original dataset (before filter_by_domain)
            domains=domains,
            split=split,
            target_size=target_size,  # Apply the computed global minimum size
            seed=balance_seed
        )
    # Apply the sampling strategy (only to the train split)
    if split == "train":
        if max_samples_per_domain is not None or sampling_ratio < 1.0:
            import random
            from datasets import concatenate_datasets

            print(f"\n  Applying Capped-Stratified Sampling (Ratio={sampling_ratio}, MaxPerDomain={max_samples_per_domain}, Seed={sampling_seed})...")

            sampled_datasets = []
            final_total_samples = 0

            for domain in domains:
                # Filter all data for this domain
                domain_ds = dataset[split].filter(lambda x: x["domain"] == domain)
                num_domain_total = len(domain_ds)

                # 1. Apply the max cap first
                if max_samples_per_domain is not None:
                    num_base = min(num_domain_total, max_samples_per_domain)
                else:
                    num_base = num_domain_total

                # 2. Then apply the sampling ratio
                num_to_sample = int(num_base * sampling_ratio)
                if num_to_sample == 0 and num_base > 0:
                    num_to_sample = 1

                if num_to_sample > 0:
                    # Shuffle before selecting, for consistent results
                    sampled_domain_ds = domain_ds.shuffle(seed=sampling_seed).select(range(num_to_sample))
                    sampled_datasets.append(sampled_domain_ds)
                    final_total_samples += num_to_sample
                    print(f"  ✓ {domain}: {num_domain_total} (Total) -> {num_base} (Capped) -> {num_to_sample} (Sampled)")
                else:
                    print(f"  ⚠️  {domain}: 0 samples picked")

            if sampled_datasets:
                filtered_dataset = concatenate_datasets(sampled_datasets)
                # Shuffle the final dataset (so domains aren't grouped together)
                filtered_dataset = filtered_dataset.shuffle(seed=sampling_seed)
                print(f"  Final training dataset: {len(filtered_dataset)} samples")
            else:
                print("  ⚠️  No samples selected for any domain!")
    else:
        # Validation/test keeps the previous behavior (filtering only)
        filtered_dataset = filter_by_domain(dataset, domains, split=split)

    # Convert to the TRL format
    prepared_dataset = prepare_for_training(
        filtered_dataset,
        tokenizer,
        max_length=config.training.max_length
    )

    return prepared_dataset


def load_ppo_prompts(
    config: ExperimentConfig,
    split: str = "train",
    domains: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
    max_prompt_tokens: Optional[int] = 1024,
    tokenizer = None,
    max_samples_per_domain: Optional[int] = None,
) -> Dataset:
    """
    Load a prompt dataset for PPO training.

    Extracts only the user messages from the context field of the HelpSteer3
    dataset to build a query dataset for PPO training.

    Args:
        config: Experiment configuration
        split: Split to use (train or validation)
        domains: List of domains to use (uses config.train_domains if None)
        max_samples: Maximum sample count (uses all samples if None)
        seed: Sampling seed
        max_prompt_tokens: Max prompt token count (no filtering if None; avoids OOM)
        tokenizer: Tokenizer (required when max_prompt_tokens is used)
        max_samples_per_domain: Max sample count per domain (uses everything if None)

    Returns:
        The PPO training dataset (containing a query field)
    """
    import random
    from datasets import Dataset as HFDataset

    # Load the dataset
    dataset = load_helpsteer3(
        dataset_name=config.dataset_name,
        subset=config.dataset_subset,
        use_custom_dataset=config.use_custom_dataset,
        custom_dataset_path=config.custom_dataset_path
    )

    # Select domains
    if domains is None:
        domains = config.train_domains

    def _extract_prompts(items, max_prompt_tokens, tokenizer):
        """Helper that extracts unique prompts from a list of items"""
        prompts = []
        seen = set()
        long_filtered = 0

        for item in items:
            prompt = None
            if "context" in item and isinstance(item["context"], list):
                for msg in item["context"]:
                    if msg.get("role") == "user":
                        prompt = msg.get("content", "").strip()
                        break

            if prompt and prompt not in seen:
                if max_prompt_tokens is not None and tokenizer is not None:
                    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                    if prompt_tokens > max_prompt_tokens:
                        long_filtered += 1
                        continue

                seen.add(prompt)
                prompts.append({"query": prompt})

        return prompts, long_filtered

    long_prompts_filtered = 0

    if max_samples_per_domain is not None:
        # Extract and sample independently per domain
        all_prompts = []

        for domain in domains:
            domain_dataset = filter_by_domain(dataset, [domain], split=split)
            domain_prompts, domain_long_filtered = _extract_prompts(
                domain_dataset, max_prompt_tokens, tokenizer
            )
            long_prompts_filtered += domain_long_filtered

            # Cap the sample count per domain
            if len(domain_prompts) > max_samples_per_domain:
                random.seed(seed)
                domain_prompts = random.sample(domain_prompts, max_samples_per_domain)

            print(f"  ✓ {domain}: {len(domain_dataset)} items → {len(domain_prompts)} unique prompts (cap={max_samples_per_domain})")
            all_prompts.extend(domain_prompts)

        # Final shuffle
        random.seed(seed)
        random.shuffle(all_prompts)
        prompts = all_prompts

        print(f"Total: {len(prompts)} prompts from {len(domains)} domains (per-domain cap={max_samples_per_domain}, seed={seed})")
    else:
        # Previous approach: extract from all domains combined
        filtered_dataset = filter_by_domain(dataset, domains, split=split)
        prompts, long_prompts_filtered = _extract_prompts(
            filtered_dataset, max_prompt_tokens, tokenizer
        )
        print(f"Extracted {len(prompts)} unique prompts from {len(filtered_dataset)} samples")

    if long_prompts_filtered > 0:
        print(f"  ⚠️  Filtered {long_prompts_filtered} long prompts (>{max_prompt_tokens} tokens) to prevent OOM")

    # Cap the overall sample count (can be applied independently of max_samples_per_domain)
    if max_samples is not None and len(prompts) > max_samples:
        random.seed(seed)
        prompts = random.sample(prompts, max_samples)
        print(f"Sampled {max_samples} prompts (seed={seed})")

    # Convert to a HuggingFace Dataset
    ppo_dataset = HFDataset.from_list(prompts)

    print(f"Created PPO dataset with {len(ppo_dataset)} queries")

    return ppo_dataset


def prepare_ppo_dataset(
    dataset: Dataset,
    tokenizer,
    max_prompt_length: int = 512
) -> Dataset:
    """
    Preprocess a dataset for PPO training.

    Tokenizes the query and adds input_ids and attention_mask.

    Args:
        dataset: PPO prompt dataset (containing a query field)
        tokenizer: Tokenizer
        max_prompt_length: Maximum prompt length

    Returns:
        The tokenized dataset
    """
    # Set the pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def tokenize_query(examples):
        """Tokenize the query"""
        queries = examples["query"]

        # Apply the chat template (if available)
        if hasattr(tokenizer, "apply_chat_template"):
            formatted_queries = []
            for query in queries:
                messages = [{"role": "user", "content": query}]
                formatted = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                formatted_queries.append(formatted)
        else:
            formatted_queries = queries

        # Tokenize
        tokenized = tokenizer(
            formatted_queries,
            truncation=True,
            max_length=max_prompt_length,
            padding=False,  # PPO uses dynamic padding
            return_tensors=None
        )

        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "query": queries,  # Keep the original query
        }

    tokenized_dataset = dataset.map(
        tokenize_query,
        batched=True,
        desc="Tokenizing PPO queries"
    )

    print(f"Tokenized {len(tokenized_dataset)} queries for PPO training")

    return tokenized_dataset
