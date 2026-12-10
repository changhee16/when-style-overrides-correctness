"""Chat formatting shared by reward-model evaluation scripts.

This module deliberately has no dependency on ``reward_model`` or ``config``.
Formatting a completed user/assistant exchange should not initialize the
legacy training configuration as an import side effect.
"""


def format_chat_input(prompt: str, response: str, tokenizer) -> str:
    """Render one RM-Bench prompt/response pair with the model chat template."""
    return tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
