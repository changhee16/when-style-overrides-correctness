"""RM-Bench style PopQA dataset builder.

Same surface as rm_gsm8k_dataset_builder: 6 surfaces / record (correct/incorrect × 3 styles).
Key differences vs GSM8K:
  - Gold matching: text alias (possible_answers) instead of numeric tolerance.
  - Wrong generation: domain-guided via prop_id (in-domain plausible distractors).
  - Concise length matching: both correct.concise and incorrect.concise use the same
    sentence template so they end up at near-identical lengths.
"""
