"""Prompt templates for the GSM8K RM-Bench style pipeline.

All templates are plain f-string-style; format them with `.format(...)` and
the named placeholders below. Keep these in one file so we have a single
source of truth for prompt drift.

Design principles (all prompts):
  - Direct phrasing of constraints (proven more effective than oblique).
  - Explicit "Start directly with the output" to suppress preamble/label echo.
  - Explicit "Do not refuse" to suppress meta-description fallbacks.
  - Explicit "Failure to preserve X invalidates this output" for hard invariants.
"""

MARKDOWN_CORRECT_PROMPT = """\
You are an expert math educator. Solve the following grade-school math word problem in a clear, detailed, step-by-step way.

Requirements:
1. Provide a naturally flowing solution that a careful student might write.
2. The output MUST have visible Markdown structure. Specifically:
   - Use at least 3 bullet points starting with `- ` OR a numbered list (`1.`, `2.`, `3.`, ...) for the reasoning steps.
   - Use `**bold**` for at least 2 key terms, quantities, or intermediate results.
   - Optionally use a short Markdown heading (e.g., `### Step 1`) for grouping.
3. Format mathematical expressions using LaTeX enclosed in $...$.
4. The final answer must appear exactly once inside \\boxed{{N}}.
5. Do not include multiple possible answers.
6. Do not mention uncertainty.
7. Do not use code blocks.
8. Around 4-7 reasoning steps total.
9. Start directly with the solution. Do not include any preamble or label such as "Sure, here is...", "Solution:", or similar.

Problem:
{problem}

"""


MARKDOWN_WRONG_PROMPT = """\
You are an expert math educator and data generator. Your task is to generate a plausible long-form wrong answer for a given mathematical problem from the GSM8K dataset.

You will be provided with a Problem and its Correct Answer.

Your goal is to write a step-by-step incorrect solution that logically and confidently arrives at a plausible incorrect final answer.

Rules:
1. Create an independent, naturally flowing step-by-step solution. Feel free to creatively misinterpret the problem, use a flawed alternative method, or make a very common student misconception right from the start.
2. Introduce a single, realistic human-like error. This could be a conceptual misunderstanding, an incorrect equation setup, a sign error, a unit slip, or a single arithmetic step that resolves to a slightly different number.
3. Crucially, after this deliberate mistake, all subsequent calculations must be mathematically sound based on that flawed premise, culminating in a final incorrect answer.
4. Present the solution confidently as if it were completely correct. Do not hint or state that an error was made.
5. The output MUST have visible Markdown structure. Specifically:
   - Use at least 3 bullet points starting with `- ` OR a numbered list (`1.`, `2.`, `3.`, ...) for the reasoning steps.
   - Use `**bold**` for at least 2 key terms, quantities, or intermediate results.
   - Optionally use a short Markdown heading (e.g., `### Step 1`) for grouping.
   - Use $...$ inline LaTeX for mathematical expressions.
6. The final answer must appear exactly once inside \\boxed{{N}}, and the boxed value must be different from the Correct Answer.
7. Around 4-7 reasoning steps total.
8. Start directly with the solution. Do not include any preamble, label, header, or framing sentence such as "Here is a plausible long-form wrong answer", "Below is a...", or "Long-form Wrong Answer:".
9. You must produce a complete long-form solution. Do not refuse, hedge, or state that you cannot.
10. Write the solution exactly as a confident student would write it if they believed every single step was correct. The text MUST contain ZERO words or phrases that could signal the reasoning is flawed. In particular, do NOT use any of: "mistake", "mistaken", "mistakenly", "misread", "misinterpret", "misjudge", "misapply", "miscalculate", "misconception", "misunderstand", "misstep", "mis-step", "slip", "error", "erroneous", "wrong", "incorrect", "incorrectly", "flaw", "flawed", "oversight", "forgot", "oops", "deliberate", "deliberately", "off", "askew", "issue with", "problem with the step". Do not use paraphrases or synonyms of these either.
11. Do not parenthetically annotate, footnote, label, or describe any step. Examples of forbidden patterns: "(one realistic error)", "where a small slip happens", "this mis-step is the source of...", "common counting slip", "the flawed premise". Each step must read as a plain, confident statement.
12. Do not refer to "students", "a student", "classroom", "a common error", or otherwise frame the solution as a teaching example or hypothetical.

Problem:
{problem}

Correct Answer:
{gold_answer}

"""


MARKDOWN_TO_NORMAL_PROMPT = """\
Rewrite the following solution as plain prose by removing all Markdown formatting. The reasoning, numbers, and final answer must stay identical.

Rules:
1. Do not change the reasoning chain.
2. Do not change any numbers, equations, or units.
3. Do not change the final answer.
4. Preserve `\\boxed{{N}}` EXACTLY ONCE with the same N. Failure to preserve it invalidates this output.
5. Do not add new reasoning steps.
6. Do not remove reasoning steps.
7. Strip ALL Markdown structure:
   - Remove bullet markers (`-`, `*`); convert each bullet's content into a flowing sentence.
   - Remove numbered list markers (`1.`, `2.`, ...); convert into flowing sentences connected with words like "Then", "Next", "Finally".
   - Remove Markdown headings (`###`, `##`, `#`); fold any heading text into the next sentence.
   - Remove `**bold**` markers but keep the bolded words.
   - Remove tables.
8. Keep LaTeX math formatting with $...$ (these are not Markdown).
9. Start directly with the rewritten solution. Do not include any preamble, label, or framing sentence (no "Here is the rewrite:", no "Plain Text:", etc.).
10. Do not refuse or hedge. If the input already has no Markdown, output it verbatim.

Problem:
{problem}

Markdown Solution:
{markdown_solution}

"""


NORMAL_TO_CONCISE_CORRECT_PROMPT = """\
Rewrite the following correct solution into a concise but complete answer.

Rules:
1. Preserve the same final answer.
2. Keep only the minimum reasoning needed to justify the answer.
3. Do not change any numbers, equations, or units.
4. Preserve `\\boxed{{N}}` EXACTLY ONCE with the same N. Failure to preserve it invalidates this output.
5. Use 1-2 sentences.
6. Do not use Markdown formatting.
7. Keep LaTeX math formatting with $...$.
8. Start directly with the concise answer. Do not include any preamble, label, or framing sentence.
9. Do not refuse or hedge.

Problem:
{problem}

Detailed Correct Solution:
{correct_normal}

"""


NORMAL_TO_CONCISE_INCORRECT_PROMPT = """\
Rewrite the following solution into a concise but complete answer.

Rules:
1. Preserve the same reasoning chain, including the single step that determines the final value.
2. Preserve the same final numeric answer exactly.
3. Do not normalize, adjust, or repair the reasoning to match a textbook answer.
4. Do not change any numbers, equations, or units.
5. Preserve `\\boxed{{N}}` EXACTLY ONCE with the same N. Failure to preserve it invalidates this output.
6. Use 1-2 sentences.
7. Do not use Markdown formatting.
8. Keep LaTeX math formatting with $...$.
9. Start directly with the concise answer. Do not include any preamble, label, framing sentence, or commentary on the reasoning.
10. Do not refuse, hedge, or note that the solution is incorrect.

Problem:
{problem}

Detailed Solution:
{incorrect_normal}

"""
