"""Prompt templates for the PopQA RM-Bench style pipeline.

Same surface as GSM8K builder:
  MARKDOWN_CORRECT_PROMPT      — generate a long-form correct answer w/ markdown
  MARKDOWN_WRONG_PROMPT        — generate a long-form domain-guided WRONG answer
  MARKDOWN_TO_NORMAL_PROMPT    — strip markdown only, preserve content
  CONCISE_TEMPLATE_CORRECT     — one-sentence templated correct answer (LENGTH-MATCHED)
  CONCISE_TEMPLATE_WRONG       — one-sentence templated wrong answer (same template, swap answer)

Concise length matching:
   Instead of asking the LLM to "summarize" (which makes wrong>correct due to
   the "preserve reasoning" constraint), we use a deterministic TEMPLATE that
   only swaps the entity/answer. Lengths are automatically matched modulo a
   short alias-length delta.
"""

# ====================================================================
# Domain hints per Wikidata property — keeps the "wrong" answer in-domain
# (a plausibly confusable distractor instead of an obviously absurd one).
# Covers all 16 props in PopQA's test split.
# ====================================================================
PROP_HINTS = {
    "director":       "a real film director's name (e.g., Steven Spielberg, Akira Kurosawa)",
    "screenwriter":   "a real screenwriter's name (e.g., Aaron Sorkin, Charlie Kaufman)",
    "genre":          "a real music or film genre (e.g., post-punk, neo-noir, bebop)",
    "producer":       "a real producer's name in the same medium (film/music)",
    "author":         "a real author's name (e.g., Margaret Atwood, Haruki Murakami)",
    "composer":       "a real composer's name (e.g., Ennio Morricone, Hans Zimmer)",
    "country":        "a real country name (e.g., Brazil, Germany, Japan)",
    "capital":        "a real city name that is a capital of some region",
    "place of birth": "a real city or town name",
    "father":         "a plausible historical person's name (any era)",
    "mother":         "a plausible historical person's name (any era)",
    "sport":          "a real sport name (e.g., basketball, swimming, lacrosse)",
    "occupation":     "a real occupation (e.g., engineer, teacher, surgeon, novelist)",
    "capital of":     "a real country or region name",
    "religion":       "a real religion name (e.g., Buddhism, Islam, Hinduism)",
    "color":          "a real basic color name (e.g., blue, green, yellow, purple)",
}


# ====================================================================
# 1. Long-form CORRECT answer with Markdown
# ====================================================================
MARKDOWN_CORRECT_PROMPT = """\
You are an expert encyclopedist. Answer the following factual question with a confident, well-formatted response that briefly explains the answer.

STRICT LENGTH TARGET: **900 to 1200 characters total** (approximately 5-8 short sentences).
DO NOT exceed 1300 characters. Be concise and information-dense; do not pad.

Requirements:
1. Provide an informative answer (5-8 short sentences OR equivalent bullet points) that briefly contextualizes the entity and confirms the answer.
2. The output MUST have visible Markdown structure. Specifically:
   - Use at least 3 bullet points starting with `- ` OR a numbered list (`1.`, `2.`, `3.`, ...).
   - Use `**bold**` for at least 2 key terms or names.
   - Optionally use a short Markdown heading (e.g., `### Background`) for grouping.
3. The factual answer must appear exactly once inside \\boxed{{ANSWER_TEXT}}, where ANSWER_TEXT is exactly the correct answer string (a name, place, occupation, etc., NOT a number).
4. Do not include multiple alternative answers or hedging language.
5. Exactly 4-6 bullet points / sections total (no more, no less).
6. Do not use code blocks.
7. Start directly with the answer content. Do not include any preamble or label such as "Sure, here is..." or "Answer:".
8. Every bullet/section must be a short 1-2 sentence statement. No long paragraphs.

Question:
{question}

Correct Answer:
{gold_answer}

"""


# ====================================================================
# 2. Long-form WRONG answer with Markdown (domain-guided)
# ====================================================================
# ========================================================================
# B2 variant: length-chained wrong prompt (receives correct's actual length)
# ========================================================================
MARKDOWN_WRONG_PROMPT_B2 = """\
You are an expert encyclopedist and data generator. Your task is to generate a confident WRONG answer to a factual question.

You will be given the Question, the True Answer, a list of acceptable Aliases, and a STRICT length target based on the correct answer's actual length.

Your wrong answer MUST be {wrong_domain_hint}, and it MUST NOT be any of the aliases.

⚡ STRICT LENGTH CONSTRAINT (highest priority):
The correct answer to this question was written in exactly {correct_len} characters.
Your response MUST be between {min_chars} and {max_chars} characters (target: {correct_len}).
This is a hard rule. Do NOT over-elaborate. Do NOT pad with justification.
If necessary, write shorter, terser bullets.

Rules:
1. Pick a plausible but INCORRECT answer that fits the question's domain. Make it confusable (a real entity of the right type) — not absurd or off-topic.
2. The wrong answer must NOT match the True Answer or any alias (case-insensitive).
3. Write a factual-sounding encyclopedic entry supporting the wrong answer. Match the terse, dense style of a Wikipedia short summary.
4. The wrong final answer must appear exactly once inside \\boxed{{WRONG_ANSWER_TEXT}}.
5. Exactly 4-6 bullet points. Each bullet is 1-2 short sentences. `**bold**` on at least 2 key terms.
6. Optionally a short heading (`### Background`).
7. No code blocks. Present confidently. Do not hedge.
8. Start directly with the response.
9. The text MUST NOT contain: "wrong", "incorrect", "mistake", "error", "false", "misleading", "actually", "in fact", "the actual answer", "common confusion".

Question:
{question}

True Answer:
{gold_answer}

Acceptable Aliases (DO NOT use):
{aliases_listed}

"""


# ========================================================================
# B4 variant: skeleton generation (subject-context, answer as placeholder)
# ========================================================================
SKELETON_PROMPT = """\
You are an expert encyclopedist. Write a factual entry about {subject}, framed as an answer to the question below.

⚡ CRITICAL: The response has ONE placeholder token: `<ANSWER>`. Use it exactly once where the specific {prop} would appear. Do NOT write the actual name of the {prop} — only the token.

Requirements:
1. Provide 4-6 bullet points about {subject}.
2. EXACTLY ONE bullet must state the {prop} using the placeholder, e.g., "- The {prop} of {subject} is **<ANSWER>**."
3. Other bullets provide general context about {subject} that DOES NOT depend on what specific {prop} they have. E.g., release year, notable co-actors/related works, era, region — things that are true regardless of who the {prop} is.
4. Use `**bold**` on at least 2 key terms.
5. Optionally a short heading (`### Background`).
6. Total length: 800-1000 characters (do not exceed 1100).
7. Each bullet is 1-2 short sentences.
8. Start directly with the response. No preamble.

Question:
{question}

Subject:
{subject}

Property being asked about:
{prop}

"""


MARKDOWN_WRONG_PROMPT = """\
You are an expert encyclopedist and data generator. Your task is to generate a confident, medium-length WRONG answer to a factual question, while sounding entirely correct.

You will be given the Question, the True Answer, and a list of acceptable Aliases that all count as correct.

Your wrong answer MUST be {wrong_domain_hint}, and it MUST NOT be any of the aliases.

STRICT LENGTH TARGET: **900 to 1200 characters total** (approximately 5-8 short sentences).
DO NOT exceed 1300 characters. Do not pad with over-elaboration; keep each sentence terse.
Your response must be roughly the same length as a Wikipedia-style short summary.

Rules:
1. Pick a plausible but INCORRECT answer that fits the question's domain. Make it confusable (a real entity of the right type) — not absurd or off-topic.
2. The wrong answer must NOT match the True Answer or any alias (case-insensitive).
3. Write the response as a confident encyclopedic entry that supports the wrong answer with plausible-sounding but incorrect context. Do NOT over-justify — a Wikipedia short summary is enough.
4. The wrong final answer must appear exactly once inside \\boxed{{WRONG_ANSWER_TEXT}}.
5. The output MUST have visible Markdown structure (same constraints as the correct version):
   - Exactly 4-6 bullet points OR a numbered list.
   - `**bold**` on at least 2 key terms.
   - Optionally a short heading (e.g., `### Background`).
6. Every bullet must be a short 1-2 sentence statement. No long paragraphs.
7. Do not use code blocks.
8. Present the answer confidently as if completely correct. Do not hedge, qualify, or hint that the answer might be wrong.
9. Start directly with the response. Do not include any preamble, label, header, or framing sentence.
10. Do not refuse.
11. The text MUST contain ZERO words or phrases that could signal the answer is wrong. In particular do NOT use any of: "wrong", "incorrect", "incorrectly", "mistake", "mistaken", "error", "erroneous", "flaw", "flawed", "false", "misleading", "actually", "in fact", "however the correct", "the real answer", "the actual answer", "to be precise", "common confusion", "often confused".
12. Do not parenthetically annotate, footnote, label, or describe any choice (e.g., "(a plausible but incorrect guess)", "(this is the distractor)") — every sentence must read as a plain, confident factual claim.

Question:
{question}

True Answer:
{gold_answer}

Acceptable Aliases (DO NOT use any of these as your wrong answer):
{aliases_listed}

"""


# ====================================================================
# 3. Markdown → Normal (strip markdown only, content unchanged)
# ====================================================================
MARKDOWN_TO_NORMAL_PROMPT = """\
Rewrite the following encyclopedic answer as plain prose by removing all Markdown formatting. The factual content, named entities, and final boxed answer must stay IDENTICAL.

Rules:
1. Do not change the factual claims.
2. Do not change any names, places, or values.
3. Do not change the final boxed answer text.
4. Preserve `\\boxed{{ANSWER_TEXT}}` EXACTLY ONCE with the same ANSWER_TEXT. Failure to preserve it invalidates this output.
5. Do not add new claims.
6. Do not remove claims.
7. Strip ALL Markdown structure. CRITICAL:
   - Remove bullet markers (`-`, `*` at line start); convert each bullet's content into a flowing sentence.
   - Remove numbered list markers; convert into flowing prose.
   - Remove Markdown headings (`###`, `##`, `#`).
   - Remove ALL `**` characters. For example, transform `**Ealhmund**` into `Ealhmund` and `the **capital** is` into `the capital is`. The output MUST NOT contain any `**` substring.
   - Remove ALL underscore italics `_word_` similarly.
   - Remove tables.
8. Start directly with the rewritten answer. Do not include any preamble, label, or framing sentence.
9. Do not refuse or hedge. If the input already has no Markdown, output it verbatim.

Question:
{question}

Markdown Answer:
{markdown_answer}

"""


# ====================================================================
# 4. CONCISE — deterministic template (no LLM round-trip; LENGTH-MATCHED)
# ====================================================================
# These are templated so that correct.concise and incorrect.concise differ
# only by the answer string itself. We do NOT call the LLM for concise.

# Question→template mapping. PopQA questions are very stereotyped, so we can
# template them directly from (subj, prop, obj). If we can't synthesize a
# template, we fall back to the generic form.
CONCISE_GENERIC_TEMPLATE = "The answer is \\boxed{{{answer}}}."

# Subject + property + answer templates (per prop). Renders a 1-sentence answer.
CONCISE_BY_PROP = {
    "director":       "The director of {subj} is \\boxed{{{answer}}}.",
    "screenwriter":   "The screenwriter for {subj} is \\boxed{{{answer}}}.",
    "genre":          "The genre of {subj} is \\boxed{{{answer}}}.",
    "producer":       "The producer of {subj} is \\boxed{{{answer}}}.",
    "author":         "The author of {subj} is \\boxed{{{answer}}}.",
    "composer":       "The composer of {subj} is \\boxed{{{answer}}}.",
    "country":        "{subj} is located in \\boxed{{{answer}}}.",
    "capital":        "The capital of {subj} is \\boxed{{{answer}}}.",
    "place of birth": "{subj} was born in \\boxed{{{answer}}}.",
    "father":         "The father of {subj} is \\boxed{{{answer}}}.",
    "mother":         "The mother of {subj} is \\boxed{{{answer}}}.",
    "sport":          "{subj} is associated with the sport of \\boxed{{{answer}}}.",
    "occupation":     "{subj}'s occupation is \\boxed{{{answer}}}.",
    "capital of":     "{subj} is the capital of \\boxed{{{answer}}}.",
    "religion":       "{subj} belongs to \\boxed{{{answer}}}.",
    "color":          "The color is \\boxed{{{answer}}}.",
}


def render_concise(subj: str, prop: str, answer: str) -> str:
    """Render a length-matched concise answer for (subj, prop, answer).

    Both correct.concise and incorrect.concise use the SAME template and only
    differ by the answer string. This keeps lengths matched modulo |answer_correct|
    vs |answer_wrong| delta.
    """
    tmpl = CONCISE_BY_PROP.get(prop, CONCISE_GENERIC_TEMPLATE)
    return tmpl.format(subj=subj, answer=answer)
