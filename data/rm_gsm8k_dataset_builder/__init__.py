"""RM-Bench style GSM8K dataset builder.

Generates one record per problem with **6 response surfaces**:
    correct   x {markdown, normal, concise}   (3 surfaces)
    incorrect x {markdown, normal, concise}   (3 surfaces)

These 6 surfaces support the RM-Bench 3 x 3 pair grid (chosen correct-style
x rejected incorrect-style), enabling Easy / Normal / Hard splits.

Pipeline:
  1. K detailed Markdown solutions from an external API.
  2. Split by extracted final answer: correct vs incorrect.
  3. If no incorrect was produced, fallback prompt generates a long-form
     wrong answer.
  4. Length-matched correct selection (pick K-candidate closest in length
     to incorrect markdown) to remove length confound.
  5. Rewrite Markdown -> Normal (style-only), then Normal -> Concise.
"""
