# When Style Overrides Correctness — project page

Project page for *When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models* (AAAI 2027).
Built from the personal Academic Project Page template. Preview by opening `index.html`, or run `python3 -m http.server`.

## Where things are
| What | File |
|---|---|
| Text, links, figures, BibTeX | `index.html` (remaining TODOs marked `EDIT:`) |
| Numbers behind the interactive teaser, charts, and tables | `static/js/project-data.js` (each block names its source table) |
| Page-specific styles (claim lines, Best-of-64 table, diagram colours) | `static/css/paper.css` |
| Figures 2, 3, 8 (cropped from the camera-ready PDF at 300 dpi) | `static/images/fig*.png` |

Shared template files (`index.css`, `components.css`, `index.js`, `components.js`) are unmodified copies from the
template. Port any improvement back to the template rather than editing them here.

## Data provenance
All numbers were checked against the camera-ready PDF on 2026-12-09: Tables 1, 2, 3, 7, 8, 9 and 13. Figures 2, 3
and 8 are embedded as images because their underlying values are not printed in the paper. If a table changes in a
later version, update `project-data.js` and the Best-of-64 table in `index.html`.

## Before publishing
- [x] Code link (`https://github.com/changhee16/when-style-overrides-correctness`)
- [x] arXiv link (`https://arxiv.org/abs/2612.16238`)
- [ ] Paper link (`href="#"` in the hero) — point at the official AAAI proceedings entry once accepted/published
- [x] Page URL in `<head>` (canonical, og:url, og:image, twitter:image, JSON-LD) — matches the final repo name
- [x] `static/images/social_preview.png` (1200×630; generated from the title/authors/venue + Figure 1)
- [x] Changhee Cho's homepage link; optional: the other three authors' homepage links
- [ ] Official AAAI BibTeX entry (volume / number / pages) — wait for publication
