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
- [ ] Paper / arXiv / Code links (`href="#"` in the hero)
- [ ] Page URL in `<head>` (canonical, og:url, og:image, twitter:image, JSON-LD)
- [ ] `static/images/social_preview.png` (1200×630; still the template placeholder)
- [ ] Homepage link in the nav; optional author homepage links
- [ ] Official AAAI BibTeX entry (volume / number / pages)
