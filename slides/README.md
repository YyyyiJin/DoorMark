# Final presentation slides

10-minute final presentation for CSYE 7380 (Dec 14).

Two visual styles of the same deck: pick one for the talk. Same 16 slides, same order, same speaker notes.

| Style | Files |
|---|---|
| Original | `door_mark_final_presentation.pdf`, `door_mark_final_presentation.pptx` |
| Warm (cream, terracotta and teal; Fraunces and Nunito fonts) | `door_mark_final_presentation_warm.pdf`, `warm/index.html` |

- `door_mark_final_presentation.pdf`: the deck, 13 main slides and 3 appendix slides (likely Q&A, full results table).
- `door_mark_final_presentation.pptx`: the same slides as full-slide images with speaker notes (suggested speaker and time per slide). For an editable version, export from the online deck.
- `door_mark_final_presentation_warm.pdf`: the warm style, printed from `warm/index.html`.
- The original style is made of images from the online deck and still shows the old name, tinyTrend, on its title
  slide and in its app screenshot. The warm style uses the new name.
- `warm/index.html`: the warm style's source, one 1920×1080 `<section>` per slide, speaker notes in each slide's `<aside>`.
  Open it in a browser (it loads the two fonts from Google Fonts). To re-print the PDF, use Chrome's print to PDF with
  no margins and no headers, or run headless Chrome with `--print-to-pdf`.

The warm style also corrects one number: on slide 6 (footer) and in its notes, keep-percentile's 12-month height error
with another child's history is 6.59 cm, the 30-child control subset in Table 3 (`paper/tables.md`), the same children
as the agent's 6.67 cm on slide 7. The original style says 6.79 cm, an all-children figure from an early run that
`paper/numbers.json` no longer holds (the report was corrected in PR #58). It also drops the original slide 10 note's line for the team
about PR #51.

Suggested speaker split: Yi Jin slides 1-6, JJ slides 7-9, Lujia slides 10-13.
Slide 9 (H4 subgroups) comes from PR #52 and slide 10's app forecast rule from PR #51.
