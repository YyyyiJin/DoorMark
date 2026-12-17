# DoorMark Team Plan

Nov 29, 2026 · JJ (Jie Li) · Revised after the dev pilot and the strategy screen

> **Snapshot for team review, exported Nov 29, 2026.** The working copy is a shared Claude Doc that JJ edits; comment on the pull request or ask JJ for access. Other docs in this folder: [index](README.md).

## Summary

**This week the Study A test run and Study B run in parallel; next week is the report and the talk.** The study keeps Yi Jin's forecasting benchmark (Study A), adds a calculator audit (Study B) and a research-driven agent strategy, and feeds the results into the app's defaults.

- **Done:** dev pilot (Nov 29). Every tool tier loses to keep\_z; its losses are concentrated in large moves off the child's percentile line (an association, not a proven cause).
- **In progress:** strategy screen. Round 1 done; round 2 partial: `pct` made no big moves on the answers it gave but shows no demonstrated improvement over keep\_z, and 4 of its 24 forecasts were malformed; self-consistency and qwen3:32b runs pending. A ridge regression (`ridge_z`) is the best method on weight so far.
- **Not started:** the Study A test run (the main result), Study B, the app changes, the README fixes.
- **Needed first:** the team agrees the model, reps, scope and owners (Open decisions). Deadline Dec 11, 5 pm PT.

## Design documents and status

**The design lives in three docs; this plan only says who does what, when.**

| Item | What it is | Status |
| --- | --- | --- |
| [High-Level Design](high_level_design.md) | Product, layers, research-to-product loop, agent designs, pilot evidence | Draft for review |
| [Evaluation Design](evaluation_design.md) | Study A spec, Study B design, strategy extensions, run setup | Draft for review |
| [Product and Agent Design](product_and_agent_design.md) | Recommended forecast, error range, agent settings, guardrails, validation gate | Draft for review |
| Branch `feat/forecast-strategies` | Strategies, `ridge_z`, task sets, run, merge and report scripts; 39 tests pass | Merged into main (PR #16, Nov 29), not reviewed |
| Dev pilot results | qwen3:8b, 10 dev children, tiers 0-3, 308 forecasts | Done |
| Strategy screen | 8 then 24 dev tasks; `pct` kept, others dropped; sc3 and qwen3:32b checks on the M1 Max | Round 1 done; round 2 partial (sc3 and 32B pending) |
| `paper/report.md` | Agent numbers filled from the test run by `evaluation/scripts/fill_numbers.py` (Dec 2); the judgment sentences and the shuffled control remain | Numbers in; conclusions to write |

## Course requirements

*Status updated Dec 9, 2026; the rest of this plan is the Nov 29 snapshot.*

| Requirement (from the course document) | Status | Where we stand |
| --- | --- | --- |
| One-sentence question with a comparison | Done | H1 and H2 in `paper/report.md` |
| A control or baseline that could fail | Done | Negative, noise and positive controls; 3 baselines |
| Results with uncertainty, limitations stated | Done | 95% child-bootstrap CIs on every row; conclusions and limitations in `paper/report.pdf` |
| Fixed seeds, pinned dependencies | Done | Seeds 0/1/2, `requirements.txt` pinned |
| README: division of work | Done | README "Division of work" and `paper/project_report.pdf` |
| README: AI-tool disclosure | Done | README "Use of AI tools" |
| One script or notebook per figure | Done | Figures 1-4 `evaluation/scripts/paper_results.py`, Figure 5 `evaluation/scripts/calc_report.py`, Figure 6 `evaluation/analysis/subgroups/` (`paper/README.md`) |
| Commit history across the term | Done | Nov 10-Dec 9, 63+ merged pull requests from all three members |
| No data files committed, retrieval script instead | Done | `backend/data_prep.py` downloads and checksums both files; neither is committed |
| Report: 3 pages, 2-4 figures | Done | `paper/report.pdf` (3 pages of main text) and the two-page `paper/project_report.pdf` |
| Presentation, every member presents | Ready | Slides in `slides/`; each member presents their own component |

## Workstreams

**Seven workstreams; the test run is the long pole, so it starts as soon as the run spec is approved and a host is free; it does not wait for the screen.**

| # | Workstream | Tasks | Depends on |
| --- | --- | --- | --- |
| 1 | Strategy screen (finish) | Read the M1 Max round 2 (sc3, qwen3:32b); `pct` with retry on dev; pick at most one strategy for test | - |
| 2 | Study A test run | Tiers 0-3 + baselines + `ridge_z` on 102 test children (3,164 forecasts), split by child across the Mac mini and M1 Max; then the chosen strategy once (791); crossing subset with tiers 0 and 2 (200); controls on a fixed 30-child subset with tier 2 if time allows (about 465). Follows the run spec in the Evaluation Design | Run spec approved (Evaluation Design); a free host. Not held up by workstream 1 |
| 3 | Study B | Build the items, the percentile agent and the scoring (Evaluation Design); run it (short); failure taxonomy figure | Scoring rules settled on dev; if not built by Dec 2, switch to the minimum audit |
| 4 | App changes | Product and Agent Design items 1-5: thinking on, `ridge_z` in the app, recommendation config, range band, research-view toggle, template explanation | Ranges need workstream 2 |
| 5 | Repo and reproducibility | Review the merged strategies PR (#16); README division of work and AI disclosure; data-file retrieval script; `paper_results.py` support for controls on a subset; a merge step and a dry run of the report pipeline on dev results before the test run; optional validation gate | - |
| 6 | Report and figures | Fill the 38 \[\[TBD\]\] markers; H1/H2 conclusions on the fixed primary endpoints; strategy and Study B sections; 2-4 figures chosen by Dec 4, and confirm whether figures and tables count toward the 3 pages (the current page check in build\_paper.py leaves them out) | 2, 3 |
| 7 | Slides and rehearsal | Each member presents their own component; two rehearsals | 6 |

**Compute budget** (measured rates with qwen3:8b: M1 Max about 37 forecasts an hour with 2 parallel slots, Mac mini about 24; the M1 Max takes shards 1-3 of 5 and the mini shards 4-5, so both finish at about the same time):

| Run | Forecasts | Both Macs | Priority |
| --- | --- | --- | --- |
| Study A test, tiers 0-3, 1 rep | 3,164 | about 53 h | Must |
| Crossing subset, tiers 0 and 2 | 200 | about 3.5 h | Must |
| Study B, tiers 0-1 (about 300 items) | about 600 | about 10 h (a guess; timed on a 20-item dev slice first) | Must |
| Chosen strategy on test | 791 | about 13 h | Should |
| Controls (noise, shuffled), 30 children, tier 2 | about 465 | about 8 h | Could |
| Dev re-checks (`pct` with retry, remaining dev children, one rerun of tier 2) | about 250 | about 4 h | Should |
| Reruns after crashes or bad runs | - | keep about 10% spare | - |

Must-have runs total about 66 hours on both Macs, all runs about 92 hours. Starting on Nov 30, the must-haves end around Dec 3 and everything else by Dec 4 evening. Cut-off: anything not started by Dec 4 noon is dropped. Adult-height agent rows are not budgeted and are dropped unless time is left. The commands for every run are in the Evaluation Design ("Entry points"); the merge-to-report path was dry-run on dev results on Nov 29.

## Division of work (proposed)

**Proposed owners, one component each, as the course asks; every owner presents their own part.** Owners are proposals until the team agrees (Open decisions).

| Component | Owner | Deliverables | Presents |
| --- | --- | --- | --- |
| **Study A analysis and report** | Yi Jin | Test-run analysis; fill all `[[TBD]]`; H1/H2 conclusions; Study A figures (2-3 of the report's 2-4 in total); final 3-page PDF | Question, method, Study A results |
| **Product and engineering** | Lujia | App changes 1-5 from the Product and Agent Design; README (reproduce steps, division of work, AI disclosure); data-file retrieval script; controls support in `paper_results.py`; PR reviews | The app, how the findings set its defaults, reproducibility |
| **Strategies, Study B and compute** | JJ | Strategy screen and the final strategy; all agent runs on the two Macs; Study B build, run and failure taxonomy; strategy and Study B report sections | What helped the agent, Study B |
| **Shared** | All | Slides, two rehearsals, reviewing each other's PRs | - |

**Load check:** JJ owns every run and Study B, the two longest pieces. Proposed backup: Lujia can restart runs on the Mac mini from the run kit; if Study B is not built by Dec 2, it shrinks to the minimum audit in the risk table.

**Working rules:** one branch and PR per task; someone else reviews before merge (no self-merges from now on); every run saved under its own `evaluation/results/<run>/` name; no changes to Study A's fixed design without agreement here.

## Timeline

```mermaid
gantt
  title Proposed plan, Nov 29 to Dec 11, 2026
  dateFormat YYYY-MM-DD
  axisFormat %b %d
  section JJ
  Strategy screen               :2026-11-29, 2026-11-30
  Study A test run              :2026-11-30, 2026-12-03
  Strategy and controls on test :2026-12-03, 2026-12-04
  Study B build                 :2026-11-30, 2026-12-02
  Study B run                   :2026-12-03, 2026-12-04
  section Lujia
  App changes                   :2026-12-01, 2026-12-05
  README and data fix           :2026-12-01, 2026-12-04
  section Yi Jin
  Report and figures            :2026-12-04, 2026-12-09
  section All
  Decisions agreed              :milestone, 2026-12-01, 0d
  Slides and rehearsal          :2026-12-07, 2026-12-10
  Deadline 5 pm PT              :milestone, 2026-12-11, 0d
```

Dates are proposals. The test run can start on Nov 30 if the team agrees qwen3:8b and 1 rep by message; otherwise it starts after the Dec 1 decisions and everything shifts by a day. Everything after Dec 4 depends on those runs finishing.

Timeline as text: strategy screen Nov 29-30 (JJ); decisions agreed Dec 1; Study A test run Nov 30-Dec 3, then strategy and controls on test Dec 3-4 (JJ); Study B build Nov 30-Dec 2 and run Dec 3-4 (JJ); app changes Dec 1-5 and README, data fix and PR Dec 1-4 (Lujia); report and figures Dec 4-9 (Yi Jin); slides and rehearsal Dec 7-10 (all); deadline Dec 11, 5 pm PT.

## Open decisions

The run spec (in the Evaluation Design, "Final test-run spec"), the model and the reps block the test run, so they need answers first: by message on Nov 30 if possible, Dec 1 at the latest.

- [ ] **Model:** qwen3:8b on Ollama, thinking on, for every scored run (100% valid answers in the pilot, free). A larger model (qwen3:32b) only as a side check. Agree?
- [ ] **Reps:** 1 rep instead of the report's 3, stated as a limitation; confidence intervals come from resampling children. Agree?
- [ ] **Strategy extension:** add `pct` (or `pct` with retry) as one extra method on test, only if it passes on the remaining dev children first, and `ridge_z` as an extra baseline. Agree?
- [ ] **Product scope:** Product and Agent Design items 1-5 (recommended forecast, range, research view, thinking on, template explanation) are must-haves; guardrails and the gate are optional. Agree?
- [ ] **Controls:** noise and shuffled-history controls on a fixed 30-child test subset with tier 2 (named now, not chosen on test); crossing subset with tiers 0 and 2; adult-height agent rows only if time remains.
- [ ] **Study B in the report:** a short section and one figure, within the 3-page limit.
- [ ] **Committed data files:** remove `berkeley.csv` and `lms_tables.json` and fetch them with `data_prep.py`, as the rules ask (recommended: data\_prep.py already rebuilds both; pin the source URL to a fixed commit, add a checksum, and check that a clean checkout reproduces the baseline numbers), or keep them and justify it in the README?
- [ ] **Instructor check:** one note to Ram that the project moved from the original exact-calculation proposal to a forecasting benchmark, with Study B kept. Who sends it?
- [ ] **Owners:** confirm or change the Division of work table.

## Risks

**The biggest risk is the schedule: the main test run has not started and needs about 2-2.5 days on both Macs.**

| Risk | Likelihood | Impact | Fallback |
| --- | --- | --- | --- |
| Test run slower than estimated | Medium | Squeezes the report week | Drop controls first, then the strategy on test; tiers 0-3 and baselines are the minimum |
| A Mac crashes or sleeps mid-run | Medium | Lost hours | Runs resume where they stopped; split by child, so one machine's loss is partial |
| The AI loses to keep\_z on test too | High | Negative headline | A valid result for the course; the story becomes what failed (big moves) and what fixed it (`pct`), and the app recommends keep\_z or `ridge_z` |
| Team not aligned by Dec 1 | Medium | Duplicate or idle work | Share the three design docs and this plan now; decide in one meeting |
| Study B slips | Medium | JJ's component is thin | Minimum Study B: 100 test items (60 clean; 40 trap: imperial, boundary, out\_of\_range), tiers 0-1, about 200 answers, run on the Mac mini by Dec 4, one figure |
| 3-page limit | High | Content cut | Strategies and Study B get one paragraph and one figure each; details stay in the repo |
| Committed data files break the rules | Low | Marks lost | Retrieval script with `data_prep.py` |

## Appendix: where things live

| Path | What it is |
| --- | --- |
| `backend/growth/growth_ref.py` | The only LMS z-score code; Study B's answer key |
| `backend/growth/baselines.py` | keep\_z, keep\_z\_mean3, z\_trend |
| `backend/agents/agent.py`, `tools.py` | Forecast agent, prompt, tool tiers 0-3 |
| `backend/agents/providers/` | Shared tool loop; Claude, Gemini and Ollama backends |
| `backend/evaluation/` | Task builder, resumable runner, metrics with bootstrap CIs |
| `evaluation/evaluation.ipynb` | Study A runs; generated by `evaluation/scripts/make_notebook.py` |
| `evaluation/scripts/paper_results.py`, `build_paper.py` | Tables, Figures 1-4, report PDF |
| `paper/report.md` | Report draft; agent numbers marked `[[TBD]]` |
| `evaluation/results/` | One folder per run, plus `latest_summary.json` for the app |
| `docs/DEVELOPMENT.md`, `docs/system_design.md` | Developer guide and architecture |
| backend/agents/strategies.py, backend/evaluation/task\_sets.py, stat\_baseline.py, evaluation/scripts/run\_strategies.py, screen\_report.py | Strategies, ridge\_z baseline, task sets, screen runs and report (merged in PR #16) |

Repo: [YyyyiJin/DoorMark](https://github.com/YyyyiJin/DoorMark) (public).
