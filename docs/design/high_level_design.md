# DoorMark High-Level Design

Nov 29, 2026 · JJ (Jie Li) · Draft for team review

> **Snapshot for team review, exported Nov 29, 2026.** The working copy is a shared Claude Doc that JJ edits; comment on the pull request or ask JJ for access. Other docs in this folder: [index](README.md).

## Purpose

**DoorMark is a growth-forecast assistant for parents whose AI behaviour is chosen and checked by its own evaluation.** Every number it shows can point to the evidence behind it.

It answers two questions at once:

- **For parents:** where is my child on the growth chart, and where are they likely to be in 6 and 12 months?
- **For the course:** can an AI agent with growth tools forecast a child's growth better than simple rules, and can it compute percentiles correctly?

The research answers the second question. Its findings then decide how the product answers the first. This document describes that whole system. The evaluation details live in the separate evaluation design doc.

## Users and what they get

The parent is the main user; the team and the course reviewers use the research view.

| User | What they do | What they get |
| --- | --- | --- |
| Parent | Adds a child, logs height and weight (form or chat) | Growth chart on WHO/CDC curves; one recommended 6- and 12-month forecast with an honest error range and a one-line reason |
| Parent | Asks a question in chat | A plain-language answer that uses the same growth tools as the forecast |
| Team / reviewer | Opens the research view and the Accuracy page | Every method side by side (keep\_z, AI tiers), with the measured error behind the recommendation |

**Today the forecast screen is a research console.** It asks the parent to tick "tier 0, 1, 2" and shows no uncertainty. The design moves the tier comparison behind a research-view toggle and gives the parent one evidence-backed forecast.

## System overview

**Three layers share one backend: research measures, the agent acts, the product shows.** The notebook and the app import the same agent and growth code, so what is measured is what parents get.

```mermaid
flowchart TB
  subgraph R["Research: measures what works"]
    A["Study A: forecasting<br/>AI tiers vs keep_z on test"]
    B["Study B: calculations<br/>exact percentiles, traps"]
    D["Dev task set<br/>gate for every change"]
  end
  subgraph G["Agent: one loop, one model"]
    T["Tool-tier agent<br/>tiers 0-3, frozen for Study A"]
    P["Percentile agent (new)<br/>picks z; code does the math"]
    L["Growth tools (LMS)<br/>one WHO/CDC engine"]
  end
  subgraph PR["Product: the parent's app"]
    F["Recommended forecast<br/>best method + error range"]
    C["Chart, log and chat"]
    V["Research view<br/>all methods + accuracy"]
  end
  R -- "picks the method and settings" --> G
  G -- "serves the recommended forecast" --> PR
  R -- "error ranges and guardrails" --> PR
  PR -. "every change re-tested: dev gate, then test" .-> R
```

Read top to bottom: research (Study A, Study B, the dev task set) picks the method and settings for the agent layer (frozen tool-tier agent, new percentile agent, growth tools), which serves the recommended forecast in the product layer (recommended forecast, chart and chat, research view). Findings flow down into the agent's settings and the parent's screen; test-set errors and Study B traps go straight to the product as error ranges and guardrails. The loop on the left sends every change back through the dev gate, then one test run, before it ships. The highlighted box is the new percentile agent.

## The loop: research decides, product follows

**No AI behaviour reaches a parent unless the evaluation picked it.** Each research output has one place where it changes the agent or the product:

| Research output | Decision it drives | Where it shows |
| --- | --- | --- |
| Study A: best method per age range (AI tier or keep\_z) | Which forecast the app recommends. Where no AI method beats keep\_z, keep\_z is the default. | The one forecast line the parent sees |
| Study A: the evaluated model and settings | The app runs exactly that configuration (the app's thinking switch reaches only Claude and Gemini; with Ollama qwen3 thinks by default, so each forecast must record what was actually used) | Agent config, logged on the Accuracy page |
| Study A: error spread on the test children, by age and horizon | The error range attached to each forecast, e.g. "most children land within 1.1 cm" | Under the forecast |
| Study A and B: how the agent fails (diagnosis) | A redesigned agent (see Agent design), tested before it can become the default | Research view first; default only if chosen on dev |
| Study B: calculation traps (units, ages past 240 months, mental math) | Guardrails: input checks and tool-only percentile math | Notices on edge cases |
| The dev task set | A validation gate: any change to prompt, model or tools must not raise invalid answers or error on dev | Gate script before merge |

**The test split is used once, for the configuration locked on dev.** Ideas come from the dev split (as the pilot did); the test split confirms them. Baseline results on the test split were computed in November and are disclosed as such; no AI choice is made from them.

## Agent design

**One agent, two designs: the frozen tool-tier agent that Study A measures, and a research-driven percentile agent that the pilot findings motivate.** Both use the same model, loop, growth tools and tasks, so they compare directly.

### Current: the tool-tier agent (frozen for Study A)

- Reads the child's sex and measurement history, and must answer through the strict `submit_forecast` tool with height and weight in cm and kg for each target age.
- Tiers 0-3 add tools step by step: none; z-score in and out (`compute_zscore`, `value_from_zscore`); reference curves; growth flags.
- The agent decides how many tool calls to make, so it can skip the tools and do the conversion in its head.

### New: the percentile agent (agent picks the percentile, code does the math)

- The agent answers with a **change in z-score from the child's current position, per target age and measure**, plus a 2-4 sentence explanation. It never writes cm or kg.
- Code converts each z to cm and kg with `growth_ref.value_from_zscore`, the one LMS implementation. No mental arithmetic is possible.
- The answer can be expressed as a **change from the child's current percentile** (0 = stay on the line, the keep\_z forecast). Any departure is an explicit, explained judgment.
- It keeps read-only tools to look at the history (`compute_zscore`, `get_reference_curve`).

**Why it matters for the research:** it takes the arithmetic out of the agent's job and makes every move off the percentile line explicit. It changes several things at once (prompt, the current z given in the prompt, fewer tools, a new output form), so a gain would show that this bundle helps, not which part of it does. Study B measures the arithmetic on its own, as a separate calculator audit.

**How it is tested:** added as one extra method on the same tasks. It is tuned only on dev, then run once on test beside the frozen tiers and keep\_z. Whether it becomes the app default is decided on dev before the test run; the test run only measures the locked choice and never picks it.

**A cheaper alternative, the recipe prompt:** keep the tier-2 tools and output, but give the model explicit steps (current z, then target z with a reason, then convert every value with the tool). Today's prompt names no method: it only says children "usually track along their own centile line" and "never guess a number a tool can compute", which the pilot shows the model ignores. Testing both on dev tells us whether instructions are enough or the structure has to change.

## Evidence so far: the dev pilot

**On the dev pilot no AI tier beats keep\_z, and its losses are concentrated in large moves off the child's percentile line (an association, not a proven cause).** Setup: qwen3:8b on Ollama with thinking on, dev split, 10 children, 77 tasks, 1 rep, run on two Macs with the same model build.

| Method | Height error (cm) | Weight error (kg) | Tool calls per forecast | Valid answers |
| --- | --- | --- | --- | --- |
| keep\_z (stay on percentile) | 1.22 | 1.28 | - | - |
| z\_trend | 1.12 | 1.23 | - | - |
| Tier 0, no tools | 1.86 | 1.37 | 0 | 77/77 |
| Tier 1 | 2.29 | 1.95 | 2.8 | 77/77 |
| Tier 2 | 1.77 | 1.63 | 2.5 | 77/77 |
| Tier 3 | 2.17 | 1.68 | 1.6 | 77/77 |

Mean absolute error over 250 target values; a ridge regression on recent z-scores (ridge\_z, fitted on dev children, leave-one-child-out) scores 1.27 cm and 1.09 kg, the best weight error of any method. Height, tier minus keep\_z with a 95% child-bootstrap range: tier 0 +0.64 cm \[+0.29, +0.99\], tier 1 +1.07 \[+0.38, +1.93\], tier 2 +0.55 \[-0.02, +1.01\], tier 3 +0.95 \[+0.33, +1.62\] (from evaluation/scripts/screen\_report.py --runs ollama\_qwen3\_pilot --tasks pilot, 1,000 child resamples, seed 0).

What the design takes from it:

- **Thinking on is required.** With it off, the earlier trial had 2 of 5 tier-2 answers fail; with it on, every answer was valid.
- **The losses go with big moves, not with skipped tool calls.** When the agent stays within 0.1 SD of the child's current percentile it ties keep\_z. The values where it moves more than 0.6 SD (12-19% per tier) have 3.5-5.6 error against 1.5-1.9 for keep\_z on the same values. Forecasts that converted every value with the tool were not more accurate.
- **Extra tools add no information keep\_z lacks.** The reference curves describe the same percentile lines keep\_z already follows exactly; they give the model more to reason about, not better evidence.
- **keep\_z is a strong incumbent.** Children mostly stay on their percentile, so the product must be ready to recommend keep\_z, and an improved agent must make fewer, better-justified moves off the line.

Caveat: 10 children, one rep, one 8B model. Conclusions will apply to qwen3:8b on the test children; claims about other models need runs on them (qwen3:32b is an optional side check).

## Scope

**Proposed: research is the core of the final submission; product changes are small and only those the findings drive.** The app already exists, so it changes defaults and display, not features.

| Area | In scope | Optional if time allows | Out of scope (future work) |
| --- | --- | --- | --- |
| Research | Study A on test, tiers 0-3; Study B calculator audit; percentile agent on dev then test | A second, larger model on a small slice; agent controls beyond the best tier | More data sets, more reps |
| Agent | App runs the evaluated model and settings; percentile agent built as a new method | Validation-gate script on the dev set | Fine-tuning, retrieval |
| Product | One recommended forecast; error range from test errors; tiers moved to a research view | Study B guardrail notices (units, unusual values) | New features, public deployment, password reset, HTTPS |

This scope is a proposal for the team to confirm; see Open design questions.

## How the documents fit together

Design comes first and plans come last; each document owns one layer.

| Document | Covers | Status |
| --- | --- | --- |
| High-level design (this doc) | Product, layers, the loop, agent designs, scope | Draft |
| [Evaluation design](evaluation_design.md) | Study A spec, Study B design, controls, run configuration | Draft |
| Product and agent design | Recommended forecast, error range, agent settings, guardrails, validation gate | Draft, Nov 29 |
| `docs/system_design.md` (repo) | Existing app architecture, accounts, providers | Exists |
| [Team plan](team_plan.md) | Owners and dates, derived from the designs | Revised Nov 29 |

## Open design questions

- [ ] Is the proposed scope right: research plus three small product changes, guardrails optional?
- [ ] Does the percentile agent join the final study, or stay a dev-only follow-up?
- [ ] If no AI method passes on dev, does the app recommend keep\_z and use the AI only for the explanation and chat?
- [ ] Model for the final run: qwen3:8b (free, local) only, or also a larger hosted model on a small slice?
- [ ] Reps: 1 instead of the report's 3, given about 2 minutes per forecast?
- [ ] Error range: which spread to show (e.g. the middle 80% of test errors per age band and horizon)?

* [ ] Try the recipe prompt on dev beside the percentile agent, and carry at most one of them to the test run?
