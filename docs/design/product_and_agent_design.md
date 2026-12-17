# DoorMark Product and Agent Design

Nov 29, 2026 · JJ (Jie Li) · Draft for team review

> **Snapshot for team review, exported Nov 29, 2026.** The working copy is a shared Claude Doc that JJ edits; comment on the pull request or ask JJ for access. Other docs in this folder: [index](README.md).

## Summary

**The app stops asking parents to pick an AI tier and shows one recommended forecast with an honest error range; the evaluation decides which method that is, through one config file.** No new features: the changes are to the default, the display and the agent settings.

- **One doc, not two.** The product agent is not designed separately: it is whichever method and settings the evaluation selects, so the agent settings and the screen that shows them change together. The research agents (tiers and strategies) are specified in the [Evaluation Design](evaluation_design.md); the system and the loop in the [High-Level Design](high_level_design.md).
- **What the evidence says so far** (dev only): no tool tier beats keep\_z; the `pct` strategy made no big moves on the answers it gave but shows no demonstrated improvement over keep\_z, and 4 of its 24 screen forecasts were malformed; a small ridge regression (`ridge_z`) is best on weight. The design therefore works whether the final recommendation is an AI method or not.
- **Where the AI still earns its place:** the plain-language explanation and the chat, both of which use the same growth tools.

## The parent's forecast screen: before and after

**The parent sees one line, a range and a reason; the method comparison moves behind a research-view toggle.**

| Element | Today | After |
| --- | --- | --- |
| Default forecast | keep\_z line, instantly | The **recommended method** for the child's age (from the config), instantly when it is not an AI method |
| AI forecasts | Dropdown of tiers 0, 1, 2; each adds a dashed line | Moved to a **Research view** toggle, with tiers and strategies; the default screen has no tier menu |
| Uncertainty | None | **Shaded band** on the chart and a card line: "likely 108.4-111.2 cm at 5 y 6 m" |
| Explanation | Only when an AI line is ticked | One or two sentences under the card, e.g. "She has stayed near her 60th percentile, which most children do" |
| Evidence | Accuracy page (evaluation summary) | Same page, plus a "How accurate is this?" link from the card, and the model and settings used |
| Failure | Falls back to keep\_z with a notice | Unchanged |

The chat panel is unchanged for now: its future answers still use keep\_z, so they can differ from the card. Making the chat quote the card's forecast and range needs a shared forecast response (scope item 9); until that ships, the design does not promise that the two agree.

## The recommendation config

**One JSON file is the only link between the evaluation and the app:** a new script writes it from the results, and the app reads it at start-up. Changing the recommendation means re-running the script, never editing app code.

```json
{
  "source_run": "qwen3-8b_final",
  "model": "qwen3:8b", "thinking": true, "commit": "<short hash>",
  "selected_on": "dev", "ranges_from": "test",
  "bands": [
    {"ages_months": [0, 24],    "method": "keep_z",
     "range": {"height": {"6": [-1.6, 1.4], "12": [-2.3, 2.0]}, "weight": {"6": [-0.5, 0.6], "12": [-0.8, 0.9]}}},
    {"ages_months": [24, 108],  "method": "ridge_z", "range": {"...": "..."}},
    {"ages_months": [108, 156], "method": "keep_z",  "range": {"...": "..."}},
    {"ages_months": [156, 240], "method": "keep_z",  "range": {"...": "..."}}
  ]
}
```

The numbers and the per-band methods above are placeholders, not results; for Dec 11 every band uses the one chosen method and bands only group the ranges.

- **Bands** follow the evaluation's cutoff ages: under 2 years (0.75, 1.25), 2-9 (4, 7), 9-13 (10, 12), 13 and over (14, 16).
- **Method per band** is chosen on **dev** results only, by a rule frozen before the test run: eligible methods are keep\_z, ridge\_z and at most one strategy that passed the screen; the decision uses dev height error with keep\_z filled in for failed forecasts; the lowest wins, a difference under 0.05 cm counts as a tie, and on a tie the simpler method wins (keep\_z, then ridge\_z, then an AI method). Weight uses the same method. One method for all ages for Dec 11; per-band methods are future work. **Changed Dec 3, after the test results:** the same rule is applied within each band (`select_by_band`, `--one-method` restores the frozen rule). On dev it picks keep\_z under 9 y (0-2 y: 2.16 vs 2.15 cm, a tie; 2-9 y: 0.75 vs 0.85) and ridge\_z from 9 y (9-13 y: 0.83 vs 0.75; 13+ y: 0.72 vs 0.67); on test ridge\_z is also ahead from 9 y (0.79 vs 0.87 and 0.71 vs 0.77 cm) and behind at 2-9 y (0.91 vs 0.70). The chosen policy and its dev numbers are saved (selection.json) before the test run starts.
- **Ranges** come from the **test** run of the chosen method (next section), so the published accuracy and the range a parent sees are the same numbers.
- **New code:** `evaluation/scripts/make_recommendation.py` (writes the file), a loader in `backend/web/api.py` (falls back to keep\_z with no range when the file is missing), and `ridge_z` exposed as a forecast method in the app, using the dev-fitted coefficients and feature version stored in the config; the app's ridge\_z predictions are checked against the evaluation rows on dev tasks before any range is shown.

## Error range

**The range is the middle 80% of the recommended method's real errors on the 102 test children, for that age band, horizon and measure.** It is measured, not modelled, so it inherits the study's honesty and its limits.

1. For every test value, signed error = true value minus forecast (cm or kg), so a method that tends to forecast short has positive errors.
2. Group by age band, horizon (6 or 12 months) and measure.
3. Take the 10th and 90th percentiles of the signed errors: the range is forecast + \[p10, p90\].
4. Shown as "likely 108.4-111.2 cm" on the card and as a shaded band on the chart.

| Choice | Decision | Why |
| --- | --- | --- |
| Coverage | 80% (p10-p90) | A 95% range from about 100 values per group is unstable; 80% is readable and stable |
| Signed, not absolute | Yes | Keeps any bias: if a method tends to forecast short, the band shifts up |
| Minimum group size | 30 values from at least 10 children within the same method, horizon, measure and reference (WHO under 24 months, CDC after); otherwise no band, never merged across those | Fewer values give a jumpy range |
| Wording | "likely", plus "the middle 80% of errors in comparable study forecasts (N forecasts from M children)" behind an info icon | A parent should not read it as a guarantee |

**Where a band is shown.** Only where the study has evidence: a 6- or 12-month horizon, a target that does not cross the 24-month WHO-to-CDC switch, a child history like the study's (a visit within about a month of today, and an age within 1 year of one of the study's cutoff ages), and at least 30 values from at least 10 children in the group. Otherwise the card shows the forecast with no band and says why. Check the sign with a deliberately biased example in the unit tests: a method that always forecasts 1 cm short must get a band shifted up by 1 cm.

**Limit to state in the app and the report:** the Berkeley children were born around 1928-29 in one city, so the range describes observed errors in that group; it is not a validated coverage guarantee for children today.

## Agent configurations

**Every agent that produces a number the parent sees must run exactly as it was evaluated; agents that only write text may be tuned for speed.**

| Agent | Role | Where it runs | Settings |
| --- | --- | --- | --- |
| Tool tiers 0-3 | Study A ablation | Notebook; app research view | Frozen prompt and tools; thinking on |
| Strategies (`pct`, others) | Research-driven fixes | Screen and test runs; app research view; app default only if the config selects one | As evaluated; thinking on |
| Explainer | One or two sentences under the card | App | Default: a fixed template from the z-scores (instant, no model). Optional AI wording; it may not change any number |
| Chat | Answers questions, logs data | App | Unchanged for Dec 11; later, a `get_recommended_forecast` tool (optional, scope item 9) so it can quote the card instead of forecasting itself |

**Model and thinking.** The evaluated setup is qwen3:8b on Ollama with thinking on. The thinking switch (`make_agent(thinking=...)`, not an environment variable) only reaches Claude and Gemini: with Ollama it is ignored and qwen3 thinks by default, so the planned local setup already matches the evaluation. What is missing is proof: each app forecast should record the provider, model, model digest and thinking setting it actually used, and the card should attach a range only to the method that produced the forecast (never to a fallback). If the served model, digest or thinking setting differs from the config, the card shows the forecast without a range and the mismatch is logged. A switch to another model (Claude, Gemini, MiniMax) needs its own evaluation run before the app uses it.

**Retry once on a malformed answer (strategies only).** In round 2, 4 of 24 `pct` answers left out one of two target ages. The agent will get the validation error back once and may resubmit. This changes the method, so it is screened again on dev as `pct` with retry; the frozen tiers do not get it.
`pct_forced` goes one step further: instead of an invalid run (no submit, a malformed answer, the turn limit) it asks once
more with the answer's JSON schema enforced by Ollama, every target age a required key. It also has to pass the dev
screen before it is used.

**Latency.** A local AI forecast takes 1.5-3 minutes. A non-AI recommendation (keep\_z, ridge\_z) shows instantly; AI methods in the research view keep today's "working..." progress line. If an AI method becomes the default, the card shows keep\_z first and swaps in the AI line when it arrives.

## Guardrails from Study B

**Study B's trap categories become checks in code, so the app never depends on the model getting a calculation right.** On the 301 test items the model without tools gave a wrong answer with no warning 38.9% of the time and 2.0% with the calculator (H3 −36.9 points, 95% CI −42.8 to −30.8); its silent failures were spread over clean items (39%), unit traps (48%), the 24-month boundary (58%) and extreme values (48%), so every trap below matters. The app already rejects ages over 240 months, heights outside 30-230 cm and weights outside 0.5-250 kg.

| Trap (Study B) | Guardrail | Where | Priority |
| --- | --- | --- | --- |
| Percentile math done in the head | Every percentile and z-score shown to a parent comes from `growth_ref.py`, on the card; in chat only once chat numbers come from tools (scope item 9) | Forecast card, chat | Must |
| Mixed units (inches, pounds, "3 ft 2 in") | Chat's add-measurement tool takes a value and a unit; code converts, the model never does | Chat | Should |
| Implausible jump since the last visit (often a typo or wrong unit) | `check_growth_flags` with the previous visit runs on entry; the app asks "is this right?" before saving | Measurement form and chat | Should |
| Child far outside the reference (below 0.1th or above 99.9th percentile) | No forecast range shown; a note suggests talking to a doctor | Forecast card | Should |
| Ages past the reference (over 20 years) | Already rejected; keep the clear message | Form, forecast | Done |
| Percentile stated wrongly in the agent's explanation (22% of tier 2 explanations on the dev pilot) | `agents/output_checks.py` checks every percentile claim against `growth_ref.py`; the card marks unsupported ones and says the numbers are checked separately | Research view | Done |
| Agent moves the child far off their line (about 3x too far on the dev pilot) | Moves beyond 0.5 SD from keep\_z are pulled back to 0.5 SD and the card says so; app only, the study's tiers stay uncapped. On dev this cut tier 2's height error from 1.77 to 1.65 cm (keep\_z 1.22) | Research view | Done |

## Validation gate

**Before a change to a prompt, model, tool or strategy is merged, the changed method runs on the 24-task dev screen and must not be worse than the method it replaces.** It reuses `evaluation/scripts/run_strategies.py` and `evaluation/scripts/screen_report.py`; the gate is a thin wrapper around them.

```bash
python evaluation/scripts/gate.py --method pct --baseline evaluation/results/gate/baseline.json   # about 40 min on one Mac
```

| Check | Fails when |
| --- | --- |
| Valid answers | more than 1 of 24 forecasts invalid |
| Big moves | more than 10% of values move more than 0.5 z off the keep\_z forecast |
| Error | height or weight error is worse than the stored baseline by more than 0.2 (cm or kg) |
| Speed | median time per forecast more than twice the baseline |

**Denominators.** Validity is counted per forecast (task) and reported per value too; error and big moves use paired valid values; latency is the median from the agent logs. A gate run must cover all 24 tasks before it is scored, and it also reports the all-task error with the app's keep\_z fallback filled in for failed forecasts, which is what a parent would see; that all-task error must also not be worse than the baseline's by more than 0.2 cm or kg, or the gate fails.

- The baseline file is written once from the accepted method's screen results and committed (numbers only, no data).
- It uses dev tasks only, so passing the gate never touches the test set.
- Non-AI methods (keep\_z, ridge\_z) pass in seconds; the gate matters for AI methods.
- The PR description pastes the gate's table, so a reviewer sees the evidence.

## Scope for Dec 11 and order of work

**Must-haves are small and wait only on the test results; everything else is optional.** Dates and owners are in the Team Plan.

| # | Work | Scope | Depends on | Size |
| --- | --- | --- | --- | --- |
| 1 | Each app forecast records provider, model, digest and thinking setting; thinking on for Claude and Gemini forecasts | Must | - | Hours |
| 2 | `ridge_z` available as an app forecast method | Must | - | Hours |
| 3 | `make_recommendation.py` and the app's config loader | Must | Test run (for ranges) | 1 day |
| 4 | Recommended line, range band and card line; tiers behind a research-view toggle | Must | 3 | 1 day |
| 5 | Template explanation under the card | Must | 3 | Hours |
| 6 | `pct` with retry, screened on dev | Should | - | Hours + 40 min run |
| 7 | Validation gate script | Should | 6 | Half a day |
| 8 | Guardrails: unit-aware chat tool, jump check, out-of-range note | Should | Study B results for priority | 1 day |
| 9 | AI-worded explanation, chat `get_recommended_forecast` tool | Could | 3 | Half a day |

**Built Nov 30 (items 1-5):** forecasts return their provider, model, model ID and thinking setting, and app forecasts run with thinking on; `ridge_z` is an app method; `evaluation/scripts/make_recommendation.py` writes `evaluation/results/recommendation.json` and `evaluation/results/selection.json`; the app shows the recommended line, its range band, the card's "likely" line and a template explanation, with the other methods behind a Research view toggle. The frozen rule picked **keep\_z**: on dev, `ridge_z` was 0.03 cm lower in height error (1.027 vs 1.056 cm), inside the 0.05 cm tie margin, so the simpler method wins. The range is attached to a forecast six or twelve months after the last visit; the "visit within about a month of today" condition was dropped, because the card already dates each forecast from the last visit. With an AI method selected, the app compares the running model and ID with the config before it shows a range (strategies are not served by the app yet).

**Changed Dec 4: the app forecasts only with validated methods.** No AI tier or strategy beat keep\_z on the held-out test children, and no subgroup was found where one did, so the Research view toggle and the AI forecast path were removed from the app: `POST /api/children/{id}/forecast` accepts only the recommended method, `servable_method` returns only keep\_z or ridge\_z, and the chat and MCP server return the same forecast. The age bands stay (keep\_z under 9 y, ridge\_z from 9 y). A swing rule was added on top, from the test subgroup analysis (post hoc, reported as exploratory): for 10-18 year olds whose height percentile moved 10+ points in the last 12 months, height uses z\_trend (29 test children, 12-month height MAE 1.14 cm vs keep\_z 1.72 and ridge\_z 1.62; on the 11 dev children it covers 0.70 vs 1.34 and 1.34), with its own range from those test errors. Weight keeps the band's method. The agents remain in the research code and on the Accuracy page.

Items 1, 2, 6 and 7 can start now. Items 3-5 can be built and tested with placeholder ranges while the test run is going, then switched to real ranges.

**Out of scope:** new app features, public deployment (HTTPS, password reset), fine-tuning, more data sets.

## Open questions

- [ ] Per-band method choice, or one method for all ages? Per band fits the data better but is one more choice made on 34 dev children.
- [ ] If `ridge_z` is the best method, is the product story "a statistical model, explained by AI" acceptable to the team and the course?
- [ ] 80% range (p10-p90) or a wider one? And may the app show it for infants, where groups are smallest?
- [ ] Does the chat keep thinking off for speed, given it quotes but no longer makes forecasts?
- [ ] Who owns the app changes (items 1-5): Yi Jin, who built the app, or Lujia?
