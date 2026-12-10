# Design documents (for team review)

> **Historical planning snapshot (Nov 29, 2026), partly updated afterwards.** These documents record what was
> planned and fixed before the test run. Sections marked "Changed" were updated later; other sections were not.
> Where they differ from the [README](../../README.md) or [paper/](../../paper/), the README and paper are current (for
> example, the app has no Research view and does not forecast with the AI agent).

Snapshot of the design and planning documents, Nov 29, 2026. They are drafts for the team to review: comment on the
pull request, or edit and push changes on the `docs/design-docs` branch. Read them in this order:

| # | Document | What it covers | Read if you want to know |
| --- | --- | --- | --- |
| 1 | [High-Level Design](high_level_design.md) | The product, the three layers (research, agent, product), how research findings set the app's behaviour, the two agent designs, the dev pilot evidence, scope | What we are building and why |
| 2 | [Evaluation Design](evaluation_design.md) | Study A (forecast benchmark, frozen), the strategy extension and screen results, Study B (calculator audit), the **final test-run spec**, entry-point commands, primary endpoints | Exactly what will be run and how it is scored |
| 3 | [Product and Agent Design](product_and_agent_design.md) | Recommended forecast, error range, recommendation config, agent settings, guardrails, validation gate | What changes in the app |
| 4 | [Team Plan](team_plan.md) | Status, workstreams, compute budget, proposed owners, timeline, open decisions, risks | Who does what, when, and what we need to decide |

**Decisions needed first** (Team Plan, "Open decisions"): approve the final test-run spec, the model (qwen3:8b) and
1 rep, so the test run can start; then confirm owners.

The existing architecture document is [../system_design.md](../system_design.md). Two independent reviews by
another AI model (GPT, through the Codex CLI) were applied to these documents before this snapshot.
