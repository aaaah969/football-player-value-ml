# Documents – where to read what

| If you want… | Open |
|---|---|
| **everything in one file** (story, definitions, diagrams, every figure, app screenshots, all docs and all code) | [`TEAM_HANDBOOK.pdf`](TEAM_HANDBOOK.pdf) |
| the whole story, the decision log and the viva questions (keep it updated) | [`TEAM_BRIEFING.md`](TEAM_BRIEFING.md) |
| a guide to every file in the repo, ranked by importance | [`../START_HERE.md`](../START_HERE.md) |
| the final course report (graded work + §13 upgrade) | [`../report/REPORT.md`](../report/REPORT.md) |
| one page on each model: use, data, scores, limits | [`MODEL_CARD.md`](MODEL_CARD.md) |
| every line of code explained, plus 94 practice questions | [`CODE_EXPLAINED.html`](CODE_EXPLAINED.html) (open in a browser) |
| the step-by-step pipeline records and gate approvals | [`../ml_pipeline/PIPELINE.md`](../ml_pipeline/PIPELINE.md) (iteration 1), [`../ml_pipeline/iteration2/PIPELINE.md`](../ml_pipeline/iteration2/PIPELINE.md), [`../ml_pipeline/iteration3/PIPELINE.md`](../ml_pipeline/iteration3/PIPELINE.md) |
| every change we made, with date and reason | [`../WHAT_WE_CHANGED.md`](../WHAT_WE_CHANGED.md) |

## Folders

| Folder | Content |
|---|---|
| `docs/` | current documents (this list) |
| `docs/history/` | documents written **before or during** the work, kept as a record: [`PROJECT_PLAN.md`](history/PROJECT_PLAN.md) (team plan, written before the work, so some paths are old), [`BASELINE_RUN.md`](history/BASELINE_RUN.md) (day 1: original project re-run), [`UPGRADE_PLAN.md`](history/UPGRADE_PLAN.md) (weaknesses and experiments that started the upgrade) |
| `docs/code_explainer/` | builder of `CODE_EXPLAINED.html`: `python docs/code_explainer/build.py` |
| `docs/team_handbook/` | builder of `TEAM_HANDBOOK.pdf`: `python docs/team_handbook/build_handbook.py` (needs Google Chrome or Microsoft Edge) |

## Keeping them current

After a new step or decision: update `TEAM_BRIEFING.md` (decision log, status board), add a row to `WHAT_WE_CHANGED.md`,
then rebuild the explainer (if code changed) and the handbook PDF, and commit everything together.
