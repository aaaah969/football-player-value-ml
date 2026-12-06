# Contributing

How our team works on this repository. Short rules, applied every day.

## Workflow
1. **Pick an issue** from the current milestone and assign yourself.
2. **Create a branch** from `main`: `<type>/<short-name>`, e.g. `feat/shap-explanations`, `fix/height-imputation`, `docs/report-eda`.
3. **Commit small and often** using [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat:` new functionality · `fix:` bug fix · `docs:` documentation · `test:` tests · `refactor:` no behaviour change · `chore:` tooling
   - Example: `feat(model): add P10/P90 quantile models with coverage check`
4. **Add a row to [WHAT_WE_CHANGED.md](WHAT_WE_CHANGED.md)** in the *same commit* as the change.
5. **Open a pull request** and fill in the template. Another member reviews it before merging.
6. **CI must be green** before merging.
7. **Push at least once a day.** Nothing stays only on a laptop overnight.

## Project rules
- **Never commit large data** (`appearances.csv`, `player_valuations.csv`, `games.csv`, `data/raw_download/`).
- **Test-set rule:** the test split is evaluated **once**, at the end, in a dedicated step. Model selection uses cross-validation on the training data only.
- **Never load pickles from untrusted sources.** Retrain and save models with our pinned environment.
- Paths are relative to the repo root (`pathlib`), never `C:\Users\...`.
- Credentials (Kaggle API token, Streamlit secrets, keys) are never committed.

## Daily rhythm (10-day sprint)
- **Morning stand-up (15 min):** done yesterday · doing today · blocked by.
- **Evening:** push, update the issue, tick checkboxes.
- **Day 8 = feature freeze.** After that, only fixes, docs, slides and rehearsal.

See [docs/history/PROJECT_PLAN.md](docs/history/PROJECT_PLAN.md), section 4.3, for the day-by-day plan.
