# original_project/ – the project we built on

Everything in this folder comes from **[Anubhav1989/football-player-market-value-prediction](https://github.com/Anubhav1989/football-player-market-value-prediction)** (MIT License), cloned at commit `2d600bb`. We keep it for **credit** and for the **before / after comparison** in `report/REPORT.md` §11 and `docs/history/BASELINE_RUN.md`.

**None of these files is used by our pipeline, app or tests.** Our work is in `notebooks/task1–task4`, `src/`, `app/` and `models/task*`.

| Path | What it is |
|---|---|
| `README_ORIGINAL.md` | the original README with its published results |
| `notebooks/01–08_*.ipynb` | the original 8 notebooks (load → clean → EDA → models → features → models with performance → tuning → evaluation). They were written to run from the old `notebooks/` folder, so their relative paths (`../data/...`) no longer point at the right files. `docs/history/BASELINE_RUN.md` shows that every number reproduced before the move |
| `data/players_clean.csv`, `data/players_features.csv`, `data/data_dictionary.md` | the original cleaned table, feature table and their column list. Our versions: `data/processed/` |
| `models/best_model.joblib`, `models/feature_schema.json` | the original author's trained model and its input list. **Never loaded** (a pickle from the internet can execute code). Our model: `models/task3_best_pipeline.joblib` |
| `images/*.png` | the original README figures. Ours: `ml_pipeline/figures/` |
| `flask_app/templates/index.html`, `flask_app/static/style.css` | the front end of a Flask app whose `app.py` was never in the repo. Replaced by our Streamlit app in `app/` |
| `requirements-original-freeze.txt` | the original 100-package `pip freeze`. Ours: `requirements.txt`, `requirements-lock.txt`, `app/requirements.txt` |
