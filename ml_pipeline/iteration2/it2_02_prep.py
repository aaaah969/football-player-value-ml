# %% [markdown]
# # Iteration 2 – steps 4–8: cleaning, data engineering, CV folds, features, preprocessing
#
# Run:  .venv\Scripts\python.exe ml_pipeline\iteration2\it2_02_prep.py
# No model is trained here (Gate B is not approved yet). The only fit is the preprocessor on one fold's
# training part, to check its output. The retired test file data/processed/task2_test.csv is not read.

# %%
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
IT2 = ROOT / "ml_pipeline" / "iteration2"
sys.path[:0] = [str(ROOT), str(ROOT / "ml_pipeline")]
import guard  # noqa: E402
from src import config as C  # noqa: E402
from src import features_v2 as F  # noqa: E402
from src.data import clean, load_players, select_scope  # noqa: E402

plt = guard._plt()

# %% [markdown]
# ## Steps 4–5 – build the one-row-per-player table at ref 2026-06-12, with cleaning counts and cut-off audit

# %%
players_raw = load_players()
cl = clean(select_scope(players_raw))                       # Task 1 cleaning rules, unchanged
val, apps, games = F.load_valuations(), F.load_appearances(), F.load_games()
table, audit = F.build_table_v2(players_raw, cl, apps, val, games, C.REF_DATE)

assert len(table) == 18_404 and table["player_id"].is_unique
assert audit.max_valuation_date_used <= audit.value_cut, "value history newer than the cut-off"
assert audit.max_match_date_used <= audit.ref and audit.max_club_game_date_used <= audit.ref
assert table[F.NUM_COLS].replace([np.inf, -np.inf], np.nan).notna().sum().min() > 0

# iteration-1 columns must equal the frozen training file for the training players
tr1 = pd.read_csv(C.PROCESSED / "task2_train.csv").set_index("player_id")
same = table.set_index("player_id").loc[tr1.index]
shared = [c for c in F.BASE_NUM + F.BASE_BIN + F.CAT_LOW + F.CAT_HIGH]
for c in shared:
    a, b = same[c], tr1[c]
    ok = np.allclose(a, b, equal_nan=True) if pd.api.types.is_numeric_dtype(b) else (a.fillna("") == b.fillna("")).all()
    assert ok, f"{c} differs from iteration 1"
assert np.allclose(same[C.TARGET], tr1[C.TARGET])

missing = table[F.FEATURES].isna().mean().loc[lambda s: s > 0].sort_values(ascending=False).round(4)
cleaning = {
    "valuations with value 0 dropped": audit.cleaning["valuations_zero_dropped"],
    "teammates' value: placeholder 0 -> missing (no teammate with a past value)": audit.cleaning["teammates_value_missing"],
    "club results missing (club has no league game in the window)": audit.cleaning["club_results_missing"],
    "players without value history (flag has_prev_value = 0)": int((table["has_prev_value"] == 0).sum()),
    "players without a value 2 years back (trend missing)": int(table["prev_trend_1y"].isna().sum()),
    "dropped iteration-1 features": ["age_sq (SHAP 0)", "red (SHAP 0)", "has_recent_games (= games > 0)"],
}
table.to_csv(C.PROCESSED / "it2_table.csv", index=False)
(IT2 / "it2_build_audit.json").write_text(json.dumps({"audit": asdict(audit), "cleaning": cleaning,
                                                      "missing_share": missing.to_dict(),
                                                      "n_features": len(F.FEATURES)}, indent=2))
print(json.dumps(asdict(audit), indent=2)); print(json.dumps(cleaning, indent=2)); print(missing)

# %% [markdown]
# ## Step 6 – no new test split. 5-fold CV on all 18,404 players; Test B (future snapshot) is the final test.

# %%
cv = KFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
fold = np.empty(len(table), dtype=int)
for k, (_, va) in enumerate(cv.split(table)):
    fold[va] = k
folds = pd.DataFrame({"player_id": table["player_id"], "fold": fold})
folds.to_csv(IT2 / "it2_folds.csv", index=False)
old_test = ~table["player_id"].isin(tr1.index)
per_fold = (table.assign(fold=fold, old_test=old_test)
            .groupby("fold").agg(players=("player_id", "size"), median_log_value=(C.TARGET, "median"),
                                 share_prev_value=("has_prev_value", "mean"), share_old_test=("old_test", "mean")))
print(per_fold.round(3))

f, ax = plt.subplots(1, 2, figsize=(11, 4))
for k in range(C.CV_FOLDS):
    ax[0].hist(table.loc[fold == k, C.TARGET], bins=40, histtype="step", density=True, label=f"fold {k}")
ax[0].set(xlabel="log value", ylabel="density", title="Target per CV fold")
ax[0].legend()
ax[1].bar(per_fold.index, per_fold["share_prev_value"], label="has value history")
ax[1].bar(per_fold.index, per_fold["share_old_test"], label="retired iteration-1 test players", alpha=0.7)
ax[1].set(xlabel="fold", ylabel="share", title="Composition per fold", ylim=(0, 1))
ax[1].legend()
spread = per_fold["median_log_value"].max() - per_fold["median_log_value"].min()
guard.fig(4, "it2_cv_folds", f,
          f"5 shuffled folds of {per_fold['players'].min()}-{per_fold['players'].max()} players have the same target "
          f"shape (median log value spread {spread:.2f}) and the same share with value history "
          f"({per_fold['share_prev_value'].min():.1%}-{per_fold['share_prev_value'].max():.1%}), so every CV score "
          "compares like with like. The retired iteration-1 test players (20%) are spread evenly; Test B stays outside.",
          state_dir=IT2)

# %% [markdown]
# ## Steps 7–8 – final feature list and the preprocessing check (fit on fold 0's training part only)

# %%
prep = F.make_preprocessor_v2()
tr = table[fold != 0]
Xt = prep.fit_transform(tr[F.FEATURES])
Xv = prep.transform(table.loc[fold == 0, F.FEATURES])
assert not Xt.isna().any().any() and not Xv.isna().any().any()
groups = {"iteration-1 kept": len(F.BASE_NUM) + len(F.BASE_BIN) + 5, "value history": len(F.VALUE_NUM) + 1,
          "multi-year form": len(F.FORM_NUM), "competition minutes": len(F.COMP_NUM),
          "club strength": len(F.CLUB_NUM) + 1}
prep_info = {"features": len(F.FEATURES), "groups": groups, "model_columns": int(Xt.shape[1]),
             "nan_after_preprocessing": 0}
(IT2 / "it2_prep_info.json").write_text(json.dumps(prep_info, indent=2))
print(json.dumps(prep_info, indent=2))
