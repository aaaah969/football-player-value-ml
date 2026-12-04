"""Write models/app_schema.json: input limits, options and defaults for the Streamlit app.

Everything comes from the TRAINING split only (data/processed/task2_train.csv), so the app's limits and
defaults never use test-set information. Run from the repo root:  python scripts/build_app_schema.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
train = pd.read_csv(ROOT / "data" / "processed" / "task2_train.csv")

# label, hard min, hard max (physically possible), step
NUMERIC = {
    "age": ("Age (years)", 15, 45, 0.5),
    "height_in_cm": ("Height (cm)", 150, 215, 1),
    "international_caps": ("International caps", 0, 250, 1),
    "international_goals": ("International goals", 0, 150, 1),
    "contract_months_left": ("Contract months left", 0, 120, 1),
    "games": ("Games, last 12 months", 0, 75, 1),
    "minutes": ("Minutes, last 12 months", 0, 7000, 10),
    "goals": ("Goals, last 12 months", 0, 80, 1),
    "assists": ("Assists, last 12 months", 0, 50, 1),
    "yellow": ("Yellow cards, last 12 months", 0, 30, 1),
    "red": ("Red cards, last 12 months", 0, 5, 1),
}
LEAGUES = {
    "GB1": "Premier League (England)", "ES1": "LaLiga (Spain)", "IT1": "Serie A (Italy)",
    "L1": "Bundesliga (Germany)", "FR1": "Ligue 1 (France)", "NL1": "Eredivisie (Netherlands)",
    "PO1": "Liga Portugal (Portugal)", "BE1": "Pro League (Belgium)", "TR1": "Süper Lig (Türkiye)",
    "RU1": "Premier Liga (Russia)", "UKR1": "Premier Liga (Ukraine)", "GR1": "Super League (Greece)",
    "SC1": "Premiership (Scotland)", "DK1": "Superliga (Denmark)", "A1": "Bundesliga (Austria)",
    "C1": "Super League (Switzerland)", "SE1": "Allsvenskan (Sweden)", "NO1": "Eliteserien (Norway)",
    "PL1": "Ekstraklasa (Poland)", "RO1": "SuperLiga (Romania)", "SER1": "SuperLiga (Serbia)",
    "TS1": "First League (Czechia)", "KR1": "HNL (Croatia)", "RSK1": "K League 1 (South Korea)",
    "JAP1": "J1 League (Japan)", "AUS1": "A-League (Australia)", "SA1": "Saudi Pro League",
    "MLS1": "MLS (USA/Canada)", "MEX1": "Liga MX (Mexico)", "BRA1": "Série A (Brazil)",
    "ARG1": "Liga Profesional (Argentina)", "COL1": "Primera A (Colombia)",
    "UNKNOWN": "Other league (not tracked)",
}
LABELS = {
    "age": "Age", "age_sq": "Age (squared)", "height_in_cm": "Height", "international_caps": "International caps",
    "international_goals": "International goals", "intl_goals_per_cap": "Intl goals per cap",
    "contract_months_left": "Contract months left", "games": "Games (12 m)", "minutes": "Minutes (12 m)",
    "goals": "Goals (12 m)", "assists": "Assists (12 m)", "yellow": "Yellow cards", "red": "Red cards",
    "goals_per90": "Goals per 90", "assists_per90": "Assists per 90", "minutes_share": "Share of each game played",
    "caps_missing": "Caps unknown", "no_league": "No tracked league", "has_contract_info": "Contract known",
    "contract_expiring_12m": "Contract ends within 12 m", "has_recent_games": "Has match data",
    "position": "Position", "sub_position": "Sub-position", "foot": "Foot", "league_id": "League",
    "country_of_citizenship": "Nationality",
}

numeric = {}
for col, (label, lo, hi, step) in NUMERIC.items():
    s = train[col].dropna()
    numeric[col] = {"label": label, "min_allowed": lo, "max_allowed": hi, "step": step,
                    "train_min": round(float(s.min()), 2), "train_max": round(float(s.max()), 2),
                    "default": round(float(s.median()), 1)}

# Countries the fitted encoder merged into 'infrequent' (fewer than 50 training players).
# Read from the preprocessing INSIDE the final Task 3 pipeline (the one the app uses).
# joblib uses pickle: safe here because we load our own Task 3 file.
prep = joblib.load(ROOT / "models" / "task3_best_pipeline.joblib").named_steps["prep"]
enc = prep.named_transformers_["cat_high"]
high_cols = list(enc.feature_names_in_)
rare = enc.infrequent_categories_[high_cols.index("country_of_citizenship")]
rare_countries = sorted(map(str, rare)) if rare is not None else []

categories = {
    "position": {"label": "Position", "options": sorted(train["position"].unique())},
    "foot": {"label": "Foot", "options": sorted(train["foot"].unique())},
    "sub_position": {"label": "Sub-position", "options": sorted(train["sub_position"].unique())},
    "league_id": {"label": "League", "options": [c for c in LEAGUES if c in set(train["league_id"])],
                  "names": LEAGUES},
    "country_of_citizenship": {"label": "Nationality", "options": sorted(train["country_of_citizenship"].unique()),
                               "rare": rare_countries},
}
missing = set(train["league_id"]) - set(LEAGUES)
assert not missing, f"league names missing for {missing}"

schema = {
    "numeric": numeric,
    "categories": categories,
    "sub_positions": {p: sorted(g.unique()) for p, g in train.groupby("position")["sub_position"]},
    "defaults": {"position": "Midfield", "sub_position": "Central Midfield", "foot": "right",
                 "league_id": "GB1", "country_of_citizenship": "England"},
    "labels": LABELS,
    "reference_date": "2026-06-12",
    "source": "data/processed/task2_train.csv (training split only)",
}
out = ROOT / "models" / "app_schema.json"
out.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}: {len(numeric)} numeric inputs, {len(categories)} categories, "
      f"{len(rare_countries)} rare countries")
