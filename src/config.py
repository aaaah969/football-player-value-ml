"""Single place for paths and settings shared by every module."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
STATE = ROOT / "ml_pipeline"                 # guard state (frozen test fingerprint) + PIPELINE.md

RANDOM_STATE = 42
REF_DATE = pd.Timestamp("2026-06-12")        # features may only use information up to this date
ACTIVE_SEASON = 2025                         # players whose last season is 2025 are "active"
TEST_SIZE = 0.20
CV_FOLDS = 5
MIN_MINUTES_FOR_RATES = 270                  # < 3 full games -> per-90 rates set to 0
MIN_HEIGHT_CM = 150                          # below this a height is a typing error -> NaN

TARGET_RAW = "market_value_in_eur"
TARGET = "log_value"                         # log1p(market_value_in_eur); invert with expm1
ID_COLS = ["player_id", "name"]
NUM_COLS = ["age", "age_sq", "height_in_cm", "international_caps", "international_goals", "intl_goals_per_cap",
            "contract_months_left", "games", "minutes", "goals", "assists", "yellow", "red",
            "goals_per90", "assists_per90", "minutes_share"]
BIN_COLS = ["caps_missing", "no_league", "has_contract_info", "contract_expiring_12m", "has_recent_games"]
CAT_LOW = ["position", "sub_position", "foot"]
CAT_HIGH = ["league_id", "country_of_citizenship"]
FEATURES = NUM_COLS + BIN_COLS + CAT_LOW + CAT_HIGH

# Columns removed in Task 1: IDs, free text, and the leak (career-peak value contains today's value).
DROP_COLS = ["first_name", "last_name", "player_code", "url", "image_url", "agent_name",
             "city_of_birth", "country_of_birth", "current_club_id", "current_club_name",
             "current_national_team_id", "highest_market_value_in_eur", "last_season"]
