"""Build docs/TEAM_HANDBOOK.pdf: the whole project in one PDF for the team.

    python docs/team_handbook/build_handbook.py

What goes in (all read from the repository, so the PDF always matches the files):
  1. docs/team_handbook/00_project_at_a_glance.md  (definitions, dimensions, key numbers)
  2. diagrams drawn here with matplotlib            (-> docs/team_handbook/figures/)
  3. docs/TEAM_BRIEFING.md
  4. every pipeline figure (iterations 1-3) with its note from the PIPELINE.md files, the course-notebook figures and the
     project report's figures (report/report_output/figures/)
  5. the app screenshots in report/screenshots/
  6. the main documents in full (README, START_HERE, report, the text of the project report notebook, model card, pipeline
     records, change log, upgrade plan, baseline run)
  7. every git-tracked Python file of the project, the code cells of the 4 course notebooks and of the project report, and the
     config files

Needs: mistune, pygments, matplotlib, tornado (all in requirements-lock.txt) and Google Chrome or Microsoft Edge.
"""
from __future__ import annotations

import base64
import html
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import mistune
import nbformat
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name, guess_lexer_for_filename
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIG_OUT = HERE / "figures"
BUILD = HERE / "_build"                      # git-ignored intermediate HTML
PDF = ROOT / "docs" / "TEAM_HANDBOOK.pdf"
REPO_URL = "https://github.com/aaaah969/football-player-value-ml/blob/main/"

GREEN, VIOLET, GRAY, BLUE, RED, INK, SOFT = "#0b6e4f", "#6a4ce2", "#9a9a9a", "#257de0", "#ec4647", "#1d2321", "#eef4f1"


# =========================================================================== diagrams
def _box(ax, x, y, w, h, text, fc, ec=None, color="white", size=9, weight="normal", r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size, weight=weight, wrap=True)


def _arrow(ax, x0, y0, x1, y1, color=GRAY, lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw))


def diagram_pipeline(path):
    phases = [
        ("Phase 1 · understand", ["1 Data\ninspection", "2 EDA", "3 Define the\nproblem"], "Gate A"),
        ("Phase 2 · prepare", ["4 Cleaning", "5 Data\nengineering", "6 Split\n(test locked)", "7 Feature\nengineering", "8 Pre-\nprocessing"], "Gate B"),
        ("Phase 3 · model", ["9 Baseline", "10 Training", "11 Tuning", "12 Evaluation"], "Gate C"),
        ("Phase 4 · prove and ship", ["13 Error\nanalysis", "14 Final test\n(once)", "15 Deployment", "16 Monitoring"], "Gate D"),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")
    for i, (name, steps, gate) in enumerate(phases):
        y = 4.55 - i * 1.3
        ax.text(0.05, y + 0.78, name, fontsize=10, weight="bold", color=INK)
        x = 0.05
        for s in steps:
            hot = s.startswith(("6 ", "14 "))
            _box(ax, x, y, 1.55, 0.68, s, RED if hot else GREEN, size=8.5)
            if x > 0.05:
                _arrow(ax, x - 0.22, y + 0.34, x - 0.02, y + 0.34)
            x += 1.77
        _arrow(ax, x - 0.22, y + 0.34, 9.25, y + 0.34, color=VIOLET)
        _box(ax, 9.27, y + 0.04, 1.5, 0.6, f"{gate}\nteam approval", VIOLET, size=8.5, weight="bold")
    ax.text(0.05, 0.02, "Red = the two steps that protect the test set: it is split off and locked at step 6 and scored only once at step 14.\n"
                        "Each gate is a stop: the team approves the phase (dated line in PIPELINE.md) before the next phase starts.",
            fontsize=8.5, color="#555")
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def diagram_architecture(path):
    fig, ax = plt.subplots(figsize=(11.5, 6.2)); ax.set_xlim(0, 11.5); ax.set_ylim(0, 6.2); ax.axis("off")
    cols = [(0.1, "Raw data"), (2.55, "Processing"), (5.0, "Trained models"), (7.3, "App data"), (9.6, "Live app pages")]
    for x, t in cols:
        ax.text(x, 5.95, t, fontsize=10, weight="bold", color=INK)
    data = ["players.csv\n50,149 players", "appearances.csv\n1.9M match rows", "player_valuations.csv\nvalue history", "clubs.csv · games.csv\nclub strength"]
    for i, d in enumerate(data):
        _box(ax, 0.1, 4.75 - i * 1.15, 2.0, 0.85, d, "#e7ecea", color=INK, size=8.5)
    # iteration 1 lane (top) and iteration 3 lane (bottom)
    _box(ax, 2.55, 3.95, 2.05, 1.6, "Iteration 1\nsrc/data.py\nsrc/features.py\n26 features\nrandom 80/20 split", GREEN, size=8.5)
    _box(ax, 2.55, 0.95, 2.05, 1.9, "Iteration 3\nsrc/features_v3.py\nyearly snapshots\n2022–2026\n41 features\ntemporal split", VIOLET, size=8.5)
    _box(ax, 5.0, 3.95, 1.95, 1.6, "task3_best_pipeline\n.joblib\n(HistGB + preprocessing)\n+ interval card ÷/× 2.76", GREEN, size=8)
    _box(ax, 5.0, 0.95, 1.95, 1.9, "it3_lightgbm.txt\n+ it3_spread.txt\n+ saved 2026\npredictions\n(tested once)", VIOLET, size=8)
    _box(ax, 7.3, 3.95, 1.95, 1.6, "app_schema.json\ninput limits from\nthe training split", GREEN, size=8.5)
    _box(ax, 7.3, 0.95, 1.95, 1.9, "models/fv_*\nbuild_fair_value_data.py\n(reload check 1e-6,\nSHAP, history)", VIOLET, size=8)
    _box(ax, 9.6, 3.95, 1.8, 1.6, "Estimate a value\n/estimate\nany existing or\nwhat-if player", GREEN, size=8.5, weight="bold")
    _box(ax, 9.6, 0.95, 1.8, 1.9, "Fair value check\n/ (opening page)\nmarket board ·\nplayer view ·\ncan you trust it?", VIOLET, size=8.5, weight="bold")
    for y in (4.75 + 0.42, 3.6 + 0.42, 2.45 + 0.42, 1.3 + 0.42):
        _arrow(ax, 2.12, y, 2.53, 4.75 if y > 4 else (4.3 if y > 3.5 else 2.2))
    for y in (4.75, 2.0):
        _arrow(ax, 4.62, y, 4.98, y); _arrow(ax, 6.97, y, 7.28, y); _arrow(ax, 9.27, y, 9.58, y)
    ax.text(9.6, 0.45, "Streamlit Community Cloud · redeploys on every push to main\nhttps://football-player-value-ml.streamlit.app",
            fontsize=8, color="#555")
    ax.text(0.1, 0.1, "Green = graded model (iteration 1). Violet = upgrade (iteration 3). The app never re-scores a test set.",
            fontsize=8.5, color="#555")
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def diagram_splits(path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.4), gridspec_kw={"height_ratios": [1, 1.5]})
    # iteration 1
    a1.set_xlim(0, 100); a1.set_ylim(0, 1); a1.axis("off")
    a1.set_title("Iteration 1 – one date, one row per player: random split, test locked", loc="left", fontsize=10.5, weight="bold", color=INK)
    a1.barh(0.5, 80, height=0.45, color=GREEN); a1.barh(0.5, 20, left=80, height=0.45, color=RED)
    a1.text(40, 0.5, "train 14,723 players → 5-fold cross-validation", ha="center", va="center", color="white", fontsize=9.5)
    a1.text(90, 0.5, "test 3,681\n(once)", ha="center", va="center", color="white", fontsize=9)
    # iteration 3
    years = [2022, 2023, 2024, 2025, 2026]
    a2.set_xlim(2020.75, 2026.6); a2.set_ylim(-0.6, 3.2); a2.set_yticks([]); a2.set_xticks(years)
    for s in ("top", "right", "left"):
        a2.spines[s].set_visible(False)
    a2.set_title("Iteration 3 – the same player in several years: train on the past, test on the future", loc="left",
                 fontsize=10.5, weight="bold", color=INK)
    rows = [("Fold 1", [2022, 2023], 2024), ("Fold 2", [2022, 2023, 2024], 2025), ("Final test", [2022, 2023, 2024, 2025], 2026)]
    for i, (name, tr, va) in enumerate(rows):
        y = 2.4 - i * 1.0
        for yr in tr:
            a2.add_patch(FancyBboxPatch((yr - 0.42, y - 0.28), 0.84, 0.56, boxstyle="round,pad=0,rounding_size=0.06", fc=GREEN, ec="white"))
        c = RED if va == 2026 else VIOLET
        a2.add_patch(FancyBboxPatch((va - 0.42, y - 0.28), 0.84, 0.56, boxstyle="round,pad=0,rounding_size=0.06", fc=c, ec="white"))
        a2.text(va, y, "test\n(once)" if va == 2026 else "validate", ha="center", va="center", color="white", fontsize=8.5)
        a2.text(2020.8, y, name, va="center", fontsize=9.5, color=INK, weight="bold")
    a2.text(2020.8, -0.45, "Green = training snapshots · violet = validation year (choices made here) · red = the 2026 test, scored once.",
            fontsize=8.5, color="#555")
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def diagram_results(path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    labels = ["Iteration 1, its test\n(2026, other players)", "Copy last year's value\n(2026 test)", "Iteration 3, check 2024",
              "Iteration 3, check 2025", "Iteration 3, 2026 test"]
    vals = [46.4, 33.3, 26.1, 25.2, 25.2]
    cols = [GRAY, GRAY, "#a99be8", "#a99be8", VIOLET]
    a1.barh(labels[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for i, v in enumerate(vals[::-1]):
        a1.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=9)
    a1.axvline(30, color=RED, ls="--", lw=1); a1.text(30.4, 4.35, "goal ≤ 30%", color=RED, fontsize=8.5)
    a1.set_xlim(0, 55); a1.set_title("Median absolute % error (lower is better)", loc="left", fontsize=10.5, weight="bold")
    a2.bar(["Iteration 1\ntest", "Copy last\nyear (2026)", "Iteration 3\n2026 test"], [0.733, 0.737, 0.876], color=[GRAY, GRAY, VIOLET], width=0.6)
    for i, v in enumerate([0.733, 0.737, 0.876]):
        a2.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    a2.set_ylim(0, 1); a2.set_title("R² on the log scale (higher is better)", loc="left", fontsize=10.5, weight="bold")
    for a in (a1, a2):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(labelsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def diagram_timeline(path):
    events = [
        ("02 Dec", "Setup: clone, venv,\nCI, team plan"), ("03 Dec", "Day-1 baseline:\noriginal R² 0.736\nreproduced"),
        ("04 Dec", "Tasks 1–4, Gates A–D\nTest once: R² 0.733\nApp live"), ("05 Dec", "Report, file guide,\ncode explainer,\nupgrade plan"),
        ("06 Dec", "Iteration 3: 2026 test\n25.2%, R² 0.876\nFair value check live"),
    ]
    fig, ax = plt.subplots(figsize=(11, 2.8)); ax.set_xlim(-0.5, len(events) - 0.5); ax.set_ylim(-1.6, 1.4); ax.axis("off")
    ax.plot([-0.4, len(events) - 0.6], [0, 0], color=GREEN, lw=3)
    for i, (d, t) in enumerate(events):
        ax.scatter(i, 0, s=160, color=GREEN if i < 4 else VIOLET, zorder=3, edgecolor="white", linewidth=2)
        ax.text(i, 0.35, d + " 2026", ha="center", fontsize=10, weight="bold", color=INK)
        ax.text(i, -0.3, t, ha="center", va="top", fontsize=8.5, color="#333")
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def diagram_range(path):
    import numpy as np
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.set_xscale("log"); ax.set_xlim(2e6, 1e8); ax.set_ylim(-0.4, 3.4); ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    lo, mid, hi = 9e6, 15e6, 25e6
    for y, tm, verdict, c in [(2.6, 5e6, "below range", BLUE), (1.5, 13e6, "within range", GRAY), (0.4, 40e6, "above range", RED)]:
        ax.add_patch(plt.Rectangle((lo, y - 0.22), hi - lo, 0.44, color=VIOLET, alpha=0.22, lw=0))
        ax.plot([mid, mid], [y - 0.24, y + 0.24], color=VIOLET, lw=3)
        ax.scatter([tm], [y], s=120, color=c, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(tm, y + 0.33, f"Transfermarkt €{tm/1e6:.0f}M → {verdict}", ha="center", fontsize=8.5, color=c, weight="bold")
    ax.text(mid, 3.15, "model fair value €15M, 80% range €9M–€25M (shaded)", ha="center", fontsize=9, color=VIOLET)
    ax.set_xticks([2e6, 5e6, 1e7, 2e7, 5e7, 1e8]); ax.set_xticklabels(["€2M", "€5M", "€10M", "€20M", "€50M", "€100M"])
    ax.set_title("How the app reads a player: the verdict compares Transfermarkt's value with the model's 80% range (log scale)",
                 loc="left", fontsize=10, weight="bold", color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


DIAGRAMS = [
    ("d1_pipeline.png", diagram_pipeline, "The 16-step pipeline and its 4 approval gates",
     "Every iteration followed these steps in this order. Nobody trains a model before Gate B, and the test set is touched only at step 14."),
    ("d2_architecture.png", diagram_architecture, "How data, models and app pages connect",
     "Two lanes: the graded model (iteration 1) powers Estimate a value; the upgrade (iteration 3) powers the opening page Fair value check. Iteration 3 also reads players.csv and appearances.csv; the arrows show what each lane adds."),
    ("d3_splits.png", diagram_splits, "How each iteration splits its data",
     "Iteration 1 has one row per player, so a random split is fine. Iteration 3 has the same player in several years, so it must train on the past and test on the future."),
    ("d4_results.png", diagram_results, "Results: error and R² of each model",
     "The upgrade's honest 2026 test (25.2%, R² 0.876) beats copying last year's value (33.3%) and the graded model (46.4%, measured on other players)."),
    ("d5_timeline.png", diagram_timeline, "Timeline of the project", "Five working days from setup to the live upgraded app."),
    ("d6_range_verdict.png", diagram_range, "Reading a verdict in the app",
     "Below range = Transfermarkt's number is under the model's 80% range; above range = over it. About 2 in 10 players sit outside by design."),
]


def make_diagrams():
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for name, fn, _, _ in DIAGRAMS:
        fn(FIG_OUT / name)


# =========================================================================== markdown
FORMATTER = HtmlFormatter(style="friendly", nowrap=False, cssclass="hl")


def _lexer(info: str | None, filename: str | None = None):
    try:
        if filename:
            return guess_lexer_for_filename(filename, "")
        return get_lexer_by_name((info or "text").split()[0])
    except ClassNotFound:
        return get_lexer_by_name("text")


class Renderer(mistune.HTMLRenderer):
    def __init__(self, base: Path, shift: int):
        super().__init__(escape=False)
        self.base, self.shift = base, shift

    def heading(self, text, level, **attrs):
        lvl = min(level + self.shift, 6)
        return f"<h{lvl}>{text}</h{lvl}>\n"

    def block_code(self, code, info=None):
        return highlight(code, _lexer(info), FORMATTER)

    def _resolve(self, url):
        if re.match(r"^[a-z]+:", url) or url.startswith("#"):
            return url, False
        target = (self.base / url.split("#")[0]).resolve()
        return target, True

    def image(self, text, url, title=None):
        target, local = self._resolve(url)
        src = img(target) if local and target.exists() else url
        return f'<img class="md-img" src="{src}" alt="{html.escape(text)}">'

    def link(self, text, url, title=None):
        target, local = self._resolve(url)
        if local:
            try:
                rel = target.relative_to(ROOT).as_posix()
                url = REPO_URL + rel
            except ValueError:
                pass
        return f'<a href="{html.escape(str(url))}">{text}</a>'


def md_to_html(path: Path, shift: int = 1, drop_title: bool = True) -> str:
    """Render a Markdown file; its ## headings become <h3> (part = h1, chapter = h2). The file's own # title is dropped."""
    md = mistune.create_markdown(renderer=Renderer(path.parent, shift), plugins=["table", "strikethrough", "url"])
    text = path.read_text(encoding="utf-8")
    if drop_title:
        text = re.sub(r"\A\s*#\s+[^\n]*\n", "", text, count=1)
    return md(text)


# =========================================================================== content pieces
def figure_notes() -> dict[str, dict[str, str]]:
    notes = {}
    for key, pipe in [("1", ROOT / "ml_pipeline/PIPELINE.md"), ("2", ROOT / "ml_pipeline/iteration2/PIPELINE.md"),
                      ("3", ROOT / "ml_pipeline/iteration3/PIPELINE.md")]:
        d = {}
        for line in pipe.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^- Figure (\S+\.png):\s*(.*)$", line.strip())
            if m:
                d[m.group(1)] = m.group(2)
        notes[key] = d
    return notes


def img(path: Path, max_w: int = 1800, quality: int = 85) -> str:
    """URI of a compressed JPEG copy of an image (keeps the PDF small); the original file is not changed."""
    from PIL import Image
    out = BUILD / "img" / (path.relative_to(ROOT).as_posix().replace("/", "__").rsplit(".", 1)[0] + ".jpg")
    if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
        out.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(path).convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        im.save(out, "JPEG", quality=quality, optimize=True, progressive=True)
    return out.as_uri()


def tracked(pattern: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return sorted(x for x in out.splitlines() if x)


CODE_GROUPS = [
    ("App (Streamlit)", ["app/streamlit_app.py", "app/app_pages/*.py", "app/*.py", ".streamlit/config.toml", "app/requirements.txt"]),
    ("Pipeline modules (src/)", ["src/*.py"]),
    ("Scripts", ["scripts/*.py"]),
    ("Tests", ["tests/*.py"]),
    ("Test-set guard", ["ml_pipeline/guard.py"]),
    ("Iteration 2 scripts", ["ml_pipeline/iteration2/*.py"]),
    ("Iteration 3 scripts", ["ml_pipeline/iteration3/*.py"]),
    ("Environment and CI", ["requirements.txt", ".github/workflows/*.yml"]),
    ("Documentation builders", ["docs/code_explainer/build.py", "docs/team_handbook/build_handbook.py", "report/build_pdf.py"]),
]
TASK3_OUT = ROOT / "notebooks/outputs/task3"
TASK3_FIGURES = [   # notes match the notebook's interpretation cells
    ("05_default_train_vs_val.png", "Default settings: train R² (grey) vs validation R² (model colour, ± fold std) and R² per fold. "
     "Ridge is too simple (0.692 vs 0.686), Random Forest over-fits (0.956 vs 0.683), HistGB is a good fit (0.783 vs 0.723)."),
    ("06_default_vs_tuned.png", "Validation R² before and after tuning: Ridge +0.000, Random Forest +0.004, HistGB +0.002. "
     "The features limit the result more than the settings."),
    ("06_tuned_train_vs_val.png", "After tuning the diagnosis is unchanged: HistGB best and most stable (0.726 ± 0.005), "
     "Random Forest still over-fits (gap 0.23)."),
    ("07_error_by_value_band.png", "Median absolute % error per value band (out-of-fold): HistGB is best in every band, "
     "about 42% above €10M against 49–58% for the others; all models are worst below €0.5M."),
    ("07_oof_actual_vs_predicted.png", "Actual vs predicted and residuals (out-of-fold) per tuned model: predictions are pulled "
     "towards the middle; residuals are centred on 0; HistGB has the tightest cloud."),
    ("09_error_by_league.png", "HistGB error by league (out-of-fold): from 36% (Australia) and 39% (Premier League) to 64.5% "
     "(Argentina); 49.8% for players without recent match data vs 45.6% with."),
    ("10_test_actual_vs_predicted.png", "The single test run (frozen predictions): R² 0.733 vs CV 0.726, median error 46.4%. "
     "It looks like the out-of-fold plots, so the CV estimate was honest."),
    ("11_permutation_importance.png", "Permutation importance on a held-out training fold: league (−0.18 R²) and age (−0.16) "
     "matter most, then contract, games, nationality and minutes."),
]
COURSE_FIGURES = [   # (chapter, notebook, output folder, figures with notes matching the notebook's interpretation cells)
    ("Task 1 notebook – data preparation and EDA", "notebooks/task1_data_cleaning_eda.ipynb", ROOT / "notebooks/outputs/task1", [
        ("1_8_value_bands.png", "Players per market-value band (all 41,528 players with a value): 70% are worth under €0.5M, only 96 over "
         "€50M; skewness 11.8."),
        ("2_3_outlier_boxplots.png", "Outliers in the clean data: the IQR rule flags 2,387 raw values but only 176 after log1p; the top "
         "values are real stars; height and caps stay within human limits."),
        ("2_4_target_raw_vs_log.png", "Raw value (skew 8.07) vs log1p(value) (skew 0.41): the log keeps every row and makes the target "
         "almost symmetric, so Task 2 models log_value."),
        ("3_1_numeric_distributions.png", "Univariate: age centred on 26, height almost normal, caps and international goals heavily "
         "skewed, some contracts already expired, log value nearly symmetric."),
        ("3_1_category_counts.png", "The 15 most common positions, feet, leagues and nationalities; two thirds of players are "
         "right-footed."),
        ("3_2_feature_vs_target.png", "Feature vs target: league separates value most (Premier League median €12M), value peaks at 26–29 "
         "(inverted U), longer contracts and more caps go with higher value, goalkeepers lowest."),
        ("3_3_feature_vs_feature.png", "Caps and international goals rise together, goalkeepers and defenders are tallest, caps grow "
         "with age."),
        ("3_4_spearman_correlation.png", "Spearman correlation: contract months +0.45 and caps +0.25 with log value; age only −0.05 "
         "because its effect goes up and then down. All VIF below 2."),
        ("3_5_value_by_age_and_position.png", "Median value by age band and position: every position peaks at 27–29; goalkeepers are "
         "cheapest and peak later (30–32)."),
    ]),
    ("Task 2 notebook – features and preprocessing", "notebooks/task2_features_preprocessing.ipynb", ROOT / "notebooks/outputs/task2", [
        ("2_2_train_test_target.png", "Target distribution of the frozen split (verified by its fingerprint): train 14,723 and test "
         "3,681 players, medians 13.30 vs 13.22, so the test set is a fair final check."),
        ("3_3_columns_per_feature.png", "26 features become 133 model columns: nationality 56 (118 rare countries grouped), league 33, "
         "sub-position 14, position 5, foot 4, every number and flag 1."),
    ]),
    ("Task 4 notebook – reliability and explainability", "notebooks/task4_reliability_explainability.ipynb", ROOT / "notebooks/outputs/task4", [
        ("1_3_interval_coverage.png", "80% interval coverage by value band (out-of-fold): conformal (B, green) stays 73–84% in every "
         "band; quantile models (A) and CQR (C) fail for expensive players (C 43% above €50M)."),
        ("1_4_calibration.png", "Point predictions within 0.05 log of the actual mean in every decile; conformal intervals promised at "
         "50–95% deliver the same coverage."),
        ("2_2_shap_global.png", "Mean |SHAP| per feature on 3,000 training players: league 14.1%, age 11.9%, minutes 11.5%, contract "
         "10.8%, games 10.2% of all pushes."),
        ("2_2_shap_beeswarm.png", "Beeswarm of the 15 strongest model columns: more minutes, caps and contract months push value up; "
         "caps_missing = 1 pushes it down."),
        ("2_3_shap_dependence.png", "Effect shapes: age an upside-down U (peak 26–29), contract months a staircase up, caps and "
         "minutes rising then flattening, height almost no effect."),
        ("2_5_waterfall_star.png", "Star: Kylian Mbappé, model €141M vs actual €180M; every feature pushes up, led by 47 games and "
         "3,756 minutes."),
        ("2_5_waterfall_typical.png", "Typical: Matthias Köbbing (goalkeeper, Ligue 1), model €0.6M vs actual €0.1M; his squad role "
         "is not in the data."),
        ("2_5_waterfall_worst_miss.png", "Worst miss: Santiago Beltrán (22, goalkeeper, Argentina), model €0.27M vs actual €9M; no "
         "match data, so his potential is invisible."),
        ("2_7_bias_league_nationality.png", "Median signed % error by league (−11% to +15%) and nationality (−13% to +19%): no group "
         "passes the ±20% line."),
    ]),
]
REPORT_NB = "report/project_report.ipynb"
REPORT_OUT = ROOT / "report/report_output/figures"
REPORT_FIGURES = [   # notes match the report's text and outputs
    ("1_4_target_raw_vs_log.png", "Report 1.4: raw market value (skew 8.07) vs log1p(value) (skew 0.41) for the 18,404 players in "
     "scope; every row is kept and the target is modelled on the log scale."),
    ("3_2_cv_r2_by_model.png", "Report 3.2: best 5-fold CV R² per model on the training set (± fold std): HistGB 0.726, Random "
     "Forest 0.686, Ridge 0.686, median dummy −0.012."),
    ("3_4_test_actual_vs_predicted.png", "Report 3.4: the iteration-1 test set drawn from the frozen predictions (R² 0.733, median "
     "error 46.4%); the report recomputes the metrics and re-scores nothing."),
    ("3_5_permutation_importance.png", "Report 3.5: top 10 features by permutation importance: league (−0.18 R²) and age (−0.16), "
     "then contract, games, nationality and minutes."),
    ("4_1_coverage_by_band.png", "Report 4.1: out-of-fold coverage of the 80% range per value band: conformal (B, chosen) stays "
     "73–84% in every band; quantile models (A) and CQR (C) fall far short above €10M."),
    ("5_3_it3_coverage_by_league.png", "Report 5.3: iteration-3 range coverage on the 2026 test for the 33 leagues with ≥ 200 "
     "players; 16 are inside the 75–85% goal band (green), the rest range from about 60% to 89%."),
    ("5_4_model_comparison.png", "Report 5.4: median % error and R² on each test set: iteration 1 46.4% / 0.733, copy last "
     "year's value 33.3% / 0.737, iteration 3 25.2% / 0.876 (different players and questions, from frozen predictions)."),
    ("5_6_true_vs_predicted_table.png", "Report 5.6: true vs predicted value group for the 19,364 players of the 2026 test, "
     "from frozen predictions: 89.8% on the diagonal (always guessing 'under €1M' gives 63.0%); weakest for €50M or more, "
     "85 of 129."),
]
NOTEBOOKS = ["notebooks/task1_data_cleaning_eda.ipynb", "notebooks/task2_features_preprocessing.ipynb",
             "notebooks/task3_model_comparison.ipynb", "notebooks/task4_reliability_explainability.ipynb"]


def code_block(name: str, text: str, lexer_name: str | None = None) -> str:
    lexer = get_lexer_by_name(lexer_name) if lexer_name else _lexer(None, name)
    fmt = HtmlFormatter(style="friendly", linenos="inline", cssclass="hl code")
    n = text.count("\n") + 1
    return (f'<div class="codefile"><div class="codehead"><span>{html.escape(name)}</span><span>{n} lines</span></div>'
            f"{highlight(text, lexer, fmt)}</div>")


def report_text_html() -> str:
    """The text (Markdown cells) of the project report notebook, in order; its # title is dropped like a document's."""
    nb = nbformat.read(ROOT / REPORT_NB, as_version=4)
    text = "\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    text = re.sub(r"\A\s*#\s+[^\n]*\n", "", text, count=1)
    md = mistune.create_markdown(renderer=Renderer((ROOT / REPORT_NB).parent, 1), plugins=["table", "strikethrough", "url"])
    return md(text)


# =========================================================================== assemble
CSS = """
@page { size: A4; margin: 16mm 14mm 18mm 14mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #1d2321; }
h1, h2, h3, h4, h5 { font-family: "Segoe UI Semibold", "Segoe UI", Arial, sans-serif; color: #12322a; line-height: 1.2; break-after: avoid; }
h1 { font-size: 22pt; margin: 0 0 6mm; padding-bottom: 2mm; border-bottom: 3px solid #0b6e4f; }
.chhead { margin: 0 0 6mm; padding-bottom: 2mm; border-bottom: 3px solid #0b6e4f; break-after: avoid; }
h2.ch { font-size: 20pt; margin: 0; }
h2 { font-size: 15pt; margin: 7mm 0 3mm; } h3 { font-size: 13.5pt; margin: 6mm 0 2.5mm; } h4 { font-size: 11.5pt; margin: 4mm 0 2mm; }
h5, h6 { font-size: 10pt; margin: 3mm 0 1mm; }
.part { break-before: page; }
.chapter { break-before: page; }
.part-title { break-before: page; height: 240mm; display: flex; flex-direction: column; justify-content: center; }
.part-title .num { font-size: 13pt; color: #0b6e4f; letter-spacing: .04em; }
.part-title h1 { font-size: 30pt; border: 0; }
.part-title p { font-size: 11pt; max-width: 140mm; color: #444; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 4mm; font-size: 8.6pt; break-inside: auto; }
th, td { border: 1px solid #d5dcd9; padding: 1.4mm 2mm; text-align: left; vertical-align: top; }
th { background: #eef4f1; } tr { break-inside: avoid; }
code { font-family: "Cascadia Mono", Consolas, "Courier New", monospace; font-size: 8.4pt; background: #f2f4f3; padding: 0 1mm; border-radius: 2px; }
pre { font-family: "Cascadia Mono", Consolas, monospace; font-size: 7.8pt; line-height: 1.35; white-space: pre-wrap; word-break: break-word; margin: 0; }
.hl { background: #f7f9f8; border: 1px solid #e0e6e3; border-radius: 4px; padding: 2mm 3mm; margin: 2mm 0 4mm; }
.code pre { font-size: 7.1pt; }
.hl .linenos { color: #a0a8a4; padding-right: 2mm; user-select: none; }
.codefile { margin: 0 0 5mm; }
.codehead { display: flex; justify-content: space-between; background: #12322a; color: white; padding: 1.4mm 3mm; border-radius: 4px 4px 0 0;
            font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.5pt; break-after: avoid; }
.codefile .hl { border-radius: 0 0 4px 4px; margin-top: 0; }
blockquote { border-left: 3px solid #0b6e4f; margin: 2mm 0; padding: 1mm 4mm; color: #333; background: #f5f8f7; }
img.md-img { max-width: 100%; display: block; margin: 2mm auto; break-inside: avoid; }
td img.md-img { max-height: 120mm; }
figure { margin: 3mm 0 6mm; break-inside: avoid; }
figure img { width: 100%; display: block; border: 1px solid #e3e8e6; border-radius: 3px; }
figure.shot img { max-height: 225mm; width: auto; max-width: 100%; margin: 0 auto; }
figcaption { font-size: 8.8pt; color: #333; margin-top: 1.5mm; }
figcaption b { color: #12322a; }
a { color: #0b6e4f; text-decoration: none; }
.cover { height: 255mm; display: flex; flex-direction: column; justify-content: space-between; }
.cover .band { background: #0b6e4f; color: white; padding: 14mm 12mm; border-radius: 6px; }
.cover .band h1 { color: white; border: 0; font-size: 30pt; margin: 0 0 4mm; }
.cover .band p { font-size: 12pt; margin: 0; opacity: .95; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4mm; margin: 8mm 0; }
.tile { border: 1px solid #d5dcd9; border-radius: 5px; padding: 4mm; }
.tile .v { font-size: 20pt; font-weight: 600; color: #12322a; } .tile .l { font-size: 8.5pt; color: #555; }
.tile.v3 .v { color: #6a4ce2; }
.meta td { border: 0; padding: 1mm 0; font-size: 9.5pt; } .meta td:first-child { width: 38mm; color: #555; }
.toc ol { padding-left: 5mm; } .toc li { margin: 1mm 0; } .toc ol ol { font-size: 9pt; color: #444; }
.note { font-size: 8.8pt; color: #555; }
""" + HtmlFormatter(style="friendly").get_style_defs(".hl")


def build_html() -> str:
    notes = figure_notes()
    parts: list[tuple[str, str, list[tuple[str, str]]]] = []   # (part title, intro, [(chapter title, html)])

    # ---- Part 1: overview
    ch = [("Project at a glance", md_to_html(HERE / "00_project_at_a_glance.md", shift=1))]
    dia = []
    for name, _, title, cap in DIAGRAMS:
        dia.append(f'<figure><img src="{img(FIG_OUT / name)}"><figcaption><b>{html.escape(title)}.</b> {html.escape(cap)}</figcaption></figure>')
    ch.append(("Diagrams: the project in six pictures", "".join(dia)))
    parts.append(("Overview", "Definitions, dimensions, key numbers and six diagrams: the whole project in a few pages.", ch))

    # ---- Part 2: briefing
    parts.append(("Team briefing", "The story in order, how each step was done, what went wrong and how it was fixed, what made the model better, "
                  "the status board, the decision log and the viva questions.",
                  [("Team briefing", md_to_html(ROOT / "docs/TEAM_BRIEFING.md", shift=1))]))

    # ---- Part 3: figures
    ch = []
    for key, folder, title in [("1", ROOT / "ml_pipeline/figures", "Iteration 1 – the graded model"),
                               ("2", ROOT / "ml_pipeline/iteration2/figures", "Iteration 2 – upgrade experiments (information only)"),
                               ("3", ROOT / "ml_pipeline/iteration3/figures", "Iteration 3 – the honest temporal test")]:
        items = []
        for f in sorted(folder.glob("*.png")):
            note = notes[key].get(f.name, "")
            items.append(f'<figure><img src="{img(f)}"><figcaption><b>{html.escape(f.name)}</b> – {html.escape(note)}</figcaption></figure>')
        ch.append((title, f'<p class="note">{len(items)} figures from <code>{folder.relative_to(ROOT).as_posix()}/</code>; '
                          f"each note is copied from the iteration's PIPELINE.md. The number before the name is the pipeline step "
                          f"(01–02 data and EDA, 04 split, 12 evaluation, 13 error analysis, 14 final test).</p>" + "".join(items)))
    items = []
    for name, note in TASK3_FIGURES:
        items.append(f'<figure><img src="{img(TASK3_OUT / name)}"><figcaption><b>{html.escape(name)}</b> – {html.escape(note)}</figcaption></figure>')
    ch.append(("Task 3 notebook – model comparison (13 sections)",
               f'<p class="note">{len(items)} figures written by <code>notebooks/task3_model_comparison.ipynb</code> to '
               f"<code>{TASK3_OUT.relative_to(ROOT).as_posix()}/</code>. The number before the name is the notebook section. "
               "Same models and numbers as iteration 1; the test figure is drawn from the frozen test predictions.</p>" + "".join(items)))
    for title, nb_path, out_dir, figures in COURSE_FIGURES:
        items = [f'<figure><img src="{img(out_dir / name)}"><figcaption><b>{html.escape(name)}</b> – {html.escape(note)}</figcaption></figure>'
                 for name, note in figures]
        ch.append((title, f'<p class="note">{len(items)} figures written by <code>{nb_path}</code> to '
                          f"<code>{out_dir.relative_to(ROOT).as_posix()}/</code>. The number before the name is the notebook "
                          "subsection. Same data and numbers as iteration 1.</p>" + "".join(items)))
    items = [f'<figure><img src="{img(REPORT_OUT / name)}"><figcaption><b>{html.escape(name)}</b> – {html.escape(note)}</figcaption></figure>'
             for name, note in REPORT_FIGURES]
    ch.append(("Project report – whole-project summary figures",
               f'<p class="note">{len(items)} figures written by <code>{REPORT_NB}</code> to '
               f"<code>{REPORT_OUT.relative_to(ROOT).as_posix()}/</code>. The number before the name is the report "
               "subsection. Drawn from saved files and frozen predictions only.</p>" + "".join(items)))
    parts.append(("Figures", "Every figure the three pipeline iterations produced, each with the one-line explanation recorded at the time, "
                  "plus the figures written by the restructured course notebooks (Tasks 1–4) and by the project report.", ch))

    # ---- Part 4: app
    shots = [("app_1_market_board.png", "Fair value check – market board (opening page)",
              "Filters, KPIs, the scatter of Transfermarkt value against the model's fair value (blue below, gray within, red above the range), league bars and the player lists (here: most valuable). Player photos via Wikimedia Commons: Erling Haaland by Jahrenvisuals (CC BY 4.0), all others by Bryan Berlin (CC BY-SA 4.0)."),
             ("app_2_player_view.png", "Fair value check – player view",
              "One player: the range rail, the four headline numbers, the six biggest reasons as multipliers, the value history since 2018 and the data behind it."),
             ("app_3_trust.png", "Fair value check – \"Can you trust it?\"",
              "The one-time 2026 test: error against the baselines, range coverage per player type and per league, and the limits."),
             ("app_5_value_predictor.png", "Value predictor (iteration 3)",
              "A what-if: Vitinha with the same numbers at age 31. The amber value is hypothetical; the purple one is the model's recorded value."),
             ("app_6_data_explorer.png", "Data explorer",
              "Market value before and after the log (skewness 9.62 to 0.55), every column's skewness, and what the log does for a simple model. 2022-2025 data only."),
             ("app_4_estimate.png", "Estimate a value (iteration 1, the first model)",
              "A typed-in what-if player: estimate, 80% range and the SHAP reasons. Existing players can be searched too.")]
    figs = "".join(f'<figure class="shot"><img src="{img(ROOT / "report/screenshots" / f, quality=88)}"><figcaption><b>{html.escape(t)}.</b> {html.escape(c)}</figcaption></figure>'
                   for f, t, c in shots)
    parts.append(("The app", "Screenshots of all four pages (local run of the app, 22 December 2026): Fair value check, Value predictor, "
                  "Data explorer and Estimate a value. "
                  "Live: https://football-player-value-ml.streamlit.app", [("Screenshots", figs)]))

    # ---- Part 5: documents
    docs = [("README – the front page", "README.md"), ("START HERE – guide to every file", "START_HERE.md"),
            ("Final report", "report/REPORT.md"), ("Model card", "docs/MODEL_CARD.md"),
            ("Pipeline record – iteration 1", "ml_pipeline/PIPELINE.md"), ("Pipeline record – iteration 2", "ml_pipeline/iteration2/PIPELINE.md"),
            ("Pipeline record – iteration 3", "ml_pipeline/iteration3/PIPELINE.md"), ("What we changed – the change log", "WHAT_WE_CHANGED.md"),
            ("Upgrade plan (history)", "docs/history/UPGRADE_PLAN.md"), ("Day-1 baseline run (history)", "docs/history/BASELINE_RUN.md"),
            ("Documents index", "docs/README.md")]
    ch = [(t, f'<p class="note">Source: <code>{p}</code></p>' + md_to_html(ROOT / p, shift=1)) for t, p in docs]
    ch.insert(3, ("Project report – the whole project in the template layout",
                  f'<p class="note">Source: the text cells of <code>{REPORT_NB}</code>. Its code, outputs and figures are in '
                  "<code>report/project_report.pdf</code> (rebuilt by <code>report/build_pdf.py</code>); its figures are also in "
                  "the Figures part and its code cells in the Code part.</p>" + report_text_html()))
    parts.append(("Documents", "The project's main Markdown documents, in full. Not included: docs/history/PROJECT_PLAN.md "
                  "(the planning document written before the work, covering two projects) and CODE_EXPLAINED.html (open it in a browser).", ch))

    # ---- Part 6: code
    ch = []
    for title, pats in CODE_GROUPS:
        files = []
        for pat in pats:
            for f in tracked(pat):
                if f not in files:
                    files.append(f)
        blocks = "".join(code_block(f, (ROOT / f).read_text(encoding="utf-8")) for f in files)
        ch.append((title, blocks))
    nb_blocks = []
    for nb_path in NOTEBOOKS:
        nb = nbformat.read(ROOT / nb_path, as_version=4)
        cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
        text = "\n\n".join(f"# ── cell {i} ──\n{c.source.rstrip()}" for i, c in enumerate(cells, 1))
        nb_blocks.append(code_block(f"{nb_path}  ({len(cells)} code cells)", text, "python"))
    nb = nbformat.read(ROOT / REPORT_NB, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
    text = "\n\n".join(f"# ── cell {i} ──\n{c.source.rstrip()}" for i, c in enumerate(cells, 1))
    nb_blocks.append(code_block(f"{REPORT_NB}  ({len(cells)} code cells)", text, "python"))
    ch.append(("Course notebooks and project report (code cells)", '<p class="note">The code cells of the four graded notebooks '
               'and of the project report, in order. '
               "Outputs and text cells are in the notebooks themselves.</p>" + "".join(nb_blocks)))
    parts.append(("Code", "Every Python file of the project (git-tracked), the code cells of the four course notebooks and of the "
                  "project report, and the "
                  "configuration files, with line numbers. Not included: the explanation texts of the code explainer and the original "
                  "project's files.", ch))

    # ---- table of contents + body
    toc, body = [], []
    for pi, (ptitle, pintro, chapters) in enumerate(parts, 1):
        pid = f"part{pi}"
        sub = "".join(f'<li><a href="#{pid}c{ci}">{html.escape(t)}</a></li>' for ci, (t, _) in enumerate(chapters, 1))
        toc.append(f'<li><a href="#{pid}"><b>Part {pi} · {html.escape(ptitle)}</b></a><ol>{sub}</ol></li>')
        body.append(f'<div class="part-title"><div class="num">PART {pi}</div><h1 id="{pid}">{html.escape(ptitle)}</h1><p>{html.escape(pintro)}</p></div>')
        for ci, (t, h) in enumerate(chapters, 1):
            body.append(f'<div class="chapter"><div class="chhead"><h2 class="ch" id="{pid}c{ci}">{html.escape(t)}</h2></div>{h}</div>')

    today = date.today().isoformat()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!docs/TEAM_HANDBOOK.pdf"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:   # built before the commit that will contain it
        commit += "</code> plus the changes committed together with this PDF<code>"
    cover = f"""
<section class="cover">
 <div>
  <div class="band"><h1>Football Player Market Value</h1>
   <p>Team handbook – the whole project in one file: definitions, story, decisions, figures, app and all the code</p></div>
  <div class="tiles">
   <div class="tile"><div class="v">0.733</div><div class="l">Iteration 1 test R² (graded model, scored once)</div></div>
   <div class="tile"><div class="v">46.4%</div><div class="l">Iteration 1 median error</div></div>
   <div class="tile v3"><div class="v">25.2%</div><div class="l">Iteration 3 median error on the 2026 test (once)</div></div>
   <div class="tile v3"><div class="v">0.876</div><div class="l">Iteration 3 R² · copy-last-year baseline 33.3%</div></div>
  </div>
  <table class="meta">
   <tr><td>Live app</td><td><a href="https://football-player-value-ml.streamlit.app">football-player-value-ml.streamlit.app</a></td></tr>
   <tr><td>Repository</td><td><a href="https://github.com/aaaah969/football-player-value-ml">github.com/aaaah969/football-player-value-ml</a></td></tr>
   <tr><td>Built</td><td>{today} from commit <code>{commit}</code> by <code>docs/team_handbook/build_handbook.py</code></td></tr>
   <tr><td>Course</td><td>Machine Learning – Project B</td></tr>
  </table>
 </div>
 <div class="toc"><h2>Contents</h2><ol>{"".join(toc)}</ol></div>
</section>"""
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Team handbook – Football Player Market Value</title><style>{CSS}</style></head><body>{cover}{"".join(body)}</body></html>'


# =========================================================================== print to PDF (Chrome DevTools protocol)
def find_browser() -> str:
    for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              "/usr/bin/google-chrome", "/usr/bin/chromium", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]:
        if Path(p).exists():
            return p
    sys.exit("Google Chrome or Microsoft Edge is needed to print the PDF")


def print_pdf(html_path: Path, pdf_path: Path):
    from tornado.ioloop import IOLoop
    from tornado.websocket import websocket_connect
    port = 9339
    prof = BUILD / "browser-profile"
    proc = subprocess.Popen([find_browser(), "--headless=new", "--disable-gpu", f"--remote-debugging-port={port}",
                             f"--user-data-dir={prof}", "--allow-file-access-from-files", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    page = None
    for _ in range(80):
        try:
            page = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")) if t["type"] == "page")
            break
        except Exception:
            time.sleep(0.25)
    footer = ('<div style="font-size:7pt;width:100%;padding:0 14mm;color:#777;display:flex;justify-content:space-between;">'
              '<span>Football Player Market Value – team handbook</span>'
              '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')

    async def run():
        ws = await websocket_connect(page["webSocketDebuggerUrl"], max_message_size=1024 * 2**20)
        n = 0

        async def cmd(method, **params):
            nonlocal n
            n += 1; mid = n
            await ws.write_message(json.dumps({"id": mid, "method": method, "params": params}))
            while True:
                msg = json.loads(await ws.read_message())
                if msg.get("id") == mid:
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    return msg.get("result", {})

        await cmd("Page.enable")
        await cmd("Page.navigate", url=html_path.as_uri())
        for _ in range(240):
            r = await cmd("Runtime.evaluate", expression="document.readyState === 'complete' && [...document.images].every(i => i.complete)",
                          returnByValue=True)
            if r["result"].get("value"):
                break
            time.sleep(0.5)
        async def pdf(tagged: bool) -> bytes:
            r = await cmd("Page.printToPDF", printBackground=True, preferCSSPageSize=True, displayHeaderFooter=True,
                          headerTemplate="<div></div>", footerTemplate=footer, generateDocumentOutline=tagged,
                          generateTaggedPDF=tagged, transferMode="ReturnAsBase64")
            return base64.b64decode(r["data"])

        tagged = await pdf(True)               # has the clickable outline (bookmarks) but is ~3x larger
        try:
            import pymupdf                     # optional: copy the outline onto a small untagged print
        except ImportError:
            pdf_path.write_bytes(tagged)
        else:
            toc = []
            for lvl, title, page_no in pymupdf.open(stream=tagged, filetype="pdf").get_toc():
                half = len(title) // 2         # Chrome sometimes repeats a heading's text: "AbcAbc" -> "Abc"
                if len(title) % 2 == 0 and title[:half] == title[half:]:
                    title = title[:half]
                if lvl <= 3:
                    toc.append([lvl, title, page_no])
            doc = pymupdf.open(stream=await pdf(False), filetype="pdf")
            doc.set_toc(toc)
            doc.set_metadata({"title": "Football Player Market Value – team handbook", "author": "Project B team",
                              "subject": "Machine Learning course project", "creator": "docs/team_handbook/build_handbook.py"})
            pdf_path.write_bytes(doc.tobytes(garbage=4, deflate=True, clean=True))
        ws.close()

    try:
        IOLoop.current().run_sync(run, timeout=900)
    finally:
        proc.kill()


def main():
    make_diagrams()
    BUILD.mkdir(parents=True, exist_ok=True)
    html_path = BUILD / "handbook.html"
    html_path.write_text(build_html(), encoding="utf-8")
    print_pdf(html_path, PDF)
    print(f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
