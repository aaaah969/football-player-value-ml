"""Automated EDA report: skewness and kurtosis with transformations, pairplot, PCA and player clusters.

Run from the repo root (about 30 s):  python scripts/build_eda_report.py
Reads only the development snapshots (data/processed/it3_dev.csv.gz, 2022-2025). The locked 2026 test snapshot is
never opened, so nothing here can leak into the test result. It describes the data; the saved model is not changed.

Writes
  report/eda_report.html                 the report, one self-contained file (figures embedded, no internet needed)
  report/report_output/figures/6_*.png   its figures
  models/eda_summary.json                every number and histogram behind the app page "Data explorer"
  models/eda_players_2025.csv.gz         1,500 random 2025 players with PCA position and cluster (dots in the app)
"""
from __future__ import annotations

import base64
import json
import sys
from html import escape
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import yeojohnson  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import PowerTransformer, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features_v3 as F3  # noqa: E402

DEV = ROOT / "data" / "processed" / "it3_dev.csv.gz"
FIGURES = ROOT / "report" / "report_output" / "figures"
REPORT = ROOT / "report" / "eda_report.html"
SUMMARY = ROOT / "models" / "eda_summary.json"
PLAYERS = ROOT / "models" / "eda_players_2025.csv.gz"

SEED = 42
N_DOTS = 1500                       # players drawn as dots (all players are used for every number)
SKEW_LIMIT = 0.5                    # |skewness| up to 0.5 = roughly symmetric, keep the column as it is
TARGET = "market_value_eur"
LABELS = {
    TARGET: "Market value (€)", "age": "Age", "height_in_cm": "Height (cm)", "games": "Games, last 12 months",
    "minutes": "Minutes, last 12 months", "goals": "Goals, last 12 months", "assists": "Assists, last 12 months",
    "yellow": "Yellow cards, last 12 months", "goals_per90": "Goals per 90 min", "assists_per90": "Assists per 90 min",
    "minutes_share": "Share of minutes played", "prev_log_value": "Last known value (log)",
    "prev_days_old": "Age of last known value (days)", "prev_peak_log_value": "Peak past value (log)",
    "prev_n_valuations": "Number of past valuations", "prev_log_value_1y_before": "Value a year before that (log)",
    "prev_trend_1y": "Value trend over a year (log)", "games_y2": "Games, year before",
    "minutes_y2": "Minutes, year before", "goals_y2": "Goals, year before", "assists_y2": "Assists, year before",
    "career_games": "Career games", "career_minutes": "Career minutes", "career_years": "Career length (years)",
    "min12_domestic_league": "League minutes", "min12_domestic_cup": "Domestic cup minutes",
    "min12_international_cup": "International cup minutes",
    "min12_national_team_competition": "National team minutes", "min12_other": "Other minutes",
    "club_ppg": "Club points per game", "club_gd_pg": "Club goal difference per game",
    "club_last_pos": "Club's last league position", "teammates_mean_log_value_1y": "Teammates' mean past value (log)",
    "teammates_n_valued": "Teammates with a past value",
}
TRANSFORMS = {"raw": "No change", "sqrt": "Square root", "log1p": "log(1 + x)", "yeo_johnson": "Yeo-Johnson"}
# One dot per player. Club results are left out: they are missing for a third of the players.
PCA_COLS = ["age", "games", "minutes_share", "goals_per90", "assists_per90", "career_minutes",
            "min12_international_cup", "prev_log_value", "teammates_mean_log_value_1y"]
PAIR_COLS = [TARGET, "age", "games", "goals", "career_minutes", "prev_log_value"]
PAIR_LOG = [TARGET, "games", "goals", "career_minutes"]          # drawn as log(1 + x)
K_RANGE = range(2, 8)
COLORS = ["#7C3AED", "#00806A", "#C27C00"]                       # validated on white, all pairs
INK, MUTED, GRID = "#1f1f23", "#62626b", "#e4e4e8"


# --------------------------------------------------------------------------- data
def load_dev() -> pd.DataFrame:
    d = pd.read_csv(DEV, parse_dates=["ref_date"])
    if d["ref_date"].dt.year.max() >= F3.TEST_YEAR:
        raise SystemExit("The development file contains the locked test year; stopping.")
    d[TARGET] = np.expm1(d["log_value"])
    return d


# --------------------------------------------------------------------------- 1. shape of each column
def transformed(x: pd.Series, how: str) -> np.ndarray | None:
    """The column after one transformation, or None where it is not defined (negative values)."""
    v = x.dropna().to_numpy(dtype=float)
    if how == "raw":
        return v
    if how in ("sqrt", "log1p"):
        return None if v.min() < 0 else (np.sqrt(v) if how == "sqrt" else np.log1p(v))
    return yeojohnson(v)[0]


def shape(v: np.ndarray) -> dict:
    s = pd.Series(v)
    return {"skew": round(float(s.skew()), 3), "kurtosis": round(float(s.kurt()), 3)}   # excess: normal = 0


def histogram(v: np.ndarray, bins: int = 40) -> dict:
    counts, edges = np.histogram(v, bins=bins)
    return {"edges": [float(f"{e:.6g}") for e in edges], "counts": counts.tolist()}


def shape_table(d: pd.DataFrame) -> list[dict]:
    rows = []
    for col in [TARGET, *F3.NUM_COLS]:
        x = d[col]
        row = {"column": col, "label": LABELS[col], "missing_pct": round(float(x.isna().mean() * 100), 1),
               "zero_pct": round(float((x == 0).mean() * 100), 1), "median": round(float(x.median()), 3),
               "min": round(float(x.min()), 3), "max": round(float(x.max()), 3)}
        if x.nunique() < 2:
            rows.append({**row, "constant": True, "transforms": {}, "histograms": {}, "best": "raw"})
            continue
        versions = {k: v for k in TRANSFORMS if (v := transformed(x, k)) is not None}
        stats = {k: shape(v) for k, v in versions.items()}
        best = "raw" if abs(stats["raw"]["skew"]) <= SKEW_LIMIT else min(stats, key=lambda k: abs(stats[k]["skew"]))
        rows.append({**row, "constant": False, "transforms": stats, "best": best,
                     "histograms": {k: histogram(v) for k, v in versions.items()}})
    return rows


def linear_check(d: pd.DataFrame) -> list[dict]:
    """Does it matter? A plain linear model trained on 2022-2024 and checked on 2025, with and without the logs."""
    year = d["ref_date"].dt.year
    cols = [c for c in F3.NUM_COLS if d[c].nunique() > 1]
    tr, va = d[year < 2025], d[year == 2025]

    def score(power: bool, log_target: bool) -> float:
        steps = [SimpleImputer(strategy="median")] + ([PowerTransformer(standardize=False)] if power else [])
        model = make_pipeline(*steps, StandardScaler(), RidgeCV(np.logspace(-2, 4, 13)))
        model.fit(tr[cols], tr["log_value"] if log_target else tr[TARGET])
        pred = model.predict(va[cols])
        pred = np.expm1(pred) if log_target else pred
        return round(float(np.median(np.abs(pred - va[TARGET]) / va[TARGET]) * 100), 1)

    return [{"setup": "Raw value, raw inputs", "median_error_pct": score(False, False)},
            {"setup": "Log value, raw inputs", "median_error_pct": score(False, True)},
            {"setup": "Log value, transformed inputs", "median_error_pct": score(True, True)}]


# --------------------------------------------------------------------------- 2. PCA and clusters (2025 snapshot)
def cluster_name(r: dict) -> str:
    """A readable name from the group's own profile."""
    if r["games"] < 3:
        return "Few or no recorded matches"
    return "Regulars with international cups" if r["intl_cup_minutes"] >= 100 else "Domestic regulars"


def pca_and_clusters(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    s = d[d["ref_date"].dt.year == 2025].reset_index(drop=True)
    prep = make_pipeline(SimpleImputer(strategy="median"), PowerTransformer(standardize=False), StandardScaler())
    X = prep.fit_transform(s[PCA_COLS])
    pca = PCA(random_state=SEED).fit(X)
    Z = pca.transform(X)

    fits = {k: KMeans(k, n_init=10, random_state=SEED).fit_predict(X) for k in K_RANGE}
    sil = {k: round(float(silhouette_score(X, lab, sample_size=6000, random_state=SEED)), 3)
           for k, lab in fits.items()}
    k = max(sil, key=sil.get)
    # cluster numbers from k-means are arbitrary: order by minutes played, then name from the profile
    lab = pd.Series(fits[k])
    order = s.groupby(lab)["minutes"].mean().sort_values(ascending=False).index.tolist()
    s["cluster"] = lab.map({old: new for new, old in enumerate(order)})
    s["pc1"], s["pc2"] = Z[:, 0].round(3), Z[:, 1].round(3)
    g = s.groupby("cluster")
    profile = pd.DataFrame({
        "players": g.size(), "median_value_eur": g[TARGET].median().round(0), "age": g["age"].median().round(1),
        "games": g["games"].median(), "goals": g["goals"].mean().round(1),
        "intl_cup_minutes": g["min12_international_cup"].mean().round(0),
        "career_minutes": g["career_minutes"].median().round(0)}).reset_index()
    profile["name"] = [cluster_name(r) for r in profile.to_dict("records")]
    if profile["name"].duplicated().any():                      # new data may need new names
        profile["name"] = [f"Group {i + 1}" for i in profile["cluster"]]
    return s, {
        "columns": PCA_COLS, "explained": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "loadings": [{"column": c, "label": LABELS[c], "pc1": round(float(a), 3), "pc2": round(float(b), 3)}
                     for c, a, b in zip(PCA_COLS, pca.components_[0], pca.components_[1])],
        "silhouette": {str(i): v for i, v in sil.items()}, "k": int(k), "players": len(s),
        "clusters": profile.to_dict("records")}


# --------------------------------------------------------------------------- 3. figures
def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "figure.dpi": 150})


def save(fig, name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return name


def fig_transforms(shapes: list[dict]) -> str:
    """Before and after, for the target and three typical inputs."""
    cols = [TARGET, "minutes", "career_minutes", "goals"]
    rows = {r["column"]: r for r in shapes}
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.8))
    for j, c in enumerate(cols):
        for i, how in enumerate(("raw", "log1p")):
            h, t = rows[c]["histograms"][how], rows[c]["transforms"][how]
            e = np.array(h["edges"])
            axes[i, j].bar(e[:-1], h["counts"], width=np.diff(e), align="edge", color="#8d8d96" if i == 0 else COLORS[0],
                           edgecolor="white", linewidth=0.4)
            axes[i, j].set_title(LABELS[c] if i == 0 else "after log(1 + x)")
            axes[i, j].set_yticks([])
            axes[i, j].text(0.98, 0.93, f"skewness {t['skew']:.2f}\nkurtosis {t['kurtosis']:.2f}", ha="right", va="top",
                            transform=axes[i, j].transAxes, color=INK)
    fig.tight_layout()
    return save(fig, "6_1_skewness_before_after.png")


def fig_correlation(d: pd.DataFrame) -> tuple[str, pd.Series]:
    cols = [c for c in F3.NUM_COLS if d[c].nunique() > 1]
    rho = d[cols].corrwith(d["log_value"], method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([LABELS[c] for c in rho.index], rho.values, color=COLORS[0], height=0.62)
    ax.axvline(0, color=MUTED, lw=0.8)
    for y, v in enumerate(rho.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), y, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.set(xlabel="Spearman correlation with market value", xlim=(min(rho.min() - 0.1, -0.1), 1))
    ax.tick_params(axis="y", length=0)
    return save(fig, "6_2_correlation_with_value.png"), rho


def pair_values(s: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: np.log1p(s[c]) if c in PAIR_LOG else s[c] for c in PAIR_COLS})


def fig_pairplot(dots: pd.DataFrame, names: list[str]) -> str:
    v = pair_values(dots)
    n = len(PAIR_COLS)
    short = {TARGET: "Market value", "games": "Games", "goals": "Goals", "career_minutes": "Career minutes",
             "prev_log_value": "Last known value", "age": "Age"}
    logged = [*PAIR_LOG, "prev_log_value"]
    fig, axes = plt.subplots(n, n, figsize=(12, 12))
    for i, y in enumerate(PAIR_COLS):
        for j, x in enumerate(PAIR_COLS):
            ax = axes[i, j]
            for c in reversed(range(len(names))):
                m = dots["cluster"] == c
                if i == j:
                    ax.hist(v.loc[m, x].dropna(), bins=24, range=(v[x].min(), v[x].max()), color=COLORS[c],
                            histtype="step", lw=1.4, density=True)
                else:
                    ax.scatter(v.loc[m, x], v.loc[m, y], s=5, color=COLORS[c], alpha=0.45, linewidths=0)
            ax.set_xticks([]), ax.set_yticks([])
            if i == n - 1:
                ax.set_xlabel(short[x] + (" (log)" if x in logged else ""))
            if j == 0:
                ax.set_ylabel(short[y] + (" (log)" if y in logged else ""))
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[c], label=nm) for c, nm in enumerate(names)]
    fig.legend(handles=handles, loc="upper center", ncol=len(names), frameon=False, bbox_to_anchor=(0.5, 0.915))
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    return save(fig, "6_3_pairplot.png")


def fig_pca(dots: pd.DataFrame, pca: dict) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), width_ratios=[1.5, 1.2, 0.8])
    for c in reversed(pca["clusters"]):
        m = dots["cluster"] == c["cluster"]
        axes[0].scatter(dots.loc[m, "pc1"], dots.loc[m, "pc2"], s=9, alpha=0.55, linewidths=0,
                        color=COLORS[c["cluster"]], label=c["name"])
    e = pca["explained"]
    axes[0].set(title="Players on the first two components", xlabel=f"PC1 ({e[0]:.0%} of the variance)",
                ylabel=f"PC2 ({e[1]:.0%})")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8, markerscale=1.6, ncol=2)
    L = pd.DataFrame(pca["loadings"]).iloc[::-1]
    y = np.arange(len(L))
    axes[1].barh(y + 0.19, L["pc1"], height=0.34, color=COLORS[0], label="PC1")
    axes[1].barh(y - 0.19, L["pc2"], height=0.34, color=COLORS[1], label="PC2")
    axes[1].axvline(0, color=MUTED, lw=0.8)
    axes[1].set_yticks(y, L["label"], fontsize=7.5)
    axes[1].set_title("What the components are made of")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    sil = pca["silhouette"]
    axes[2].plot(list(sil), list(sil.values()), color=MUTED, lw=2, marker="o", ms=5)
    axes[2].plot(str(pca["k"]), sil[str(pca["k"])], marker="o", ms=9, color=COLORS[0])
    axes[2].annotate(f"{sil[str(pca['k'])]:.2f}", (str(pca["k"]), sil[str(pca["k"])]), xytext=(8, 4),
                     textcoords="offset points", fontweight="bold")
    axes[2].set(title="Silhouette score", xlabel="number of clusters", ylim=(0, max(sil.values()) * 1.2))
    fig.tight_layout()
    return save(fig, "6_4_pca_clusters.png")


# --------------------------------------------------------------------------- 4. the HTML page
def table(rows: list[list[str]], head: list[str]) -> str:
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def img(name: str, alt: str) -> str:
    b64 = base64.b64encode((FIGURES / name).read_bytes()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{b64}">'


def num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}"


def alerts(d: pd.DataFrame, shapes: list[dict]) -> list[list[str]]:
    out = []
    for r in shapes:
        if r["constant"]:
            out.append([r["label"], "Constant", "one single value in every row, so it carries no information"])
            continue
        if r["missing_pct"] >= 5:
            out.append([r["label"], "Missing", f"{r['missing_pct']:.0f}% of the rows are empty"])
        if abs(r["transforms"]["raw"]["skew"]) >= 3:
            out.append([r["label"], "Strong skew", f"skewness {r['transforms']['raw']['skew']:.1f}, "
                                                   f"kurtosis {r['transforms']['raw']['kurtosis']:.0f}"])
        if r["zero_pct"] >= 60:
            out.append([r["label"], "Many zeros", f"{r['zero_pct']:.0f}% of the rows are 0"])
    dup = int(d.duplicated(["player_id", "ref_date"]).sum())
    out.append(["Rows", "Duplicates", f"{dup} repeated player-and-date pairs"])
    return out


def write_report(d: pd.DataFrame, shapes: list[dict], linear: list[dict], pca: dict, figs: dict, rho: pd.Series) -> None:
    by = {r["column"]: r for r in shapes}
    t = by[TARGET]["transforms"]
    e, names = pca["explained"], pca["clusters"]
    skewed = [r for r in shapes if not r["constant"] and abs(r["transforms"]["raw"]["skew"]) > SKEW_LIMIT]
    usable = [r for r in shapes if not r["constant"]]
    no_games = by["games"]["zero_pct"]
    shape_rows = [[r["label"], *(("-",) * 5)] if r["constant"] else
                  [r["label"], f"{r['transforms']['raw']['skew']:.2f}", f"{r['transforms']['raw']['kurtosis']:.2f}",
                   *(f"{r['transforms'][k]['skew']:.2f}" if k in r["transforms"] else "-" for k in ("sqrt", "log1p", "yeo_johnson")),
                   ] for r in shapes]
    for row, r in zip(shape_rows, shapes):
        row.append("Constant" if r["constant"] else TRANSFORMS[r["best"]])
    biggest = names[0]
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Automated EDA report: football player market values</title>
<style>
body {{ font: 15px/1.55 system-ui, "Segoe UI", Arial, sans-serif; color: {INK}; margin: 0; background: #fff; }}
main {{ max-width: 1020px; margin: 0 auto; padding: 32px 20px 64px; }}
h1 {{ font-size: 28px; margin: 0 0 4px; }} h2 {{ font-size: 20px; margin: 40px 0 8px; }}
p {{ max-width: 75ch; }} .muted {{ color: {MUTED}; }} img {{ width: 100%; height: auto; margin: 8px 0; }}
.wrap {{ overflow-x: auto; }} table {{ border-collapse: collapse; font-size: 13.5px; margin: 8px 0; }}
th, td {{ text-align: left; padding: 5px 14px 5px 0; border-bottom: 1px solid {GRID}; font-variant-numeric: tabular-nums; }}
th {{ color: {MUTED}; font-weight: 600; }} li {{ margin: 4px 0; max-width: 75ch; }}
</style></head><body><main>
<h1>Automated EDA report</h1>
<p class="muted">Football player market values, {len(d):,} player rows on 12 June 2022 to 2025. Built by
<code>python scripts/build_eda_report.py</code>. The locked 2026 test snapshot is not opened.</p>

<h2>Main findings</h2>
<ul>
<li><b>Market value is extremely skewed.</b> Skewness {t['raw']['skew']:.2f} and excess kurtosis {t['raw']['kurtosis']:.0f}
(a normal curve has 0 and 0). After log(1 + x) they fall to {t['log1p']['skew']:.2f} and {t['log1p']['kurtosis']:.2f}.</li>
<li><b>The log matters for the target.</b> A simple linear model checked on 2025 has a median error of
{linear[0]['median_error_pct']:.0f}% on raw euros and {linear[1]['median_error_pct']:.0f}% on log euros. Transforming the
inputs too gave {linear[2]['median_error_pct']:.0f}%, so it did not help.</li>
<li><b>{no_games:.0f}% of the rows have no recorded match</b> in the last 12 months. No transformation can make a
column with that many zeros symmetric.</li>
<li><b>Two components keep {e[0] + e[1]:.0%} of the variance</b> of {len(pca['columns'])} columns, and k-means finds
{pca['k']} groups with median values from €{min(c['median_value_eur'] for c in names) / 1e6:.2f}M to
€{max(c['median_value_eur'] for c in names) / 1e6:.1f}M.</li>
</ul>

<h2>1. Automatic data checks</h2>
{table(alerts(d, shapes), ["Column", "Check", "Result"])}

<h2>2. Skewness, kurtosis and transformations</h2>
<p>Skewness measures how lopsided a column is (0 = symmetric). Excess kurtosis measures how heavy its tails are
(0 = like a normal curve). {len(skewed)} of {len(usable)} usable columns are outside ±{SKEW_LIMIT}. For those,
the last column names the transformation that brings skewness closest to 0.</p>
{img(figs['transforms'], 'Histograms of four columns before and after the log')}
{table(shape_rows, ["Column", "Skewness", "Kurtosis", "Skew, square root", "Skew, log(1 + x)", "Skew, Yeo-Johnson", "Closest to 0"])}
<p><b>Does it change the result?</b> Linear model trained on 2022 to 2024, checked on 2025:</p>
{table([[r['setup'], f"{r['median_error_pct']:.1f}%"] for r in linear], ["Setup", "Median error"])}
<p>The final model therefore learns the log of the value. Its inputs stay as they are: LightGBM splits on order only,
so a log or a square root of an input would not change which players a split can separate.</p>

<h2>3. Correlation with market value</h2>
<p>Spearman correlation compares rankings, so skewness does not distort it. The strongest link is
{LABELS[rho.idxmax()].lower()} ({rho.max():.2f}).</p>
{img(figs['corr'], 'Bar chart of the correlation of each column with market value')}

<h2>4. Pairplot</h2>
<p>Each dot is one of {N_DOTS:,} random players from the 2025 snapshot, colored by the groups of section 5. The diagonal
shows each column's distribution per group.</p>
{img(figs['pair'], 'Pairplot of six columns colored by player group')}

<h2>5. PCA and player groups</h2>
<p>{pca['players']:,} players of the 2025 snapshot, one row each. {len(pca['columns'])} columns were filled with the median
where missing, made more symmetric with Yeo-Johnson and standardized. Market value itself was not used, so the value
differences below are a result, not an input. k-means was tried with 2 to 7 groups and the highest silhouette score won
({pca['silhouette'][str(pca['k'])]:.2f} for {pca['k']} groups).</p>
{img(figs['pca'], 'Players on two principal components, component weights and silhouette scores')}
{table([[c['name'], f"{c['players']:,}", f"€{c['median_value_eur'] / 1e6:.2f}M", f"{c['age']:.0f}", f"{c['games']:.0f}",
         f"{c['goals']:.1f}", f"{c['intl_cup_minutes']:.0f}"] for c in names],
       ["Group", "Players", "Median value", "Median age", "Median games", "Mean goals", "Mean int. cup minutes"])}
<p>PC1 is mostly playing time and output. PC2 is mostly age and past value. The groups describe the data; the model does not use them.
A silhouette of {pca['silhouette'][str(pca['k'])]:.2f} means the groups overlap at their edges. "{escape(biggest['name'])}" is the
smallest and most valuable one.</p>

<h2>6. Column profile</h2>
{table([[r['label'], r['column'], f"{r['missing_pct']:.1f}%", f"{r['zero_pct']:.1f}%", num(r['min']), num(r['median']),
         num(r['max'])] for r in shapes], ["Column", "Name in the data", "Missing", "Zeros", "Minimum", "Median", "Maximum"])}
</main></body></html>
"""
    REPORT.write_text(html, encoding="utf-8")


def main() -> None:
    style()
    d = load_dev()
    shapes, linear = shape_table(d), linear_check(d)
    s, pca = pca_and_clusters(d)
    dots = s.sample(N_DOTS, random_state=SEED).sort_values("player_id")
    corr_fig, rho = fig_correlation(d)
    figs = {"transforms": fig_transforms(shapes), "corr": corr_fig,
            "pair": fig_pairplot(dots, [c["name"] for c in pca["clusters"]]), "pca": fig_pca(dots, pca)}
    write_report(d, shapes, linear, pca, figs, rho)

    SUMMARY.write_text(json.dumps({"rows": len(d), "years": [2022, 2025], "transform_names": TRANSFORMS, "columns": shapes,
                                   "linear_check": linear, "pca": pca}, ensure_ascii=False), encoding="utf-8")
    keep = ["player_id", "name", "position", "cluster", "pc1", "pc2", *PAIR_COLS]
    dots[keep].round(3).to_csv(PLAYERS, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Wrote {REPORT.relative_to(ROOT)}, 4 figures, {SUMMARY.relative_to(ROOT)} and {PLAYERS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
