"""Build docs/CODE_EXPLAINED.html: every piece of ML code in this project, next to its explanation.

    python docs/code_explainer/build.py

The code shown is read from the real files at build time, so the page always matches the repo.
Explanations live in content_py.py (Python files) and content_nb.py (notebook cells); the viva prep section in content_viva.py. The build fails if
a line of a covered file, or a notebook code cell, has no explanation, or if an anchor no longer matches.
"""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import date
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from content_nb import NB  # noqa: E402
from content_py import EXCERPTS, PY  # noqa: E402
from content_viva import CHEAT, COMPARISONS, QA  # noqa: E402

OUT = ROOT / "docs" / "CODE_EXPLAINED.html"
FORMATTER = HtmlFormatter(style="friendly", nowrap=True)


# ----------------------------------------------------------------------------- text helpers
def md(text: str) -> str:
    """Tiny markup: '- ' bullets, '1. ' numbered lines, `code`, **bold**; other lines are paragraphs."""
    def inline(s: str) -> str:
        s = html.escape(s, quote=False)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)

    out, mode = [], None
    for raw in text.strip().splitlines():
        line = raw.strip()
        kind = "ul" if line.startswith("- ") else "ol" if re.match(r"^\d+\. ", line) else None
        if kind != mode:
            if mode:
                out.append(f"</{mode}>")
            if kind:
                out.append(f"<{kind}>")
            mode = kind
        if kind == "ul":
            out.append(f"<li>{inline(line[2:])}</li>")
        elif kind == "ol":
            item = re.sub(r"^\d+\. ", "", line)
            out.append(f"<li>{inline(item)}</li>")
        elif line:
            out.append(f"<p>{inline(line)}</p>")
    if mode:
        out.append(f"</{mode}>")
    return "".join(out)


def code_html(lines: list[str], start: int | None) -> str:
    body = highlight("".join(lines) or "\n", PythonLexer(), FORMATTER)
    if start is None:
        return f'<pre class="code"><span class="src">{body}</span></pre>'
    nums = "\n".join(str(i) for i in range(start, start + len(lines)))
    return f'<pre class="code"><span class="ln">{nums}</span><span class="src">{body}</span></pre>'


def row(code: str, expl: str) -> str:
    return f'<div class="row"><div class="c">{code}</div><div class="e">{md(expl)}</div></div>'


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# ----------------------------------------------------------------------------- blocks
def py_blocks(rel: str, spec: list) -> list[str]:
    lines = (ROOT / rel).read_text(encoding="utf-8").splitlines(keepends=True)
    starts, pos = [], 0
    for anchor, _ in spec:
        for i in range(pos, len(lines)):
            hit = lines[i].startswith(anchor[1:]) if anchor.startswith("^") else anchor in lines[i]
            if hit:
                starts.append(i)
                pos = i + 1
                break
        else:
            raise SystemExit(f"{rel}: anchor not found (or out of order): {anchor!r}")
    first_code = next(i for i, l in enumerate(lines) if l.strip())
    if starts[0] > first_code:
        raise SystemExit(f"{rel}: lines 1-{starts[0]} have no explanation")
    rows = []
    for k, (start, (_, text)) in enumerate(zip(starts, spec)):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        chunk = lines[start:end]
        while chunk and not chunk[-1].strip():
            chunk = chunk[:-1]
        rows.append(row(code_html(chunk, start + 1), text))
    return rows


def excerpt_blocks(rel: str, spec: list) -> list[str]:
    lines = (ROOT / rel).read_text(encoding="utf-8").splitlines(keepends=True)
    rows = []
    for start_a, end_a, text in spec:
        s = next((i for i, l in enumerate(lines) if start_a in l), None)
        e = next((i for i in range((s or 0) + 1, len(lines)) if end_a in lines[i]), None)
        if s is None or e is None:
            raise SystemExit(f"{rel}: excerpt anchors not found: {start_a!r} / {end_a!r}")
        chunk = lines[s:e]
        while chunk and not chunk[-1].strip():
            chunk = chunk[:-1]
        rows.append(row(code_html(chunk, s + 1), text))
    return rows


def nb_blocks(name: str, spec: list) -> list[str]:
    nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    given = [i for i, _, _ in spec]
    if sorted(given) != sorted(cells) or len(set(given)) != len(given):
        raise SystemExit(f"{name}: explained cells {sorted(given)} != code cells {sorted(cells)}")
    rows = []
    for n, (i, anchor, text) in enumerate(spec, start=1):
        if anchor not in cells[i]:
            raise SystemExit(f"{name} cell {i}: anchor {anchor!r} not found")
        src = cells[i].splitlines(keepends=True)
        if src and not src[-1].endswith("\n"):
            src[-1] += "\n"
        label = f'<div class="cell-tag">cell {n} of {len(spec)} · notebook cell [{i}]</div>'
        rows.append(row(label + code_html(src, None), text))
    return rows


# ----------------------------------------------------------------------------- page content
NOTEBOOKS = [
    ("task1_data_cleaning_eda", "Task 1 – Data preparation & EDA",
     "Load the raw players → choose the 18,404 players in scope → clean them with a reason for every rule → find and treat outliers (log target) → explore the data (univariate, bivariate, correlation, VIF, groupBy). Output: <code>data/processed/players_task1_clean.csv</code>."),
    ("task2_features_preprocessing", "Task 2 – Feature engineering & preprocessing",
     "Build 26 leak-free features (age, contract, last-12-month form) → split 80/20 once with the test set locked → learn preprocessing on train only (26 features → 133 columns) → check and save. Outputs: <code>task2_train/test.csv</code>, the preprocessor, the feature info."),
    ("task3_model_comparison", "Task 3 – Model research, validation & comparison",
     "Dummy, Ridge, Random Forest and HistGB in identical pipelines → 5-fold CV with defaults → tuning → comparison → winner (HistGB) → error analysis → the single test run → save and reload."),
    ("task4_reliability_explainability", "Task 4 – Reliability & explainability",
     "80% prediction ranges (3 methods compared, conformal chosen) → calibration → SHAP global, dependence and local explanations → the 10 worst misses → bias by league and nationality. Training set only."),
]
GROUPS = [
    ("src/ – the notebooks as reusable modules", ["src/__init__.py", "src/config.py", "src/data.py", "src/features.py",
                                                  "src/train.py", "src/evaluate.py"]),
    ("app/ – the Streamlit app", ["app/predictor.py", "app/streamlit_app.py", "app/app_pages/estimate.py"]),
    ("scripts/ – one-command tools", ["scripts/run_all.py", "scripts/build_app_schema.py", "scripts/feature_ablation.py",
                                      "scripts/smoke_test.py"]),
    ("tests/ – automatic checks", ["tests/test_predictor.py", "tests/test_src.py"]),
]
FILE_PURPOSE = {
    "src/__init__.py": "Marks <code>src/</code> as a package and lists its modules.",
    "src/config.py": "All paths and settings in one place.",
    "src/data.py": "Load data, Task 1 cleaning, rebuild and verify the frozen split.",
    "src/features.py": "Task 2 features and the preprocessing recipe.",
    "src/train.py": "Task 3: cross-validation of every model on train, tuning, save the winner.",
    "src/evaluate.py": "The only reader of the test set; shows the single frozen result.",
    "app/predictor.py": "All app logic: load, validate, build features, predict, explain.",
    "app/streamlit_app.py": "Entry point: navigation between the four pages.",
    "app/app_pages/estimate.py": "Page Estimate a value: estimate tab and how-the-model-works tab.",
    "app/app_pages/fair_value_check.py": "Page Fair value check (iteration 3; not covered line by line here): logic in "
                                         "<code>app/fair_value.py</code> and <code>app/fv_charts.py</code>, 17 tests.",
    "app/app_pages/value_predictor.py": "Page Value predictor (iteration 3; not covered line by line here): logic in "
                                        "<code>src/predictor.py</code> and <code>src/feature_inputs.py</code>.",
    "app/app_pages/data_explorer.py": "Page Data explorer (not covered line by line here): logic in <code>app/eda_view.py</code>.",
    "scripts/run_all.py": "Rebuild everything from the raw CSVs and prove it matches.",
    "scripts/build_app_schema.py": "Make the app's input limits and options from the training split.",
    "scripts/feature_ablation.py": "Report §5: profile vs + match counts vs all 26 features.",
    "scripts/smoke_test.py": "Quick check that libraries and data files load.",
    "tests/test_predictor.py": "17 tests for the app logic.",
    "tests/test_src.py": "7 tests: modules reproduce the notebooks; test set never reused.",
    "ml_pipeline/guard.py": "Split + one-time test lock + figure saving (library, excerpts).",
}

GLOSSARY = [
    ("Regression", "Predicting a number (here: a value in euros), not a class."),
    ("Target (y) / features (X)", "The target is what we predict (log market value). Features are the 26 inputs used to predict it."),
    ("log1p / expm1", "log1p(v) = ln(1 + v). It shrinks huge values so €200M stars do not dominate, and turns errors into relative errors. expm1 turns predictions back into euros."),
    ("Leakage", "Information in the inputs that would not be known when predicting, or that contains the answer (e.g. career-peak value, test rows used for learning). It makes scores look better than reality."),
    ("Train / test split", "80% of players to learn from, 20% held back to check the final model once. Our test set is locked by a fingerprint and was scored once."),
    ("Cross-validation (5-fold KFold)", "The training set is cut into 5 parts; each part is predicted once by a model trained on the other 4. The mean score estimates performance on new players without touching the test set."),
    ("OOF (out-of-fold) prediction", "The prediction a player gets in cross-validation from a model that never saw him. Used for honest error analysis, intervals and SHAP checks."),
    ("R²", "Share of the variation in (log) value the model explains. 1 = perfect, 0 = no better than predicting the mean. Ours: 0.733 on test."),
    ("MAE / RMSE", "Mean absolute error / root mean squared error. RMSE punishes big errors more."),
    ("Median APE", "Median absolute percentage error in euros: half the players are predicted within this % of their real value. Ours: 46.4%."),
    ("Baseline (dummy)", "A model that always predicts the training median. Every real model must beat it."),
    ("Imputation", "Filling missing values. Medians are learned from training rows only."),
    ("Scaling (StandardScaler)", "Rescales a column to mean 0 and std 1. Needed by Ridge; trees do not mind."),
    ("One-hot encoding", "A category becomes one 0/1 column per value. min_frequency=50 merges values with fewer than 50 training players into one 'infrequent' column."),
    ("Pipeline / ColumnTransformer", "A chain of steps (preprocessing → model) fitted and used as one object, so training and prediction always do the same thing and CV re-learns preprocessing in every fold."),
    ("Ridge", "Linear regression with an L2 penalty that keeps weights small and stable."),
    ("Random Forest", "Many deep decision trees on random samples, averaged (bagging)."),
    ("Gradient boosting (HistGB)", "Trees built one after another, each fixing the previous errors; values are binned into histograms for speed. Our winner."),
    ("Hyperparameters / tuning", "Settings chosen before training (learning rate, tree size…). GridSearchCV tries all combinations; RandomizedSearchCV tries a random sample. Both use CV on train."),
    ("Overfitting / gap", "A model that memorises the training data: high train score, lower validation score. Gap = train R² − validation R²."),
    ("Prediction interval (80%)", "A range that should contain the real value for 80% of players. Ours: prediction ÷ 2.76 to × 2.76."),
    ("Conformal interval", "Prediction ± q, where q is the size that 80% of past OOF errors stay under. Simple, with honest coverage."),
    ("Quantile regression / CQR", "Models that predict the 10th and 90th percentiles directly; CQR corrects their width with conformal scores. Both were tested and rejected."),
    ("Calibration", "When the model says €5M, players in that group are worth €5M on average. Checked by deciles."),
    ("SHAP value (push)", "How much one feature moved one prediction away from the average (start value). Start + all pushes = prediction. On the log scale, a push of +0.69 ≈ ×2."),
    ("TreeExplainer / waterfall / beeswarm / dependence plot", "Exact SHAP for trees / one player's pushes stacked / every player's pushes as dots / a feature's value vs its push."),
    ("Fingerprint", "A SHA-256 code computed from every test row. If any test value changes, the code changes; guard compares it before scoring."),
    ("joblib / pickle", "Saves a fitted Python object (our pipeline) to a file. Loading a pickle can run code, so we only load files this project made."),
    ("Streamlit cache / session_state", "cache_resource / cache_data keep loaded models and tables between clicks; session_state remembers form values between re-runs."),
    ("pytest fixture / CI", "A fixture prepares shared test input. CI (GitHub Actions) installs the project and runs the tests on every push."),
]

CSS = """
:root{--bg:#f6f7fb;--card:#fff;--ink:#1d2433;--muted:#5b6475;--line:#e3e6ee;--accent:#1d2bd8;--code:#fbfbfd}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font:15px/1.55 "Segoe UI",system-ui,-apple-system,sans-serif;color:var(--ink);background:var(--bg)}
nav{position:fixed;top:0;left:0;bottom:0;width:270px;overflow:auto;background:#141a33;color:#cdd3ea;padding:18px 14px}
nav h2{font-size:15px;color:#fff;margin:0 0 4px}nav .sub{font-size:12px;color:#8f98b8;margin-bottom:12px}
nav input{width:100%;padding:7px 9px;border-radius:6px;border:0;margin-bottom:12px;font-size:13px}
nav a{display:block;color:#cdd3ea;text-decoration:none;font-size:13px;padding:3px 6px;border-radius:4px}
nav a:hover{background:#26305a;color:#fff}nav .grp{margin:12px 0 4px;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#7f89ad}
nav a.f{padding-left:16px;font-family:Consolas,monospace;font-size:12px}
main{margin-left:270px;padding:28px 36px 80px;max-width:1600px}
h1{font-size:28px;margin:0 0 6px}h2.sec{font-size:22px;margin:42px 0 8px;padding-top:8px;border-top:3px solid var(--accent)}
h3.file{font:600 17px Consolas,monospace;margin:30px 0 4px;color:var(--accent)}
.lead{color:var(--muted);margin:0 0 14px}.purpose{color:var(--muted);margin:0 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:14px 0}
.row{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:0;background:var(--card);border:1px solid var(--line);border-radius:10px;margin:10px 0;overflow:hidden}
.row .c{background:var(--code);border-right:1px solid var(--line);overflow:auto}
.row .e{padding:12px 18px}.row .e p{margin:0 0 8px}.row .e ul,.row .e ol{margin:4px 0 8px;padding-left:20px}.row .e li{margin:3px 0}
pre.code{margin:0;padding:12px 14px;font:12.5px/1.5 Consolas,"Cascadia Mono",monospace;white-space:pre;display:flex;gap:14px}
pre.code .ln{color:#a3a9b8;text-align:right;user-select:none;white-space:pre;border-right:1px solid var(--line);padding-right:10px}
.cell-tag{font:11px Consolas,monospace;color:#7a8299;padding:8px 14px 0}
code{font-family:Consolas,monospace;font-size:.92em;background:#eef0f8;padding:1px 4px;border-radius:4px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f0f2f8}.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.flow span{background:#eef0ff;border:1px solid #c9cef5;border-radius:8px;padding:6px 10px;font-size:13px}.flow b{color:var(--accent)}
.hidden{display:none!important}
h3.vt{font-size:18px;margin:26px 0 6px}.take{background:#f4f6ff;border-left:4px solid var(--accent);padding:8px 12px;margin-top:10px;border-radius:4px}
details.qa{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:8px 0;padding:0}
details.qa summary{cursor:pointer;padding:11px 16px;font-weight:600;list-style:none}details.qa summary::-webkit-details-marker{display:none}
details.qa summary:before{content:'Q';display:inline-block;background:var(--accent);color:#fff;border-radius:5px;font-size:11px;padding:1px 6px;margin-right:9px}
details.qa[open] summary{border-bottom:1px solid var(--line)}details.qa .a{padding:10px 18px 4px}details.qa .a p{margin:0 0 8px}
.tools button{border:1px solid #c9cef5;background:#eef0ff;border-radius:6px;padding:6px 12px;margin:0 6px 6px 0;cursor:pointer;font-size:13px}
table.cheat td:first-child{width:220px;font-weight:600}
@media(max-width:1000px){nav{display:none}main{margin-left:0;padding:16px}.row{grid-template-columns:1fr}.row .c{border-right:0;border-bottom:1px solid var(--line)}}
"""
JS = """
const q=document.getElementById('q');
q.addEventListener('input',()=>{const t=q.value.toLowerCase().trim();
document.querySelectorAll('.row,details.qa').forEach(r=>r.classList.toggle('hidden',t&&!r.textContent.toLowerCase().includes(t)));});
function qaAll(open){document.querySelectorAll('details.qa').forEach(d=>d.open=open);}
"""


def build() -> str:
    nav, body = [], []
    # intro
    nav.append('<div class="grp">Start</div><a href="#intro">How to read this page</a><a href="#flow">How the pieces connect</a>'
               '<a href="#files">Files at a glance</a><a href="#glossary">Glossary</a>')
    body.append(f"""
<h1 id="intro">Football player market value – every piece of ML code, explained</h1>
<p class="lead">Project B (Machine Learning). Every code block of the project sits <b>on the left</b>; its explanation
sits <b>on the right</b>. The code is copied from the real files when this page is built ({date.today():%d %B %Y}),
so it matches the repository exactly. Line numbers are the real line numbers in each file.</p>
<div class="card"><b>The project in 4 lines.</b> We predict a player's Transfermarkt market value (in euros) from his profile and
his last 12 months of matches. The model is a tuned Histogram Gradient Boosting pipeline: test R² <b>0.733</b> (test set used once),
typical error 46%. Every estimate comes with an 80% range (÷/× 2.76) and SHAP reasons, in a live Streamlit app:
<a href="https://football-player-value-ml.streamlit.app">football-player-value-ml.streamlit.app</a>.</div>
<div class="card"><b>How to read it.</b> Follow the order of the sidebar: the 4 course notebooks first (they tell the story), then the
modules that turn them into reusable code, the app, the scripts and the tests. Use the search box to show only the blocks that
mention a word (for example <code>leak</code>, <code>median</code>, <code>SHAP</code>, <code>test_touches</code>). Terms are defined in the
<a href="#glossary">glossary</a>. The last part, <a href="#viva"><b>Viva prep</b></a>, has the numbers to know, comparison tables
(why each algorithm and method was chosen) and a question bank with model answers.</div>""")
    body.append("""
<h2 class="sec" id="flow">How the pieces connect</h2>
<div class="card flow">
<span>data/players.csv<br>+ appearances.csv</span><b>→</b>
<span><b>Task 1</b> · src/data.py<br>scope + cleaning</span><b>→</b>
<span>players_task1_clean.csv</span><b>→</b>
<span><b>Task 2</b> · src/features.py<br>26 features + locked split</span><b>→</b>
<span>task2_train / task2_test</span><b>→</b>
<span><b>Task 3</b> · src/train.py<br>CV on train → HistGB</span><b>→</b>
<span>task3_best_pipeline.joblib<br>test once: R² 0.733</span><b>→</b>
<span><b>Task 4</b><br>range q + SHAP + bias</span><b>→</b>
<span>app/predictor.py<br>+ app_pages/estimate.py</span>
</div>
<p class="purpose"><code>ml_pipeline/guard.py</code> locks the test set at Task 2 and allows exactly one evaluation at Task 3.
<code>scripts/run_all.py</code> reruns the chain from the raw CSVs; <code>tests/</code> prove the modules and the app match the notebooks.</p>""")
    rows_f = "".join(f"<tr><td><code>{f}</code></td><td>{p}</td></tr>" for f, p in FILE_PURPOSE.items())
    nb_rows = "".join(f'<tr><td><code>notebooks/{n}.ipynb</code></td><td>{t}</td></tr>' for n, t, _ in NOTEBOOKS)
    body.append(f'<h2 class="sec" id="files">Files at a glance</h2><div class="card"><table><tr><th>File</th><th>Job</th></tr>{nb_rows}{rows_f}</table></div>')
    gl = "".join(f"<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>" for k, v in GLOSSARY)
    body.append(f'<h2 class="sec" id="glossary">Glossary</h2><div class="card"><table>{gl}</table></div>')

    # notebooks
    nav.append('<div class="grp">Course notebooks</div>')
    body.append('<h2 class="sec" id="notebooks">The 4 course notebooks</h2><p class="lead">Every code cell, in order. '
                'Markdown cells (titles and observations) are not repeated; their content is summarised in the explanations.</p>')
    for name, title, purpose in NOTEBOOKS:
        sid = slug(name)
        nav.append(f'<a class="f" href="#{sid}">{title.split(" – ")[0]}</a>')
        body.append(f'<h3 class="file" id="{sid}">notebooks/{name}.ipynb</h3><p class="purpose"><b>{title}.</b> {purpose}</p>')
        body.extend(nb_blocks(name, NB[name]))

    # python files
    for group, files in GROUPS:
        gid = slug(group.split(" – ")[0])
        nav.append(f'<div class="grp">{html.escape(group.split(" – ")[0])}</div>')
        body.append(f'<h2 class="sec" id="{gid}">{html.escape(group)}</h2>')
        for rel in files:
            sid = slug(rel)
            nav.append(f'<a class="f" href="#{sid}">{rel.split("/")[-1]}</a>')
            body.append(f'<h3 class="file" id="{sid}">{rel}</h3><p class="purpose">{FILE_PURPOSE[rel]} Every line is shown.</p>')
            body.extend(py_blocks(rel, PY[rel]))
    nav.append('<div class="grp">ml_pipeline/</div><a class="f" href="#ml-pipeline-guard-py">guard.py</a>')
    body.append('<h2 class="sec" id="guard">ml_pipeline/guard.py – the test-set lock</h2>'
                '<h3 class="file" id="ml-pipeline-guard-py">ml_pipeline/guard.py</h3><p class="purpose">A 512-line library copied from the '
                'ml-pipeline tool. Shown here: every part this project calls (split, fingerprint, final_test, fig). Its step-1 helpers '
                '<code>profile()</code> (wrote <code>ml_pipeline/data_profile.json</code>: column types, missing values, leakage suspects) and '
                '<code>eda_figures()</code> (drew the <code>01_</code>/<code>02_</code> figures) ran once at the start and are not repeated line by line.</p>')
    body.extend(excerpt_blocks("ml_pipeline/guard.py", EXCERPTS["ml_pipeline/guard.py"]))

    viva_nav, viva_body = viva()
    nav.extend(viva_nav)
    body.extend(viva_body)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Project B – ML code explained</title><style>{CSS}{FORMATTER.get_style_defs('pre.code')}</style></head>
<body><nav><h2>ML code explained</h2><div class="sub">Football player market value</div>
<input id="q" placeholder="Search code and explanations…">{''.join(nav)}</nav>
<main>{''.join(body)}</main><script>{JS}</script></body></html>"""


def table(headers: list, rows: list, cls: str = "") -> str:
    def cell(v: str) -> str:
        return md(v).removeprefix("<p>").removesuffix("</p>")
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><tr>{head}</tr>{body}</table>' if headers else f'<table class="{cls}">{body}</table>'


def viva() -> tuple[list[str], list[str]]:
    n_q = sum(len(items) for _, _, items in QA)
    nav = ['<div class="grp">Viva prep</div><a href="#viva">How to use it</a><a href="#cheat">Numbers to know</a>',
           '<a href="#comparisons">Comparisons</a>']
    nav += [f'<a class="f" href="#{cid}">{html.escape(title)}</a>' for cid, title, *_ in COMPARISONS]
    nav.append('<a href="#questions">Question bank</a>')
    nav += [f'<a class="f" href="#{tid}">{html.escape(title)}</a>' for tid, title, _ in QA]
    body = [f"""
<h2 class="sec" id="viva">Viva prep – get ready for the discussion</h2>
<div class="card"><p><b>How to use this section.</b> 1) Learn the <a href="#cheat">numbers</a> by heart. 2) Read the
<a href="#comparisons">comparison tables</a>: most "why did you choose X?" questions are answered there. 3) Go through the
<a href="#questions">{n_q} questions</a>: read the question, answer out loud, then click it to check the model answer.
Every answer points back to a notebook, file or number in this repository, so you can show the evidence.</p>
<div class="tools"><button onclick="qaAll(false)">Hide all answers (self-test)</button><button onclick="qaAll(true)">Show all answers</button></div>
<p class="purpose">Tip: the search box in the sidebar also filters the questions.</p></div>"""]
    body.append('<h3 class="vt" id="cheat">Numbers to know by heart</h3><div class="card">'
                + table([], [[k, v] for k, v in CHEAT], "cheat") + "</div>")
    body.append('<h3 class="vt" id="comparisons">Comparisons – why we chose what we chose</h3>')
    for cid, title, intro, headers, rows, take in COMPARISONS:
        intro_html = f'<p class="purpose">{md(intro).removeprefix("<p>").removesuffix("</p>")}</p>' if intro else ""
        body.append(f'<div class="card" id="{cid}"><h3 class="vt" style="margin-top:0">{html.escape(title)}</h3>{intro_html}'
                    f'{table(headers, rows)}<div class="take">{md(take)}</div></div>')
    body.append(f'<h3 class="vt" id="questions">Question bank ({n_q} questions)</h3>')
    for tid, title, items in QA:
        body.append(f'<h3 class="vt" id="{tid}">{html.escape(title)}</h3>')
        body += [f'<details class="qa"><summary>{html.escape(q)}</summary><div class="a">{md(a)}</div></details>'
                 for q, a in items]
    return nav, body


if __name__ == "__main__":
    page = build()
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(page) / 1e3:.0f} kB)")
