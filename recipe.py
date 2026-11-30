"""The plumbing behind the article's seven code blocks, so the blocks can show only the ideas.

Moved here verbatim from the v6 blocks (same seeds, same model settings, same prompts, same cache keys), so every
number in the article replays unchanged from llm_cache/responses.jsonl:
  setup        seeds, the narrator model, asset() for glossaries and cached answers
  data         the time split, the PCA embedding, one LightGBM recipe, cases per caught fraud event
  LLM          ask(): one structured-output request per case, cached, so replays need no API key
  analysis     the bookkeeping behind Results 1-3 and the better-features section
tsl.py holds the simulators, the feature builders, the Context class and the plots.
"""
import os, sys, json, hashlib, shutil, textwrap, time, urllib.request, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib
if "ipykernel" not in sys.modules:                # a script: draw off-screen
    matplotlib.use("Agg")                         # (a notebook also shows each figure)
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsl import *                                 # simulators, features, Context, stats, plots

# ---------------------------------------------------------------- setup
ss = np.random.SeedSequence(20261013)            # one root seed for everything
SEEDS = dict(zip(["fraud", "aml", "credit", "claims", "secops", "sample"],
                 [int(s.generate_state(1)[0]) for s in ss.spawn(6)]))
MODEL = "claude-haiku-5-5"                        # the narrator ($0.10 / $0.50 per M tokens)
REPO = "https://raw.githubusercontent.com/BjBodner/trees-shap-llm/main"
for d in ("images", "glossary", "llm_cache"):
    Path(d).mkdir(exist_ok=True)


def asset(rel):
    """Glossaries, cached LLM answers and tsl.py live in the repo. Copy them from a
    local clone (TSL_HOME=path/to/clone) or download them once."""
    p = Path(rel)
    if not p.exists():
        try:
            if os.environ.get("TSL_HOME"):
                shutil.copy(Path(os.environ["TSL_HOME"]) / rel, p)
            else:
                urllib.request.urlretrieve(f"{REPO}/{rel}", p)
        except (OSError, ValueError):
            if not rel.startswith("llm_cache"):   # only the cache may be missing
                raise
    return p


apply_theme("dark")                               # white on #121212, Okabe-Ito colours
warnings.filterwarnings("ignore", category=UserWarning)   # shap's output-format notice
pd.set_option("display.width", 200)


def glossary(desk):
    return pd.read_csv(asset(f"glossary/{desk}.csv"), sep="|",
                       keep_default_na=False).set_index("feature")


TYPO = pd.read_csv(asset("glossary/typologies.csv"), sep="|")     # the fraud patterns, one line each
SCHEMA_F = alert_schema(TYPOLOGIES + ["unclear"])                 # the JSON the narrator must return
CHANNEL = ["is_card_present", "is_online"]                        # context a human needs: in store or online?

# ---------------------------------------------------------------- data and models
def time_split(tx):
    """warmup | train | val | test, by date (days 0-30 | 30-75 | 75-85 | 85-120)."""
    return np.select([tx.t < 30 * DAY, tx.t < 75 * DAY, tx.t < 85 * DAY], ["warmup", "train", "val"], "test")


def mcc_medians(tx):
    """Median amount per shop category, from the first 85 days (used by the expert features)."""
    return tx[tx.t < 85 * DAY].groupby("mcc").amount.median().reindex(range(10)).to_numpy()


def pca_embedding(X_expert, split):
    """The same 43 expert numbers, standardized and PCA-rotated so no column has a human meaning."""
    fill = X_expert[split == "train"].median()
    pca = make_pipeline(StandardScaler(), PCA(n_components=43, random_state=0))
    pca.fit(X_expert[split == "train"].fillna(fill))
    return pd.DataFrame(pca.transform(X_expert.fillna(fill)), columns=[f"emb_{i:02d}" for i in range(43)])


PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              n_estimators=3000, verbose=-1, deterministic=True, force_row_wise=True,
              num_threads=4)


def train(X, y, split, seed, alert_rate=0.01, params=None):
    """One LightGBM recipe for every feature set: early stopping on the validation days,
    an alert on the top 1% of test scores, and a TreeSHAP explainer (log-odds)."""
    m = lgb.LGBMClassifier(**(params or PARAMS), random_state=seed)
    m.fit(X[split == "train"], y[split == "train"], eval_X=X[split == "val"],
          eval_y=y[split == "val"], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict_proba(X[split == "test"])[:, 1]
    return dict(p=p, thr=np.quantile(p, 1 - alert_rate),       # alert threshold
                ap=average_precision_score(y[split == "test"], p),
                X=X[split == "test"].reset_index(drop=True),
                explainer=shap.TreeExplainer(m))               # TreeSHAP, in log-odds


def caught_by_pattern(r, test_tx):
    """Fraud events with at least one alerted purchase, per planted pattern."""
    caught = test_tx[(r["p"] >= r["thr"]) & (test_tx.is_fraud == 1)]
    return caught.groupby("label").event_id.nunique()


def make_cases(run, X_train, truth, prefix, rows):
    pct = percentiles(X_train)                      # where a value sits among normal ones
    mu, sd = X_train.mean(), X_train.std().replace(0, 1)
    sv = run["explainer"].shap_values(run["X"].iloc[rows])
    cases = {}
    for i, s in zip(rows, sv):
        vals = run["X"].iloc[i]
        cases[i] = dict(case_id=f"{prefix}{i}", truth=truth[i], score=run["p"][i],
                        score_line=f"Model score: {run['p'][i]:.3f} (alert threshold "
                                   f"{run['thr']:.3f}). Decision: ALERT",
                        values=vals, zvalues=(vals - mu) / sd, shap=pd.Series(s, vals.index),
                        pct=pd.Series({c: pct(c, v) for c, v in vals.items()}))
    return cases


def caught_cases(r, X_train, test_tx, prefix):
    """One case per caught fraud event: its best-scoring alert. Returns (cases, best alerts)."""
    alerted = pd.DataFrame({"i": np.arange(len(test_tx)), "p": r["p"],
                            "event": test_tx.event_id, "label": test_tx.label})
    alerted = alerted[(alerted.p >= r["thr"]) & (alerted.event >= 0)]
    top = alerted.sort_values("p", ascending=False).groupby("event").head(1)   # best alert per event
    return make_cases(r, X_train, test_tx.label, prefix, np.sort(top.i.to_numpy())), top


def sample_per_pattern(top, rng, n=50):
    """n caught events per fraud pattern (the hidden-names test uses this sample)."""
    return np.sort(np.concatenate([rng.choice(g.i.to_numpy(), min(n, len(g)), replace=False)
                                   for _, g in top.groupby("label")]))


# ---------------------------------------------------------------- the LLM call, cached
load_env(); load_env(".env.local")        # optional: ANTHROPIC_API_KEY (+ workspace id)
ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
try:
    import anthropic
    client = (anthropic.Anthropic(max_retries=8,
                                  default_headers={"anthropic-workspace-id": ws} if ws else None)
              if os.environ.get("ANTHROPIC_API_KEY") else None)
except ImportError:                       # replaying from the cache needs no SDK
    client = None
CACHE_PATH, CACHE = asset("llm_cache/responses.jsonl"), {}
if CACHE_PATH.exists():                   # every answer so far: replays need no key
    CACHE = {r["key"]: r for r in map(json.loads, open(CACHE_PATH, encoding="utf-8"))}
STATS = {"api_calls": 0, "replayed": 0, "prompt_drift": 0}


def ask(key, system, user, schema):
    """Replay the saved answer to this exact prompt, or ask Claude once and save it."""
    sha = hashlib.sha256((MODEL + system + user + json.dumps(schema, sort_keys=True))
                         .encode()).hexdigest()[:16]
    rec = CACHE.get(key)
    if rec and (rec["prompt_sha"] == sha or client is None):
        STATS["replayed"] += 1
        STATS["prompt_drift"] += rec["prompt_sha"] != sha
        return rec
    if client is None:
        raise RuntimeError(f"no cached answer for {key}: set ANTHROPIC_API_KEY")
    r = client.messages.create(                 # Haiku 5.5: adaptive thinking, no temperature
        model=MODEL, max_tokens=4000, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}})
    text = next((b.text for b in r.content if b.type == "text"), "")   # skip thinking
    rec = dict(key=key, prompt_sha=sha, model=r.model, date=time.strftime("%Y-%m-%d"),
               stop=r.stop_reason, inp=r.usage.input_tokens, out=r.usage.output_tokens,
               answer=json.loads(text) if r.stop_reason == "end_turn" else None)
    STATS["api_calls"] += 1
    CACHE[key] = rec
    with open(CACHE_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def llm_stats():
    return (f"LLM calls this session: {STATS['api_calls']} | replayed: {STATS['replayed']} | "
            f"prompt drift: {STATS['prompt_drift']}")


# ---------------------------------------------------------------- analysis helpers
def paired_gain(df, a, b):
    """Accuracy of condition a minus condition b, paired over the same cases (+ 95% CI)."""
    m = df[df.cond == a][["case_id", "correct"]].merge(
        df[df.cond == b][["case_id", "correct"]], on="case_id")
    d = m.correct_x.astype(float).to_numpy() - m.correct_y.astype(float).to_numpy()
    return d.mean(), boot_ci(d)


def print_gains(df, pairs, width=34, show_acc=False):
    """One line per pair: the paired difference in points, with its 95% interval."""
    acc = lambda c: df[df.cond == c].correct.mean()
    sure_wrong = lambda c: (~df[df.cond == c].correct & ~df[df.cond == c].unclear).mean()
    for label, a, b in pairs:
        d, (lo, hi) = paired_gain(df, a, b)
        if show_acc:
            print(f"{label:33s} {acc(b):.0%} -> {acc(a):.0%} | {d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"
                  f" | confidently wrong {sure_wrong(b):.0%} -> {sure_wrong(a):.0%}")
        else:
            print(f"{label:{width}s} {d * 100:+5.1f} [{lo * 100:+5.1f}, {hi * 100:+5.1f}]")


def false_takeover_calls(df, gl):
    """Which conditions produce false 'account takeover' calls, and how many cite distance from home."""
    fa = df[(df.said == "account_takeover") & (df.truth != "account_takeover")].copy()
    fa["cite_distance"] = fa.answer.apply(lambda a: any(r["feature"] == "distance_from_home_km"
                                                        for r in a["reasons"]))
    print("\nfalse account-takeover calls (and how many cite distance_from_home_km):")
    print(fa.groupby("cond", sort=False).agg(calls=("case_id", "size"),
                                             cite_distance=("cite_distance", "sum")).to_string())
    print("glossary row distance_from_home_km catches:", gl.at["distance_from_home_km", "catches"],
          f"| rows that mention takeover: {gl.catches.str.contains('takeover').sum()} of {len(gl)}")


def by_pattern(df, conds):
    """Share of correct answers per true fraud pattern, one row per condition."""
    return (df[df.cond.isin(conds)].pivot_table(index="cond", columns="truth", values="correct", sort=False)
            .loc[conds].map("{:.0%}".format).to_string())


def plot_same_alerts(E1, RUNS, path="images/02_same_alerts.png"):
    """Figure 2: the five evidence versions on the 143 alerts all three models caught."""
    order = [("embed_names", "embed", "PCA\nembedding"), ("kitchen_names", "kitchen", "Kitchen\nsink"),
             ("anonymized", "expert", "Expert,\nnames hidden"), ("names", "expert", "Expert\nfeatures"),
             ("glossary+pct", "expert", "Expert + glossary\n+ percentiles")]
    acc = np.array([E1[E1.cond == c].correct.mean() for c, _, _ in order])
    ci = np.array([boot_ci(E1[E1.cond == c].correct) for c, _, _ in order])
    fig, ax = plt.subplots(figsize=(9, 6))
    bars(ax, [f"{lab}\nPR-AUC {RUNS[m]['ap']:.2f}" for _, m, lab in order], acc, ci=ci,
         colors=[GREY, GREY, OKABE_ITO[1], OKABE_ITO[0], OKABE_ITO[2]], ylim=1.1,
         ylabel="Correct fraud pattern", fs=11)
    ax.axhline(0.25, ls="--", lw=1, color=GREY)
    ax.text(-0.42, 0.27, "random guess", ha="left", fontsize=10, color=GREY)
    n = E1[E1.cond == "anonymized"].shape[0]
    ax.set_title(f"Same transactions, same {n} alerts.\nHow often does the LLM name the real fraud "
                 "pattern?", loc="left")
    save(fig, path)
    return acc
