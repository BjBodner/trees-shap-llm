# file: code/03_evidence.py
# Narrator step 1: the evidence. One case per caught fraud event (its best alert); for each,
# the top-10 inputs by |SHAP|, plus any we pin, as a small table the LLM reads.
CASES, top = caught_cases(RUNS["expert"], X_expert[split == "train"], test_tx, "F")
print(f"{len(CASES)} caught fraud events:", test_tx.label[list(CASES)].value_counts().to_dict())
rng = np.random.default_rng(SEEDS["sample"])
S_rows = sample_per_pattern(top, rng)                 # 200 of them (50 per pattern), for the hidden-names test
hc = CASES[min((i for i in S_rows if round(RUNS["expert"]["p"][i], 2) == 0.97),
               key=lambda i: test_tx.t[i])]          # the hero image's case: earliest alert scored 0.97
ANON = dict(hide=dict(zip(rng.permutation(X_expert.columns), [f"V{j:02d}" for j in range(1, 44)])))

def render_case(case, cond, gl):
    k, hide = cond.get("k", 10), cond.get("hide")             # hide = {feature: "V01", ...}
    order = case["shap"].abs().sort_values(ascending=False).index
    keep = list(order if k == "all" else order[:k])
    keep += [f for f in cond.get("pin", []) if f not in keep]  # context a human always needs
    shown = [dict(feature=f, name=hide[f] if hide else f, shap=case["shap"][f],
                  value=case["zvalues" if hide else "values"][f], pct=case["pct"][f],
                  vcat=vcat(case["pct"][f])) for f in keep]    # vcat: higher/typical/lower
    pct = lambda s: " | n/a" if pd.isna(s["pct"]) else f" | {ordinal(s['pct'])}"   # "| 87th"
    msg = (f"Case {case['case_id']}\n{case['score_line']}\n\n"
           f"Features ({'all' if k == 'all' else 'largest |SHAP| first'}):\n"
           f"feature | value | SHAP{' | percentile' if cond.get('pct') else ''}\n"
           + "\n".join(f"{s['name']} | {fmt(s['value'])} | {s['shap']:+.2f}"
                       + (pct(s) if cond.get("pct") else "") for s in shown))
    if cond.get("gloss"):
        rows = [(s["name"], gl.loc[s["feature"]]) for s in shown]
        msg += "\n\nGlossary for these features:\n" + "\n".join(
            f"- {n}: {g.what}. Catches: {g.catches}. Why: {g.motivation}. If higher than "
            f"expected: {g.if_higher}. If lower: {g.if_lower}. Typical: {g.typical}."
            for n, g in rows)
    return msg, shown

print("\nWhat the narrator sees for the 0.97 case, with the two channel flags pinned:\n")
print(render_case(hc, dict(pct=True, pin=CHANNEL), None)[0])
