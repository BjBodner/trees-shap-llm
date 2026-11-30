# file: code/06_experiments.py
# Same model, same SHAP values, same 371 cases. Only the evidence the narrator sees changes.
CONDS = {"names": dict(),                                         # top 10 by |SHAP|, names and values
         "names+pct": dict(pct=True),                             # + each value's percentile
         "glossary+pct": dict(pct=True, gloss=True),              # + the glossary rows
         "names+pct|top_10+context": dict(pct=True, pin=CHANNEL),             # + the channel flags pinned
         "top_10+context": dict(pct=True, gloss=True, pin=CHANNEL)}           # + glossary and pinned flags
LADDER = {k: CONDS[k] for k in ["names", "names+pct", "glossary+pct"]}
FRAUD = pd.concat([run("fraud", CASES.values(), name, c, G_FRAUD, SCHEMA_F, "card-fraud")
                   for name, c in CONDS.items()], ignore_index=True)
print(summarize(FRAUD).to_string())

# Result 1: hide the names. The 143 sampled alerts that all three models catch, five kinds of evidence.
both = [i for i in S_rows if all(RUNS[m]["p"][i] >= RUNS[m]["thr"] for m in ("kitchen", "embed"))]
E1 = [FRAUD[FRAUD.case_id.isin([f"F{i}" for i in both]) & FRAUD.cond.isin(["names", "glossary+pct"])],
      run("fraud", [CASES[i] for i in both], "anonymized", ANON, None, SCHEMA_F, "card-fraud")]  # V01..V43
for fs in ["kitchen", "embed"]:                    # the same rows, the other feature sets, names shown
    cs = make_cases(RUNS[fs], FEATURE_SETS[fs][split == "train"], test_tx.label, fs[0].upper(), both)
    E1.append(run("fraud", cs.values(), f"{fs}_names", LADDER["names"], None, SCHEMA_F, "card-fraud"))
E1 = pd.concat(E1, ignore_index=True)
print(f"\nResult 1: {len(both)} of {len(S_rows)} sampled cases are alerted by all three models:",
      test_tx.label[both].value_counts().to_dict())
print(summarize(E1).to_string())

# Result 2: what the top-10 list hides, and what the glossary steers.
cf = [c for c in CASES.values() if c["truth"] == "counterfeit_card"]
n_cp = sum(any(s["feature"] == "is_card_present" for s in render_case(c, CONDS["names"], None)[1]) for c in cf)
print(f"\nResult 2: is_card_present in the top-10 SHAP list: {n_cp} of {len(cf)} counterfeit cases")
print("counterfeit cards named correctly:",
      FRAUD[FRAUD.truth == "counterfeit_card"].groupby("cond", sort=False).correct.mean().map("{:.0%}".format).to_dict())
print("\npaired differences between evidence formats (points, 95% interval):")
print_gains(FRAUD, [("percentiles vs names only", "names+pct", "names"),
                    ("glossary added (top 10)", "glossary+pct", "names+pct"),
                    ("glossary vs names only", "glossary+pct", "names"),
                    ("pin channel flags (names+pct)", "names+pct|top_10+context", "names+pct"),
                    ("glossary added (channel pinned)", "top_10+context", "names+pct|top_10+context")], show_acc=True)
false_takeover_calls(FRAUD, G_FRAUD)

# Result 3: say what a big value means, in words. Context (tsl.py) is built from training rows only.
CTX = Context(X_expert[split == "train"], tx.label[split == "train"])
CTX.eq = Context(X_expert[split == "train"], tx.label[split == "train"], balanced=True)  # every pattern counts equally
CONTEXT_CONDS = {"A1 names+tail": dict(),                                         # rarity instead of percentile
                 "A2 names+tail+lift": dict(rate=True),                           # + fraud rate
                 "A3 names+tail+lift+mix": dict(rate=True, mix=True),             # + past fraud, per row
                 "A5 names+tail+lift|chan": dict(rate=True, pin=CHANNEL),         # + the channel flags
                 "A8 names+tail+lift+balmix": dict(rate=True, mix=True, equal=True),          # past fraud, patterns equal
                 "A9 names+tail+lift+balmix|chan": dict(rate=True, mix=True, equal=True, pin=CHANNEL)}
CTXRES = pd.concat([run("fraud", CASES.values(), n, c, G_FRAUD, SCHEMA_F, "card-fraud", render=CTX.render,
                        key="card-fraud-v6") for n, c in CONTEXT_CONDS.items()], ignore_index=True)
ALL = pd.concat([FRAUD, CTXRES], ignore_index=True)
show = [*CONDS, *CONTEXT_CONDS]
print("\nResult 3:\n" + summarize(ALL[ALL.cond.isin(show)]).loc[show].to_string())
print("\nwhat the narrator sees for the 0.97 case (rarity version, first rows):")
print("\n".join(CTX.render(hc, CONTEXT_CONDS["A1 names+tail"], G_FRAUD)[0].splitlines()[:9]))
print("\npaired differences (points, 95% interval):")
print_gains(ALL, [("rarity text instead of percentile", "A1 names+tail", "names+pct"),
                  ("rarity text vs names only", "A1 names+tail", "names"),
                  ("+ fraud rate", "A2 names+tail+lift", "A1 names+tail"),
                  ("+ past fraud, counted per row", "A3 names+tail+lift+mix", "A2 names+tail+lift"),
                  ("+ past fraud, kinds equal", "A8 names+tail+lift+balmix", "A2 names+tail+lift"),
                  ("channel pinned, rarity + rate", "A5 names+tail+lift|chan", "names+pct|top_10+context"),
                  ("+ past fraud, equal, pinned", "A9 names+tail+lift+balmix|chan", "A5 names+tail+lift|chan")])
print("\ncorrect pattern, by true fraud pattern:")
print(by_pattern(ALL, ["A2 names+tail+lift", "A3 names+tail+lift+mix", "A8 names+tail+lift+balmix"]))
print(llm_stats())
