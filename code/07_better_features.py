# file: code/07_better_features.py
# 19 features added after reading the model's mistakes: for each fraud pattern, the clue the first
# 43 features missed (features_v6 in tsl.py; each uses only the past and the present purchase).
X_v6 = pd.concat([X_expert, features_v6(tx, cust, X_expert, X_kitchen)], axis=1)
G_V6 = glossary("fraud_v6")                          # the 43 old glossary rows + 19 new ones
RUN6 = train(X_v6, y, split, SEEDS["fraud"], params=dict(PARAMS, learning_rate=0.03))   # same recipe, slower
EV = {"v5, 43 features": caught_by_pattern(RUNS["expert"], test_tx), "v6, 62 features": caught_by_pattern(RUN6, test_tx)}
for (name, ev), r in zip(EV.items(), [RUNS["expert"], RUN6]):
    print(f"{name:16s} AUROC {roc_auc_score(test_tx.is_fraud, r['p']):.4f} | PR-AUC {r['ap']:.3f} | "
          f"fraud events caught {ev.sum()} of 400: {ev.to_dict()}")

# Explain the new model's alerts the same way: every caught event, best alert, graded.
CASES6, _ = caught_cases(RUN6, X_v6[split == "train"], test_tx, "V")
CTX = Context(X_v6[split == "train"], tx.label[split == "train"])          # rarity for the 62 features
V6 = pd.concat([run("fraud", CASES6.values(), n, CONDS[n], G_V6, SCHEMA_F, "card-fraud", key="w1v6")
                for n in ["names+pct", "glossary+pct", "names+pct|top_10+context", "top_10+context"]]
               + [run("fraud", CASES6.values(), "A5 names+tail+lift|chan", CONTEXT_CONDS["A5 names+tail+lift|chan"],
                      G_V6, SCHEMA_F, "card-fraud", render=CTX.render, key="w1v6")], ignore_index=True)
print(f"\n{len(CASES6)} caught events explained by the v6 model:")
print(summarize(V6).to_string())
print_gains(V6, [("glossary added (top 10)", "glossary+pct", "names+pct"),
                 ("pin channel flags", "names+pct|top_10+context", "names+pct")], width=26)
print("by true pattern:", V6[V6.cond == "A5 names+tail+lift|chan"].groupby("truth").correct.mean()
      .map("{:.0%}".format).to_dict())
print(llm_stats())
