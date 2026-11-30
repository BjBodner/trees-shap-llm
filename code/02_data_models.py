# file: code/02_data_models.py
# 5,000 simulated card customers, 120 days, 4 planted fraud patterns: every fraud case has a KNOWN reason.
tx, events, cust = simulate_fraud(SEEDS["fraud"], n_cust=5000)
split = time_split(tx)                                          # warmup | train | val | test, by date
print(f"{len(tx):,} transactions, {tx.is_fraud.sum():,} fraud ({tx.is_fraud.mean():.2%}), "
      f"{len(events)} planted fraud events")

# The same purchases, three ways to make 43 model inputs:
X_expert, X_kitchen = build_features(tx, cust, mcc_medians(tx))   # expert: one glossary row each
X_embed = pca_embedding(X_expert, split)                          # the same numbers, mixed: no names
FEATURE_SETS = {"embed": X_embed, "kitchen": X_kitchen, "expert": X_expert}

# One LightGBM recipe for every feature set; analysts review the top 1% of scores.
y, test_tx = tx.is_fraud.to_numpy(), tx[split == "test"].reset_index(drop=True)
RUNS = {name: train(X, y, split, SEEDS["fraud"]) for name, X in FEATURE_SETS.items()}
for name, r in RUNS.items():
    print(f"{name:8s} PR-AUC {r['ap']:.3f} | fraud events caught: {caught_by_pattern(r, test_tx).to_dict()}")
