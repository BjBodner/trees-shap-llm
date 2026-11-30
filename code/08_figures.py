# file: code/08_figures.py
# Repo-only: every figure in the article, from the objects the seven blocks built.
from matplotlib.patches import FancyArrowPatch

# Hero, plot 1: shap's standard waterfall for the 0.97 case, all 43 features.
expl = shap.Explanation(values=hc["shap"].to_numpy(), data=hc["values"].round(2).to_numpy(),
                        base_values=float(np.ravel(RUNS["expert"]["explainer"].expected_value)[-1]),
                        feature_names=list(hc["shap"].index))
shap.plots.waterfall(expl, max_display=43, show=False)
fig = plt.gcf()
fig.set_size_inches(8, 10)
for ax_ in fig.axes:
    ax_.tick_params(labelsize=9)                    # 43 features: small text on purpose
save(fig, "images/01_shap_waterfall.png")

# Hero, plot 2: the same plot crossed out, next to the customer message the narrator wrote (block 4).
fig = plt.figure(figsize=(16, 8))
ax = fig.add_axes([0.0, 0.0, 0.42, 0.90])
ax.imshow(plt.imread("images/01_shap_waterfall.png")); ax.axis("off")
for ys in [(0.03, 0.97), (0.97, 0.03)]:             # the X
    ax.plot([0.03, 0.97], ys, transform=ax.transAxes, color="#FFFFFF", lw=10, alpha=0.85)
fig.text(0.01, 0.93, f"Fraud score {hc['score']:.2f}. {len(expl.values)} SHAP values.",
         fontsize=26, fontweight="bold")
fig.add_artist(FancyArrowPatch((0.44, 0.47), (0.53, 0.47), transform=fig.transFigure,
                               arrowstyle="-|>", mutation_scale=55, lw=6, color=OKABE_ITO[2]))
msg = said["answer"]["customer_message"]
fig.text(0.56, 0.74, "The narrative we tell the client:", fontsize=21, color=GREY)
fig.text(0.56, 0.47, textwrap.fill(msg, len(msg) // 3 + 2), fontsize=25, fontweight="bold",
         va="center", linespacing=1.4)
fig.text(0.56, 0.20, f"{said['model']}, {said['date']}\nreading the top-10 SHAP values, their "
         "percentiles\nand the feature glossary", fontsize=15, color=GREY, va="top")
save(fig, "images/00_hero.png")
print(f"hero: case {hc['case_id']} ({hc['truth']}), score {hc['score']:.2f}, base value "
      f"{expl.base_values:.2f}, f(x) {expl.base_values + expl.values.sum():.2f}")
print("LLM to the client:", msg)

plot_same_alerts(E1, RUNS)                          # figure 2
plot_what_it_sees(ALL, len(CASES))                  # figure 3
plot_better_model(EV, ALL, V6)                      # figure 4
print("figures: images/00_hero.png, 01_shap_waterfall.png, 02_same_alerts.png, 03_what_it_sees.png, 04_better_model.png")
