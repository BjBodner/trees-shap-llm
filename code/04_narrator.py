# file: code/04_narrator.py
# Narrator step 2: the call. A system prompt with the rules and the fraud patterns, one structured-output
# request per case. ask() (recipe.py) replays the saved answer, so no API key is needed.
def system_prompt(desk, label, cond):
    hidden = ("\nFeature names are anonymized and values are standardized (mean 0, sd 1)."
              if cond.get("hide") else "")
    return (f"You are a senior {label} analyst. A gradient-boosted tree model scored a case "
            "and you must explain its decision.\nEach feature comes with its SHAP value: "
            "positive pushed the score toward 'suspicious', negative pushed it away (units: "
            f"log-odds). Follow the SHAP sign when you state a feature's effect.{hidden}\n"
            "Rules:\n1. Use only the evidence given. Refer to features by the exact names shown.\n"
            "2. Choose the typology that best explains the evidence, or 'unclear'.\n"
            "3. List the 2 to 4 reasons that matter most. For each: its effect (raises_risk or "
            "lowers_risk) and whether its value is higher, lower or typical compared with "
            "normal (unknown if you cannot tell).\n"
            "4. analyst_rationale: 3 to 5 plain-English sentences for the investigator.\n"
            "5. customer_message: 1 to 2 plain-English sentences for the customer, at most "
            "35 words; no jargon, no feature names, no scores.\nTypologies:\n"
            + "\n".join(f"- {r.typology}: {r.definition}"
                        for r in TYPO[TYPO.desk == desk].itertuples()))

G_FRAUD = glossary("fraud")                          # 43 rows, one per expert feature
cond = dict(pct=True, gloss=True)                    # top 10 + percentiles + glossary rows
user, shown = render_case(hc, cond, G_FRAUD)
said = ask(f"fraud|glossary+pct|{hc['case_id']}", system_prompt("fraud", "card-fraud", cond), user, SCHEMA_F)
a = said["answer"]
print(f"case {hc['case_id']}: score {hc['score']:.2f}, truth {hc['truth']}. "
      f"{said['model']} ({said['date']}) answered {a['typology']}, because:")
for r in a["reasons"]:
    print(f"  {r['feature']}: {r['effect']}, value vs normal: {r['value_vs_normal']}")
for who in ["analyst_rationale", "customer_message"]:
    print(textwrap.fill(f"{who}: {a[who]}", 100, subsequent_indent="  "))
