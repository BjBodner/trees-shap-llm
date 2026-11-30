# file: code/01_setup.py
# pip install numpy==2.4.6 pandas==3.0.6 scikit-learn==1.9.0 lightgbm==4.7.0 shap==0.53.0 matplotlib==3.11.0 anthropic==1.11.0
import os, urllib.request
for f in ("tsl.py", "recipe.py"):        # tsl: simulators, features, plots | recipe: seeds, models, the cached LLM call
    if not os.path.exists(f):
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/BjBodner/trees-shap-llm/main/{f}", f)
from recipe import *
print("seeds:", SEEDS, "| narrator:", MODEL)
