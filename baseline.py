"""Block 2: a normal ML model (predicts failure well) used for 'what-if' (answers wrongly)."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from simulator import simulate, VARS

FEATURES = VARS
train = simulate(T=6000, seed=1)
test = simulate(T=6000, seed=2)

model = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train["fail"])
auc = roc_auc_score(test["fail"], model.predict_proba(test[FEATURES])[:, 1])
print(f"Prediction quality (AUC on unseen data): {auc:.3f}   <- the model is GOOD at predicting\n")

imp = permutation_importance(model, test[FEATURES], test["fail"], n_repeats=5,
                             random_state=0, scoring="roc_auc")
print("Which sensors does the model rely on?")
for name, val in sorted(zip(FEATURES, imp.importances_mean), key=lambda x: -x[1])[:6]:
    print(f"  {name:14s} {val:.3f}")


def naive_whatif(var, mode, x):
    """The tempting trick: change one input column and re-predict."""
    X = test[FEATURES].copy()
    X[var] = x if mode == "set" else X[var] * x
    return model.predict_proba(X)[:, 1].mean() - model.predict_proba(test[FEATURES])[:, 1].mean()


def true_effect(var, mode, x):
    """Ground truth: actually intervene in the simulator."""
    return simulate(T=6000, seed=2, do={var: (mode, x)})["p_fail"].mean() - test["p_fail"].mean()


print("\nWhat-if: change in failure probability")
print(f"  {'action':26s} {'ML model says':>14s} {'TRUTH':>9s}")
for label, (var, mode, x) in {
    "pump_speed +7%": ("pump_speed", "scale", 1.07),
    "pump_speed +15%": ("pump_speed", "scale", 1.15),
    "load -7%": ("load", "scale", 0.93),
    "wear reset to 0.1": ("wear", "set", 0.1),
    "exhaust_temp -10% (decoy)": ("exhaust_temp", "scale", 0.9),
    "noise_db -10% (decoy)": ("noise_db", "scale", 0.9),
}.items():
    print(f"  {label:26s} {naive_whatif(var, mode, x):+14.4f} {true_effect(var, mode, x):+9.4f}")
