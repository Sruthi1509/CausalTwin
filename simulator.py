"""Factory-line simulator with a KNOWN causal graph (ground truth for evaluation).

Failure depends ONLY on motor_temp and vibration.
Decoys (exhaust_temp, noise_db, power) correlate with failure but do not cause it.
Hard interventions: do={'var': ('set', value)} or do={'var': ('scale', factor)}.
Common random numbers (same seed) => clean counterfactual comparisons.
"""
import numpy as np
import pandas as pd

VARS = ["ambient", "load", "pump_speed", "wear", "coolant_flow", "motor_temp",
        "vibration", "oil_pressure", "power", "exhaust_temp", "noise_db",
        "humidity", "voltage"]

# (cause, effect, lag) -- ground truth, used only for scoring discovery
TRUE_EDGES = [
    ("pump_speed", "coolant_flow", 1), ("coolant_flow", "motor_temp", 1),
    ("load", "motor_temp", 1), ("ambient", "motor_temp", 0),
    ("motor_temp", "motor_temp", 1), ("wear", "vibration", 0),
    ("load", "vibration", 0), ("wear", "oil_pressure", 0),
    ("pump_speed", "oil_pressure", 0), ("load", "power", 0),
    ("motor_temp", "power", 0), ("motor_temp", "exhaust_temp", 0),
    ("vibration", "noise_db", 0),
    ("motor_temp", "FAILURE", 0), ("vibration", "FAILURE", 0),
]

CONTROLLABLE = ["pump_speed", "load", "wear"]  # wear = maintenance action


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(T=3000, seed=0, do=None, t_start=0):
    rng = np.random.default_rng(seed)
    n = {v: rng.normal(size=T) for v in VARS}
    u = rng.uniform(size=T)
    do = do or {}
    d = {v: np.zeros(T) for v in VARS}
    wear_nat = np.zeros(T)

    def put(v, t, val):
        if v in do and t >= t_start:
            mode, x = do[v]
            val = x if mode == "set" else val * x
        d[v][t] = val

    # initial state
    init = dict(ambient=25, load=60, pump_speed=50, wear=0.1, coolant_flow=40,
                motor_temp=70, vibration=2.8, oil_pressure=38, power=100,
                exhaust_temp=93, noise_db=59, humidity=50, voltage=230)
    for v in VARS:
        d[v][0] = init[v]
    wear_nat[0] = 0.1

    for t in range(1, T):
        put("ambient", t, 25 + 5 * np.sin(2 * np.pi * t / 288) + 0.5 * n["ambient"][t])
        put("load", t, 60 + 8 * np.sin(2 * np.pi * t / 144) + 2 * n["load"][t])
        put("pump_speed", t, 50 + 2 * n["pump_speed"][t])
        wear_nat[t] = wear_nat[t - 1] + 0.00005 + 0.0002 * abs(n["wear"][t])
        put("wear", t, min(wear_nat[t], 1.0))
        put("coolant_flow", t, 0.8 * d["pump_speed"][t - 1] + 1.0 * n["coolant_flow"][t])
        target = (70 + 0.35 * (d["load"][t - 1] - 60) + 0.5 * (d["ambient"][t] - 25)
                  - 0.8 * (d["coolant_flow"][t - 1] - 40))
        put("motor_temp", t, 0.6 * d["motor_temp"][t - 1] + 0.4 * target + 0.5 * n["motor_temp"][t])
        put("vibration", t, 2 + 4 * d["wear"][t] + 0.03 * (d["load"][t] - 60) + 0.15 * n["vibration"][t])
        put("oil_pressure", t, 40 - 10 * d["wear"][t] + 0.2 * (d["pump_speed"][t] - 50) + 0.5 * n["oil_pressure"][t])
        put("power", t, 100 + 1.2 * (d["load"][t] - 60) + 0.5 * (d["motor_temp"][t] - 70) + 1.5 * n["power"][t])
        put("exhaust_temp", t, 30 + 0.9 * d["motor_temp"][t] + 0.8 * n["exhaust_temp"][t])
        put("noise_db", t, 60 + 5 * (d["vibration"][t] - 3) + 0.8 * n["noise_db"][t])
        put("humidity", t, 50 + 3 * n["humidity"][t])
        put("voltage", t, 230 + 2 * n["voltage"][t])

    df = pd.DataFrame(d)
    # ORACLE ground truth: only for evaluation, never given to the AI engine
    df["p_fail"] = _sigmoid(0.35 * (df["motor_temp"] - 78) + 1.5 * (df["vibration"] - 4.0))
    df["fail"] = (u < df["p_fail"]).astype(int)
    return df


if __name__ == "__main__":
    base = simulate(seed=1)
    obs = [v for v in VARS]
    print(f"Baseline: failure rate {base.fail.mean():.3f}, mean p_fail {base.p_fail.mean():.4f}\n")
    print("Correlation with failure (what a naive ML model sees):")
    print(base[obs].corrwith(base["p_fail"]).sort_values(ascending=False).round(2).to_string())

    print("\nTrue effect of interventions on mean p_fail (same noise):")
    tests = {
        "pump_speed +7%": {"pump_speed": ("scale", 1.07)},
        "pump_speed +15%": {"pump_speed": ("scale", 1.15)},
        "exhaust_temp -10% (decoy)": {"exhaust_temp": ("scale", 0.9)},
        "noise_db -10% (decoy)": {"noise_db": ("scale", 0.9)},
        "load -7%": {"load": ("scale", 0.93)},
        "wear reset to 0.1": {"wear": ("set", 0.1)},
    }
    for name, do in tests.items():
        r = simulate(seed=1, do=do)
        print(f"  {name:28s} -> {r.p_fail.mean():.4f}  (delta {r.p_fail.mean() - base.p_fail.mean():+.4f})")
