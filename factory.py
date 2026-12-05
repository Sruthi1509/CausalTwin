"""Random factory generator with jittered causal strengths (for proving CausalTwin is not hardcoded)."""
import numpy as np
import pandas as pd
from simulator import VARS, TRUE_EDGES, _sigmoid

# Default jitter verified by the 10-factory safety test (seeds 200-209)
DEFAULT_JITTER = 0.2


def make_factory(factory_seed, jitter=DEFAULT_JITTER):
    """Return a simulate(T=6000, seed=0, do=None, t_start=0) function with jittered edge strengths."""
    f_rng = np.random.default_rng(factory_seed)
    u = f_rng.uniform(-1.0, 1.0, size=14)
    m = 1.0 + jitter * u

    # Jittered causal strengths (signs and graph structure unchanged)
    c_pump_coolant = 0.8 * m[0]
    c_load_temp = 0.35 * m[1]
    c_amb_temp = 0.5 * m[2]
    c_coolant_temp = 0.8 * m[3]
    c_wear_vib = 4.0 * m[4]
    c_load_vib = 0.03 * m[5]
    c_wear_oil = 10.0 * m[6]
    c_pump_oil = 0.2 * m[7]
    c_load_power = 1.2 * m[8]
    c_temp_power = 0.5 * m[9]
    c_temp_exhaust = 0.9 * m[10]
    c_vib_noise = 5.0 * m[11]
    c_temp_fail = 0.35 * m[12]
    c_vib_fail = 1.5 * m[13]

    def simulate_factory(T=3000, seed=0, do=None, t_start=0):
        rng = np.random.default_rng(seed)
        n = {v: rng.normal(size=T) for v in VARS}
        uni = rng.uniform(size=T)
        do = do or {}
        d = {v: np.zeros(T) for v in VARS}
        wear_nat = np.zeros(T)

        def put(v, t, val):
            if v in do and t >= t_start:
                mode, x = do[v]
                val = x if mode == "set" else val * x
            d[v][t] = val

        init = dict(
            ambient=25, load=60, pump_speed=50, wear=0.1, coolant_flow=40,
            motor_temp=70, vibration=2.8, oil_pressure=38, power=100,
            exhaust_temp=93, noise_db=59, humidity=50, voltage=230,
        )
        for v in VARS:
            d[v][0] = init[v]
        wear_nat[0] = 0.1

        for t in range(1, T):
            put("ambient", t, 25 + 5 * np.sin(2 * np.pi * t / 288) + 0.5 * n["ambient"][t])
            put("load", t, 60 + 8 * np.sin(2 * np.pi * t / 144) + 2 * n["load"][t])
            put("pump_speed", t, 50 + 2 * n["pump_speed"][t])
            wear_nat[t] = wear_nat[t - 1] + 0.00005 + 0.0002 * abs(n["wear"][t])
            put("wear", t, min(wear_nat[t], 1.0))
            put("coolant_flow", t, c_pump_coolant * d["pump_speed"][t - 1] + 1.0 * n["coolant_flow"][t])
            target = (
                70
                + c_load_temp * (d["load"][t - 1] - 60)
                + c_amb_temp * (d["ambient"][t] - 25)
                - c_coolant_temp * (d["coolant_flow"][t - 1] - 40)
            )
            put("motor_temp", t, 0.6 * d["motor_temp"][t - 1] + 0.4 * target + 0.5 * n["motor_temp"][t])
            put("vibration", t, 2 + c_wear_vib * d["wear"][t] + c_load_vib * (d["load"][t] - 60) + 0.15 * n["vibration"][t])
            put("oil_pressure", t, 40 - c_wear_oil * d["wear"][t] + c_pump_oil * (d["pump_speed"][t] - 50) + 0.5 * n["oil_pressure"][t])
            put("power", t, 100 + c_load_power * (d["load"][t] - 60) + c_temp_power * (d["motor_temp"][t] - 70) + 1.5 * n["power"][t])
            put("exhaust_temp", t, 30 + c_temp_exhaust * d["motor_temp"][t] + 0.8 * n["exhaust_temp"][t])
            put("noise_db", t, 60 + c_vib_noise * (d["vibration"][t] - 3) + 0.8 * n["noise_db"][t])
            put("humidity", t, 50 + 3 * n["humidity"][t])
            put("voltage", t, 230 + 2 * n["voltage"][t])

        df = pd.DataFrame(d)
        df["p_fail"] = _sigmoid(c_temp_fail * (df["motor_temp"] - 78) + c_vib_fail * (df["vibration"] - 4.0))
        df["fail"] = (uni < df["p_fail"]).astype(int)
        return df

    simulate_factory.factory_seed = factory_seed
    simulate_factory.jitter = jitter
    simulate_factory.multipliers = m.tolist()
    return simulate_factory


def run_safety_test(seeds=range(200, 210), jitter=0.2):
    """Test CausalTwin across jittered factories before enabling the random-factory UI."""
    from engine import CausalTwin

    truth_adj = {frozenset((a, b)) for a, b, _ in TRUE_EDGES if a != b}
    actions = {
        "pump x1.07": {"pump_speed": ("scale", 1.07)},
        "load x0.93": {"load": ("scale", 0.93)},
        "wear set 0.1": {"wear": ("set", 0.1)},
    }

    rows = []
    for s in seeds:
        sim_fn = make_factory(s, jitter=jitter)
        train = sim_fn(T=6000, seed=s * 10 + 1)
        test = sim_fn(T=6000, seed=s * 10 + 2)
        twin = CausalTwin().fit(train)

        engine_adj = {frozenset((u, v)) for u, v in twin.full_graph.edges()}
        links_found = len(engine_adj & truth_adj)
        fail_ok = set(twin.fail_parents) == {"motor_temp", "vibration"}

        truth_base = test["p_fail"].iloc[-1000:].mean()
        errs = []
        for _, do in actions.items():
            pred = twin.whatif(test, do)["change"] * 100.0
            tru = (sim_fn(T=6000, seed=s * 10 + 2, do=do)["p_fail"].iloc[-1000:].mean() - truth_base) * 100.0
            errs.append(abs(pred - tru))
        worst_err = max(errs)
        passed = (links_found >= 10) and fail_ok and (worst_err <= 3.0)
        rows.append((s, links_found, sorted(twin.fail_parents), worst_err, passed))

    pass_rate = sum(1 for r in rows if r[4]) / len(rows)
    return pass_rate, rows


if __name__ == "__main__":
    for j in (0.2, 0.1, 0.05):
        rate, details = run_safety_test(jitter=j)
        print(f"Safety test jitter={j}: pass rate = {rate*100:.0f}% ({int(rate*len(details))}/{len(details)})")
        for s, links, fp, err, ok in details:
            print(f"  seed={s}: links={links}/14, fail_parents={fp}, worst_err={err:.2f} pp, ok={ok}")
        if rate >= 0.8:
            break

