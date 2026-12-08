"""Generate copy-ready docs/SUBMISSION_ANSWERS.md strictly from saved JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "docs" / "SUBMISSION_ANSWERS.md"


def load_json(name: str) -> dict:
    with open(ROOT / name, "r") as f:
        return json.load(f)


def main() -> None:
    perf = load_json("perf.json")
    bench = load_json("benchmark.json")
    real = load_json("real_data.json")

    hw = perf["hardware"]
    libs = hw["libraries"]
    st = perf["stages"]
    res = perf["resources"]
    bsum = bench["summary"]
    hsum = bench.get("holdout_summary", {})
    sp = real["split"]
    r_raw = real["runs"]["raw"]
    r_reg = real["runs"]["regime_normalized"]

    bench_all_pass = sum(
        1 for r in bench["factories"]
        if r["failure_causes_correct"] and r["decoys_ignored"] and r["worst_error_pp"] <= 3.0
    )
    holdout_all_pass = hsum.get("all_checks_passed_count")

    lines = [
        "# CausalTwin Submission Answers",
        "",
        "All numbers below are generated from `perf.json`, `benchmark.json`, and `real_data.json`.",
        "",
        "## Models and Libraries Used",
        "",
        f"- **Causal discovery:** PCMCI+ with partial-correlation tests (`tigramite {libs['tigramite']}`) and periodic wave removal (`numpy {libs['numpy']}`).",
        f"- **Structural equations:** Cycle breaking (`networkx {libs['networkx']}`) and ordinary linear regression per non-exogenous sensor (`scikit-learn {libs['scikit-learn']}`).",
        f"- **Failure-risk model:** Backward-elimination Logit (`p < 0.01`, `statsmodels {libs['statsmodels']}`) followed by logistic regression (`scikit-learn {libs['scikit-learn']}`).",
        f"- **Comparison baseline:** Gradient-boosting classifier (`GradientBoostingClassifier`, `scikit-learn {libs['scikit-learn']}`).",
        f"- **Intervention recommender:** Grid search over controllable knob changes simulated forward on the learned equations (`numpy {libs['numpy']}`).",
        "",
        "## Training Time (10 Runs on Default Factory)",
        "",
        f"- **Cause discovery (PCMCI+):** {st['discovery_pcmci']['median_s']:.4f} s median ({st['discovery_pcmci']['p95_s']:.4f} s p95).",
        f"- **Equation learner (linear regressions):** {st['equation_learner']['median_s']:.4f} s median ({st['equation_learner']['p95_s']:.4f} s p95).",
        f"- **Failure-risk model (Logit selection + fit):** {st['failure_risk_model']['median_s']:.4f} s median ({st['failure_risk_model']['p95_s']:.4f} s p95).",
        f"- **Total CausalTwin fit (discovery + equations + failure risk):** {st['full_twin_fit']['median_s']:.4f} s median ({st['full_twin_fit']['p95_s']:.4f} s p95).",
        f"- **Standard ML baseline fit:** {st['standard_ml_fit']['median_s']:.4f} s median ({st['standard_ml_fit']['p95_s']:.4f} s p95).",
        f"- **Confidence resampling (20 contiguous windows, 1 run):** {st['confidence_20_windows']['median_s']:.2f} s.",
        "",
        "## End-to-End and Live Inference Latency",
        "",
        f"- **End-to-end (raw data -> discovery -> fitted twin -> first recommendation):** {st['end_to_end']['median_s']:.4f} s median ({st['end_to_end']['p95_s']:.4f} s p95).",
        (
            f"- **Stage breakdown (medians):** simulate data {st['simulate_train']['median_s']:.4f} s -> "
            f"PCMCI+ discovery {st['discovery_pcmci']['median_s']:.4f} s -> equation learner {st['equation_learner']['median_s']:.4f} s -> "
            f"failure-risk model {st['failure_risk_model']['median_s']:.4f} s -> best-fix search {st['recommend']['median_s']:.4f} s."
        ),
        f"- **One what-if simulation (1,000 rows):** {st['one_whatif']['median_s'] * 1000:.2f} ms median ({st['one_whatif']['p95_s'] * 1000:.2f} ms p95).",
        f"- **One failure-risk update (1,000 rows):** {st['one_risk_update']['median_s'] * 1000:.2f} ms median ({st['one_risk_update']['p95_s'] * 1000:.2f} ms p95).",
        "",
        "## Hardware",
        "",
        f"- **CPU:** {hw['cpu_model']} ({hw['cpu_cores']} cores).",
        f"- **RAM:** {hw['ram_gb']} GB.",
        f"- **GPU:** {hw['gpu']} (none used or required).",
        f"- **OS / Python:** {hw['os']} / Python {hw['python']}.",
        "",
        "## Fine-Tuning and Adaptation",
        "",
        "- **Fine-tuning / pretrained weights:** None. There are no pretrained neural weights and no fine-tuning loop.",
        f"- **Adapting to a new machine:** CausalTwin refits cleanly from scratch in {st['full_twin_fit']['median_s']:.2f} s median ({st['end_to_end']['median_s']:.2f} s through first recommendation).",
        "",
        "## Model Size and Parameter Count",
        "",
        f"- **CausalTwin:** {res['twin_total_parameters']} parameters total ({res['saved_twin_bytes']:,} bytes saved).",
        f"- **Standard ML baseline:** {res['standard_ml_trees']} trees with {res['standard_ml_total_nodes']:,} nodes ({res['saved_standard_ml_bytes']:,} bytes saved).",
        f"- **Runtime memory:** {res['tracemalloc_peak_mb']} MB peak Python allocation; {res['process_max_rss_mb']} MB process max RSS.",
        "",
        "## Data Used",
        "",
        "- **Simulated factory:** 6,000 training rows and 6,000 test rows (default seeds 1 and 2; 1,000-row active window) with known intervention truth.",
        (
            f"- **20-factory benchmark (seeds 100-119, jitter 0.2):** {bench_all_pass} of {bsum['num_factories']} passed all checks "
            f"({bsum['failure_causes_correct_count']}/{bsum['num_factories']} exact failure causes, "
            f"{bsum['decoys_ignored_count']}/{bsum['num_factories']} misleading sensors ignored, median worst error {bsum['median_worst_error_pp']:.2f} pp)."
        ),
    ]
    if holdout_all_pass is not None:
        lines.append(
            f"- **20-factory hold-out set (seeds 300-319, jitter 0.2):** {holdout_all_pass} of {hsum['num_factories']} passed all checks "
            f"({hsum['failure_causes_correct_count']}/{hsum['num_factories']} exact failure causes, "
            f"{hsum['decoys_ignored_count']}/{hsum['num_factories']} misleading sensors ignored, median worst error {hsum['median_worst_error_pp']:.2f} pp)."
        )
    lines.extend([
        (
            f"- **Public turbofan check — {real['dataset_label']} (`{real['subset']}`):** "
            f"{sp['total_engines']} engines / {sp['total_rows']:,} rows split 70/30 by engine ({sp['train_engines']} train, {sp['test_engines']} test; RUL <= 30 cycles). "
            f"Held-out AUC: logistic {r_raw['logistic_risk_model']['auc']:.4f} vs baseline {r_raw['gbdt_baseline']['auc']:.4f} (raw), "
            f"and logistic {r_reg['logistic_risk_model']['auc']:.4f} vs baseline {r_reg['gbdt_baseline']['auc']:.4f} (regime-normalized). "
            f"Citation: {real['citation']}."
        ),
        "",
        "## Known Limits",
        "",
        "- **Simulated ground truth:** Counterfactual intervention effects and repair recommendations are validated on simulated factories where truth is known.",
        "- **Expert links supplied:** Two domain links (`wear -> vibration`, `wear -> oil_pressure`) are provided alongside discovered links.",
        "- **Confidence intervals:** Resampled windows overlap, so confidence intervals are slightly narrow and measure consistency rather than proof of truth.",
        (
            "- **C-MAPSS scope:** On NASA C-MAPSS FD002, the benchmark checks unseen warning prediction and wear-sensitive sensor selection, "
            "not repair recommendations (no controllable knob changes wear and there is no intervention answer key). "
            f"Cause discovery on FD002 is dense ({r_raw['discovery']['total_links']} raw, {r_reg['discovery']['total_links']} regime-normalized) "
            "because sensors drift together with hidden wear, so that graph is not interpreted."
        ),
        "- **Large networks:** Joint discovery slows down as sensor counts grow, so large plants should run one twin per machine or line.",
        "",
    ])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines))
    print(f"Wrote {OUT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()

