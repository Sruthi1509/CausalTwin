"""Human-friendly sensor names and plain-English tooltip definitions."""
import html

SENSOR_LABELS = {
    "ambient": "Outside temperature",
    "load": "Machine load",
    "pump_speed": "Pump speed",
    "wear": "Bearing wear",
    "coolant_flow": "Coolant flow",
    "motor_temp": "Motor temperature",
    "vibration": "Vibration level",
    "oil_pressure": "Oil pressure",
    "power": "Power draw",
    "exhaust_temp": "Exhaust temperature",
    "noise_db": "Noise level",
    "humidity": "Room humidity",
    "voltage": "Supply voltage",
    "FAILURE": "Failure",
    "fail": "Failure (0/1)",
    "p_fail": "True failure risk",
}

TOOLTIPS = {
    "failure_risk": "Chance the machine fails during this period, shown as a percentage from 0% to 100%.",
    "points": "Direct difference between two percentages. Dropping from 50% to 35% is a 15-point drop.",
    "knob": "A machine setting or maintenance step operators can directly adjust to prevent failure.",
    "symptom": "A warning-sign sensor that rises when trouble starts, but changing it directly fixes nothing.",
    "causal_chain": "Step-by-step path showing how changing a control knob travels through sensors to failure.",
    "consistency": "How often the same cause link appears across different slices of historical data.",
    "confidence_range": "Expected effect spread across 20 historical data samples (5th to 95th percentile).",
    "expert_knowledge": "Two known engineering rules supplied upfront: bearing wear raises vibration and lowers oil pressure.",
    "standard_model": "A regular prediction model trained on correlations without separating causes from symptoms.",
    "what_if": "Testing a change inside the digital twin to see the effect before touching the machine.",
    "factory_seed": "Number that picks a brand-new machine with slightly different physical strengths and noise.",
    "situation": "The operating condition of the machine you are inspecting right now.",
    "root_cause": "The control knob whose abnormal value explains the largest share of current failure risk.",
    "impact_inputs": "Example business numbers used to estimate avoided failures and savings; edit them to match your plant.",
    "lag": "Time delay (in sensor steps) before a change in one variable affects the next.",
    "p_value": "Statistical check measuring how unlikely a link is by pure chance; lower means stronger evidence.",
    "pcmci": "Time-series discovery algorithm that finds directed cause links while removing shared waves.",
    "logit": "Statistical regression model used to select which sensors directly drive binary failure.",
    "auc": "Score from 0 to 1 showing how well warnings rank upcoming failures above healthy rows (1.0 is perfect).",
    "precision_recall": "Precision is the share of flagged rows truly within 30 cycles of failure; recall is the share of all such rows caught.",
    "regime_norm": "Compares each sensor against healthy values from the same flight altitude and speed condition.",
    "latency_p95": "Median is the typical run time; 95th percentile is the slow-case ceiling (19 of 20 runs are faster).",
}


def label_of(name):
    """Convert internal sensor name to a readable human label."""
    return SENSOR_LABELS.get(name, name)


def humanize_path(path):
    """Format a node list into a readable chain of cause and effect."""
    return " -> ".join(label_of(n) for n in path)


def humanize_paths(paths):
    """Format multiple causal chains into one plain-English line."""
    return "; ".join(humanize_path(p) for p in paths)


def info_icon(term_key):
    """Return a CSS-only keyboard-focusable (i) tooltip badge for the given term key."""
    tip = html.escape(TOOLTIPS.get(term_key, ""))
    if not tip:
        return ""
    return (
        '<span class="ct-tip-wrap">'
        '<button type="button" class="ct-tip-btn" aria-label="More info">i</button>'
        f'<span class="ct-tip-box" role="tooltip">{tip}</span>'
        "</span>"
    )

