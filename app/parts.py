"""Turn symbol detections into a takeoff: counts, categories and an optional LLM summary."""
from __future__ import annotations

import json
import os
from collections import Counter

# Category and plain-English description for each Digitize-PID class.
CATALOG: dict[str, tuple[str, str]] = {
    "Gate_Valve": ("Valves", "Gate valve"),
    "Globe_Valve": ("Valves", "Globe valve"),
    "Ball_Valve": ("Valves", "Ball valve"),
    "Plug_Valve": ("Valves", "Plug valve"),
    "Butterfly_Valve": ("Valves", "Butterfly valve"),
    "Butterfly_Valve_Alt": ("Valves", "Butterfly valve (alternate symbol)"),
    "Needle_Valve": ("Valves", "Needle valve"),
    "Check_Valve": ("Valves", "Check valve"),
    "3-Way_Valve": ("Valves", "Three-way valve"),
    "Angle_Valve": ("Valves", "Angle valve"),
    "Diaphragm_Valve": ("Valves", "Diaphragm valve"),
    "Double_Block_Valve": ("Valves", "Double block valve"),
    "Control_Valve": ("Valves", "Control valve"),
    "Solenoid_Valve": ("Valves", "Solenoid valve"),
    "Closed_Valve": ("Valves", "Valve, normally closed"),
    "Safety_Valve": ("Safety devices", "Safety valve"),
    "Relief_Valve": ("Safety devices", "Relief valve"),
    "Pressure_Relief_Valve": ("Safety devices", "Pressure relief valve"),
    "Flame_Arrestor": ("Safety devices", "Flame arrestor"),
    "Orifice": ("Piping components", "Orifice plate"),
    "Blind_Flange": ("Piping components", "Blind flange"),
    "Reducer": ("Piping components", "Reducer"),
    "Strainer": ("Piping components", "Strainer"),
    "Spectacle_Blind": ("Piping components", "Spectacle blind"),
    "Spacer": ("Piping components", "Spacer"),
    "Silencer": ("Piping components", "Silencer"),
    "Static_Mixer": ("Piping components", "Static mixer"),
    "Indicator_General": ("Instruments", "General indicator"),
    "Rotameter": ("Instruments", "Rotameter (flow)"),
    "Differential_Indicator": ("Instruments", "Differential indicator"),
    "Position_Switch": ("Instruments", "Position switch"),
    "Controller": ("Instruments", "Controller"),
}
CATEGORY_ORDER = ["Valves", "Safety devices", "Piping components", "Instruments"]


def takeoff(detections) -> dict:
    counts = Counter(d.name for d in detections)
    conf = {}
    for d in detections:
        conf.setdefault(d.name, []).append(d.conf)
    items = []
    for name, n in counts.items():
        cat, desc = CATALOG.get(name, ("Other", name.replace("_", " ")))
        items.append({
            "symbol": name, "description": desc, "category": cat, "quantity": n,
            "mean_confidence": round(sum(conf[name]) / n, 3),
            "low_confidence": sum(c < 0.7 for c in conf[name]),
        })
    items.sort(key=lambda r: (CATEGORY_ORDER.index(r["category"]) if r["category"] in CATEGORY_ORDER else 99,
                              -r["quantity"]))
    return {"total_symbols": len(detections), "line_items": items}


def llm_summary(table: dict) -> str | None:
    """Ask Claude for a short takeoff summary. Returns None when no API key is set."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    import anthropic

    client = anthropic.Anthropic(api_key=key)
    prompt = (
        "You are helping a piping estimator. Below is an automatic symbol takeoff from one P&ID "
        "drawing (counts by symbol type, with detector confidence). Write a short takeoff note: "
        "a two-sentence overview, the line items an estimator should double-check (low confidence "
        "or unusual counts), and what the drawing alone cannot tell them (sizes, ratings, line "
        "numbers). Do not invent quantities.\n\n" + json.dumps(table, indent=1)
    )
    msg = client.messages.create(model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
                                 max_tokens=600, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
