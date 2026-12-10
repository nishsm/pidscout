"""FastAPI service: upload a P&ID drawing, get detected symbols and a parts takeoff."""
from __future__ import annotations

import io
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from .detector import PIDDetector
from .parts import llm_summary, takeoff

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "pid-yolo11n.onnx"))
NAMES = [  # class order used in training
    "Gate_Valve", "Globe_Valve", "Ball_Valve", "Plug_Valve", "Butterfly_Valve", "Needle_Valve",
    "Orifice", "Check_Valve", "3-Way_Valve", "Angle_Valve", "Diaphragm_Valve", "Double_Block_Valve",
    "Flame_Arrestor", "Control_Valve", "Butterfly_Valve_Alt", "Blind_Flange", "Safety_Valve",
    "Relief_Valve", "Pressure_Relief_Valve", "Reducer", "Strainer", "Spectacle_Blind", "Spacer",
    "Silencer", "Closed_Valve", "Indicator_General", "Rotameter", "Solenoid_Valve",
    "Differential_Indicator", "Static_Mixer", "Position_Switch", "Controller",
]

app = FastAPI(title="PIDScout", version="0.1.0",
              description="Detect symbols on piping and instrumentation diagrams and count them into a parts list.")
detector = PIDDetector(MODEL, NAMES)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL.name, "classes": len(NAMES)}


@app.post("/takeoff")
async def run_takeoff(
    file: UploadFile = File(..., description="P&ID drawing as PNG or JPG"),
    conf: float = Query(0.5, ge=0.05, le=0.95),
    summary: bool = Query(False, description="Add a Claude-written takeoff note (needs ANTHROPIC_API_KEY)"),
):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Upload a PNG or JPG drawing.")
    dets = detector.detect(image, conf=conf)
    table = takeoff(dets)
    return {
        "image": {"width": image.width, "height": image.height},
        **table,
        "detections": [
            {"symbol": d.name, "confidence": round(d.conf, 3), "box": [round(v, 1) for v in d.box]} for d in dets
        ],
        "summary": llm_summary(table) if summary else None,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html><meta charset=utf-8><title>PIDScout API</title>
<body style="font:16px system-ui;max-width:720px;margin:40px auto;padding:0 16px">
<h1>PIDScout API</h1>
<p>POST a drawing to <code>/takeoff</code>, or try it here. Interactive docs are at <a href="/docs">/docs</a>.</p>
<form id=f><input type=file name=file accept="image/*" required> <button>Run takeoff</button></form>
<pre id=o style="white-space:pre-wrap;background:#f4f4f4;padding:12px"></pre>
<script>
f.onsubmit=async e=>{e.preventDefault();o.textContent='Running...';
const r=await fetch('/takeoff',{method:'POST',body:new FormData(f)});const j=await r.json();
o.textContent=j.line_items?j.line_items.map(i=>i.quantity+'  '+i.description+'  ('+i.category+')').join('\\n')+'\\n\\nTotal symbols: '+j.total_symbols:JSON.stringify(j,null,1)}
</script>"""
