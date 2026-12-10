# PIDScout

**AI symbol takeoff for P&ID drawings.**

Detect valves, instruments and piping components on piping and instrumentation diagrams (P&IDs) and turn them into a parts takeoff, the count an estimator does by hand before pricing a job.

**Live demo:** [nishsm.github.io/pidscout](https://nishsm.github.io/pidscout/) (runs entirely in the browser with TensorFlow.js; source in `demo/`)

![PIDScout detecting symbols on a held-out drawing](docs/pidscout-demo.gif)

## What it does

1. **Downscale** a large drawing so symbols are about 25 px, the size the model was trained on.
2. **Tile** the sheet into overlapping 640 px tiles so small symbols survive.
3. **Detect** symbols in each tile with a fine-tuned **YOLO11n** model exported to **ONNX**.
4. **Merge** tile detections back into sheet coordinates with class-wise NMS.
5. **Take off**: group counts into a parts list (valves, safety devices, piping components, instruments) and flag low-confidence items for a human check.
6. **Summarize** (optional): Claude writes a short takeoff note for the estimator: what to double-check and what the drawing alone cannot tell them. Quantities always come from the detector, never from the LLM.

## Results

| Evaluation | Result |
|---|---|
| Validation tiles (300 tiles from 20 drawings, 3,354 symbols) | mAP@50 **98.6%**, mAP@50-95 **89.0%**, precision 95.6%, recall 96.2% |
| Full-drawing takeoff on 3 unseen drawings (330 symbols, conf 0.5, IoU 0.5) | precision **95.4%**, recall **99.7%** |

Trained for 12 epochs on 1,200 tiles cut from 80 drawings, on CPU (2 cores, about 80 minutes). The API (ONNX Runtime, CPU) processes a full drawing in about 1 second; the browser demo (TensorFlow.js, WebGL) is slower on machines without a GPU.

## Run the API

```bash
docker build -t pidscout .
docker run -p 8000:8000 pidscout
# optional Claude takeoff note: docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... pidscout

curl -F "file=@samples/pid-sample-1.jpg" "http://localhost:8000/takeoff?conf=0.5"
```

Or without Docker: `pip install -r requirements.txt && uvicorn app.main:app`. Open `http://localhost:8000` for an upload page and `/docs` for the OpenAPI docs.

`POST /takeoff` returns:

```json
{
  "total_symbols": 104,
  "line_items": [
    {"symbol": "Ball_Valve", "description": "Ball valve", "category": "Valves",
     "quantity": 9, "mean_confidence": 0.91, "low_confidence": 0}
  ],
  "detections": [{"symbol": "Ball_Valve", "confidence": 0.94, "box": [412.0, 1033.5, 455.2, 1061.0]}],
  "summary": null
}
```

## Train it yourself

```bash
pip install -r requirements-train.txt
# put the YOLO-format Digitize-PID dataset at data/digitize-pid
bash scripts/train.sh
```

`scripts/make_tiles.py` downscales each drawing by 1/3 and cuts 640 px tiles with 64 px overlap, keeping a box only if at least 60% of it falls inside the tile.

## Layout

```
app/detector.py   tiled ONNX inference + NMS (numpy, Pillow, onnxruntime only)
app/parts.py      symbol catalog, takeoff table, optional Claude note
app/main.py       FastAPI service
scripts/          tiling and training
models/           pid-yolo11n.onnx (10 MB)
samples/          three held-out drawings
```

## Limits

- Trained only on **synthetic** drawings (Digitize-PID). Real P&IDs use company-specific symbol styles and scan noise, so expect lower accuracy on them without fine-tuning on a few labeled sheets.
- Detects symbols only. It does not read tags, line numbers or connectivity; those are the natural next steps (OCR plus line tracing).
- Trained on CPU with a small model for a quick build; a larger model, more drawings and more epochs would push accuracy higher.

## Data and credit

Digitize-PID: Paliwal, S., Jain, A., Sharma, M., & Vig, L. (2021). *Digitize-PID: Automatic Digitization of Piping and Instrumentation Diagrams.* [arXiv:2109.03794](https://arxiv.org/abs/2109.03794). YOLO-format conversion from [yunwoong7/digitize-pid-yolo](https://github.com/yunwoong7/digitize-pid-yolo). Check the dataset's terms before any commercial use. Code in this repository is MIT licensed.

Built by [Nishanth Madthila](https://www.linkedin.com/in/nishanthsm01/).
