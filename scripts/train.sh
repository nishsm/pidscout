#!/usr/bin/env bash
# Reproduce the model: tile Digitize-PID drawings, fine-tune YOLO11n, export to ONNX.
# Expects the YOLO-format Digitize-PID dataset at data/digitize-pid (images/, labels/{train,val}/, data.yaml).
set -euo pipefail
python scripts/make_tiles.py data/digitize-pid data/tiles --n-train 80 --n-val 20
yolo detect train model=yolo11n.pt data=data/tiles/data.yaml imgsz=640 epochs=12 batch=8 \
  fliplr=0.0 hsv_h=0 hsv_s=0 close_mosaic=3 cos_lr=True seed=0 val=False project=runs name=pid exist_ok=True
yolo detect val model=runs/pid/weights/last.pt data=data/tiles/data.yaml imgsz=640
yolo export model=runs/pid/weights/last.pt format=onnx imgsz=640 simplify=True opset=12
cp runs/pid/weights/last.onnx models/pid-yolo11n.onnx
# Browser model for demo/: export TF.js (needs tensorflow + tensorflowjs), then
#   tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model pid_saved_model demo/model
