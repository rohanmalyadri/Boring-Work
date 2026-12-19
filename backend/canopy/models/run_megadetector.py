"""MegaDetector v6 (compact YOLOv10) over a list of images. Runs in the separate .venv-md
environment (ultralytics), invoked as a subprocess by process_images.py.

usage: python run_megadetector.py <weights.pt> <list.txt> <out.json>
Writes {path: [{"cls": "animal"|"person"|"vehicle", "conf": float, "xyxy_norm": [x0, y0, x1, y1]}]}.
"""
import json
import sys

from ultralytics import YOLO


def main() -> None:
    weights, lst, out = sys.argv[1:4]
    paths = [p.strip() for p in open(lst) if p.strip()]
    model = YOLO(weights)
    res = {}
    for i in range(0, len(paths), 8):
        batch = paths[i:i + 8]
        for p, r in zip(batch, model.predict(batch, imgsz=1280, conf=0.05, device="cpu", verbose=False)):
            dets = []
            for b, c, k in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                dets.append({"cls": model.names[int(k)], "conf": round(float(c), 4), "xyxy_norm": [round(v, 4) for v in b]})
            res[p] = dets
        print(f"md {min(i + 8, len(paths))}/{len(paths)}", flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
