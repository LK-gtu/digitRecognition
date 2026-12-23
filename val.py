"""Fixed held-out evaluation. The training-time CSV uses the validation split only."""
import os, json
from pathlib import Path
os.environ.setdefault("YOLO_OFFLINE","true")
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/train/YOLOv5/seed884/weights"
MODELS = {"epoch08":"epoch08.pt","epoch20":"last.pt"}

if __name__ == "__main__":
    os.chdir(ROOT)
    out = {}
    for name,file in MODELS.items():
        model = YOLO(WEIGHTS/file)
        metrics = model.val(data="local_data/data.yaml",split="test",imgsz=416,
                            device=0,workers=0,batch=32,conf=.001,iou=.7,plots=True,
                            project="runs/test",name=name,exist_ok=True)
        b = metrics.box
        scores = {str(i+1):dict(precision=float(b.p[i]),recall=float(b.r[i]),
                    AP50=float(b.ap50[i]),AP=float(b.ap[i])) for i in range(6)}
        out[name] = dict(precision=float(b.mp),recall=float(b.mr),mAP50=float(b.map50),
                         mAP=float(b.map),ms=float(metrics.speed["inference"]),classes=scores)
        print(name,out[name])
        Path("runs/test/metrics.json").write_text(json.dumps(out,indent=2))
