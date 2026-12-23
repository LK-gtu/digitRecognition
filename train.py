"""One training trajectory, two predeclared checkpoints, no test data."""
from pathlib import Path
import os
os.environ.setdefault("YOLO_OFFLINE", "true")
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

ROOT = Path(__file__).resolve().parent
EARLY, TOTAL = 8, 20

def check_split(trainer):
    valid = set(Path("local_data/val.txt").read_text(encoding="utf8").splitlines())
    held = set(Path("local_data/test.txt").read_text(encoding="utf8").splitlines())
    observed = set(trainer.test_loader.dataset.im_files)
    assert observed == valid and not held.intersection(observed), "Unexpected validation set"
    print(f"Verified validation loader: {len(observed)} images, zero test overlap.")

def snapshot(trainer):
    if trainer.epoch + 1 == EARLY:
        strip_optimizer(trainer.last, str(trainer.wdir / "epoch08.pt"))

if __name__ == "__main__":
    os.chdir(ROOT)
    if not Path("local_data/fit.yaml").exists():
        from prepare import prepare
        prepare()
    if Path("runs/train/YOLOv5/seed884/results.csv").exists():
        raise FileExistsError("Archive the previous runs directory before retraining.")
    model = YOLO("ultralytics/cfg/models/v5/yolov5n.yaml")
    model.add_callback("on_train_start", check_split)
    model.add_callback("on_model_save", snapshot)
    model.train(data="local_data/fit.yaml", imgsz=416, epochs=TOTAL,
                batch=32, workers=2, device=0, cache=False, amp=True,
                optimizer="AdamW", lr0=0.002, seed=884, deterministic=True,
                fliplr=0.0, close_mosaic=4, plots=True,
                project="runs/train/YOLOv5", name="seed884", exist_ok=True)
