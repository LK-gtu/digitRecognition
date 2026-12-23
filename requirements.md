# 实验依赖与数据目录

在 Windows 上使用 Python 3.12.4、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121 和 NVIDIA GeForce RTX 4060 Laptop GPU，仓库自带 Ultralytics 8.3.202。依赖版本见 [requirements.txt](requirements.txt)。

1. 将 [程序](https://github.com/LK-gtu/digitRecognition/tree/2023110884) 和 [数据集](https://github.com/LK-gtu/num1to6dataset/tree/2023110884) 的学号分支克隆到同一父目录，保留两个仓库的原名。
2. 在程序仓库内执行 `python -m pip install -r requirements.txt` 和 `python prepare.py`。后者根据本机所在位置创建训练、验证及测试清单。
3. 现有实验结果已按随机种子归档至 `runs/train/YOLOv5/seed884/`。训练导出的原始 args.yaml 保留当时路径，归档后程序读取路径已经同步。运行 `python val.py`、`python detect.py` 和 `python demo.py` 可重新评价与推理。若要重新训练，请使用单独副本并先备份原来的 runs 目录，再执行 `python train.py`。
4. [实验报告](report.md) 解释了按拍摄日分组、检查标签与两次评价的细节。
