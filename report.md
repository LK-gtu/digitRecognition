# 单数字图片识别项目报告(模板)

- 学号：____________________
- 姓名：____________________
- 日期：____年____月____日
- 课程/项目：数字 1–6 目标检测

## 1. 项目简介
- 任务描述：识别图片中数字 1–6 的位置（YOLOv5）。
- 数据来源：`num1to6dataset`（train/test 划分）。
- 代码仓库：`digitRecognition`。

## 2. 环境配置
- 硬件：CPU/GPU（型号、显存）
- 软件：
  - OS：________
  - Python：________
  - PyTorch：________ (CUDA/cuDNN 版本)
  - Ultralytics：________
- 依赖安装：`pip install -r requirements.txt`

## 3. 数据集与标注
- 数据结构：`images/{train,test}`，`labels/{train,test}`
- 类别：6 类（数字 1–6）
- 标注说明：YOLO txt；标注顺序需按数字 1→6
- 数据示例图（插入图）
  - ![样例图片](path/to/sample_image.png)
  - ![样例标签](path/to/sample_label.png)

## 4. 训练设置
- 脚本：`python train.py`
- 关键超参：imgsz=640，epochs=___，batch=___，optimizer=SGD/AdamW，workers=___
- 设备：单/多 GPU（device=__）
- 配置文件：`ultralytics/cfg/default.yaml`（如有修改列出）

## 5. 训练过程与日志
- 训练曲线：
  - ![loss 曲线](path/to/results.png)
  - ![混淆矩阵](path/to/confusion_matrix.png)
- 训练日志文件：`runs/train/YOLOv5/` 下的 `results.csv`、`args.yaml`
- 备注：如有异常/重启/断点续训说明

## 6. 测试与验证
- 脚本：`python val.py`
- 数据 split：test
- 核心指标（示例表格，按实际替换）：

| 指标 | 数值 |
| --- | --- |
| Precision | 0.___ |
| Recall | 0.___ |
| mAP50 | 0.___ |
| mAP50-95 | 0.___ |
| 推理延迟 (ms/img) | ___ |
| FPS | ___ |

- 详细指标截图/表格：
  - ![指标表](path/to/metrics_table.png)

## 7. 推理与可视化
- 命令：`python detect.py`
- 检测效果图：
  - ![检测结果](path/to/detect_result.png)

## 8. 模型与文件
- 权重文件：`runs/train/YOLOv5/weights/best.pt`（大小：___ MB）
- 其它产物：`paper_data.txt`（如在验证时生成）、`results.csv`、`args.yaml`
- 备份/提交说明：需要上传的文件列表

## 9. 结论与改进
- 结论：模型表现、是否达成目标
- 改进方向：
  - 数据：增广/平衡/清洗
  - 模型：更大 backbone、蒸馏/剪枝/量化
  - 训练：更长训练/调参（lr, batch, warmup, cosine 等）
