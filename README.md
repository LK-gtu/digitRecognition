# 单数字图片识别人工智能识别

**目标**: 识别图片中数字 1--6 的位置

**工具**: Yolo v5

1.环境配置：

- Python version: 3.10.14
- PyTorch version: 2.2.2
- ultralytics: 8.3.202
- CUDA version (torch): 12.1

** pytorch的版本要根据自己电脑的显卡实际情况选择合适的版本**

2.构建数据集：

- 数据集都在dataset文件夹下面, 这里的train文件用于训练模型，test用于训练完成后检测
数据集结构：
```
               dataset
               |- images
               |     |-test
               |     |-train
               |- labels
               |     |-test
               |     |-train
```
- data.yaml 文件中需要指明数据集文件路径、分类种数及类别名称

3.脚本文件说明:（详细的超参数介绍及取值见具体的脚本）
```
    train.py    #训练模型的脚本
    val.py      #使用训练好的模型计算指标的脚本
    detect.py   #推理的脚本
    get_FPS.py  #计算模型储存大小、模型推理时间、FPS的脚本
```
4.模型训练的默认超参数在这个文件中：
```
ultralytics/cfg/default.yaml
```
5.打标签所用的工具：labelImg

参考网址：https://pypi.org/project/labelImg/

这个工具使用的时候要注意的问题：

- yolo的标签格式必须为 .txt 文件，保存标签时在工具栏中的“保存”按钮下方，单击“ PascalVOC”按钮切换为YOLO格式。
- 标签列表在处理图像列表的过程中不得更改。保存图像时，classes.txt也将被更新，而以前的注释将不被更新。（**图片中的数字123456，打标签时必须先找到数字1打好标签，再打数字2，依次类推。  ！！！不能按图片中数字顺序打标签**）
- 训练集和测试集的图片比例为 8：2

## 操作流程

将本次的一些**关键操作截屏**，存在 report-pics 文件夹内，在本项目的根目录下，写一份 report.md 并上传，作为本次作业的**报告**。

如果修改了超参数或者模型文件，也需要在 report.md 中说明。

### 图片标记

0. 从github 上clone 数据集，数据集地址：`git@github.com:dusgroup/num1to6dataset.git`
1. 进入 num1to6dataset ，对 images/test/ 文件夹下的图像文件打标签。
2. 保存标签文件为 相同文件名.txt
3. 将所打的标签文件上传到服务器，需要在 num1to6dataset 文件夹下操作：
```bash
git branch 你的学号
git checkout 你的学号
git add labels/test/*.txt
git commit -m "你的学号, 图片标签"
git push origin 你的学号
```
4. 在 https://github.com/dusgroup/num1to6dataset 中，创建一个 pull request
5. 以学号为标记，每一位同学针对学号在前一位（数字更小）的同学的 commit 进行审核并进行合并。学号在第一位的同学审核学号在最后一位的同学的 commit
6. 合并后，删除以学号命名的分支
7. 在本地 num1to6dataset 文件夹下操作，切换到 main 分支，删除学号分支
```bash
git checkout main
git branch -D 你的学号
git pull
```
8. 在所有同学都提交了测试数据集的标签后，再次更新本地数据库，在本地 num1to6dataset 文件夹下操作
```bash
git checkout main
git pull
```

### 训练准备工作
1. Clone 本项目
2. 利用 AI editor 找出本项目所需要的 python 库，生成 requirements.txt 进行安装，requirements.txt 需要上传
3. 可以调节 train.py 中的超参数，进行训练（以达到最佳效果），如修改了超参数，需要在 report.md 中说明修改了哪些超参数及其取值
4. 也可以修改 ultralytics/yolo/models/ 下的模型文件，进行训练（以达到最佳效果），如修改了模型文件，需要在 report.md 中说明修改了哪些模型文件及其改动内容


### 训练
进入项目所在的文件夹 digitRecognition
```bash
python train.py
```

运行所得的结果文件存放在 `runs/train/YOLOv5`，如果有多组训练结果，只需要上传最佳的一组即可，文件夹名称必须是 `YOLOv5`（大小写敏感）。在结果文件中，以下几个比较重要：
- `weights` 文件夹下的 .pt 文件，是模型的训练所得的结果（即权重系数的值）
- `confusion_matrix*.png`为模型在测试集上的表现（即正确值的数量对预测值的数量(比值)）**这个文件需要上传，作为结果**
- results.csv 这是训练过程结果，残差、每一次训练的损失值、…… **这个文件需要上传，作为结果**
- ｀results.png` 这是训练过程图 **这个文件需要上传，作为结果**
- `args.yaml` 这是训练产生的配置文件  **这个文件需要上传，作为结果**

### 检验

```bash
python val.py
```
将检验结果上传。

### 推理
```
python detect.py
```
将推理结果上传。