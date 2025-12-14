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

- yolo的标签格式必须为.txt文件，保存标签时在工具栏中的“保存”按钮下方，单击“ PascalVOC”按钮切换为YOLO格式。
- 标签列表在处理图像列表的过程中不得更改。保存图像时，classes.txt也将被更新，而以前的注释将不被更新。（**图片中的数字123456，打标签时必须先找到数字1打好标签，再打数字2，依次类推。  ！！！不能按图片中数字顺序打标签**）
- 训练集和测试集的图片比例为 8：2
