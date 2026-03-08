# Fashion MNIST AlexNet - Pure NumPy Implementation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

一个**从零开始**、**纯 NumPy 实现**的简化版 AlexNet 深度学习框架，用于 Fashion MNIST 图像分类任务。本项目完全手动实现了神经网络的前向传播、反向传播、优化器等核心组件，是学习深度学习原理的绝佳实践。

## ✨ 项目亮点

- 🔧 **纯手工实现**：不依赖任何深度学习框架（PyTorch/TensorFlow），所有核心算法手写
- 📦 **完整功能**：包含卷积层、全连接层、批归一化、Dropout、池化层等
- 🚀 **性能优化**：使用 im2col 算法优化卷积计算，Numba JIT 加速
- 📈 **现代训练技术**：支持 Momentum、L2 正则化、带 Warmup 的余弦退火学习率调度
- 🎯 **SOTA 性能**：在 Fashion MNIST 测试集上达到 **92.73%** 准确率

## 🏗️ 模型架构

简化版 AlexNet 架构，包含 5 个卷积块和 3 个全连接层：

```
输入 (28×28×1)
├─ Conv1: 1→32, k=5, BN, ReLU, MaxPool → 32×14×14
├─ Conv2: 32→64, k=3, BN, ReLU, MaxPool → 64×7×7
├─ Conv3: 64→128, k=3, BN, ReLU → 128×7×7
├─ Conv4: 128→128, k=3, BN, ReLU → 128×7×7
├─ Conv5: 128→64, k=3, BN, ReLU, MaxPool → 64×3×3
├─ Flatten → 576
├─ FC1: 576→512, BN, ReLU, Dropout(0.5)
├─ FC2: 512→256, BN, ReLU, Dropout(0.5)
└─ FC3: 256→10 → Softmax 输出
```

## 📦 安装

### 环境要求

- Python 3.10+
- NumPy
- Pandas
- Matplotlib
- Numba
- Scikit-learn (用于评估)

### 快速开始

```bash
# 克隆项目
git clone https://github.com/YOUR_USERNAME/fashion-mnist-alexnet.git
cd fashion-mnist-alexnet

# 安装依赖
pip install -r requirements.txt

# 或使用 uv（推荐）
uv pip install -r requirements.txt
```

## 🚀 使用指南

### 训练模型

```bash
# 开始训练（使用 uv run）
uv run examples/train.py

# 或直接在 src 目录运行
cd src
uv run train.py
```

### 模型预测与评估

```bash
# 运行预测和完整评估
uv run examples/predict.py

# 或直接在 src 目录运行
cd src
uv run predict.py
```

## 📊 性能表现

### 最佳模型结果

| 模型 | Epochs | 学习率 | Batch Size | 测试集准确率 |
|------|--------|--------|------------|-------------|
| Best Model | 50 | 0.008 | 128 | **92.73%** |
| Vice Best | 30 | 0.005 | 96 | **92.71%** |

### 训练曲线

![训练曲线](./train_curve_e50_lr0.005_bs128_w5.6_m0.9_wd0.0001.png)

### 混淆矩阵

![混淆矩阵](./confusion_matrix_e50_lr0.005_bs128_w5.6_m0.9.pkl.png)
![混淆矩阵](./confusion_matrix_e30_lr0.005_bs128_w3.6_m0.9.pkl.png)

### 特征可视化

![卷积核可视化](./conv1_filters_trained_model_e50_lr0.005_bs128_w5.6_m0.9.png)

## 📁 项目结构

```
fashion-mnist-alexnet/
├── src/
│   ├── data.py          # 数据加载与预处理
│   ├── layers.py        # 神经网络层定义
│   ├── model.py         # AlexNet 模型架构
│   ├── train.py         # 训练逻辑
│   ├── predict.py       # 预测与评估
│   ├── util.py          # 损失函数、优化器
│   └── visual.py        # 可视化功能
├── Fashion_MNIST/       # 数据集目录
├── examples/            # 使用示例
├── results/             # 训练结果（模型、图像、日志）
│   ├── models/          # 训练的模型文件
│   └── images/          # 训练曲线、混淆矩阵等
├── coursework/          # 课程作业相关文档（非必需）
├── requirements.txt     # Python 依赖
├── README.md            # 项目说明
├── LICENSE              # 开源许可证
├── 调参过程.md           # 调参经验记录
└── AlexNet.md           # 模型架构说明
```

## 🔬 核心实现

### 神经网络层 (`src/layers.py`)

- **Conv2D**: 2D 卷积层，支持 stride/padding，使用 im2col 算法优化
- **Linear**: 全连接层，He 初始化
- **BatchNormalization**: 批归一化，支持 1D/2D
- **MaxPooling2D**: 最大池化，Numba 加速
- **Dropout**: 随机失活正则化
- **ReLU/Softmax**: 激活函数

### 优化器 (`src/util.py`)

- **SGD**: 随机梯度下降
  - ✅ Momentum 动量
  - ✅ L2 正则化（权重衰减）
  - ✅ 带 Warmup 的余弦退火学习率调度

### 训练特性 (`src/train.py`)

- ✅ 自动学习率调度
- ✅ 训练/测试集性能监控
- ✅ 模型保存与加载
- ✅ 训练日志记录

## 📝 调参经验

详细的调参过程和实验记录请查看 [调参过程.md](./调参过程.md)

### 关键发现

1. **Batch Size**: 128 是最佳平衡点（BN 效果与内存占用）
2. **学习率**: 0.005-0.008 范围最合适
3. **Warmup**: 总 epoch 的 10%-15% 作为热身阶段
4. **优化器**: Momentum=0.9 效果稳定

## 🎓 教育意义

本项目适合：

- 📖 深度学习初学者理解神经网络底层原理
- 🔍 学习反向传播、梯度下降等核心算法
- 💻 实践 NumPy 数值计算与优化技巧
- 🎯 了解 CNN 架构设计与训练技巧

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](./LICENSE) 文件

## 🙏 致谢

- Fashion MNIST 数据集：https://github.com/zalandoresearch/fashion-mnist
- AlexNet 原始论文：[ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)

## 📬 联系方式

如有问题或建议，欢迎通过 GitHub Issues 联系！

---

*这是一个课程作业的纪念版本，记录了一段呕心沥血的学习旅程* 🎓
