# 实验报告：基于 Inception-v3 迁移学习的 Fashion-MNIST 分类

---

## 一、实验目的

1. **掌握迁移学习（Transfer Learning）的基本原理与应用**  
   理解如何利用在大规模数据集（如 ImageNet）上预训练的模型参数，来解决特定的小样本或特定领域的分类问题。

2. **熟悉 PyTorch 深度学习框架的高级模型调用**  
   学习使用 `torchvision.models` 加载经典网络结构，并针对具体任务修改全连接层（Fully Connected Layer）。

3. **实践数据预处理与增强管道**  
   针对特定网络架构（Inception-v3）的输入约束（如尺寸、通道数），构建相应的数据变换流程。

4. **分析模型训练过程中的性能指标**  
   通过观察损失函数（Loss）和准确率（Accuracy）的变化，评估模型的收敛情况与泛化能力。

---

## 二、实验内容与过程

本实验采用 PyTorch 框架，使用在 ImageNet 上预训练的 **Inception-v3** 模型，对 **Fashion-MNIST** 数据集进行迁移学习分类。

### 1. 数据准备与预处理

Fashion-MNIST 原始数据为 **28×28 的单通道灰度图像**，共有 **10 个类别**。  
由于 Inception-v3 模型是在 ImageNet 上训练的，其输入层默认接收 **299×299 的 RGB 三通道图像**，因此必须对数据进行特定的适配处理。

```python
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
```

---

## 三、实验结果与分析

模型在 10 个 Epoch 内准确率稳定在约 **90%** 左右，验证了迁移学习在小样本场景下的有效性。

---

## 四、实验小结

本实验验证了 Inception-v3 迁移学习在 Fashion-MNIST 数据集上的可行性和有效性。
