# 实验报告：基于 Inception-v3 迁移学习的 Fashion-MNIST 分类

## 一、实验目的

1. **掌握迁移学习（Transfer Learning）的基本原理与应用**  

2. **熟悉 PyTorch 深度学习框架的高级模型调用**  

3. **实践数据预处理与增强管道**  

4. **分析模型训练过程中的性能指标**  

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

为了提高实验效率并验证小样本下的迁移学习效果，本实验采用随机采样的方式，仅抽取原始数据集的 1/20 进行训练和测试。

```
n = 20  # 设置采样比例为 1/20
rng = np.random.default_rng(42) # 固定随机种子以确保实验可复现

# 构建数据子集索引
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

# 构建 DataLoader，Batch Size 设置为 16
train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=16, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                          batch_size=16, shuffle=False)
```

### 2. 模型构建与迁移策略

实验加载了官方提供的 Inception-v3 预训练权重。迁移学习的核心步骤是替换模型的最后一层分类器，使其输出维度适配当前任务的类别数（10类）。

代码实现与分析：

```
# 加载预训练权重
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)

# 修改全连接层
# model.fc.in_features 获取原模型倒数第二层的输出特征数
# 替换为新的 Linear 层，输出节点数为 10
model.fc = nn.Linear(model.fc.in_features, 10)

model = model.to(device) # 部署模型至计算设备（GPU/CPU）
```

### 3. 优化器与训练配置

采用 Adam 优化器，学习率设定为 1e-4。该学习率较小，旨在对预训练的特征提取层参数进行微调（Fine-tuning），避免剧烈更新导致原有特征知识的丢失。

```
optimizer = optim.Adam(model.parameters(), lr=1e-4)
```

### 4. 训练与评估循环

训练过程共进行 10 个 Epoch。在训练循环中，针对 Inception-v3 的特殊输出结构进行了处理；在评估循环中，计算测试集上的平均损失与准确率。

```
# 训练阶段关键逻辑
out = model(x).logits  # 提取主分类器的输出
loss = F.cross_entropy(out, y) # 计算交叉熵损失

# 测试阶段关键逻辑
out = model(x) # 测试模式下直接返回 Tensor
correct += (out.argmax(1) == y).sum().item() # 统计预测正确的样本数
```


## 三、实验结果与分析

### 1. 实验数据记录

经过 10 轮（Epochs）的训练与测试，得到的损失值（Loss）与准确率（Accuracy）变化如下图所示：

![image](/image/1.png)

### 2.关键代码分析

关于预训练权重 (weights=DEFAULT)：
预训练权重是指模型在 ImageNet 等超大规模数据集上提前训练好的参数集合。本次实验代码中使用 weights=models.Inception_V3_Weights.DEFAULT，这意味着模型不再是“白纸一张”，而是直接继承了顶级的视觉识别能力。
如果不使用这行代码（即随机初始化），模型就是一个完全的初学者，面对 Fashion-MNIST 需要从零开始学习如何识别线条、圆圈和纹理，Loss 会非常高且收敛极慢。使用了预训练权重后，相当于模型已经“读过万卷书”，只需针对当前的“衣服分类”考题进行简单的复习（微调）。这也解释了为什么在 第 1 轮 训练结束时，准确率就能惊人地达到 88.00%，证明了迁移学习策略的有效性。

关于训练/评估模式切换 (train() vs eval())：
model.train() 和 model.eval() 是模型在“学习状态”和“考试状态”之间的切换开关。这一设置主要影响 Dropout 层和 Batch Normalization (BN) 层的工作方式。
在 train 模式下，Dropout 会随机“丢弃”一部分神经元，防止模型死记硬背（过拟合），且 BN 层会计算当前批次（batch）的均值和方差。而在 eval 模式下，Dropout 被关闭，所有神经元全力输出，BN 层则使用训练过程中积累的全局统计量。
如果遗漏了这一步，就像考试时还允许参考错误的笔记（即使用测试集小批量的局部统计量来归一化），会导致测试集的准确率大幅波动，无法反映模型的真实水平。实验结果中测试集准确率稳定在 89%-90%，反向验证了模式切换逻辑的正确性。

关于优化器学习率 (lr=1e-4)：
学习率（Learning Rate）控制了模型参数在每次迭代中更新的幅度，即优化过程中“下山”步子的大小。本次实验设置为 1e-4 (0.0001)，这是一个非常小的数值，属于经典的微调（Fine-tuning）参数范围。
如果学习率设置过大（如 0.1），参数更新步伐过猛，可能会破坏预训练好的底层特征（即“遗忘”了 ImageNet 学到的通用知识），导致模型性能不升反降。如果设置过小（如 1e-6），模型进步太慢，训练时间将无限拉长。
使用 1e-4 既保护了底层卷积层提取通用特征的能力，又允许顶层全连接层快速适应 Fashion-MNIST 的 10 分类任务，从而实现了快速且稳定的收敛。

关于分类决策 (argmax)：
argmax 操作是模型最终给出“分类答案”的关键决策步骤。模型输出的 out 是一个长度为 10 的数组（Logits），代表模型认为当前图片属于衬衫、鞋子、包包等 10 个类别的置信度得分。
代码中的 out.argmax(1) 的作用是从这 10 个得分中挑出数值最大的那个索引，作为模型的最终预测类别。这相当于模型在进行判断：“虽然我觉得它有 10% 像衬衫，但有 85% 像鞋子，所以我判定它是鞋子。”
实验结果中 correct 变量的累加正是基于这一逻辑。约 90% 的准确率表明，经过这一行代码的“择优”操作，模型在绝大多数情况下预测出的最大概率类别与真实标签 y 是一致的，证明模型成功建立了特征与类别之间的正确映射。
## 四、实验小结

本实验深入学习了 Inception 模型的核心设计理念，即通过卷积核分解来优化网络结构。理论上，5x5 的卷积核做一次卷积的感受野与计算结果，可以通过两次 3x3 的卷积核堆叠来实现，这种设计不仅提供了多尺度并行处理的基础，更通过选用更小的卷积核极大地减少了模型参数数量，提升了计算效率。

在工程实现方面，考虑到 PyTorch 中 Inception 源码结构复杂，需要分别构建 InceptionA、InceptionB 等多个基础模块后才能组装出完整的 InceptionC 结构，复现难度较大且容易出错。因此，实验采取了调用 torchvision.models 官方预训练模型的高效方案，将重心放在迁移学习的微调策略上。
