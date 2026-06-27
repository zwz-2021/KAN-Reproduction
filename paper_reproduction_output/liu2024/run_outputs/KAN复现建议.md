## 一、建议你的复现目标分成三级

对于课程论文复现，我建议不要把论文里所有实验都完整跑一遍。KAN 论文实验范围很广，包含函数拟合、特殊函数、Feynman 物理公式、PDE、持续学习、结理论、Anderson localization 等。官方仓库也说明：普通 tutorial 通常 CPU 十分钟内可跑，但论文全部实验单 CPU 一天内，PDE 可能需要数小时到数天，而且论文中为了 Pareto Frontier 做了大量小模型扫描。

因此可以分为：

| 级别           | 复现内容                                                     | 作用                       | 建议           |
| -------------- | ------------------------------------------------------------ | -------------------------- | -------------- |
| 必做           | KAN 基本训练、toy function fitting、KAN vs MLP、grid extension、可视化与剪枝 | 支撑论文核心结论           | 一定要做       |
| 强烈建议       | 自定义数据集迁移、KAN/MLP 对比、超参数消融                   | 体现“自己的见解”           | 一定要做       |
| 可选提高       | PDE、Feynman、特殊函数、持续学习                             | 增加报告深度               | 选 1～2 个即可 |
| 不建议完整复现 | Knot theory、Anderson localization 全流程                    | 数据和领域复杂，复现成本高 | 报告中解读即可 |

------

# 二、论文中“需要复现”的全部内容

## 1. 环境与代码复现

这是所有实验的基础，必须保存。

| 内容        | 需要做什么                                                   | 需要保存什么                                 |
| ----------- | ------------------------------------------------------------ | -------------------------------------------- |
| 代码仓库    | 使用 pykan 或论文官方代码运行基础示例                        | GitHub 仓库地址、commit 版本、安装命令       |
| Python 环境 | 建议 conda 环境，例如 `kan`                                  | `python --version`、`pip list`、`conda list` |
| 依赖安装    | 安装 torch、numpy、matplotlib、scikit-learn、sympy、pykan 等 | 安装过程截图、requirements 文件              |
| 基础验证    | 跑通 `hellokan` 或最简单的 KAN 训练代码                      | 运行截图、loss 曲线、模型输出图              |

官方仓库提供了 GitHub 安装、PyPI 安装和 requirements 信息，并建议开发者可直接 `pip install -e .` 安装。

------

## 2. KAN 基本结构复现

这一部分不是单独实验，但报告里必须体现你理解了 KAN。

| 内容                | 需要复现/说明                            | 需要保存                           |
| ------------------- | ---------------------------------------- | ---------------------------------- |
| MLP 与 KAN 结构差异 | MLP 是节点激活；KAN 是边上可学习激活函数 | 结构图、自己的解释图               |
| KAN layer           | 输入节点到输出节点之间是一组一元函数     | 代码中 KAN(width=[...]) 的结构截图 |
| B-spline 参数       | 每条边上的函数由 B 样条系数学习          | 训练前后边函数图                   |
| 参数量统计          | KAN 与 MLP 参数量对比                    | 参数量表格                         |
| 前向传播结果        | 给定输入，KAN 输出预测                   | 示例输入输出                       |

论文中明确说 KAN 层可以看成一个“一元函数矩阵”，节点只做求和，边上的函数负责非线性变换。

------

# 三、必须复现的核心实验

## 3. Toy function fitting：函数拟合实验

这是最适合你复现的核心实验。论文第 3.1 节使用 5 个 toy examples 比较 KAN 和 MLP，并画出参数量与测试 RMSE 的关系，证明 KAN 在这些有 KA 表示结构的函数上有更好的 scaling curve。

### 你需要复现什么

至少选择 2～3 个函数：

| 实验              | 输入        | 输出   | 模型       |
| ----------------- | ----------- | ------ | ---------- |
| 一元函数拟合      | x           | f(x)   | KAN vs MLP |
| 二元函数拟合      | x, y        | f(x,y) | KAN vs MLP |
| 四维/高维函数拟合 | x1,x2,x3,x4 | f(x)   | KAN vs MLP |

### 需要保存的过程数据

| 类型     | 保存内容                                                     |
| -------- | ------------------------------------------------------------ |
| 数据集   | 训练集、测试集、随机种子、数据生成公式                       |
| 模型配置 | KAN width、grid、k、训练步数、优化器；MLP 层数、宽度、激活函数 |
| 训练日志 | train loss、test loss、RMSE、每轮/每步耗时                   |
| 模型文件 | KAN checkpoint、MLP checkpoint                               |
| 结果图   | loss 曲线、真实函数图、预测函数图、误差分布图                |
| 对比表   | KAN 参数量、MLP 参数量、KAN RMSE、MLP RMSE                   |

### 报告中要写出的结论

你可以重点分析：

KAN 在低维函数拟合上通常比 MLP 更容易拟合到较低误差，因为 KAN 的边函数本身就是一元样条函数；MLP 需要用多层权重和固定激活函数间接逼近这些变化。

------

## 4. KAN vs MLP 参数效率对比

这是报告里最重要的实验之一。

### 需要复现什么

用同一个数据集，设置多个模型规模：

| 模型   | 配置示例                   | 目的         |
| ------ | -------------------------- | ------------ |
| 小 KAN | width=[2,1,1], grid=3/5/10 | 看小模型效果 |
| 中 KAN | width=[2,5,1], grid=3/5/10 | 看复杂度提升 |
| 小 MLP | 2-16-1                     | 作为基线     |
| 中 MLP | 2-64-64-1                  | 作为更大基线 |
| 大 MLP | 2-128-128-1                | 对比参数效率 |

### 需要保存什么

| 保存项        | 说明                    |
| ------------- | ----------------------- |
| `results.csv` | 每一行保存一次实验结果  |
| 参数量        | `num_params`            |
| 训练误差      | train RMSE / MSE        |
| 测试误差      | test RMSE / MSE         |
| 训练时间      | seconds                 |
| 随机种子      | seed                    |
| 模型配置      | width/grid/k/lr/steps   |
| Pareto 图     | x轴参数量，y轴测试 RMSE |

论文多处用 **Pareto Frontier** 比较 KAN 和 MLP，即在“参数量—误差”的平面上，看哪个模型能用更少参数获得更低误差。特殊函数实验和 Feynman 实验也采用了这种比较方式。

------

## 5. Grid extension：网格拓展实验

这是 KAN 论文很有特色的实验，建议一定做。论文第 2.4 节说明：KAN 可以先用粗网格训练，再把样条网格细化，从而提升精度；图 2.3 中显示 grid extension 后 loss 会出现阶梯式下降。

### 需要复现什么

同一个 KAN 模型，依次训练：

```
grid = 3 → grid = 5 → grid = 10 → grid = 20 → grid = 50
```

每次拓展网格后继续训练，而不是从头训练。

### 需要保存什么

| 保存项                  | 说明                         |
| ----------------------- | ---------------------------- |
| 每个 grid 的 train loss | 观察是否下降                 |
| 每个 grid 的 test loss  | 判断是否过拟合               |
| grid 与参数量           | 网格越细，参数量越大         |
| grid 与训练时间         | 看计算代价                   |
| loss 阶梯图             | 证明 grid extension 发生作用 |
| 最优 grid               | 说明不是 grid 越大越好       |

### 报告中可以写的分析

Grid extension 的意义是：KAN 中每条边是样条函数，样条函数由网格控制分辨率。网格越细，函数表达越精细，但也更容易过拟合。因此实验要同时观察 train loss 和 test loss。

------

## 6. 可解释性实验：可视化、稀疏化、剪枝

这一部分非常适合写报告，因为 KAN 的亮点之一就是可解释性。论文第 2.5 节提出了 sparsification、visualization、pruning、symbolification 等简化技术；第 4 节用 toy examples、knot theory、Anderson localization 展示 KAN 的可解释性。

### 需要复现什么

建议选择一个简单公式，例如：

```
f(x,y) = sin(x) + y^2
```

或者：

```
f(x,y) = x * y
```

训练 KAN 后做：

1. 原始 KAN 可视化；
2. 加稀疏正则训练；
3. prune 剪枝；
4. 尝试识别边上的函数，例如 sin、x²、linear；
5. 输出 symbolic formula。

### 需要保存什么

| 阶段     | 保存内容                   |
| -------- | -------------------------- |
| 训练前   | 初始 KAN 图                |
| 训练后   | 完整 KAN 图                |
| 稀疏化后 | 稀疏 KAN 图                |
| 剪枝后   | pruned KAN 图              |
| 符号化后 | symbolic formula           |
| 指标     | 剪枝前后 RMSE、参数量变化  |
| 解释文字 | 哪些边重要，哪些节点被剪掉 |

### 报告中可以写的结论

KAN 的可解释性不是“自动给出解释”，而是因为每条边是一元函数，可以画出来、剪枝、替换为符号函数，所以人可以参与分析模型结构。

------

# 四、建议复现的拓展实验

## 7. Continual learning：持续学习/灾难性遗忘实验

论文第 3.5 节使用 5 个 Gaussian peaks 的一维回归任务，数据按区域顺序出现。结果显示 KAN 因为样条局部性，在新区域训练时不容易破坏旧区域；MLP 则容易发生灾难性遗忘。

### 需要复现什么

构造一个一维函数：

```
f(x) = 5 个高斯峰叠加
```

训练顺序：

```
阶段1：只训练第1个峰附近数据
阶段2：只训练第2个峰附近数据
阶段3：只训练第3个峰附近数据
阶段4：只训练第4个峰附近数据
阶段5：只训练第5个峰附近数据
```

对比：

```
KAN vs MLP
```

### 需要保存什么

| 保存项          | 说明                           |
| --------------- | ------------------------------ |
| 每阶段数据      | 当前阶段训练样本范围           |
| 每阶段预测曲线  | 看旧峰是否被遗忘               |
| 每阶段全局 RMSE | 在全部 x 区间上测试            |
| 旧任务误差      | 每训练新峰后，旧峰误差是否上升 |
| KAN/MLP 对比图  | 直观看出遗忘程度               |

### 适合报告中的观点

这部分可以回答你之前问过的“KAN 是否更不容易遗忘”。注意要写严谨：论文只是在一个非常简单的一维 toy continual learning 任务中展示了 KAN 的局部样条更新有助于减少遗忘，并不能直接证明 KAN 在所有持续学习任务中都优于 MLP。论文自己也说这是初步结果，是否推广到真实任务仍需进一步研究。

------

## 8. Special functions：特殊函数拟合实验

论文第 3.2 节收集了 15 个数学/物理常见特殊函数，包括 Bessel、Legendre、spherical harmonics 等，并比较 KAN 与 MLP 的 Pareto Frontier。

### 你可以简化复现

不需要跑 15 个函数，选 2～3 个即可：

| 函数                | 建议程度 |
| ------------------- | -------- |
| Bessel function     | 推荐     |
| Legendre function   | 推荐     |
| spherical harmonics | 可选     |

### 需要保存什么

| 保存项        | 说明                   |
| ------------- | ---------------------- |
| 函数定义      | 使用的 scipy API       |
| 输入范围      | 采样范围               |
| 训练/测试数据 | `.npy` 或 `.csv`       |
| KAN/MLP 结果  | RMSE、参数量、训练时间 |
| Pareto 图     | 参数量—RMSE            |
| 函数拟合图    | 真实曲线 vs 预测曲线   |

------

## 9. Feynman 公式数据集实验

论文第 3.3 节使用 Feynman dataset，把物理公式看成监督学习任务，比较人工构造 KAN、未剪枝 KAN、剪枝 KAN、MLP。论文对每个方程报告了模型结构和 test RMSE。

### 你可以简化复现

选 2～3 个 Feynman 公式即可，例如：

```
加法/乘法结构明显的公式
相对论速度合成公式
简单力学公式
```

### 需要保存什么

| 保存项     | 说明                                  |
| ---------- | ------------------------------------- |
| 公式编号   | 例如 I.6.2、I.12.11                   |
| 原始公式   | 物理公式表达式                        |
| 变量范围   | 每个变量采样范围                      |
| 数据集     | train/test                            |
| KAN 结构   | human-constructed / pruned / unpruned |
| MLP 结构   | width、depth、activation              |
| 结果表     | RMSE、参数量、是否剪枝                |
| 可解释性图 | pruned KAN 图                         |

------

## 10. PDE 求解实验

论文第 3.4 节用 PINN 框架求解 Poisson 方程，比较 KAN 与 MLP 的 L2 和 H1 loss，结果显示 KAN 收敛更快、误差更低、缩放律更陡。

### 是否建议你做？

建议作为“提高项”做一个简化版。PDE 训练比普通函数拟合更慢，官方仓库也提醒 PDE 是最耗时部分之一。

### 简化复现方案

只做二维 Poisson 方程：

```
输入: x, y
输出: u(x,y)
约束: PDE residual + boundary loss
模型: KAN vs MLP
```

### 需要保存什么

| 保存项       | 说明                             |
| ------------ | -------------------------------- |
| PDE 形式     | 方程、边界条件、真解             |
| 采样点       | interior points、boundary points |
| loss 组成    | PDE residual loss、boundary loss |
| L2 error     | 预测解与真解误差                 |
| H1 error     | 如果能算就保存                   |
| 解图像       | 真解、预测解、误差热力图         |
| 训练曲线     | KAN/MLP 的 loss 对比             |
| 参数量与时间 | 证明成本差异                     |

# 六、最终建议你保存的文件结构

建议你的复现项目这样组织：

```
KAN_reproduction/
│
├── README.md
├── environment/
│   ├── conda_env.yml
│   ├── pip_list.txt
│   └── run_log.md
│
├── data/
│   ├── toy/
│   ├── special_functions/
│   ├── feynman/
│   └── custom_dataset/
│
├── configs/
│   ├── toy_kan.yaml
│   ├── toy_mlp.yaml
│   ├── grid_extension.yaml
│   └── custom_dataset.yaml
│
├── scripts/
│   ├── train_toy_kan.py
│   ├── train_toy_mlp.py
│   ├── grid_extension.py
│   ├── interpretability_prune.py
│   ├── train_custom_dataset.py
│   └── plot_results.py
│
├── results/
│   ├── toy_results.csv
│   ├── grid_extension_results.csv
│   ├── kan_vs_mlp_results.csv
│   ├── continual_learning_results.csv
│   └── custom_dataset_results.csv
│
├── checkpoints/
│   ├── kan/
│   └── mlp/
│
├── figures/
│   ├── loss_curves/
│   ├── function_fitting/
│   ├── pareto_frontier/
│   ├── grid_extension/
│   ├── kan_visualization/
│   └── custom_dataset/
│
└── report_materials/
    ├── paper_translation_notes.md
    ├── experiment_summary.md
    ├── failure_cases.md
    └── final_report_outline.md
```

------

# 七、实验结果表格建议

你的报告里至少要有这些表。

## 表 1：环境配置表

| 项目     | 内容                    |
| -------- | ----------------------- |
| OS       | Windows 11              |
| Python   | 3.x                     |
| PyTorch  | x.x                     |
| pykan    | x.x                     |
| CPU/GPU  | 你的设备                |
| 运行方式 | Jupyter / Python script |

## 表 2：KAN vs MLP 函数拟合结果

| 数据集/函数 | 模型 | 结构            | 参数量 | Train RMSE | Test RMSE | 时间 |
| ----------- | ---- | --------------- | ------ | ---------- | --------- | ---- |
| toy-1       | KAN  | [1,5,1], grid=5 | xxx    | xxx        | xxx       | xxx  |
| toy-1       | MLP  | 1-64-64-1       | xxx    | xxx        | xxx       | xxx  |

## 表 3：Grid extension 结果

| Grid | 参数量 | Train RMSE | Test RMSE | 是否过拟合 | 训练时间 |
| ---- | ------ | ---------- | --------- | ---------- | -------- |
| 3    | xxx    | xxx        | xxx       | 否         | xxx      |
| 5    | xxx    | xxx        | xxx       | 否         | xxx      |
| 10   | xxx    | xxx        | xxx       | 轻微       | xxx      |
| 20   | xxx    | xxx        | xxx       | 是/否      | xxx      |

## 表 4：剪枝前后对比

| 阶段     | 结构     | 参数量 | Test RMSE | 可解释性   |
| -------- | -------- | ------ | --------- | ---------- |
| 原始 KAN | [2,5,1]  | xxx    | xxx       | 边较多     |
| 稀疏化后 | [2,5,1]  | xxx    | xxx       | 无用边变淡 |
| 剪枝后   | [2,1,1]  | xxx    | xxx       | 结构清晰   |
| 符号化后 | sin + x² | xxx    | xxx       | 可读公式   |

