**所有编辑、创建工作导致目录中文件发生变化的需要记录在本文档中；这是你最核心的工作之一**

**CORE DESIGN Document**: ./Docs/Draft/Adaptive Channel Number of Time Series Prediction(Analysis) Via Vision.pdf

算法实现的参考文件在Docs目录下，其中Draft是我们的一些调研思路；Reference目录下是我们的可以参考的论文；

Codebase是我们可以参考的代码仓库；

算法设计与工程设计不同，算法设计的一定要确保公平，被行业认可；所以我们需要有各种参考来源，不能自己想怎么写就怎么写代码；并且算法代码的核心一定是干净整洁，思路清晰；当然我们也要考虑到算法实验过程中的日志记录、可视化、参数加载等等算法工程中常见的需求；所以算法是一个精雕细琢核心思路又需要考虑工程健壮的高级实施项目。

---

## 项目文件变更记录

### 2026-01-30 初始架构实现

#### 创建的目录结构
```
VisionMatters/
├── src/visionmatters/          # 核心代码
│   ├── config/                 # 配置模块
│   ├── models/                 # 模型模块
│   │   └── layers/             # 模型层
│   ├── data/                   # 数据模块
│   ├── training/               # 训练模块
│   ├── rl/                     # 强化学习模块
│   └── utils/                  # 工具模块
├── configs/                    # YAML配置文件
│   ├── model/
│   ├── data/
│   ├── training/
│   └── experiment/
├── scripts/                    # 脚本
├── data/                       # 数据目录
├── outputs/                    # 输出目录
└── tests/                      # 测试目录
```

#### 创建的文件列表

**配置模块 (src/visionmatters/config/)**
- `__init__.py` - 配置模块入口
- `model_config.py` - VisionMattersConfig 模型配置类
- `training_args.py` - TrainingArguments 训练参数类

**数据模块 (src/visionmatters/data/)**
- `__init__.py` - 数据模块入口
- `loaders.py` - UnifiedDataLoader 统一数据加载器（支持自动下载）
- `ts_to_image.py` - 可微分时间序列渲染器
  - LearnableResolutionPredictor: 可学习分辨率预测器
  - DifferentiableRenderer: 软光栅化渲染器
  - TimeSeriesImageRenderer: 端到端渲染器
- `dataset.py` - PyTorch数据集类
  - VisionMattersDataset: 基础数据集
  - WindowDataset: 滑动窗口数据集
  - MultiDomainDataset: 多领域数据集
- `collator.py` - 数据整理器
  - VisionMattersCollator: 变长通道批处理
  - VariableResolutionCollator: 变分辨率图像批处理
  - SequencePackingCollator: 序列打包

**模型模块 (src/visionmatters/models/)**
- `__init__.py` - 模型模块入口
- `vitar_encoder.py` - ViTAR编码器封装
  - ViTAREncoder: 支持变分辨率的视觉编码器
  - SimpleViT: 备用ViT实现
- `qformer_bridge.py` - Q-Former模态桥接
  - QFormerLayer: Q-Former层
  - QFormerBridge: 视觉-语言桥接模块
- `regression_head.py` - 回归输出头
  - RegressionHead: 基础回归头
  - MultiHeadRegressionHead: 多horizon回归头
  - ProbabilisticRegressionHead: 概率回归头
- `visionmatters.py` - 主模型
  - VisionMattersForPrediction: 预测模型
  - VisionMattersForClassification: 分类模型
- `layers/__init__.py` - 层模块入口
- `layers/resolution_predictor.py` - 可学习分辨率预测器

**训练模块 (src/visionmatters/training/)**
- `__init__.py` - 训练模块入口
- `trainer.py` - VisionMattersTrainer 训练器
- `metrics.py` - MetricsCalculator 评估指标
- `callbacks.py` - 训练回调
  - TrainingCallback: 基类
  - EarlyStoppingCallback: 早停
  - CheckpointCallback: 检查点
  - LoggingCallback: 日志
  - GradientMonitorCallback: 梯度监控

**强化学习模块 (src/visionmatters/rl/)**
- `__init__.py` - RL模块入口
- `rewards.py` - 扩展奖励函数
  - ExtendedRewardFunctions: 10+奖励函数
  - RewardConfig: 领域特定奖励权重
- `grpo_trainer.py` - GRPOTrainer GRPO训练器

**工具模块 (src/visionmatters/utils/)**
- `__init__.py` - 工具模块入口
- `logging.py` - 日志系统
  - setup_logging: 日志配置
  - LoggerManager: 统一日志管理器
- `visualization.py` - 可视化工具
  - plot_predictions: 预测可视化
  - plot_time_series_image: 渲染图像可视化
  - plot_multi_channel: 多通道可视化
  - plot_training_curves: 训练曲线

**配置文件 (configs/)**
- `config.yaml` - 主配置入口
- `model/visionmatters_base.yaml` - 基础模型配置
- `model/visionmatters_large.yaml` - 大模型配置
- `data/default.yaml` - 默认数据配置
- `data/lotsa.yaml` - LotSA多数据集配置
- `training/default.yaml` - 默认训练配置
- `training/grpo.yaml` - GRPO训练配置
- `experiment/debug.yaml` - 调试实验配置

**脚本 (scripts/)**
- `train.py` - 训练入口脚本
- `test_basic.py` - 基础功能测试脚本

**项目文件**
- `requirements.txt` - Python依赖
- `src/visionmatters/__init__.py` - 包入口

#### 核心设计特点

1. **数据自动下载**: UnifiedDataLoader 在首次访问时自动下载数据集，无需单独下载脚本
2. **可配置数据集**: 通过YAML配置文件指定使用的数据集及权重
3. **端到端可微**: 从分辨率预测到图像渲染全程可微分
4. **变分辨率支持**: ViTAR + Fuzzy Position Encoding 支持任意分辨率输入
5. **多领域奖励**: GRPO支持10+奖励函数，可按领域配置权重

### 2026-03-06 Lightweight Baseline 重构

**动机**: 原架构（可微渲染+ViTAR+QFormer+Qwen2-VL+GRPO）模块过多，算力开销过大。
基于 Data-Centric AI 调研，采用"最轻架构先跑通 baseline"策略。

**架构变更**:
```
旧: TS → LearnableResPred → DiffRenderer → ViTAR(变分辨率) → QFormer(6层) → Qwen2-VL → Head
新: TS → StaticPILRenderer(离线) → FrozenViT(224固定) → RegressionHead
```

**修改的文件**:
- `src/visionmatters/config/model_config.py` — 简化配置，冻结ViT默认开，VLM/QFormer默认关
- `src/visionmatters/models/visionmatters.py` — 模型接受 images 输入而非 time_series
- `src/visionmatters/data/dataset.py` — __getitem__ 中调用 static_renderer 渲染图像
- `src/visionmatters/data/collator.py` — 堆叠预渲染图像 (B,3,224,224)
- `src/visionmatters/training/trainer.py` — _train_step 传递 images 给模型
- `scripts/train.py` — build_model_config 简化，dataset 传入渲染参数
- `configs/model/visionmatters_base.yaml` — 新 baseline 配置
- `src/visionmatters/data/__init__.py` — 导出 static_renderer

**新增的文件**:
- `src/visionmatters/data/static_renderer.py` — 快速 PIL 折线图渲染器（非可微，~1ms/图）

**保留但不再主路径使用的文件**:
- `src/visionmatters/data/ts_to_image.py` — 旧可微渲染器（留作参考）
- `src/visionmatters/models/qformer_bridge.py` — QFormer（可通过 use_qformer=True 启用）
