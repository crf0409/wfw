# wfw | 科研数据分析与论文撰写框架

系统化科研实验数据分析管道，包含消融实验、统计分析和论文质量图表生成的完整工具链。

## 功能特性

- 实验数据清洗与标准化
- 消融实验自动化（ablation.py）
- 统计显著性检验
- 论文质量图表输出（matplotlib / seaborn）

## 快速开始

```bash
pip install -r requirements.txt

# 配置实验参数
python config.py

# 训练基线模型
python train.py

# 消融实验
python ablation.py --config config.py

# 生成图表
python utils/plot.py --results results/
```

## 目录结构

```
wfw/
├── models/        # 模型定义
├── data/          # 实验数据
├── utils/         # 分析工具
├── config.py      # 全局配置
├── train.py       # 训练脚本
└── ablation.py    # 消融实验
```
