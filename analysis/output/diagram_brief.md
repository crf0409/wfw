# 图示说明

## 数据集概览

| 数据集 | 场景数 | 服务数 | 故障类型数 | 总案例数 | 模态 | 示例案例 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| RE2-SS | 30 | 5 | 6 | 90 | metrics + logs | `RE2-SS/RE2-SS/carts_cpu/1` |
| RE2-OB | 30 | 5 | 6 | 91 | metrics + logs + traces | `RE2-OB/RE2-OB/checkoutservice_cpu/1` |
| RE3-OB | 10 | 4 | 5 | 30 | metrics + logs + traces | `RE3-OB/RE3-OB/adservice_f3/1` |

## 关键观察

- 三套数据集都采用 24 分钟观测窗口，metrics 采样频率为 1 Hz；故障注入时刻保存在 `inject_time.txt`，位置接近时间窗中点。
- `RE2-OB` 同时包含 metrics、logs、traces，是画系统架构图和多模态流程图的最佳主数据源。
- `RE2-SS` 没有 traces，更适合用于数据结构图、指标分布图和日志结构说明。
- `RE3-OB` 使用代码级故障标签（`f1`-`f5`），适合在汇报里强调隐蔽故障或细粒度根因分析。
- `RE2-OB/checkoutservice_cpu` 目录下额外存在一个 `multi-source-data` 文件夹，因此总案例数是 91 而不是 90。

## 建议用法

- `dataset_structure.svg`：放在数据集介绍部分，解释目录层级和每个案例文件构成。
- `multimodal_pipeline.svg`：放在方法或实验设置部分，解释多模态预处理与分析流程。
- `re2ob_service_architecture.svg`：放在系统背景部分，解释 RE2-OB 中可由 traces 直接观测到的服务关系。

## RE2-OB 中最主要的 traces 调用边

| 调用方 | 被调方 | 次数 |
| --- | --- | ---: |
| `frontendservice` | `productcatalogservice` | 84,412 |
| `frontendservice` | `currencyservice` | 52,421 |
| `frontendservice` | `recommendationservice` | 12,929 |
| `recommendationservice` | `productcatalogservice` | 12,929 |
| `checkoutservice` | `currencyservice` | 2,323 |
| `checkoutservice` | `productcatalogservice` | 1,655 |
| `frontendservice` | `checkoutservice` | 669 |
| `checkoutservice` | `paymentservice` | 669 |
| `checkoutservice` | `emailservice` | 669 |
