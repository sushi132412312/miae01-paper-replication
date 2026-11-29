# 种子 43 核对材料

黄翊轩（2260032761）负责本组记录的个人核对。核对 LoRA 的 Q/V 更新、适配器与分类头参数量，以及最佳权重回读。

下表来自组内统一实验流程和本机复算。所有运行使用完整 872 条验证样本，各训练 3 轮。

| 训练样本 | 方法 | 最佳轮次 | 正确数 | 验证准确率 | 证据 |
| ---: | --- | ---: | ---: | ---: | --- |
| 512 | 全量微调 | 3 | 789 / 872 | 90.48% | [指标](samples_512/clean_ft_seed43/metrics.json) · [回读](samples_512/clean_ft_seed43/replay.json) |
| 512 | LoRA | 3 | 775 / 872 | 88.88% | [指标](samples_512/clean_lora_seed43/metrics.json) · [回读](samples_512/clean_lora_seed43/replay.json) |
| 67,349 | 全量微调 | 3 | 820 / 872 | 94.04% | [指标](samples_67349/clean_ft_seed43/metrics.json) · [回读](samples_67349/clean_ft_seed43/replay.json) |
| 67,349 | LoRA | 3 | 818 / 872 | 93.81% | [指标](samples_67349/clean_lora_seed43/metrics.json) · [回读](samples_67349/clean_lora_seed43/replay.json) |

统一复算命令、环境和结果图见 [全量主实验说明](../README.md)。
