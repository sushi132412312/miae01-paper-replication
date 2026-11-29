# 种子 42 核对材料

郑子俊（2260032070）负责本组记录的个人核对。核对固定的模型与数据版本、两种训练规模的配置差异和训练入口。

下表来自组内统一实验流程和本机复算。所有运行使用完整 872 条验证样本，各训练 3 轮。

| 训练样本 | 方法 | 最佳轮次 | 正确数 | 验证准确率 | 证据 |
| ---: | --- | ---: | ---: | ---: | --- |
| 512 | 全量微调 | 3 | 768 / 872 | 88.07% | [指标](samples_512/clean_ft_seed42/metrics.json) · [回读](samples_512/clean_ft_seed42/replay.json) |
| 512 | LoRA | 3 | 777 / 872 | 89.11% | [指标](samples_512/clean_lora_seed42/metrics.json) · [回读](samples_512/clean_lora_seed42/replay.json) |
| 67,349 | 全量微调 | 2 | 819 / 872 | 93.92% | [指标](samples_67349/clean_ft_seed42/metrics.json) · [回读](samples_67349/clean_ft_seed42/replay.json) |
| 67,349 | LoRA | 2 | 814 / 872 | 93.35% | [指标](samples_67349/clean_lora_seed42/metrics.json) · [回读](samples_67349/clean_lora_seed42/replay.json) |

统一复算命令、环境和结果图见 [全量主实验说明](../README.md)。
