# 种子 44 核对材料

林树辉（2260031586）负责本组记录的个人核对。用逐例预测复算准确率，核对最佳轮次、三种子均值与样本标准差。

下表来自组内统一实验流程和本机复算。所有运行使用完整 872 条验证样本，各训练 3 轮。

| 训练样本 | 方法 | 最佳轮次 | 正确数 | 验证准确率 | 证据 |
| ---: | --- | ---: | ---: | ---: | --- |
| 512 | 全量微调 | 3 | 785 / 872 | 90.02% | [指标](samples_512/clean_ft_seed44/metrics.json) · [回读](samples_512/clean_ft_seed44/replay.json) |
| 512 | LoRA | 3 | 782 / 872 | 89.68% | [指标](samples_512/clean_lora_seed44/metrics.json) · [回读](samples_512/clean_lora_seed44/replay.json) |
| 67,349 | 全量微调 | 2 | 816 / 872 | 93.58% | [指标](samples_67349/clean_ft_seed44/metrics.json) · [回读](samples_67349/clean_ft_seed44/replay.json) |
| 67,349 | LoRA | 3 | 820 / 872 | 94.04% | [指标](samples_67349/clean_lora_seed44/metrics.json) · [回读](samples_67349/clean_lora_seed44/replay.json) |

统一复算命令、环境和结果图见 [全量主实验说明](../README.md)。
