# 黄翊轩：种子 43 复核材料

学号：2260032761。对应 PR #10 的固定提交为 `d235e6698e08a43ff8c7e84217938275984e5216`。

| 材料 | 内容 |
|---|---|
| [个人复核记录](../../../docs/week04/04_黄翊轩_个人复核记录.md) | 四个文件的源码依据、参数推导、逐轮计数与全量配对分析 |
| [review_summary.json](review_summary.json) | `seed43` 下按训练量和方法列出四次运行，每项含初末参数报告、更新名录、逐轮 CSV 哈希、选轮和历史回读；`full_pair` 为验证样本配对计数 |
| [verification_log.txt](verification_log.txt) | 本地实际运行的解释器、命令、时间、stdout、stderr、退出码 |
| [PR 审查草稿](../../../PR10_技术审查意见.md) | 可单独阅读的审查意见 |
| [原始记录](../20261129/seed43/) | 512 条与 67,349 条两种规模，按 FT、LoRA 分目录保存 |

在仓库根目录可使用 Python 标准库重新执行：

```sh
python -m tools.verify_full_sst2_evidence --evidence records/week04/20261129
```

成功时退出码为 0，末行说明复算 12 次运行及 36 份逐轮预测。验证集准确率的分母为 872，方法差值单位为百分点。JSON 中 `weights_metadata` 和 `replay_weights_sha256` 均来自归档记录；`input_sha256` 是本次从种子 43 原始文件实际重算的摘要。