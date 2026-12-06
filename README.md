# LoRA 论文复现

课程：MIAE01。小组成员：郑子俊2260032070、黄翊轩2260032761、林树辉2260031586。

本组复现 LoRA 论文 Table 2 中 RoBERTa-base 在 SST-2 上的准确率和可训练参数对照，并通过固定翻转训练标签检验两种微调方法对标签噪声的敏感度。

复现实验由学生小组组织，组员提交项目材料并独立复核参数和统计结果，Codex 提供实现与运行辅助。[成员提交记录](#成员提交记录) · [AI Usage Statement](#ai-usage-statement)

## 最终结果

主实验使用 67,349 条训练样本和 872 条验证样本，三组配对种子各训练 12 轮。表中的准确率是各次最佳轮的均值 ± 样本标准差，标准差单位为百分点。[逐轮预测、最佳权重回读与论文对照](records/week05/20261206/README.md)

| 方法 | 验证准确率 | 可训练参数 |
| --- | ---: | ---: |
| 全量微调（FT） | 93.88% ± 0.26 | 124,647,170 |
| Query/Value LoRA | 94.46% ± 0.35 | 887,042 |

LoRA 的配对平均差为 +0.57 个百分点，按两种方法均计入分类头的口径，可训练参数减少 99.29%。综合准确率差异和训练设置差异，本组判定为部分复现。[三种子统计与局限](records/week05/20261206/README.md)

在标签噪声扩展中，同一份 512 条训练子集固定翻转 51 条训练标签。FT 和 LoRA 的验证准确率分别平均下降 2.52 和 2.26 个百分点。[扩展结果与验收图](docs/week04/实验收尾_中文.md)

## 阶段记录

2026-11-29 已验收 RTX 4090 的全量 SST-2 训练规模对照。在全部 67,349 条训练样本和 872 条验证样本上各训练 3 轮，三个种子的平均验证准确率为 FT **93.85% ± 0.24**、LoRA **93.73% ± 0.35**，± 后为样本标准差，单位是百分点。包含 512 条同卡基线在内的 12 次运行均有逐轮预测、最佳权重回读和可复算记录。[第四周全量结果和三人核对材料](records/week04/20261129/README.md)

正式训练已完成。2026-11-22 在单张 V100 上完成原始标签与固定翻转 51 条训练标签两种条件，每种条件均有 FT 和 LoRA 的三个种子，共 12 次真实 RoBERTa-base／SST-2 运行。每次使用 512 条训练、872 条完整验证、3 轮。原始标签的验证准确率为 FT 89.14% ± 0.88 个百分点，LoRA 89.72% ± 0.58 个百分点（均值 ± 样本标准差）。

2026-11-28 已补齐并复算三位成员的逐轮证据，表格、图、论文对照及下周分工见 [第四周实验验收](docs/week04/实验收尾_中文.md)。较早的合成检查见 [第三周结果与三人交接](docs/week03/README_本周结果_中文.md)。

早期 RTX 4090 工程试跑使用固定 64 条训练候选、64 条验证、种子 42、每种方法 10 步。FT 与 LoRA 均答对 34/64，全部预测为类别 0。原始指标和局限见 [云端试跑记录](docs/week02/04_云端真实试跑记录_中文.md)，安装与离线检查见 [第二周运行指南](docs/week02/README_运行指南_中文.md)。

林树辉已提交 [评估模块复核](https://github.com/sushi132412312/miae01-paper-replication/blob/69743a591879d26228380ea540dbe4b886fcd0e6/records/week02/recount_verification/README.md)。黄翊轩的 [LoRA 独立模块 PR #5](https://github.com/sushi132412312/miae01-paper-replication/pull/5) 和本组 [试跑集成 PR #4](https://github.com/sushi132412312/miae01-paper-replication/pull/4) 已合并。

## 阅读入口

1. [从启动脚本到训练主程序：中文串讲](docs/week01/00_从脚本到训练主程序_中文.md)
2. [郑子俊建议主责：数据与训练入口](docs/week01/01_数据与训练入口_中文.md)
3. [黄翊轩建议主责：LoRA接入与初始化](docs/week01/02_LoRA接入与初始化_中文.md)
4. [林树辉建议主责：评估统计与日志](docs/week01/03_评估统计与日志_中文.md)
5. [今天三人的任务与提交方式](docs/week01/04_今日三人任务与提交_中文.md)

## 已核对的参考代码

官方仓库：https://github.com/microsoft/LoRA

参考版本：c4593f060e6a368d7bb5af5273b8e42810cdef90。第一周检查SST-2脚本、任务主程序、RoBERTa模型接入和LoRA线性层；第二周引入未改动的官方loralib，保留MIT许可证与[来源校验](third_party/loralib_source.json)，另写现代Transformers训练入口，未沿用上游旧版NLU训练栈。

项目保留上游的三个 `loralib` 源文件及 MIT 许可证，文件范围与校验值见[第三方来源与许可证](third_party/NOTICE.md)。本组的新实现位于 [src](src/)、[tools](tools/)、[configs](configs/) 和 [tests](tests/)。V100 扩展的训练数据、模型和评估源码见[部署清单](records/week03/seed42_20261122/deployment_manifest.json)，全量 12 轮阶段的源码和环境见[来源记录](records/week05/20261206/provenance.json)。

## 复算和复跑

### 复算已发布的预测

在仓库根目录使用 Python 3.10 或更新版本。第一条命令核对 RTX 4090 的三个阶段共 18 次运行和 108 份逐轮预测。第二条命令另行复算 V100 上的 12 次标签噪声对照并写出 JSON。

~~~bash
python -m tools.verify_full_sst2_evidence --evidence records/week04/20261129 --long-evidence records/week05/20261206
python tools/audit_v100_results.py --output local_runs/verified_v100.json
~~~

### 在新 Linux conda 环境复跑 12 轮主实验

在仓库根目录使用支持 CUDA 12.6 的 NVIDIA GPU 主机。原始实跑使用 RTX 4090 和 Python 3.10.16，核心依赖版本见[实跑环境](records/week05/20261206/provenance.json)。首次运行会下载配置锁定版本的 RoBERTa-base 与 SST-2。

~~~bash
conda create -n miae01-sst2 python=3.10.16 pip -y
conda activate miae01-sst2
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1+cu126'
python -m pip install -r records/week03/seed42_20261122/requirements.v100.local.lock.txt
python -m pip check
python -c 'import torch; print(torch.cuda.get_device_name(0))'
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_XET=1

config=records/week05/20261206/config.json
output=local_runs/sst2_full_12
cache=cache
for seed in 42 43 44; do
  for method in ft lora; do
    run="$output/clean_${method}_seed${seed}"
    python -m src.train --config "$config" --train-seed "$seed" --method "$method" \
      --device cuda --cache-dir "$cache" --output "$run" || exit 1
    python -m src.replay --run "$run" --output "$run/replay.json" \
      --cache-dir "$cache" || exit 1
  done
done
python -m src.paired --runs "$output"/clean_* --seeds 42 43 44 \
  --output "$output/paired_summary.json"
~~~

每次训练使用新的运行目录。输出包括逐轮预测、最佳轮次、训练步次、参数核对和权重，回读后生成 `replay.json`，六次运行合并为 `paired_summary.json`。原 RTX 4090 的单次训练记录约 1.8–3.7 小时，串行六次合计约 16 小时，另计首次下载和权重回读。数据缓存写入 `cache`，权重写入各自的运行目录。

### 复跑 3 轮对照和标签噪声扩展

全量 3 轮与同卡 512 样本对照可在上面的 GPU 环境运行，记录耗时约 3 小时。[运行方式和训练规模](docs/全量SST2实验_中文.md)

~~~bash
python -m tools.run_full_sst2 --output local_runs/sst2_full --cache-dir cache --hours 4
~~~

以下为标签噪声扩展的 V100 环境与命令，跑完原始标签和翻转 51 条标签的两个条件。配置和逐轮验收详见[实验收尾记录](docs/week04/实验收尾_中文.md)。

~~~bash
conda create -n miae01-v100 python=3.10.12 pip -y
conda activate miae01-v100
python -m pip install "torch==2.7.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r records/week03/seed42_20261122/requirements.v100.local.lock.txt
python -m pip check
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_XET=1
python tools/check_cloud_environment.py --output local_runs/reproduction_environment.json
for condition in clean noise; do
  config="records/week03/seed42_20261122/${condition}_ft_seed42/config.json"
  for seed in 42 43 44; do
    for method in ft lora; do
      run="local_runs/reproduction/${condition}_${method}_seed${seed}"
      python -m src.train --config "$config" --method "$method" --train-seed "$seed" --device cuda --output "$run" || exit 1
      python -m src.replay --run "$run" --output "$run/replay.json" || exit 1
    done
  done
done
python -m src.paired --runs local_runs/reproduction/* --seeds 42 43 44 --output local_runs/reproduction_summary.json
~~~

首次运行按配置下载固定版本模型与数据。默认 Hugging Face；本次 V100 环境的实际镜像与哈希见 [资源校验](records/week03/seed42_20261122/verified_assets.json)。以 V100 实测为参考，一次训练进程约 62–72 秒，首次设置与下载、权重回读另计。每个目录会生成 `metrics.json`、逐轮和最佳轮次的预测、样本清单、模型权重及回读记录。缓存和权重存于本地运行环境。

## 第一周源码核对记录

只读核对工具：[tools/week01_readonly_audit.py](tools/week01_readonly_audit.py)。仅使用Python标准库，读取官方源码文本，记录校验值和源码位置，进行明确标记的人工教学计算。它不导入PyTorch、不调用GPU、不下载数据或模型、不训练模型。

- [数据与入口：助手执行的静态核对记录](records/week01/assistant_data_audit.json)
- [LoRA：助手执行的静态核对记录](records/week01/assistant_lora_audit.json)
- [统计：助手执行的教学核对记录](records/week01/assistant_statistics_audit.json)

在自己的电脑上复查时，先下载同一版官方源码，然后运行：

~~~text
python tools/week01_readonly_audit.py --repo "官方源码所在目录" --part data --actor "本人姓名与学号"
python tools/week01_readonly_audit.py --repo "官方源码所在目录" --part lora --actor "本人姓名与学号"
python tools/week01_readonly_audit.py --repo "官方源码所在目录" --part statistics --actor "本人姓名与学号"
~~~

可用--output指定保存位置。相对源码路径、SHA256和生成者保存在记录中；机器记录只是证据的一部分，个人还应说明看过什么、如何核对、发现和修改了什么。

## 成员提交记录

- 郑子俊（2260032070）提交全量 SST-2 实验与三种子证据。[全量对照提交](https://github.com/sushi132412312/miae01-paper-replication/commit/d235e6698e08a43ff8c7e84217938275984e5216)
- 黄翊轩（2260032761）提交 LoRA 参数、训练源码和最佳权重的复核。[独立复核提交](https://github.com/sushi132412312/miae01-paper-replication/commit/6eff3cad02cc5482806a91bbb18cb488b72360fe)
- 林树辉（2260031586）提交逐轮准确率、三种子配对均值与样本标准差的独立复算。[统计复核提交](https://github.com/sushi132412312/miae01-paper-replication/commit/0c813c019d4d6652cc9f8f2ed1db49f227bd1ceb)

按课程周检要求，各成员使用本人账号提交，并在提交信息中写明本人的学号和全名。上游版权和许可证见[第三方来源](third_party/NOTICE.md)。

### AI Usage Statement

The student team organized the reproduction and is responsible for the analysis and final submission. The contribution records above document the team's work on the full SST-2 comparison, checks of LoRA parameters and checkpoint records, and independent recomputation of per-epoch results and paired statistics across three seeds. Codex assisted with implementing the training workflow and preparing reproducibility materials. It also ran the six automated 12-epoch training jobs and their best-checkpoint replays under the project's configuration. [Execution provenance](records/week05/20261206/provenance.json)
