# LoRA Paper Replication (MIAE01)

**Course:** MIAE01 – Machine Learning Programming and Tools (Academic Year 2026–2027)  
**Target Paper:** *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., ICLR 2022, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685))  
**Team Members:**
- Zheng Zijun (郑子俊, `2260032070`, `@sushi132412312`)
- Huang Yixuan (黄翊轩, `2260032761`, `@hyxuan26`)
- Lin Shuhui (林树辉, `2260031586`, `@2967338890-rgb`)

> **中文摘要：** 本仓库是 MIAE01 课程的 LoRA 论文复现项目，由三名学生主导实验协议设计、源码与参数审阅、逐轮预测独立复算及最终分析，AI 工具仅用于编码脚手架、文档整理与按锁定配置辅助执行云端作业。本组复现了论文 Table 2 中 RoBERTa-base 在 GLUE SST-2 上的全量微调（FT）与 Query/Value LoRA 对比：在全量 67,349 条训练样本、872 条验证样本、3 个配对种子（42/43/44）训练 12 轮的条件下，LoRA 平均验证准确率为 **94.46% ± 0.35**，FT 为 **93.88% ± 0.26**（配对差 **+0.57 ± 0.61** 个百分点），可训练参数（含分类头）减少 **99.29%**；综合设置差异与结果，总体判定为**部分复现（Partially reproduced）**。扩展实验在单张 V100 的 512 样本 3 轮相同预算下固定翻转 51 条训练标签（9.96%），FT 与 LoRA 准确率分别平均下降 **2.52 ± 1.50** 和 **2.26 ± 0.81** 个百分点。

---

## 1. Project Purpose & Scope

We replicate the core comparison in **Table 2** of Hu et al. (2022) on **RoBERTa-base / GLUE SST-2**, testing two claims anchored to the paper and one controlled extension:

1. **Parameter Efficiency (Table 2):** Query/Value LoRA ($r = 8, \alpha = 8$) drastically reduces trainable parameters relative to full fine-tuning (FT) while keeping the pretrained RoBERTa backbone strictly frozen. -> **Supported** (`887,042` vs. `124,647,170` trainable parameters including the classification head, a **99.29%** reduction; `294,912` adapter-only parameters match the paper's `~0.3M`).
2. **Accuracy Parity (Table 2):** LoRA achieves validation accuracy comparable to or exceeding FT under the same data, seeds, and step budget. -> **Partially supported** (`+0.57 ± 0.61` pp over FT at 12 epochs on full SST-2, though below the paper's 60-epoch, max-length-512, 5-seed-median Table 2 scores).
3. **One-Factor Extension (Label-Noise Robustness):** Holding hardware (Tesla V100), sample subset (`512` train / `872` val), seeds (`42, 43, 44`), and compute budget (`3` epochs, `192` steps) fixed, we flip exactly `51` training labels (`9.96%`) while leaving validation labels untouched.

**Overall verdict:** **Partially reproduced** (exact parameter reduction and matched-budget FT-vs-LoRA parity hold; absolute scores remain `0.64–0.92` pp below Table 2 due to declared budget, sequence-length, batch-size, and aggregation deviations).

---

## 2. Key Results & Traceable Logs

Every number below is recomputed directly from committed per-epoch prediction CSV files and verified best-checkpoint replay logs in this repository.

### 2.1 Main Experiment: Full SST-2 (12 Epochs, RTX 4090, Paper vs. Ours)

All runs use all **67,349** training examples, all **872** public validation examples, `101,028` optimizer updates, FP32, AdamW, linear schedule with `0.06` warmup, batch size `8`, max length `128`, `r = 8`, `alpha = 8`, LR `2e-5` (FT) / `5e-4` (LoRA), and best-validation-accuracy epoch selection (earliest epoch wins ties). Standard deviations are sample SD across 3 seeds in percentage points (pp).

| Method | Trainable Params (Adapter + Head) | Paper Table 2 | Ours (12 Epochs, Mean ± SD) | Ours − Paper (pp) | Relative Gap | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full Fine-Tuning (FT) | 124,647,170 | 94.80% | **93.88% ± 0.26** | −0.92 | −0.97% | [records/week05/20261206/accepted_results.json](records/week05/20261206/accepted_results.json) |
| Query/Value LoRA | 887,042 (`294,912` + `592,130`) | 95.10% ± 0.20 | **94.46% ± 0.35** | −0.64 | −0.68% | [records/week05/20261206/README.md](records/week05/20261206/README.md) |

- **Paired LoRA − FT (12 epochs):** **+0.57 ± 0.61 pp** (`seed 42`: 94.15% vs. 94.04%; `seed 43`: 94.84% vs. 93.58%; `seed 44`: 94.38% vs. 94.04%).
- Paper Table 2 reports FT from prior work and LoRA as the median over 5 seeds at 60 epochs, batch size 16, max length 512 (Appendix D.1 & Table 9).

### 2.2 Controlled Scale, Epoch, and Label-Noise Comparisons (30 Formal Runs Total)

| Stage / Experiment | GPU | Train Size | Epochs | FT (Mean ± SD) | LoRA (Mean ± SD) | LoRA − FT (pp) | Traceable Logs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Reduced-scale clean baseline | Tesla V100 | 512 | 3 | 89.14% ± 0.88 | 89.72% ± 0.58 | +0.57 | [records/week04/20261128/accepted_results.json](records/week04/20261128/accepted_results.json) |
| **Extension: 51 flipped train labels (9.96%)** | Tesla V100 | 512 | 3 | 86.62% ± 2.38 | 87.46% ± 1.23 | +0.84 | [docs/week04/实验收尾_中文.md](docs/week04/实验收尾_中文.md) |
| Same-GPU reduced baseline | RTX 4090 | 512 | 3 | 89.53% ± 1.28 | 89.22% ± 0.41 | −0.31 | [records/week04/20261129/accepted_results.json](records/week04/20261129/accepted_results.json) |
| Controlled scale-up (3 epochs) | RTX 4090 | 67,349 | 3 | 93.85% ± 0.24 | 93.73% ± 0.35 | −0.11 | [records/week04/20261129/README.md](records/week04/20261129/README.md) |
| **Main full-data long run (12 epochs)** | **RTX 4090** | **67,349** | **12** | **93.88% ± 0.26** | **94.46% ± 0.35** | **+0.57** | [records/week05/20261206/README.md](records/week05/20261206/README.md) |

- **Scale effect (512 -> 67,349 at 3 epochs on RTX 4090):** FT `+4.32 pp`, LoRA `+4.51 pp`.
- **Epoch budget effect (3 -> 12 epochs on full SST-2):** FT `+0.04 pp`, LoRA `+0.73 pp`.
- **Label-noise drop (Clean -> 51 flipped labels on V100):** FT `−2.52 ± 1.50 pp`, LoRA `−2.26 ± 0.81 pp`.

---

## 3. Quick Offline Verification (No GPU or Download Needed)

Using Python 3.10+ standard library from the repository root:

```bash
# 1. Recompute all 18 RTX 4090 runs (108 per-epoch prediction CSVs) and verify replay hashes
python -m tools.verify_full_sst2_evidence --evidence records/week04/20261129 --long-evidence records/week05/20261206

# 2. Recompute all 12 V100 runs (36 per-epoch prediction CSVs, 31,392 prediction rows)
python tools/audit_v100_results.py --output local_runs/verified_v100.json
```

Expected output for command 1:
```text
control ft 89.53% ± 1.28 pp
control lora 89.22% ± 0.41 pp
full ft 93.85% ± 0.24 pp
full lora 93.73% ± 0.35 pp
long ft 93.88% ± 0.26 pp
long lora 94.46% ± 0.35 pp
已复算 18 次运行及 108 份逐轮预测，核对历史权重回读记录
```

To run the full 26-test offline unit test suite (in any environment with PyTorch + Transformers installed, e.g., via `pip install -r requirements.cpu.lock.txt`):

```bash
python -m unittest discover -s tests -v
```

---

## 4. Reproducing the Experiments from Scratch

All pretrained weights (`FacebookAI/roberta-base`, commit `e2da8e2f811d1448a5b465c236feacd80ffbac7b`) and datasets (`nyu-mll/glue` `sst2`, commit `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`) are downloaded automatically by `src/train.py` and `src/data.py` at pinned revisions. No paths are hard-coded; all random seeds (`42, 43, 44`; subset seed `2026`; label-noise seed `2027`) are fixed.

### 4.1 Option A: Fresh Linux Conda Environment (Exact Pinned GPU Lock)

Requires a Linux host with an NVIDIA GPU supporting CUDA 12.6 (tested on RTX 4090 with Python `3.10.16` and Tesla V100 with Python `3.10.12`).

```bash
conda create -n miae01-sst2 python=3.10.16 pip -y
conda activate miae01-sst2
python -m pip install -r requirements.gpu.lock.txt
python -m pip check
python tools/check_cloud_environment.py --output local_runs/environment.json

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_XET=1
```

### 4.2 Option B: Fresh Google Colab Environment (GPU Runtime)

In a fresh Google Colab notebook with a GPU runtime (`Runtime -> Change runtime type -> GPU`), keep Colab's preinstalled CUDA PyTorch and install the pinned Hugging Face/data dependencies:

```bash
git clone https://github.com/sushi132412312/miae01-paper-replication.git
cd miae01-paper-replication
python -m pip install -r requirements.colab.txt
python -m unittest discover -s tests -v

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_XET=1
```

*(Note: Colab's preinstalled PyTorch/CUDA minor version may differ slightly from `2.7.1+cu126`, which can introduce tiny floating-point variance across runs. For exact package parity, use Option A with `requirements.gpu.lock.txt`.)*

### 4.3 Run Commands, Expected Outputs, and Runtimes

#### A. Main Full SST-2 Experiment (12 Epochs, 3 Paired Seeds)

```bash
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
```

- **Expected outputs:** For each run directory `local_runs/sst2_full_12/clean_<method>_seed<seed>/`: `config.json`, `metrics.json`, `parameter_check.json`, `checkpoint_selection.json`, `training_steps.json`, `predictions.csv`, `epochs/001..012/predictions.csv`, `replay.json`, and local checkpoint weights (excluded from Git via `.gitignore`). Aggregated summary in `paired_summary.json`.
- **Expected runtime (RTX 4090):** ~1.8–3.7 hours per single 12-epoch run (~16 hours total for all 6 runs serially, excluding initial model/dataset download and replay).

#### B. Controlled 3-Epoch Scale Comparison (512 vs. 67,349 Samples)

```bash
python -m tools.run_full_sst2 --output local_runs/sst2_full --cache-dir cache --hours 4
```

- **Expected outputs:** 12 run directories (`samples_512` and `samples_67349`, 3 seeds × 2 methods), replay logs, and paired summary JSON.
- **Expected runtime (RTX 4090):** ~3 hours total.

#### C. Label-Noise Extension (512 Samples, 3 Epochs, Clean vs. 51 Flipped Labels)

```bash
for condition in clean noise; do
  config="records/week03/seed42_20261122/${condition}_ft_seed42/config.json"
  for seed in 42 43 44; do
    for method in ft lora; do
      run="local_runs/reproduction/${condition}_${method}_seed${seed}"
      python -m src.train --config "$config" --method "$method" --train-seed "$seed" \
        --device cuda --cache-dir cache --output "$run" || exit 1
      python -m src.replay --run "$run" --cache-dir cache --output "$run/replay.json" || exit 1
    done
  done
done

python -m src.paired --runs local_runs/reproduction/* --seeds 42 43 44 \
  --output local_runs/reproduction_summary.json
```

- **Expected outputs:** 12 run directories (`clean_*` and `noise_*`) with per-epoch predictions, frozen-parameter SHA-256 audits, best-checkpoint replays, and `reproduction_summary.json`.
- **Expected runtime (Tesla V100 / Colab T4):** ~62–72 seconds per run on V100 (~15 minutes total for all 12 runs plus replay).

To regenerate the V100 extension figures (requires `matplotlib==3.10.8`):
```bash
python tools/plot_v100_results.py records/week04/20261128/accepted_results.json --output local_runs/figures
```

### 4.4 Dependency Files Overview

| File | Purpose |
| --- | --- |
| [requirements.gpu.lock.txt](requirements.gpu.lock.txt) | **Primary pinned lock file** for reproducing GPU experiments in a fresh Linux CUDA 12.6 conda environment (`torch==2.7.1+cu126`, `transformers==4.57.3`, `datasets==4.4.1`, `numpy==1.26.4`). |
| [requirements.colab.txt](requirements.colab.txt) | Pinned core Hugging Face / dataset packages for a fresh Google Colab GPU runtime without overwriting Colab's preinstalled CUDA PyTorch. |
| [requirements.cpu.lock.txt](requirements.cpu.lock.txt) | Pinned CPU environment lock for running offline unit tests and synthetic self-checks locally (`torch==2.9.1+cpu`). |
| [requirements.txt](requirements.txt) | Minimal direct dependency list for quick reference. |
| [requirements.cloud.txt](requirements.cloud.txt) / [requirements.cloud.lock.txt](requirements.cloud.lock.txt) | Historical direct list and full container snapshot from the rented cloud GPU instance (kept for provenance). |

---

## 5. Upstream Attribution, License & Complete File Inventory

- **Original Repository:** [https://github.com/microsoft/LoRA](https://github.com/microsoft/LoRA)
- **Starting Commit:** `c4593f060e6a368d7bb5af5273b8e42810cdef90`
- **Licenses:** Repository MIT license in [LICENSE](LICENSE); verbatim upstream `loralib` MIT license and attribution in [third_party/LICENSE.loralib.md](third_party/LICENSE.loralib.md), [third_party/NOTICE.md](third_party/NOTICE.md), and SHA-256 verification record in [third_party/loralib_source.json](third_party/loralib_source.json).

Because the upstream `examples/NLU` training stack depends on a legacy 2021 Transformers fork, we kept the official `loralib` layer implementation **unmodified** and wrote a clean, modern PyTorch/Transformers reproduction pipeline around it.

### Complete List of Retained Upstream Files vs. Added Project Files

- **Verbatim upstream files (0 modifications):**
  - `third_party/loralib/__init__.py`, `third_party/loralib/layers.py`, `third_party/loralib/utils.py`
  - `third_party/LICENSE.loralib.md`
- **Core training, LoRA integration, evaluation & replay code (`src/` — 10 new files):**
  - `src/__init__.py` — package metadata
  - `src/common.py` — deterministic seeding (`seed_everything`), JSON/tensor SHA-256 hashing, execution context logging
  - `src/data.py` — pinned GLUE SST-2 loading, deterministic subset selection, fixed label-flip corruption, tokenization
  - `src/models.py` — RoBERTa-base loading and `loralib.Linear` injection into Attention Query/Value projections (`merge_weights=False`), parameter & frozen-backbone SHA-256 audit
  - `src/protocol.py` — epoch schedule validation and step calculation
  - `src/checkpoints.py` — saving and reloading best-epoch trainable weights
  - `src/evaluation.py` — per-example validation inference, CSV export, and 3-seed mean/sample-SD statistics
  - `src/train.py` — unified FT and LoRA training CLI with per-epoch evaluation and frozen-weight verification
  - `src/replay.py` — standalone best-checkpoint reload and prediction-match verification CLI
  - `src/paired.py` — standard-library paired FT-vs-LoRA and multi-seed aggregation CLI
- **Audit, runner & plotting scripts (`tools/` — 13 new files):**
  - `tools/week01_readonly_audit.py` — Week 1 static read-only inspection of upstream LoRA sources
  - `tools/check_environment.py`, `tools/check_cloud_environment.py` — CPU/CUDA runtime verification
  - `tools/prepare_data.py` — deterministic SST-2 subset preparation
  - `tools/cloud_pilot_runner.py`, `tools/rehearse_week03.py`, `tools/run_checks.py` — engineering pilot, synthetic rehearsal, and offline self-check runners
  - `tools/run_full_sst2.py` — automated full SST-2 training & replay runner
  - `tools/recompute_metrics.py`, `tools/audit_v100_results.py`, `tools/audit_full_sst2.py`, `tools/verify_full_sst2_evidence.py` — independent standard-library metric recomputation and evidence auditors
  - `tools/plot_v100_results.py` — publication figure generator for V100 results
- **Configurations (`configs/` — 6 new files):**
  - `configs/sst2_full.json` (3-epoch full SST-2; 12-epoch config archived in `records/week05/20261206/config.json`)
  - `configs/reduced_scale.proposed.json`, `configs/pilot.approved.20261115.json`, `configs/pilot.pending.json`, `configs/epoch_rehearsal.json`, `configs/selfcheck.json`
- **Unit tests (`tests/` — 2 new files):**
  - `tests/test_data_metrics.py` — data selection, prediction recount, and 3-seed sample SD tests
  - `tests/test_models_pipeline.py` — LoRA injection, frozen-backbone invariance, paired RNG, and end-to-end synthetic reproducibility tests
- **Archived Week 2 independent module (`submission_files/`):**
  - Retained unmodified in structure as Week 2 PR #5 historical evidence (Mac MPS module checks); the canonical active codebase lives in the root `src/`, `tools/`, `configs/`, and `tests/`.

---

## 6. Team Contributions

This reproduction project is led and owned by the three student team members, who defined the experimental protocol, reviewed the implementation, independently audited model parameters and per-epoch predictions, and are responsible for all analyses and submissions.

- **Zheng Zijun (郑子俊, `2260032070`, `@sushi132412312`):** Project coordination, replication scope and deviation design, data/training pipeline integration, seed 42 runs, full SST-2 3-epoch and 12-epoch evidence consolidation, and repository reproducibility documentation. Key commits: [`344d5c3`](https://github.com/sushi132412312/miae01-paper-replication/commit/344d5c3), [`7fcffbb`](https://github.com/sushi132412312/miae01-paper-replication/commit/7fcffbb), [`f7ee957`](https://github.com/sushi132412312/miae01-paper-replication/commit/f7ee957), [`737e164`](https://github.com/sushi132412312/miae01-paper-replication/commit/737e164), [`d235e66`](https://github.com/sushi132412312/miae01-paper-replication/commit/d235e6698e08a43ff8c7e84217938275984e5216), [`03ffbd4`](https://github.com/sushi132412312/miae01-paper-replication/commit/03ffbd4), [`051b02e`](https://github.com/sushi132412312/miae01-paper-replication/commit/051b02e).
- **Huang Yixuan (黄翊轩, `2260032761`, `@hyxuan26`):** LoRA injection location and initialization audit (`W_q`, `W_v`, Kaiming A, zero B), standalone LoRA module verification, parameter count (`294,912` adapter / `887,042` total) and frozen-backbone SHA-256 verification, best-checkpoint replay validation, PR reviews, and seed 43 evidence verification. Key commits: [`577474a`](https://github.com/sushi132412312/miae01-paper-replication/commit/577474a), [`e83fa04`](https://github.com/sushi132412312/miae01-paper-replication/commit/e83fa04), [`1f5afe2`](https://github.com/sushi132412312/miae01-paper-replication/commit/1f5afe2), [`1801c2f`](https://github.com/sushi132412312/miae01-paper-replication/commit/1801c2f), [`7bb5b9f`](https://github.com/sushi132412312/miae01-paper-replication/commit/7bb5b9f), [`6eff3ca`](https://github.com/sushi132412312/miae01-paper-replication/commit/6eff3cad02cc5482806a91bbb18cb488b72360fe).
- **Lin Shuhui (林树辉, `2260031586`, `@2967338890-rgb`):** Evaluation metric and sample-SD audit, independent per-epoch prediction recomputation across all stages, paired FT-vs-LoRA and 51-label-flip extension verification, PR review, and seed 44 independent verification. Key commits: [`03f8c54`](https://github.com/sushi132412312/miae01-paper-replication/commit/03f8c54), [`a3d3410`](https://github.com/sushi132412312/miae01-paper-replication/commit/a3d3410), [`9d0cc00`](https://github.com/sushi132412312/miae01-paper-replication/commit/9d0cc00), [`a626830`](https://github.com/sushi132412312/miae01-paper-replication/commit/a626830), [`672b1f8`](https://github.com/sushi132412312/miae01-paper-replication/commit/672b1f8), [`0c813c0`](https://github.com/sushi132412312/miae01-paper-replication/commit/0c813c019d4d6652cc9f8f2ed1db49f227bd1ceb).

---

## 7. AI Usage Statement

The student team directed the entire replication study—including paper claim selection, experimental design, hyperparameter/scale trade-offs, code and parameter verification, independent metric recomputation, and interpretation of discrepancies—and takes full academic responsibility for all code, results, and submissions.

AI coding assistants (including Codex) were used strictly as **engineering and workflow support tools** under student supervision for:
1. Assisting with Python training/evaluation scaffolding, unit test boilerplate, and documentation cleanup;
2. Automating execution of the six long-running 12-epoch RTX 4090 jobs and their best-checkpoint replays strictly under the student-locked configuration and audited source code (`d235e66`, recorded in [records/week05/20261206/provenance.json](records/week05/20261206/provenance.json)).

No experimental numbers were fabricated or generated by AI: every reported metric is produced by real PyTorch GPU training runs and verified deterministically from committed per-example prediction CSVs and checkpoint replay hashes via `tools/verify_full_sst2_evidence.py` and `tools/audit_v100_results.py`.

---

## 8. Weekly Progress & Documentation Index

- **Week 1 (Source Reading & Static Audit):** [00_从脚本到训练主程序](docs/week01/00_从脚本到训练主程序_中文.md) · [01_数据与训练入口](docs/week01/01_数据与训练入口_中文.md) · [02_LoRA接入与初始化](docs/week01/02_LoRA接入与初始化_中文.md) · [03_评估统计与日志](docs/week01/03_评估统计与日志_中文.md) · [Static audit records](records/week01/)
- **Week 2 (Engineering Pilot & Standalone LoRA Checks):** [运行指南](docs/week02/README_运行指南_中文.md) · [云端真实试跑记录](docs/week02/04_云端真实试跑记录_中文.md) · [评估复核](records/week02/recount_verification/README.md)
- **Week 3 (V100 3-Seed Formal Runs & Label-Noise Extension):** [实验协议](docs/week03/01_实验协议与运行指南_中文.md) · [本周结果](docs/week03/README_本周结果_中文.md) · [Seed 42](records/week03/seed42_20261122/README.md) · [Seed 43](records/week03/seed43_20261122/README.md) · [Seed 44](records/week03/seed44_20261122/README.md)
- **Week 4 (V100 Closeout & RTX 4090 Full SST-2 3-Epoch Scale Comparison):** [实验收尾](docs/week04/实验收尾_中文.md) · [全量 SST-2 3 轮记录](records/week04/20261129/README.md) · [黄翊轩复核](docs/week04/04_黄翊轩_个人复核记录.md) · [林树辉复核](docs/week04/03_全量SST2复核_林树辉.md)
- **Week 5 (Full SST-2 12-Epoch Main Results & Reproducibility Polish):** [12 轮证据与复算入口](records/week05/20261206/README.md) · [Execution provenance](records/week05/20261206/provenance.json)
