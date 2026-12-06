"""用 Python 标准库复算已发布的全量 SST-2 对照记录。"""

import argparse
from pathlib import Path

from src.common import json_hash, read_json
from src.data import validate_real_config
from src.evaluation import summarize_seed_results
from src.paired import read_manifest, read_verified_selection, summarize_differences
from src.protocol import training_steps
from tools.audit_full_sst2 import changes_between


def verify_run(folder, expected_config, validation, train_digest, method):
    config = read_json(folder / "config.json")
    metrics = read_json(folder / "metrics.json")
    validate_real_config(config)
    protocol = {key: value for key, value in config.items() if key != "train_seed"}
    if (config != expected_config or metrics["seed"] != config["train_seed"]
            or metrics["method"] != method or metrics["run_id"] != folder.name
            or metrics["device"] != "cuda" or metrics["steps"] != training_steps(config)
            or metrics["protocol_sha256"] != json_hash(protocol)
            or metrics["validation_selection_sha256"] != validation["selection_sha256"]
            or metrics["train_selection_sha256"] != train_digest):
        raise ValueError(f"{folder} 的协议、设备或样本摘要与计划不符")

    selection = read_verified_selection(folder, config, metrics, validation)
    replay = read_json(folder / "replay.json")
    if (replay["all_predictions_match"] is not True
            or replay["verified_weights_sha256"] != selection["weights"]["sha256"]
            or any(replay[key] != metrics[key] for key in ("count", "correct", "best_epoch", "device"))):
        raise ValueError(f"{folder} 的最佳权重回读记录不一致")

    check = read_json(folder / "parameter_check.json")
    initial, final = check["initial"], check["final"]
    changed = set(check["changed_trainable_names"])
    if (not changed or not changed.issubset(initial["trainable_parameter_names"])
            or not check["frozen_weights_unchanged"]
            or initial["frozen_parameters_sha256"] != final["frozen_parameters_sha256"]
            or initial["trainable_parameters"] != (124_647_170 if method == "ft" else 887_042)):
        raise ValueError(f"{folder} 的参数统计或冻结检查不一致")
    return metrics


def summarize_stage(root, config, train_digest, validation, seeds):
    metrics = {}
    for method in ("ft", "lora"):
        for seed in seeds:
            folder = root / f"seed{seed}" / f"samples_{config['train_size']}" / f"clean_{method}_seed{seed}"
            metrics[method, seed] = verify_run(
                folder, {**config, "train_seed": seed}, validation, train_digest, method
            )
    fields = ("run_id", "method", "seed", "best_epoch", "steps", "checkpoint",
              "count", "correct", "accuracy_percent")
    return {
        "status": "complete",
        "missing": [],
        "runs": [{key: record[key] for key in fields} for record in metrics.values()],
        "methods": {method: summarize_seed_results([metrics[method, seed] for seed in seeds])
                    for method in ("ft", "lora")},
        "lora_minus_ft": summarize_differences({
            seed: metrics["lora", seed]["accuracy_percent"] - metrics["ft", seed]["accuracy_percent"]
            for seed in seeds
        }),
    }


def for_comparison(value):
    if isinstance(value, dict):
        return {str(key): for_comparison(item) for key, item in value.items()}
    if isinstance(value, list):
        return [for_comparison(item) for item in value]
    return round(value, 12) if isinstance(value, float) else value


def audit_evidence(root, long_root=None):
    protocol = read_json(root / "plan.json")["protocol"]
    base = protocol["base_config"]
    seeds = protocol["seeds"]
    if (protocol["synthetic_only"] or seeds != [42, 43, 44] or base["epochs"] != 3
            or base["train_size"] != 67349 or protocol["control_size"] != 512):
        raise ValueError("公开证据需使用本周已核验的全量训练计划")
    validation = read_manifest(root, "validation", base["validation_size"])
    if validation["source_split_count"] != validation["count"]:
        raise ValueError("验证清单没有涵盖全部样本")
    stages = read_json(root / "training_splits.json")
    summaries = {}
    for label, size in (("control", protocol["control_size"]), ("full", base["train_size"])):
        stage = stages[label]
        config, train = stage["config"], stage["train_manifest_metadata"]
        expected = {**base, "train_size": size, "purpose": config["purpose"]}
        if (config != expected or train["count"] != size or train["source_split_count"] != base["train_size"]
                or train["dataset_revision"] != config["dataset_revision"]
                or train["selection_sha256"] != train["clean_selection_sha256"]):
            raise ValueError(f"{label} 的训练划分或配置与计划不一致")
        summaries[label] = summarize_stage(root, config, train["selection_sha256"], validation, seeds)

    recorded = read_json(root / "accepted_results.json")
    recomputed = {
        "experiment_kind": "sst2_full_training_split",
        "seeds": seeds,
        "validation_count": validation["count"],
        "validation_selection_sha256": validation["selection_sha256"],
        "control_samples": protocol["control_size"],
        "full_samples": base["train_size"],
        "base_epochs": base["epochs"],
        **summaries,
        "full_minus_control": changes_between(summaries["control"], summaries["full"], seeds),
    }
    if for_comparison(recorded) != for_comparison(recomputed):
        raise ValueError("逐轮复算与发布的统计结果不一致")

    if long_root is not None:
        long_config = read_json(long_root / "config.json")
        if long_config != {**base, "epochs": 12}:
            raise ValueError("12 轮训练配置与全量 3 轮计划不匹配")
        train_digest = stages["full"]["train_manifest_metadata"]["selection_sha256"]
        extended = summarize_stage(long_root, long_config, train_digest, validation, seeds)
        recomputed.update({
            "long_epochs": long_config["epochs"],
            "long": extended,
            "long_minus_full": changes_between(summaries["full"], extended, seeds),
        })
        long_recorded = read_json(long_root / "accepted_results.json")
        if for_comparison(long_recorded) != for_comparison(recomputed):
            raise ValueError("12 轮逐轮复算与发布的统计结果不一致")
    return recomputed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--long-evidence", type=Path, help="已发布的全量 12 轮证据目录")
    args = parser.parse_args()
    results = audit_evidence(args.evidence, args.long_evidence)
    epochs_by_stage = {"control": results["base_epochs"], "full": results["base_epochs"]}
    if "long" in results:
        epochs_by_stage["long"] = results["long_epochs"]
    for stage in epochs_by_stage:
        for method, summary in results[stage]["methods"].items():
            print(f"{stage} {method} {summary['mean_percent']:.2f}% ± {summary['sample_sd_pp']:.2f} pp")
    runs = sum(len(results[stage]["runs"]) for stage in epochs_by_stage)
    predictions = sum(len(results[stage]["runs"]) * epochs for stage, epochs in epochs_by_stage.items())
    print(f"已复算 {runs} 次运行及 {predictions} 份逐轮预测，核对历史权重回读记录")


if __name__ == "__main__":
    main()
