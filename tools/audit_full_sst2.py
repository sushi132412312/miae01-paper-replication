"""从保存的预测、样本清单和回读记录复算 SST-2 各阶段的配对结果。"""
import argparse
from pathlib import Path

from src.common import json_hash, read_json, save_json
from src.paired import summarize, summarize_differences


def audit_stage(stage, seeds, planned_config):
    config = read_json(stage / "config.json")
    comparison_fields = ("train_size", "epochs", "purpose")
    if ({k: v for k, v in config.items() if k not in comparison_fields}
            != {k: v for k, v in planned_config.items() if k not in comparison_fields}):
        raise ValueError(f"{stage} 的配置与实验计划不同")
    if stage.name != f"epochs_{config['epochs']:02}" or stage.parent.name != f"samples_{config['train_size']}":
        raise ValueError(f"{stage} 的目录与实验配置不同")

    folders = [stage / f"seed{seed}" / f"clean_{method}_seed{seed}"
               for seed in seeds for method in ("ft", "lora")]
    results = summarize(folders, seeds)
    if json_hash(results) != json_hash(read_json(stage / "paired_summary.json")):
        raise ValueError(f"{stage} 的配对统计与逐例证据不同")
    clean = results["conditions_by_flipped_label_count"]["0"]
    if clean["status"] != "complete":
        raise ValueError(f"{stage} 缺少种子或方法")
    for folder in folders:
        config_file = read_json(folder / "config.json")
        metrics = read_json(folder / "metrics.json")
        weights = read_json(folder / "checkpoint_selection.json")["weights"]
        replay = read_json(folder / "replay.json")
        if (config_file != {**config, "train_seed": metrics["seed"]}
                or replay["all_predictions_match"] is not True
                or replay["verified_weights_sha256"] != weights["sha256"]
                or any(replay[k] != metrics[k] for k in ("count", "correct", "device", "best_epoch"))):
            raise ValueError(f"{folder} 的训练记录或回读与计划不同")
    first = folders[0]
    return (clean, read_json(first / "train_manifest.json"), read_json(first / "validation_manifest.json"))


def changes_between(before, after, seeds):
    before_scores = {(run["method"], run["seed"]): run["accuracy_percent"] for run in before["runs"]}
    after_scores = {(run["method"], run["seed"]): run["accuracy_percent"] for run in after["runs"]}
    return {method: summarize_differences(
        {seed: after_scores[method, seed] - before_scores[method, seed] for seed in seeds})
        for method in ("ft", "lora")}


def audit(root):
    protocol = read_json(root / "plan.json")["protocol"]
    if protocol["synthetic_only"]:
        raise ValueError("训练规模对照需要真实 SST-2 记录")
    config = protocol["base_config"]
    seeds = protocol["seeds"]
    epochs = config["epochs"]
    size = config["train_size"]
    control_path = root / f"samples_{protocol['control_size']}" / f"epochs_{epochs:02}"
    full_path = root / f"samples_{size}" / f"epochs_{epochs:02}"
    control, control_train, control_validation = audit_stage(control_path, seeds, config)
    full, full_train, full_validation = audit_stage(full_path, seeds, config)
    full_samples = {row["sample_id"]: row for row in full_train["samples"]}
    if (control_validation != full_validation
            or any(full_samples.get(row["sample_id"]) != row for row in control_train["samples"])):
        raise ValueError("基线训练样本和验证集与全量阶段不匹配")
    if full_train["source_split_count"] != size:
        raise ValueError("全量训练样本数与原始划分不同")

    result = {
        "experiment_kind": "sst2_full_training_split",
        "seeds": seeds,
        "validation_count": full_validation["count"],
        "validation_selection_sha256": full_validation["selection_sha256"],
        "control_samples": control_train["count"],
        "full_samples": full_train["count"],
        "base_epochs": epochs,
        "control": control,
        "full": full,
        "full_minus_control": changes_between(control, full, seeds),
    }
    decision = root / "long_stage.json"
    if decision.exists() and (extra_epochs := read_json(decision)["chosen_epochs"]) is not None:
        long_path = full_path.with_name(f"epochs_{extra_epochs:02}")
        if (long_path / "paired_summary.json").exists():
            extended, extended_train, extended_validation = audit_stage(long_path, seeds, config)
            if extended_train != full_train or extended_validation != full_validation:
                raise ValueError("训练轮数对照未使用相同训练集和验证集")
            result["long_epochs"] = extra_epochs
            result["long"] = extended
            result["long_minus_full"] = changes_between(full, extended, seeds)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请指定新的审计输出文件")
    report = audit(args.runs)
    save_json(args.output, report)
    print(f"复算完成，配对种子 {report['seeds']}，验证条数 {report['validation_count']}")


if __name__ == "__main__":
    main()
