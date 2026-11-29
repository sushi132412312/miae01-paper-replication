"""按固定顺序执行全量 SST-2 实验、最佳权重回读和配对汇总。"""
import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from src.common import PROJECT_ROOT, read_json, save_json
from src.paired import summarize
from src.protocol import training_steps

SEEDS = (42, 43, 44)
METHODS = ("ft", "lora")


@contextmanager
def lock_job(directory):
    with (directory / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_job_record(path, record):
    temporary = path.with_suffix(".pending.json")
    save_json(temporary, record)
    temporary.replace(path)


def run_command(module, arguments, log_path, deadline):
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("本次任务的运行时间预算已用完")
    print(f"{module} → {log_path}", flush=True)
    with log_path.open("ab") as log:
        subprocess.run(
            [sys.executable, "-X", "utf8", "-u", "-m", module, *map(str, arguments)],
            cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
            timeout=remaining, check=True,
        )


def existing_metrics(run, config, method, device):
    try:
        metrics = read_json(run / "metrics.json")
    except (FileNotFoundError, json.JSONDecodeError):
        if run.exists():
            interrupted = run.with_name(f"{run.name}.interrupted-{time.time_ns()}")
            run.rename(interrupted)
            print(f"保留中断记录 {interrupted}", flush=True)
        return None
    if (read_json(run / "config.json") != config or metrics["method"] != method
            or metrics["run_id"] != run.name or metrics["device"] != device
            or metrics["steps"] != training_steps(config)):
        raise ValueError(f"{run} 的既有记录与计划不同")
    return metrics


def run_stage(output, config, cache, deadline, synthetic):
    stage = output / f"samples_{config['train_size']}" / f"epochs_{config['epochs']:02}"
    stage.mkdir(parents=True, exist_ok=True)
    write_job_record(stage / "config.json", config)
    device = "cpu" if synthetic else "cuda"
    folders = []
    results = []
    for seed in SEEDS:
        seed_folder = stage / f"seed{seed}"
        seed_folder.mkdir(exist_ok=True)
        for method in METHODS:
            name = f"clean_{method}_seed{seed}"
            run = seed_folder / name
            expected_config = {**config, "train_seed": seed}
            metrics = existing_metrics(run, expected_config, method, device)
            if metrics is None:
                arguments = ["--config", stage / "config.json", "--train-seed", seed,
                             "--method", method, "--device", device, "--cache-dir", cache,
                             "--output", run]
                if synthetic:
                    arguments.append("--synthetic-selfcheck")
                run_command("src.train", arguments, seed_folder / f"{name}.train.log", deadline)
                metrics = existing_metrics(run, expected_config, method, device)
                if metrics is None:
                    raise ValueError(f"{run} 缺少完整训练记录")
            replay_path = run / "replay.json"
            if not replay_path.exists():
                run_command("src.replay", ["--run", run, "--output", replay_path,
                                          "--cache-dir", cache],
                            seed_folder / f"{name}.replay.log", deadline)
            replay = read_json(replay_path)
            weights = read_json(run / "checkpoint_selection.json")["weights"]
            if (replay["all_predictions_match"] is not True or
                    replay["verified_weights_sha256"] != weights["sha256"] or
                    any(replay[key] != metrics[key] for key in ("count", "correct", "best_epoch", "device"))):
                raise ValueError(f"{run} 的回读与训练记录不一致")
            folders.append(run)
            results.append(metrics)
            print(f"完成 {name}，{metrics['correct']}/{metrics['count']}，最佳轮次 {metrics['best_epoch']}",
                  flush=True)
    summary = summarize(folders, SEEDS)
    if summary["conditions_by_flipped_label_count"]["0"]["status"] != "complete":
        raise ValueError(f"{stage} 缺少配对结果")
    write_job_record(stage / "paired_summary.json", summary)
    return results


def execute(output, cache, hours, synthetic):
    config_path = "configs/epoch_rehearsal.json" if synthetic else "configs/sst2_full.json"
    config = read_json(PROJECT_ROOT / config_path)
    config["epochs"] = 1 if synthetic else config["epochs"]
    control_size = 4 if synthetic else 512
    long_epoch_options = (2,) if synthetic else (12, 7)
    protocol = {"base_config": config, "long_epoch_options": list(long_epoch_options), "seeds": list(SEEDS),
                "control_size": control_size, "hours": hours, "synthetic_only": synthetic}
    plan_path = output / "plan.json"
    if plan_path.exists():
        plan = read_json(plan_path)
        if plan["protocol"] != protocol:
            raise ValueError("已有任务使用另一套配置或时间预算，请使用新目录")
    else:
        plan = {"protocol": protocol, "started_unix": time.time()}
        write_job_record(plan_path, plan)
    deadline = plan["started_unix"] + hours * 3600

    control_config = {**config, "train_size": control_size,
                      "purpose": "SST-2 matched control using the same device as the full run"}
    run_stage(output, control_config, cache, deadline, synthetic)
    baseline = run_stage(output, config, cache, deadline, synthetic)
    decision_path = output / "long_stage.json"
    if decision_path.exists():
        decision = read_json(decision_path)
    else:
        loop_growth = sum(run["training_seconds"] + run["evaluation_seconds"] for run in baseline)
        baseline_time = sum(run["elapsed_seconds"] for run in baseline)
        reserve = 90 if synthetic else 1800
        remaining = deadline - time.time()
        required = {}
        for epochs in long_epoch_options:
            forecast = baseline_time + (epochs / config["epochs"] - 1) * loop_growth
            required[str(epochs)] = forecast * 1.10 + reserve
        chosen = next((epochs for epochs in long_epoch_options if remaining >= required[str(epochs)]), None)
        decision = {"chosen_epochs": chosen, "remaining_seconds": remaining, "required_seconds": required}
        write_job_record(decision_path, decision)
    if decision["chosen_epochs"] is not None:
        run_stage(output, {**config, "epochs": decision["chosen_epochs"]}, cache, deadline, synthetic)
    print(f"全量任务目录 {output}。长训轮数 {decision['chosen_epochs']}。",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--synthetic-selfcheck", action="store_true")
    args = parser.parse_args()
    if not 0 < args.hours <= 24:
        parser.error("--hours 必须大于 0 且最多 24")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with lock_job(output):
        execute(output, args.cache_dir.resolve(), args.hours, args.synthetic_selfcheck)


if __name__ == "__main__":
    main()
