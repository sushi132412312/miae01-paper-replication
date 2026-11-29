"""林树辉 · week04 全量 SST-2 三种子结果独立复核。

对象：PR #10 的 records/week04/20261129/
  12 次运行 = 3 种子 × {512 对照, 67349 全量} × {FT, LoRA}
  每次 3 轮，每轮 872 条验证；最佳轮次 = 验证准确率最高、同分取最早。

只使用 Python 标准库。
用法：python verify_week04.py <records/week04/20261129> <输出 json>
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

SIZES = ("samples_512", "samples_67349")
METHODS = ("ft", "lora")
SEEDS = (42, 43, 44)
TOL = 1e-9


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    manifest = load(root / "validation_manifest.json")
    expected = {s["sample_id"]: s["label"] for s in manifest["samples"]}
    report = {"reviewer": "林树辉 2260031586", "date": "2026-11-29",
              "validation_size": len(expected), "problems": [], "runs": {}}

    for size in SIZES:
        for method in METHODS:
            for seed in SEEDS:
                name = f"clean_{method}_seed{seed}"
                d = root / f"seed{seed}" / size / name
                sel = load(d / "checkpoint_selection.json")
                metrics = load(d / "metrics.json")
                epochs = []
                for e in sorted((d / "epochs").iterdir()):
                    rows = list(csv.DictReader((e / "predictions.csv").open(encoding="utf-8-sig", newline="")))
                    if {r["sample_id"] for r in rows} != set(expected):
                        report["problems"].append(f"{size}/{name} epoch {e.name}: 样本集合不符")
                    correct = sum(int(r["predicted_label"]) == expected[r["sample_id"]] for r in rows)
                    epochs.append({"epoch": int(e.name), "count": len(rows), "correct": correct,
                                   "percent": 100 * correct / len(rows)})
                rec = {x["epoch"]: x for x in sel["epochs"]}
                for ep in epochs:
                    r = rec.get(ep["epoch"])
                    if not r or r["correct"] != ep["correct"] or abs(r["accuracy_percent"] - ep["percent"]) > TOL:
                        report["problems"].append(f"{size}/{name}: epoch {ep['epoch']} 与选轮记录不一致")
                best = max(epochs, key=lambda x: (x["percent"], -x["epoch"]))
                if best["epoch"] != sel["best_epoch"]:
                    report["problems"].append(f"{size}/{name}: 最佳轮次 {sel['best_epoch']} != {best['epoch']}")
                if metrics["correct"] != best["correct"] or metrics["best_epoch"] != best["epoch"]:
                    report["problems"].append(f"{size}/{name}: metrics 与复算不一致")
                report["runs"][f"{size}|{name}"] = {
                    "method": method, "seed": seed, "best_epoch": best["epoch"],
                    "correct": best["correct"], "percent": best["percent"],
                    "epochs": [(e["epoch"], e["correct"]) for e in epochs],
                    "train_selection_sha256": metrics["train_selection_sha256"],
                    "validation_selection_sha256": metrics["validation_selection_sha256"],
                }

    # 汇总：控制 512 与全量 67349
    acc = load(root / "accepted_results.json")
    groups = {}
    for size in SIZES:
        for method in METHODS:
            vals = [report["runs"][f"{size}|clean_{method}_seed{s}"]["percent"] for s in SEEDS]
            pairs = [report["runs"][f"{size}|clean_lora_seed{s}"]["percent"]
                     - report["runs"][f"{size}|clean_ft_seed{s}"]["percent"] for s in SEEDS]
            groups[f"{size}|{method}"] = {
                "mean": statistics.mean(vals),
                "sample_sd": statistics.stdev(vals),
                "paired_lora_minus_ft_mean": statistics.mean(pairs),
            }
    stage_key = {"samples_512": "control", "samples_67349": "full"}
    diff = {}
    for method in METHODS:
        recomputed = {"mean_percent": groups[f"samples_67349|{method}"]["mean"],
                      "sample_sd_pp": groups[f"samples_67349|{method}"]["sample_sd"]}
        recorded = acc["full"]["methods"][method]
        diff[method] = {
            "recomputed_mean": recomputed["mean_percent"],
            "recorded_mean": recorded["mean_percent"],
            "recomputed_sd": recomputed["sample_sd_pp"],
            "recorded_sd": recorded["sample_sd_pp"],
            "match": abs(recomputed["mean_percent"] - recorded["mean_percent"]) < 1e-6
                     and abs(recomputed["sample_sd_pp"] - recorded["sample_sd_pp"]) < 1e-6,
        }
    for method in METHODS:
        rec = acc["control"]["methods"][method]
        g = groups[f"samples_512|{method}"]
        diff[method].update({
            "control_recomputed_mean": g["mean"],
            "control_recorded_mean": rec["mean_percent"],
            "control_match": abs(g["mean"] - rec["mean_percent"]) < 1e-6,
        })
    report["summary"] = {"groups": groups, "vs_accepted_results": diff,
                         "full_minus_control_recorded": acc.get("full_minus_control")}

    report["consistent"] = {
        "epoch_recount_matches": not report["problems"],
        "full_means_match": all(v["match"] for v in diff.values()),
        "control_means_match": all(v["control_match"] for v in diff.values()),
        "all_875_runs_have_872": all(
            r["correct"] <= 872 for r in report["runs"].values()),
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"consistent": report["consistent"],
                      "problems": report["problems"][:6],
                      "groups": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                                     for kk, vv in v.items()} for k, v in groups.items()}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
