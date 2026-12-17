"""Expose CSV and TIGER log evidence and calculate exact metric comparisons."""

import argparse
import csv
import json
import re
from decimal import Decimal
from pathlib import Path

from langchain_core.tools import tool
from training_log import summarize_run

RUNS_DIR = Path(__file__).with_name("runs")
TIGER_DIR = RUNS_DIR / "tiger"
RUN_FILES = {
    "run_a": RUNS_DIR / "run_a.csv",
    "run_b": RUNS_DIR / "run_b.csv",
    **{path.stem: path for path in sorted(TIGER_DIR.glob("run_tiger_*.json"))},
}
MAX_HISTORY_ROWS = 60


@tool
def get_run_metrics(run_id: str, include_history: bool = False) -> dict:
    """Read named experiment evidence. Use include_history for per-epoch or equal-step comparisons."""
    run_id = run_id.lower()
    path = RUN_FILES.get(run_id)
    if path is None:
        return {"run_id": run_id, "error": "找不到这份训练记录"}

    try:
        if path.suffix == ".csv":
            return {"run_id": run_id, **summarize_run(path)}

        evidence = json.loads(path.read_text(encoding="utf-8"))
        history = evidence.pop("history", None)
        if include_history and history is not None:
            evidence["history"] = history[-MAX_HISTORY_ROWS:]
            evidence["history_total"] = len(history)
        return {"run_id": run_id, **evidence}
    except OSError:
        return {"run_id": run_id, "error": f"无法读取 {path.name}"}
    except (csv.Error, ValueError) as error:
        return {"run_id": run_id, "error": str(error)}


def _metric_value(row: dict, split: str, metric: str) -> Decimal | None:
    fields = row if split == "train" else row.get(split, {})
    value = fields.get(metric)
    if not isinstance(value, (Decimal, int)) or isinstance(value, bool):
        return None
    numeric_value = Decimal(value)
    return numeric_value if numeric_value.is_finite() else None


def _comparison_point(run_id: str, split: str, metric: str, step: int | None) -> tuple[dict, Decimal]:
    path = RUN_FILES.get(run_id)
    if path is None:
        raise ValueError(f"找不到训练记录 {run_id}")

    if path.suffix == ".csv" and metric == "val_loss" and step is None:
        summary = summarize_run(path)
        value = Decimal(str(summary["best_val_loss"]))
        return {"source": path.name, "epoch": summary["best_epoch"], "value": float(value)}, value

    if path.suffix != ".json":
        raise ValueError(f"{run_id} 的 CSV 仅支持不指定 optimizer step 的 val_loss 比较")

    evidence = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if evidence.get("stage") != "tiger_t5":
        raise ValueError(f"{run_id} 没有可比较的 TIGER T5 训练记录")

    history = evidence.get("history", [])
    if step is None and split == "test":
        checkpoint = evidence.get("last_saved_best_checkpoint") or evidence.get("best_validation")
        if not checkpoint:
            raise ValueError(f"{run_id} 缺少最佳验证 checkpoint 的记录")
        epoch = checkpoint["epoch"]
        row = next((record for record in history if record["epoch"] == epoch), None)
        if row is None:
            raise ValueError(f"{run_id} 缺少最佳验证 checkpoint 第 {epoch} 轮的记录")
    else:
        candidates = []
        for row in history:
            if step is not None and row.get("optimizer_steps") != step:
                continue
            value = _metric_value(row, split, metric)
            if value is not None:
                candidates.append((value, row))

        if not candidates or (step is not None and len(candidates) != 1):
            at = f"在 optimizer step {step}" if step is not None else ""
            raise ValueError(f"{run_id} {at}没有唯一可用的 {split}.{metric} 记录")

        select = min if split == "train" else max
        _, row = select(candidates, key=lambda candidate: candidate[0])

    value = _metric_value(row, split, metric)
    if value is None:
        raise ValueError(f"{run_id} 第 {row['epoch']} 轮缺少 {split}.{metric}")

    lines = [row["train_loss_line"]] if split == "train" else row.get(f"{split}_lines", [])
    return {
        "source": evidence.get("source", path.name),
        "epoch": row["epoch"],
        "optimizer_steps": row.get("optimizer_steps"),
        "lines": lines,
        "value": float(value),
    }, value


@tool
def compare_runs(run_id_a: str, run_id_b: str, metric_name: str, step: int | None = None) -> dict:
    """Compare two runs numerically with run_id_a as the baseline for B/A and (B-A)/A.

    Use NDCG@K or Recall@K for validation, or prefix with validation. or test.
    TIGER T5 also supports train_loss. With step, both values must exist at that
    exact optimizer step. Without step, use each run's best value for the
    requested metric. Report test values from the saved best checkpoint selected
    by validation NDCG@20, or the best validation row if no save was recorded.
    CSV supports val_loss without step. Quote the fields ending in _text.
    """
    run_id_a, run_id_b = run_id_a.lower(), run_id_b.lower()
    split, _, metric = metric_name.strip().lower().rpartition(".")
    if not split:
        split = {"train_loss": "train"}.get(metric, "validation")
    result = {"run_id_a": run_id_a, "run_id_b": run_id_b, "step": step}

    ranking_metric = re.fullmatch(r"(ndcg|recall)@([1-9]\d*)", metric)
    if ranking_metric and split in {"validation", "test"}:
        name, cutoff = ranking_metric.groups()
        metric = f"{'NDCG' if name == 'ndcg' else 'Recall'}@{cutoff}"
    elif (split, metric) not in {("train", "train_loss"), ("validation", "val_loss")}:
        return {**result, "error": f"不支持的比较指标：{metric_name}"}

    result.update(metric_name=metric, split=split)
    try:
        point_a, value_a = _comparison_point(run_id_a, split, metric, step)
        point_b, value_b = _comparison_point(run_id_b, split, metric, step)
    except (OSError, csv.Error, ValueError) as error:
        return {**result, "error": str(error)}

    difference = value_b - value_a
    abs_diff = abs(difference)
    result.update(a=point_a, b=point_b, abs_diff=float(abs_diff), abs_diff_text=format(abs_diff, "f"))
    if value_a == 0:
        return {
            **result,
            "ratio": None,
            "ratio_text": None,
            "rel_increase_pct": None,
            "rel_increase_pct_text": None,
            "ratio_unavailable_reason": "A 的指标值为 0，无法计算倍数和相对增幅",
        }

    ratio_text = f"{value_b / value_a:.2f}"
    increase_text = f"{difference * 100 / value_a:.2f}"
    return {
        **result,
        "ratio": float(ratio_text),
        "ratio_text": f"{ratio_text}x",
        "rel_increase_pct": float(increase_text),
        "rel_increase_pct_text": f"{increase_text}%",
    }


def main() -> None:
    """Compare two bundled runs locally without a model or network access."""
    parser = argparse.ArgumentParser(description="离线对比训练指标，以第一个运行为基准")
    parser.add_argument("run_id_a", help="基准运行，例如 run_tiger_20k")
    parser.add_argument("run_id_b", help="对比运行，例如 run_tiger_10k")
    parser.add_argument("--metric", default="validation.NDCG@20", help="默认 validation.NDCG@20，CSV 用 val_loss")
    parser.add_argument("--step", type=int, help="仅对比指定的 optimizer step")
    args = parser.parse_args()
    result = compare_runs.func(args.run_id_a, args.run_id_b, args.metric, args.step)
    if "error" in result:
        parser.error(result["error"])
    print(json.dumps(result, ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
