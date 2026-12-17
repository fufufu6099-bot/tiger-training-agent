"""Summarize validation loss from a CSV training log."""

import argparse
import csv
import json
import math
from pathlib import Path


def summarize_run(path: str | Path) -> dict[str, int | float | None]:
    """Find the best and final epochs by validation loss in one run."""
    loss_by_epoch: dict[int, float] = {}
    train_loss_by_epoch: dict[int, float] = {}

    with Path(path).open(encoding="utf-8-sig", newline="") as log_file:
        reader = csv.DictReader(log_file, strict=True)
        columns = reader.fieldnames or []
        missing = {"epoch", "val_loss"}.difference(columns)
        if missing:
            raise ValueError(f"缺少列 {', '.join(sorted(missing))}")
        if len(columns) != len(set(columns)):
            raise ValueError("CSV 表头有重复列")

        for row in reader:
            try:
                epoch = int(row["epoch"])
                val_loss = float(row["val_loss"])
                raw_train_loss = row.get("train_loss")
                if raw_train_loss and raw_train_loss.strip():
                    train_loss = float(raw_train_loss)
                    if not math.isfinite(train_loss):
                        raise ValueError("train_loss 超出有效范围")
                    train_loss_by_epoch[epoch] = train_loss
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"第 {reader.line_num} 行的 epoch 或损失不是有效数字"
                ) from error

            if epoch < 0 or not math.isfinite(val_loss):
                raise ValueError(f"第 {reader.line_num} 行的 epoch 或 val_loss 超出有效范围")
            if epoch in loss_by_epoch:
                raise ValueError(f"第 {reader.line_num} 行的 epoch {epoch} 重复")
            loss_by_epoch[epoch] = val_loss

    if not loss_by_epoch:
        raise ValueError("CSV 中没有训练记录")

    best_epoch = min(loss_by_epoch, key=lambda epoch: (loss_by_epoch[epoch], epoch))
    final_epoch = max(loss_by_epoch)
    return {
        "best_epoch": best_epoch,
        "best_val_loss": loss_by_epoch[best_epoch],
        "final_epoch": final_epoch,
        "final_val_loss": loss_by_epoch[final_epoch],
        "train_loss_at_best_epoch": train_loss_by_epoch.get(best_epoch),
        "train_loss_at_final_epoch": train_loss_by_epoch.get(final_epoch),
    }


def main() -> None:
    """Print the summary of the requested run as JSON."""
    parser = argparse.ArgumentParser(description="从训练日志中找出验证损失最低的一轮")
    parser.add_argument("csv_file", type=Path, help="UTF-8 编码的 CSV 日志路径")
    args = parser.parse_args()

    try:
        summary = summarize_run(args.csv_file)
    except (OSError, csv.Error, ValueError) as error:
        parser.exit(2, f"错误：{error}\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
