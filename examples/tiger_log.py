"""Turn TIGER training logs into typed evidence without sending raw logs to a model."""

import argparse
import ast
import json
import math
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from statistics import median

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
T5_CONFIG_FIELDS = (
    "max_steps", "num_epochs", "lr", "lr_schedule", "batch_size", "infer_size",
    "seed", "early_stop", "beam_size", "topk_list", "limit_train_samples",
    "limit_eval_samples", "device", "num_layers", "num_decoder_layers", "d_model",
    "d_ff", "num_heads", "d_kv", "dropout_rate", "vocab_size", "max_len",
    "pad_token_id", "eos_token_id", "feed_forward_proj",
)
RQ_CONFIG_FIELDS = (
    "learner", "lr", "epochs", "batch_size", "eval_step", "lr_scheduler_type",
    "warmup_epochs", "weight_decay", "loss_type", "num_emb_list", "e_dim", "layers",
    "quant_loss_weight", "beta", "patience", "dropout_prob", "bn", "kmeans_init",
    "kmeans_iters", "sk_epsilons", "sk_iters",
)


def short_path(value: str, depth: int = 2) -> str:
    """Keep only the trailing components of a logged path."""
    path = PurePosixPath(value.replace("\\", "/"))
    return "/".join(path.parts[-depth:])


def config_subset(config: dict, fields: tuple[str, ...]) -> dict:
    """Select experiment settings and shorten data and artifact paths."""
    facts = {field: config[field] for field in fields if field in config}
    for field in ("dataset_path", "data_path", "code_path"):
        if isinstance(config.get(field), str):
            facts[field] = short_path(config[field])
    return facts


def tagged_metrics(text: str) -> dict[str, float]:
    """Read finite Recall and NDCG values from a logged dictionary."""
    raw = ast.literal_eval(text)
    return {
        name: value
        for name, value in raw.items()
        if re.fullmatch(r"(?:Recall|NDCG)@\d+", name)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    }


def timestamp(line: str) -> datetime | None:
    """Parse the optional timestamp at the start of a log line."""
    try:
        return datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")
    except ValueError:
        return None


def parse_t5(lines) -> dict:
    """Extract per-epoch metrics and checkpoint evidence from a T5 run."""
    config = {}
    config_line = None
    history = []
    row = None
    selected_checkpoint = None
    early_stop_counter = None
    parameter_count = None

    for line_no, line in lines:
        if "Configuration: " in line:
            if config_line is not None:
                raise ValueError("Multiple T5 configurations found. Import each training session separately.")
            config = config_subset(ast.literal_eval(line.split("Configuration: ", 1)[1]), T5_CONFIG_FIELDS)
            config_line = line_no
            continue
        if match := re.search(r"#Total trainable parameters:\s*(\d+)", line):
            parameter_count = int(match[1])
        if match := re.search(r"\bEpoch (\d+)/\d+", line):
            epoch = int(match[1])
            if row and epoch <= row["epoch"]:
                raise ValueError("T5 epochs restarted or repeated. Import each training session separately.")
            row = {"epoch": epoch, "epoch_line": line_no}
            history.append(row)
            epoch_start, train_end, validation_end = timestamp(line), None, None
            continue
        if row is None:
            continue
        if match := re.search(r"Optimizer steps so far:\s*(\d+)", line):
            row["optimizer_steps"] = int(match[1])
            row["steps_line"] = line_no
        elif match := re.search(rf"Training loss:\s*({NUMBER})", line):
            row["train_loss"] = float(match[1])
            row["train_loss_line"] = line_no
            train_end = timestamp(line)
            if epoch_start and train_end:
                row["training_seconds"] = round((train_end - epoch_start).total_seconds(), 3)
        elif match := re.search(r"(Validation|Test) Dataset:\s*(\{.*\})", line):
            split = match[1].lower()
            row.setdefault(split, {}).update(tagged_metrics(match[2]))
            row.setdefault(f"{split}_lines", []).append(line_no)
            event_time = timestamp(line)
            if split == "validation":
                validation_end = event_time
                if train_end and validation_end:
                    row["validation_seconds"] = round((validation_end - train_end).total_seconds(), 3)
            elif validation_end and event_time:
                row["test_seconds"] = round((event_time - validation_end).total_seconds(), 3)
        elif "Best model saved to " in line:
            selected_checkpoint = {
                "epoch": row["epoch"],
                "line": line_no,
                "file": short_path(line.split("Best model saved to ", 1)[1].strip(), 1),
            }
        elif match := re.search(r"Early stop counter:\s*(\d+)", line):
            early_stop_counter = {"value": int(match[1]), "epoch": row["epoch"], "line": line_no}

    validated = [record for record in history if record.get("validation")]
    selected = [record for record in validated if "NDCG@20" in record["validation"]]
    if not history:
        raise ValueError("No TIGER T5 epoch records found.")

    best_by_metric = {}
    for record in validated:
        for metric, value in record["validation"].items():
            if metric not in best_by_metric or value > best_by_metric[metric]["value"]:
                best_by_metric[metric] = {
                    "epoch": record["epoch"], "value": value, "lines": record["validation_lines"]
                }

    timings = {}
    for duration in ("training_seconds", "validation_seconds", "test_seconds"):
        values = [record[duration] for record in history if duration in record]
        if values:
            timings[duration] = {"median": round(median(values), 3), "epochs": len(values)}

    best = max(selected, key=lambda record: record["validation"]["NDCG@20"]) if selected else None
    return {
        "stage": "tiger_t5",
        "config": config,
        "config_line": config_line,
        "trainable_parameters": parameter_count,
        "selection_metric": {"split": "validation", "metric": "NDCG@20", "direction": "max"},
        "epochs_observed": len(history),
        "epochs_validated": len(validated),
        "first_observation": history[0],
        "best_validation": best,
        "last_observation": history[-1],
        "last_validation": validated[-1] if validated else None,
        "best_by_validation_metric": best_by_metric,
        "last_saved_best_checkpoint": selected_checkpoint,
        "last_logged_early_stop_counter": early_stop_counter,
        "timings_seconds": timings,
        "history": history,
    }


def parse_rqvae(lines) -> dict:
    """Summarize RQ-VAE losses and collision evaluations."""
    config = {}
    config_line = None
    first_training = last_training = None
    epochs_observed = 0
    history = []
    reported_best = {}
    early_stop_line = None

    for line_no, line in lines:
        stripped = line.strip()
        if stripped.startswith("Namespace("):
            if config_line is not None:
                raise ValueError("Multiple RQ-VAE configurations found. Import each run separately.")
            namespace = ast.parse(stripped, mode="eval").body
            config = config_subset(
                {entry.arg: ast.literal_eval(entry.value) for entry in namespace.keywords},
                RQ_CONFIG_FIELDS,
            )
            config_line = line_no
        elif match := re.search(
            rf"epoch (\d+) training.*?train loss: ({NUMBER}), reconstruction loss: ({NUMBER})",
            line,
        ):
            last_training = dict(epoch=int(match[1]), train_loss=float(match[2]),
                                 reconstruction_loss=float(match[3]), line=line_no)
            if first_training is None:
                first_training = last_training
            epochs_observed += 1
        elif match := re.search(rf"epoch (\d+) evaluating.*?collision_rate: ({NUMBER})", line):
            history.append(dict(epoch=int(match[1]), collision_rate=float(match[2]), line=line_no))
        elif match := re.fullmatch(rf"Best (Loss|Collision Rate)\s+({NUMBER})", stripped):
            reported_best[match[1].lower().replace(" ", "_")] = {
                "value": float(match[2]), "line": line_no
            }
        elif "RQ-VAE early stopping triggered" in line:
            early_stop_line = line_no

    if last_training is None:
        raise ValueError("No RQ-VAE training records found.")
    lowest_logged_collision = min(history, key=lambda row: row["collision_rate"]) if history else None
    return {
        "stage": "tiger_rqvae",
        "config": config,
        "config_line": config_line,
        "epochs_observed": epochs_observed,
        "collision_evaluations": len(history),
        "first_training": first_training,
        "last_training": last_training,
        "last_collision_evaluation": history[-1] if history else None,
        "lowest_logged_collision": lowest_logged_collision,
        "reported_best": reported_best,
        "early_stop_line": early_stop_line,
        "history": history,
    }


def parse_codes(lines) -> dict:
    """Collect collision and output statistics from semantic ID generation."""
    facts = {"stage": "tiger_codes"}
    last_sinkhorn_pass = None
    for line_no, line in lines:
        if match := re.search(rf"Initial collision rate:\s*({NUMBER})", line):
            facts["initial_collision_rate"] = {"value": float(match[1]), "line": line_no}
        elif match := re.search(r"Final unique codes:\s*(\d+)", line):
            facts["final_unique_codes"] = {"value": int(match[1]), "line": line_no}
        elif match := re.search(r"Saved codes with shape \((\d+),\s*(\d+)\) to (.+)", line):
            facts["output"] = {
                "shape": [int(match[1]), int(match[2])],
                "artifact": short_path(match[3].strip()),
                "line": line_no,
            }
        elif match := re.search(r"Sinkhorn collision pass (\d+): (\d+) groups", line):
            last_sinkhorn_pass = {"pass": int(match[1]), "groups": int(match[2]), "line": line_no}
        elif match := re.search(r"^Items:\s*(\d+)", line):
            facts["input_items"] = {"value": int(match[1]), "line": line_no}
    if "output" not in facts:
        raise ValueError("No TIGER code export result found.")
    facts["last_sinkhorn_pass"] = last_sinkhorn_pass
    return facts


PARSERS = {"t5": parse_t5, "rqvae": parse_rqvae, "codes": parse_codes}


def read_evidence(path: Path, stage: str, source_label: str) -> dict:
    """Parse one training stage with a display label for citations."""
    # Split on the original LF boundaries so citation line numbers match the log.
    with path.open(encoding="utf-8-sig", errors="replace", newline="\n") as log:
        lines = ((line_no, ANSI_ESCAPE.sub("", line)) for line_no, line in enumerate(log, 1))
        return {"source": source_label, **PARSERS[stage](lines)}


def main() -> None:
    """Write a structured evidence snapshot for one log file."""
    parser = argparse.ArgumentParser(description="提取 TIGER 日志证据")
    parser.add_argument("stage", choices=PARSERS)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", help="用于报告的日志名称，默认为输入文件名")
    args = parser.parse_args()
    result = read_evidence(args.log, args.stage, args.source or args.log.name)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
