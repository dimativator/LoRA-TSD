"""Summarize fresh runs or plot the archived paper step-time measurements."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics


def history(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_csv(path, rows):
    if not rows:
        raise ValueError("No completed measurements found")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(kind, root):
    rows, groups = [], defaultdict(list)
    if kind == "speed":
        for path in sorted(root.glob("*.json")):
            record = json.loads(path.read_text())
            if record.get("status") != "completed":
                continue
            rows.append(dict(method=record["method"], rank=record["rank"],
                             effective_batch=record["batch"], full_step_ms=1000*record["full_step_seconds"]["mean"]))
    else:
        for run in sorted(root.iterdir()):
            config_path, log_path = run / "config.json", run / "history.jsonl"
            if not config_path.exists() or not log_path.exists():
                continue
            config, log = json.loads(config_path.read_text()), history(log_path)
            if kind == "generation":
                test = [row for row in log if row.get("event") == "test" and row.get("step") == config["steps"]]
                if not test:
                    continue
                last = test[-1]
                dataset = config["dataset"]
                rows.append(dict(dataset=dataset, method=config["optimizer"], seed=config["seed"],
                                 test_bleu=last[f"test/{dataset}/bleu"], test_chrfpp=last[f"test/{dataset}/chrfpp"],
                                 test_loss=last["test/loss"]))
            else:
                result_path = run / "result.json"
                if not result_path.exists():
                    continue
                result = json.loads(result_path.read_text())
                if result["steps"] != config["steps"]:
                    raise ValueError(f"Incomplete run: {run}")
                if kind == "tangent":
                    key = (config["dataset"], config["variant"], config["ball_iters"])
                    score = result["best_score"]
                else:
                    key = (config["dataset"], config["optimizer"], config["retraction"])
                    scores = [row["validation_score"] for row in log if row.get("step",0)>0 and "validation_score" in row]
                    if not scores:
                        raise ValueError(f"No validation scores: {run}")
                    score = max(scores)
                groups[key].append((config["seed"], score, config["lr_A"]))
        for (dataset, method, setting), values in sorted(groups.items()):
            if len(set(seed for seed, _, _ in values)) != len(values):
                raise ValueError("Duplicate seeds: summarize selected runs separately from the LR sweep")
            if len(set(lr for _, _, lr in values)) != 1:
                raise ValueError("Cannot aggregate seeds with different learning rates")
            scores = [100*value for _, value, _ in values]
            rows.append(dict(dataset=dataset, method=method, setting=setting, n=len(scores),
                             mean_percent=statistics.mean(scores),
                             sample_sd_percent=statistics.stdev(scores) if len(scores)>1 else ""))
    return rows


def plot_speed(csv_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    values = {}
    for row in csv.DictReader(csv_path.open()):
        if row.get("status", "completed") == "completed":
            key = row["method"], int(row["rank"]), int(row["effective_batch"])
            if key in values:
                raise ValueError(f"Duplicate measurement: {key}")
            values[key] = float(row["full_step_ms"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True)
    batches = [8,16,32,64,128]
    for ax, method, title in zip(axes, ["riemannion_original","adamw","lora_muon"], ["Riemannion","AdamW","LoRA-Muon"]):
        for rank, color in zip([4,8,16,32], ["#864b68","#bd9e65","#6b9fb3","#666666"]):
            overhead = [100*(values["tsd_tau3",rank,b]/values[method,rank,b]-1) for b in batches]
            ax.plot(batches, overhead, marker="o", color=color, label=f"r = {rank}")
        ax.set_title(f"LoRA-TSD vs {title}")
        ax.set_xlabel("Effective batch size")
        ax.set_xticks(batches)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Overhead (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].axhline(100*(values['tsd_tau3',16,64]/values['adamw',16,64]-1), color='black', linestyle='--', linewidth=.8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["generation","tangent","retraction","speed","plot-speed"])
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.kind == "plot-speed":
        plot_speed(args.input, args.output)
    else:
        write_csv(args.output, summarize(args.kind, args.input))


if __name__ == "__main__":
    main()
