"""Sequential paper recipes. Print commands by default; --execute runs them."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 0, 1)
METHODS = ("adamw", "lora_rite", "riemannion_original", "lora_muon_manifold", "lora_tsd")
TANGENT = (("frobenius", 0, .01), ("one_step", 1, .005), ("factorwise", 0, .005),
           ("coupled", 3, .005), ("coupled", 5, .003))


def commands(args):
    output = args.output.resolve()
    py = sys.executable
    if args.experiment == "generation":
        for dataset in ("webnlg", "viggo"):
            for method in METHODS:
                yield [py, str(ROOT / "scripts/generation/train_generation.py"),
                       "--dataset", dataset, "--method", method, "--output-dir", str(output / f"{dataset}-{method}")]
    elif args.experiment == "tangent":
        for variant, tau, selected_lr in TANGENT:
            lrs = (.001, .003, .005, .01) if args.sweep else (selected_lr,)
            seeds = (42,) if args.sweep else SEEDS
            for lr in lrs:
                for seed in seeds:
                    name = f"{variant}-tau{tau}-lr{lr:g}-s{seed}"
                    yield [py, str(ROOT / "scripts/tangent_ablation/train.py"), "--variant", variant,
                           "--coupled-tau", str(max(tau, 1)), "--lr", str(lr), "--seed", str(seed),
                           "--dataset", "boolq", "--output-dir", str(output / name)]
    elif args.experiment == "retraction":
        cases = json.loads((ROOT / "experiments/retraction_ablation.json").read_text())
        for case in cases:
            run = output / case["name"]
            yield [py, str(ROOT / "scripts/retraction_ablation/train.py"), *case["args"],
                   "--output-dir", str(run), "--metrics-jsonl", str(run / "history.jsonl"),
                   "--result-json", str(run / "result.json"), "--checkpoint-every", "0"]
    elif args.experiment == "step-speed":
        if not args.model_path:
            raise ValueError("step-speed requires --model-path pointing to the pinned 8B snapshot")
        for rank in (4, 8, 16, 32):
            for batch in (8, 16, 32, 64, 128):
                for method in ("riemannion_original", "adamw", "lora_muon", "tsd_tau3"):
                    yield [py, str(ROOT / "scripts/step_speed/benchmark.py"), "--method", method,
                           "--rank", str(rank), "--batch", str(batch), "--microbatch", "8",
                           "--model-path", str(Path(args.model_path).resolve()),
                           "--output", str(output / f"{method}-r{rank}-b{batch}.json")]


def execute(command, output):
    sys.path.insert(0, str(ROOT / "scripts/generation"))
    from disk_guard import DiskGuard
    output.mkdir(parents=True, exist_ok=True)
    guard = DiskGuard(output, "launcher")
    guard(reason="before_launch")
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
    try:
        while True:
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                guard(reason="launcher_watchdog")
                continue
            if code:
                raise subprocess.CalledProcessError(code, command)
            return
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["generation", "tangent", "retraction", "step-speed"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-path")
    p.add_argument("--sweep", action="store_true", help="BoolQ seed-42 LR sweep for each tangent variant")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.sweep and args.experiment != "tangent":
        p.error("--sweep applies only to tangent")
    try:
        jobs = list(commands(args))
    except ValueError as error:
        p.error(str(error))
    for command in jobs:
        print(shlex.join(command), flush=True)
        if args.execute:
            execute(command, args.output.resolve())


if __name__ == "__main__":
    main()
