"""Run the archived BoolQ/OBQA retraction protocol with portable storage checks."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/generation"))
sys.path.insert(0, str(ROOT / "experiments/retraction_runtime"))
from disk_guard import DiskGuard
from args_parser import parse_config
import main as runtime
import importlib


def main():
    config = parse_config(sys.argv[1:])
    if config["dataset"] not in {"boolq", "obqa"}:
        raise ValueError("This recipe supports BoolQ and OBQA")
    if config.get("checkpoint_every", 0) or config.get("save_to"):
        raise ValueError("The paper retraction recipe does not save model checkpoints")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "history.jsonl").exists() or (output / "config.json").exists():
        raise FileExistsError(output)
    guard = DiskGuard(output, config["run_name"], output / "disk.jsonl")
    guard(pending_write_bytes=3_000_000_000, reason="before_model_load")
    # Guard the original update loop without changing its numerical operations.
    training = importlib.import_module("run.train")
    original_tqdm = training.tqdm
    class GuardedProgress(original_tqdm):
        def update(self, n=1):
            guard(reason="training_update")
            return super().update(n)
    training.tqdm = GuardedProgress
    import json
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    runtime.main(config)


if __name__ == "__main__":
    main()
