"""Pinned benchmark model and pre-load RAM/VRAM checks (Linux CUDA)."""
import json
from pathlib import Path
import time
SPEC = json.loads(Path(__file__).with_name("model-spec.json").read_text())

def memory_before_load() -> dict:
    import torch

    available = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
    for limit_path, used_path in [
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ]:
        if Path(limit_path).exists():
            value = Path(limit_path).read_text().strip()
            if value != "max":
                remaining = int(value) - int(Path(used_path).read_text())
                available = remaining if available is None else min(available, remaining)
    free, total = torch.cuda.mem_get_info()
    result = {"timestamp": time.time(), "weight_bytes": SPEC["weight_bytes"],
              "host_available_bytes": available, "gpu_free_bytes": free, "gpu_total_bytes": total,
              "host_required_before_load": SPEC["weight_bytes"] + 4_000_000_000,
              "gpu_required_for_weights_and_workspace": SPEC["weight_bytes"] + 2_000_000_000}
    print("SPEED_MEMORY_BEFORE_LOAD " + json.dumps(result), flush=True)
    if available is None or available < result["host_required_before_load"]:
        raise MemoryError("Insufficient host RAM to load the 8B model")
    if free < result["gpu_required_for_weights_and_workspace"]:
        raise MemoryError("Insufficient VRAM for the 8B weights and loading workspace")
    return result
