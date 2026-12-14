"""Read only explicitly selected benchmark split files on cloud workers."""
import json
import os
from functools import lru_cache
from pathlib import Path
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset


@lru_cache(maxsize=16)
def load_benchmark_split(name: str, split: str):
    manifest = json.loads((Path(__file__).with_name('benchmark_data_manifest.json')).read_text())
    spec = manifest[name]
    root = os.environ.get('LORA_BENCHMARK_DATA_DIR')
    if root:
        if split not in spec['splits']:
            raise ValueError(f'Unselected benchmark split: {name}/{split}')
        files = [str(Path(root) / name / f['filename']) for f in spec['splits'][split]]
        # Keep Arrow conversion in RAM rather than duplicating parquet on disk.
        return Dataset(pq.read_table(files))
    from huggingface_hub import hf_hub_download
    files = [hf_hub_download(spec["repo"], f["filename"], repo_type="dataset",
                             revision=spec["revision"]) for f in spec["splits"][split]]
    return Dataset(pq.read_table(files))
