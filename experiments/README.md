# Additional paper experiments

These recipes cover the supplementary experiments: full training-step time,
retraction time, WebNLG/ViGGO generation, tangent-space ablation, and retraction
ablation. Run commands from the repository root with one visible NVIDIA GPU.
The launch script runs cases sequentially, each in a fresh process.

## Environment

Use Python 3.11 in a separate environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-experiments.txt
```

Install the torch wheel appropriate for the host's CUDA version. Authenticate
with Hugging Face and set `HF_TOKEN` for access to the gated Llama models.
`HF_HOME` controls the model cache. Full GPU experiments were not rerun when
packaging this release.

Each command below prints its complete job list. Add `--execute` to run it.
Existing output directories containing logs are rejected. Use a new directory
for each campaign. No model checkpoints are saved. The tangent ablation saves
small shared initial-adapter tensors to pair initialization across methods.

## WebNLG and ViGGO

```bash
python scripts/paper_experiments.py generation --output results/generation --execute
python scripts/report_paper_experiments.py generation results/generation results/generation.csv
```

The paper recipe runs AdamW, LoRA-Rite, Riemannion, LoRA-Muon, and LoRA-TSD on
both datasets. It uses Llama-3.2-1B-Instruct, rank 16, seed 42, 3,000 updates,
microbatch 4 and accumulation 8. The per-method learning rates and optimizer
settings are in `scripts/generation/optimizer_presets.py`. LoRA-TSD uses five
inner steps in this experiment.

The loader downloads pinned WebNLG 2017 English and ViGGO splits and checks
file hashes. Training supervises assistant tokens only. Evaluation groups
references by input, uses greedy decoding, and records sacreBLEU BLEU and
chrF++ (`word_order=2`), their signatures, and token-weighted validation loss.
Validation runs every 250 updates. The final in-memory model is evaluated on
test after update 3,000. The test split is not used for model selection.

Each run writes `config.json`, `data-manifest.json`, `history.jsonl`, and
predictions. Training and validation loss can be read from `train/loss` and
`val/loss` in the history. `results/generation_1b.csv` contains the archived
measurements for the five methods reported in the paper.

## Tangent-space ablation

```bash
python scripts/paper_experiments.py tangent --output results/tangent --execute
python scripts/report_paper_experiments.py tangent results/tangent results/tangent.csv
```

This runs BoolQ with seeds 42, 0, and 1 for the Frobenius direction, one-step
tangent matrix sign, factorwise spectral direction, and coupled LoRA-TSD
updates with three and five inner steps. All use the same factor-induced
retraction, paired initial adapters, rank 16 and 3,000 updates. Microbatch is 8
with accumulation 4. `scripts/tangent_ablation/optimizer.py` defines each
direction and records singular values and stable rank in `spectra.jsonl`.

The default recipe uses the selected learning rates from the completed runs:
0.01 for Frobenius, 0.005 for one-step and factorwise updates, 0.005 for coupled
three-step updates, and 0.003 for coupled five-step updates. To repeat selection:

```bash
python scripts/paper_experiments.py tangent --sweep --output results/tangent-sweep --execute
```

The sweep tries {0.001, 0.003, 0.005, 0.01} separately for every variant on BoolQ
with seed 42. Select the LR with the highest validation accuracy over scheduled
post-update evaluations, breaking ties in favor of the smaller LR. Run the
selected LR with seeds 0 and 1 and reuse its seed-42 sweep result. Keep selected
runs separate from the sweep when aggregating. The individual trainer accepts
`--lr`, `--seed`, `--variant`, and `--coupled-tau` for this purpose.

## Retraction ablation

```bash
python scripts/paper_experiments.py retraction --output results/retractions --execute
python scripts/report_paper_experiments.py retraction results/retractions results/retractions.csv
```

The 48 configurations in `retraction_ablation.json` cover BoolQ and OBQA,
seeds 42/0/1, LoRA-TSD with three inner steps and Riemannion, and factor-induced,
truncated-SVD, orthographic, and KSL retractions. They preserve the original
rank-16, 3,000-update settings, including projected momentum for LoRA-TSD and the
left-orthogonal factor gauge. This is a separate controlled protocol from the
tangent-space ablation. The LR is 0.005 for LoRA-TSD and 0.00003 for Riemannion.
Validation is measured every 300 updates. Reports use the best validation
accuracy per seed and sample standard deviation across seeds.

The original campaign reused six existing Riemannion SVD results. Those cases
are included in the standalone launch grid. The historical internal optimizer
name `spectral_ball` denotes LoRA-TSD in this runtime.

## Full training-step time

Download the pinned Llama-3.1-8B snapshot listed in
`scripts/step_speed/model-spec.json`. For example:

```bash
python -c 'import json; from huggingface_hub import snapshot_download; s=json.load(open("scripts/step_speed/model-spec.json")); print(snapshot_download(s["model"], revision=s["revision"], allow_patterns=[f["path"] for f in s["files"]]))'
python scripts/paper_experiments.py step-speed --model-path /path/to/snapshot --output results/step-speed --execute
python scripts/report_paper_experiments.py speed results/step-speed results/step-speed.csv
python scripts/report_paper_experiments.py plot-speed results/step-speed.csv results/step-speed.pdf
```

The grid uses ranks 4/8/16/32, effective batches 8/16/32/64/128, and sequence
length 512. Microbatch is fixed at 8, with gradient accumulation, BF16 base
weights and FP32 q/k/v adapters. Gradient checkpointing is disabled. After ten
warmup updates, three synchronized windows of ten updates are averaged.
Timing includes host-to-device transfer, forward/backward, clipping, optimizer
update and gradient zeroing. The five-step optimizer-only measurement is a
separate diagnostic. The synthetic token workload measures update cost rather
than dataset quality.

The paper measurements used an NVIDIA H100 80 GB. Overhead is
`100 * (T_LoRA-TSD / T_baseline - 1)`. To plot the archived measurements:

```bash
python scripts/report_paper_experiments.py plot-speed experiments/results/step_speed_8b.csv results/archived-step-speed.pdf
```

## Isolated retraction time

```bash
python scripts/retraction_speed/benchmark.py --device cuda --output results/retraction-time.json
```

This is the original kernel microbenchmark for the three Llama-3.1-8B matrix
shapes in the paper. It uses rank 16, FP32, 50 warmup calls, and at least 100
CUDA-event measurements, reporting the median. Factor-induced factor
increments are compared with the QR/truncated-SVD routine. Each method receives
independently sampled random inputs. This measures the recorded computational
workloads, not the numerical agreement of two maps on an identical tangent.
The published rounded measurements on an H200 are in
`results/retraction_speed_8b.csv`. CPU timing uses a mean and should not be
compared with the GPU table.

## Provenance

`runtime/` preserves the implementation used by the generation, tangent and
step-time campaigns from October 2026. `retraction_runtime/` preserves the
separate retraction-ablation implementation and its data/initialization path.
They are isolated from the main `src/` training code because the experiment
protocols differ. Packaging changes add portable paths, launchers, storage
checks and reports. Unused retraction-runtime optimizers and datasets were
removed. `source_manifest.json` records hashes of the recovered source files.

The CSV files in `results/` are archived measurements, not new runs from this
release. The retraction-time CSV is transcribed from the paper's rounded table.


The guard requires more than 5 GB of free disk space on output, home, temporary
and Hugging Face cache filesystems. Add any additional cache or shared mounts
with `EXPERIMENT_STORAGE_PATHS` (colon-separated on Linux). Cloud launchers must
also check their bootstrap-log mount before submission. These scripts do not
submit cluster jobs or manage shared-server allocations.
