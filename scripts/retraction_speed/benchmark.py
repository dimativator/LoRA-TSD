"""Standalone timing of a single retraction on randomly generated matrices.

Compares:
  * SpectralBall retraction  — exact factorization of ΔW into (dA, dB) via r×r
    inverses (spectral_ball.py:354-355, 402-406). No SVD.
  * Riemannion retraction    — truncated SVD of rank 2r (riemannian_lora.py
    FixedRank.retraction): embed to rank 2r -> 2 QRs -> SVD(2r,2r) -> truncate.

For a weight W of shape (m, n) with LoRA rank r, both retractions map a tangent
update at W = B A to updated low-rank factors. Only the retraction is timed;
inputs are random. CUDA uses the median of at least 100 event timings after warmup.
The original microbenchmark uses independently sampled factored inputs for each method.
"""

import argparse
import json
import sys
from pathlib import Path
import os
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/runtime"))
import time

import torch

from optimizers.riemannian_lora import FixedRank

torch.manual_seed(0)

DEVICE = os.environ.get("BENCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32
R = 16                 # LoRA rank (as in the sweeps)
LR = 1e-3
WARMUP = 50
REPS = 20

# (m, n) = (out_features, in_features); r fixed. Real Llama-3.1-8B shapes flagged.
SIZES = [
    (512, 512, ""),
    (1024, 1024, ""),
    (2048, 2048, ""),
    (4096, 4096, "Llama-8B q_proj"),
    (1024, 4096, "Llama-8B k/v_proj"),
    (14336, 4096, "Llama-8B gate/up_proj"),
    (8192, 8192, ""),
    (16384, 16384, ""),
]


def spd_inv(M: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    r = M.shape[0]
    ridge = eps * M.diagonal().mean().clamp_min(1e-12)
    return torch.linalg.inv(M + ridge * torch.eye(r, device=M.device, dtype=M.dtype))


@torch.no_grad()
def spectral_ball_retraction(A, B, L, R_fac, lr):
    """Factorize ΔW = -lr·L@R_fac (in the tangent space at W=B A) into (dA, dB)."""
    BtB_i = spd_inv(B.t() @ B)
    AAt_i = spd_inv(A @ A.t())
    RA_t = R_fac @ A.t()
    dB = -lr * (L @ RA_t) @ AAt_i
    BtL = B.t() @ L
    BtdB = B.t() @ dB
    dA = BtB_i @ (-lr * (BtL @ R_fac) - BtdB @ A)
    return dA, dB


def make_spectral_inputs(m, n, r):
    A = torch.randn(r, n, device=DEVICE, dtype=DTYPE)        # (r, n)
    B = torch.randn(m, r, device=DEVICE, dtype=DTYPE)        # (m, r)
    L = torch.randn(m, 2 * r, device=DEVICE, dtype=DTYPE)    # tangent step, factored
    R_fac = torch.randn(2 * r, n, device=DEVICE, dtype=DTYPE)
    return A, B, L, R_fac


def make_riemannion_inputs(m, n, r):
    manifold = FixedRank(r=r)
    A_eff = torch.linalg.qr(torch.randn(m, r, device=DEVICE, dtype=DTYPE)).Q  # Stiefel (m,r)
    B_eff = torch.randn(r, n, device=DEVICE, dtype=DTYPE)                     # (r, n)
    dot_A = torch.randn(m, r, device=DEVICE, dtype=DTYPE)
    dot_B = torch.randn(r, n, device=DEVICE, dtype=DTYPE)
    point = [A_eff, B_eff]
    tangent = [-LR * dot_A, B_eff - LR * dot_B]
    return manifold, point, tangent


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def time_call(fn, reps=REPS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    _sync()
    if DEVICE == "cuda":
        # device-side timing via CUDA events. On a shared GPU, preemption makes
        # outliers strictly one-sided (slower), so the median is the robust
        # estimate of the true kernel time; reps bumped to expose it.
        reps = max(reps, 100)
        ts = []
        for _ in range(reps):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            ts.append(start.elapsed_time(end))  # already ms
        t = torch.tensor(ts)
        return t.median().item(), t.std().item()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    t = torch.tensor(ts)
    return t.mean().item() * 1e3, t.std().item() * 1e3  # ms



def main():
    global DEVICE, R, LR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=DEVICE)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rank < 1 or args.reps < 2 or args.warmup < 0:
        parser.error("Require positive rank, reps >= 2 and nonnegative warmup")
    DEVICE, R = args.device, args.rank
    if args.output.exists():
        raise FileExistsError(args.output)
    sizes = [x for x in SIZES if x[2]]
    rows = []
    for m, n, layer in sizes:
        if 2 * R > min(m, n):
            parser.error("2 * rank must fit both matrix dimensions")
        A, B, L, R_fac = make_spectral_inputs(m, n, R)
        factor_ms, factor_sd = time_call(lambda: spectral_ball_retraction(A, B, L, R_fac, LR), args.reps, args.warmup)
        manifold, point, tangent = make_riemannion_inputs(m, n, R)
        svd_ms, svd_sd = time_call(lambda: manifold.retraction(point, tangent), args.reps, args.warmup)
        rows.append(dict(m=m, n=n, layer=layer, factor_ms=factor_ms, svd_ms=svd_ms,
                         factor_sd_ms=factor_sd, svd_sd_ms=svd_sd, speedup=svd_ms/factor_ms))
    result = dict(device=DEVICE, gpu=torch.cuda.get_device_name() if DEVICE=="cuda" else None,
                  torch=torch.__version__, rank=R, dtype="float32", seed=0, warmup=args.warmup,
                  reps=max(args.reps,100) if DEVICE=="cuda" else args.reps,
                  statistic="median" if DEVICE=="cuda" else "mean", rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
