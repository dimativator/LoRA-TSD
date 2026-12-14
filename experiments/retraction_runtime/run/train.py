import os
import json
import time
import torch
try:
    import wandb
except ImportError:
    wandb = None
from tqdm import tqdm
import matplotlib.pyplot as plt

from .checkpointing import load_training_checkpoint, save_training_checkpoint


def _write_local_metric(config, record):
    path = config.get("metrics_jsonl")
    if path:
        with open(path, "a") as stream:
            stream.write(json.dumps(record) + "\n")


def _flatten_optimizer_params(optimizer):
    params = []
    for group in optimizer.param_groups:
        params.extend([p for p in group.get("params", []) if p is not None])
    return params


def _capture_adamw_lora_probe(optimizer):
    """Capture the first adjacent LoRA A/B pair from the split AdamW groups."""
    groups = optimizer.param_groups
    for idx in range(len(groups) - 1):
        group_a, group_b = groups[idx], groups[idx + 1]
        if group_a.get("lora_factor") != "A" or group_b.get("lora_factor") != "B":
            continue
        params_a = group_a.get("params", [])
        params_b = group_b.get("params", [])
        if len(params_a) == 1 and len(params_b) == 1:
            A, B = params_a[0], params_b[0]
            return A, B, A.detach().clone(), B.detach().clone()
    return None


@torch.no_grad()
def _low_rank_product_fro_norm_tensor(B, A):
    """Compute ||B A||_F from small Gram matrices without materializing B A."""
    gram_b = B.T.float() @ B.float()
    gram_a = A.float() @ A.T.float()
    squared = torch.sum(gram_b * gram_a.T)
    return torch.sqrt(torch.clamp(squared, min=0.0))


@torch.no_grad()
def _low_rank_product_fro_norm(B, A):
    return _low_rank_product_fro_norm_tensor(B, A).item()


@torch.no_grad()
def _project_adamw_lora_effective_norm(optimizer, cap, lora_scale):
    """Project every split AdamW LoRA pair to ``scale * ||BA||_F <= cap``.

    Scaling B preserves the represented low-rank direction and leaves A's
    learned subspace unchanged. Optimizer moments remain untouched, matching a
    standard projected-optimizer update: AdamW proposes a step and parameters
    are projected back onto the feasible set afterwards.
    """
    cap = float(cap or 0.0)
    lora_scale = abs(float(lora_scale))
    if cap <= 0.0 or lora_scale == 0.0:
        return {}

    projected = None
    max_before = None
    max_after = None
    groups = optimizer.param_groups
    for idx in range(len(groups) - 1):
        group_a, group_b = groups[idx], groups[idx + 1]
        if group_a.get("lora_factor") != "A" or group_b.get("lora_factor") != "B":
            continue
        params_a = group_a.get("params", [])
        params_b = group_b.get("params", [])
        if len(params_a) != 1 or len(params_b) != 1:
            continue

        A, B = params_a[0], params_b[0]
        effective_norm = _low_rank_product_fro_norm_tensor(B, A) * lora_scale
        shrink = torch.clamp(
            effective_norm.new_tensor(cap) / torch.clamp(effective_norm, min=1e-30),
            max=1.0,
        )
        B.mul_(shrink.to(dtype=B.dtype))

        projected_here = (shrink < 1.0).to(dtype=torch.int64)
        effective_after = effective_norm * shrink
        if projected is None:
            projected = projected_here
            max_before = effective_norm
            max_after = effective_after
        else:
            projected = projected + projected_here
            max_before = torch.maximum(max_before, effective_norm)
            max_after = torch.maximum(max_after, effective_after)

    if projected is None:
        return {}
    return {
        "train/lora_norm_cap_projected_layers": int(projected.item()),
        "train/lora_norm_cap_max_before": max_before.item(),
        "train/lora_norm_cap_max_after": max_after.item(),
    }


@torch.no_grad()
def _adamw_lora_probe_metrics(probe):
    if probe is None:
        return {}
    A, B, A_before, B_before = probe
    A_after, B_after = A.detach(), B.detach()
    # B_after A_after - B_before A_before = [B_after, -B_before]
    #                                             @ [A_after; A_before].
    product_left = torch.cat((B_after, -B_before), dim=1)
    product_right = torch.cat((A_after, A_before), dim=0)
    delta_w_norm = _low_rank_product_fro_norm(product_left, product_right)
    w_norm = _low_rank_product_fro_norm(B_after, A_after)
    return {
        "train/probe0_A_norm": A_after.float().norm().item(),
        "train/probe0_B_norm": B_after.float().norm().item(),
        "train/probe0_dA_norm": (A_after - A_before).float().norm().item(),
        "train/probe0_dB_norm": (B_after - B_before).float().norm().item(),
        "train/probe0_lora_W_norm": w_norm,
        "train/probe0_dW_norm": delta_w_norm,
        "train/probe0_relative_dW": delta_w_norm / max(w_norm, 1e-12),
    }


@torch.no_grad()
def _min_sigma_r(optimizer):
    """Assumption (A3): sigma_r(A_k), sigma_r(B_k) >= delta > 0 along the trajectory.

    Returns (min_A, min_B): the smallest sigma_r over all LoRA layers, for each factor
    separately. A: (r, n) and B: (m, r) both have exactly r singular values, so sigma_r
    is the last one.

    Uses an exact SVD rather than eigh on the Gram matrix: forming A A^T squares the
    condition number, which destroys precision in sigma_r exactly when sigma_r is
    small — the regime this metric exists to detect. In float64 rather than the
    params' float32 for the same reason: fp32 resolves sigma_r only down to about
    1e-7 * sigma_1, so a collapsing sigma_r would flatten onto that floor and fake a
    positive delta. The factors are (r, n)/(m, r) with r=16, so this stays cheap.

    Returns None if no group looks like a LoRA (A, B) pair (e.g. full fine-tuning).
    """
    sig_A, sig_B = [], []
    for group in optimizer.param_groups:
        params = [p for p in group.get("params", []) if p is not None]
        if len(params) != 2:
            continue
        A, B = params
        # A: (r, n), B: (m, r) share the rank dimension
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
            continue
        sig_A.append(torch.linalg.svdvals(A.detach().double())[-1])
        sig_B.append(torch.linalg.svdvals(B.detach().double())[-1])

    if not sig_A:
        return None

    return torch.stack(sig_A).min().item(), torch.stack(sig_B).min().item()


def _run_periodic_math_eval(config, model, tokenizer, global_step):
    """Evaluate configured math benchmarks during MetaMathQA training."""
    from data_pipelines.math_reasoning_eval import make_eval_fn

    checkpointing_enabled = config.get("grad_checkpointing", False)
    previous_use_cache = model.config.use_cache

    if checkpointing_enabled:
        model.gradient_checkpointing_disable()
        model.config.use_cache = True

    try:
        print(f"Periodic evaluation at step {global_step}...")
        results = {}
        for dataset_name in config["eval_datasets"]:
            eval_fn = make_eval_fn(dataset_name)
            accuracy = eval_fn(
                model,
                tokenizer,
                config["eval_batch_size"],
                mode=config["eval_mode"],
                num_samples=config["eval_num_samples"],
                max_samples=(config["eval_max_samples"] or None),
            )
            results[dataset_name] = accuracy

            if config["log_wandb"]:
                wandb.log({f"eval/{dataset_name}": accuracy}, step=global_step)

        print(f"-------------- Eval step {global_step} --------------")
        for dataset_name, accuracy in results.items():
            print(f"{dataset_name}: {accuracy:.4f}")
    finally:
        if checkpointing_enabled:
            model.config.use_cache = previous_use_cache
            model.gradient_checkpointing_enable()
        model.train()


def train(
    config,
    model,
    optimizer,
    dataloader,
    tokenizer=None,
    compute_test_metric=None,
    optimizer_lr_scheduler=None,
):
    if config.get("metrics_jsonl"):
        os.makedirs(os.path.dirname(os.path.abspath(config["metrics_jsonl"])), exist_ok=True)
    metrics_started = time.monotonic()
    model.train()
    losses = []
    logged_grads = []
    resume_state = load_training_checkpoint(
        config,
        model,
        optimizer,
        optimizer_lr_scheduler,
    )
    global_step = int(resume_state["global_step"]) if resume_state else 0
    resume_epoch = int(resume_state["epoch"]) if resume_state else 0
    resume_batch_index = int(resume_state["next_batch_index"]) if resume_state else 0
    resume_epoch_generator_state = (
        resume_state.get("epoch_generator_state") if resume_state else None
    )

    # (A3) probe: min over layers of sigma_r(A), sigma_r(B) -> CSV, one row per sample.
    sigma_r_every = config.get("log_sigma_r_every", 0) or 0
    sigma_r_path = None
    if sigma_r_every > 0:
        sigma_r_dir = os.path.expanduser(config.get("sigma_r_log_dir", "~/LORA_LOGS"))
        os.makedirs(sigma_r_dir, exist_ok=True)
        sigma_r_path = os.path.join(sigma_r_dir, f"sigma_r_{config['run_name']}.csv")
        append_sigma_log = resume_state is not None and os.path.isfile(sigma_r_path)
        with open(sigma_r_path, "a" if append_sigma_log else "w") as fh:
            if not append_sigma_log:
                fh.write("step,min_sigma_r_A,min_sigma_r_B\n")
        print(f"[sigma_r] logging every {sigma_r_every} steps to {sigma_r_path}")

    ball_dual_ratio_path = None

    if config.get("eval_at_start", False) and global_step == 0:
        if compute_test_metric is not None:
            score = compute_test_metric(
                model,
                tokenizer,
                max(config["train_batch_size"] // 4, 1),
            )
            if config["log_wandb"]:
                wandb.log({"validation_score": score}, step=global_step)
            else:
                print("validation_score", score, "step:", global_step)
            model.train()
        elif config.get("eval_datasets"):
            _run_periodic_math_eval(config, model, tokenizer, global_step)

    pbar = tqdm(
        total=config["steps"],
        initial=global_step,
        desc="Training",
        leave=True,
    )

    epoch = resume_epoch
    first_epoch = True
    micro_batches_since_update = 0
    while global_step < config["steps"]:
        dataloader_generator = getattr(dataloader, "generator", None)
        if (first_epoch
                and resume_epoch_generator_state is not None
                and dataloader_generator is not None):
            dataloader_generator.set_state(resume_epoch_generator_state)

        epoch_generator_state = (
            dataloader_generator.get_state()
            if dataloader_generator is not None
            else None
        )
        data_iterator = iter(dataloader)
        start_batch_index = resume_batch_index if first_epoch else 0
        for _ in range(start_batch_index):
            try:
                next(data_iterator)
            except StopIteration:
                break

        for step_in_epoch, batch in enumerate(
            data_iterator,
            start=start_batch_index,
        ):
            if global_step >= config["steps"]:
                break

            batch = {k: v.to("cuda") for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss
            loss = loss / config["grad_accum_steps"]
            loss.backward()
            micro_batches_since_update += 1

            if micro_batches_since_update == config["grad_accum_steps"]:
                grad_norm = None
                if config.get("grad_clip_norm", None) and config["grad_clip_norm"] > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        _flatten_optimizer_params(optimizer),
                        config["grad_clip_norm"],
                    )
                used_lrs = [group.get("lr") for group in optimizer.param_groups]
                adamw_lora_probe = _capture_adamw_lora_probe(optimizer)
                optimizer.step()
                lora_norm_cap_metrics = _project_adamw_lora_effective_norm(
                    optimizer,
                    config.get("lora_effective_norm_cap", 0.0),
                    config["lora_alpha"] / config["lora_r"],
                )
                adamw_lora_metrics = _adamw_lora_probe_metrics(adamw_lora_probe)
                if optimizer_lr_scheduler is not None:
                    optimizer_lr_scheduler.step()

                optimizer.zero_grad()
                micro_batches_since_update = 0
                global_step += 1
                pbar.update(1)

                loss_value = loss.item() * config["grad_accum_steps"]
                losses.append(loss_value)

                # --------------------------- logging ---------------------------

                if (config["eval_every"] is not None
                        and compute_test_metric is not None
                        and global_step % config["eval_every"] == 0
                        and global_step < config["steps"]):
                    score = compute_test_metric(model, tokenizer, max(config["train_batch_size"] // 4, 1))
                    _write_local_metric(config, {"step": global_step, "validation_score": float(score)})
                    if config["log_wandb"]:
                        wandb.log({"validation_score": score}, step=global_step)
                    else:
                        print("validation_score", score, "step:", global_step)
                    model.train()

                if (config["eval_every"] is not None
                        and compute_test_metric is None
                        and config.get("eval_datasets")
                        and global_step % config["eval_every"] == 0
                        and global_step < config["steps"]):
                    _run_periodic_math_eval(config, model, tokenizer, global_step)

                checkpoint_every = int(config.get("checkpoint_every", 0) or 0)
                if checkpoint_every > 0 and global_step % checkpoint_every == 0:
                    save_training_checkpoint(
                        config,
                        model,
                        optimizer,
                        optimizer_lr_scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        next_batch_index=step_in_epoch + 1,
                        epoch_generator_state=epoch_generator_state,
                    )


                log_dict = {
                    "train/loss": loss_value,
                }
                if hasattr(optimizer, "last_retraction_fallbacks"):
                    log_dict["train/retraction_fallback_layers"] = optimizer.last_retraction_fallbacks
                _write_local_metric(config, {
                    "step": global_step, **log_dict,
                    "elapsed_seconds": time.monotonic() - metrics_started,
                    "lr_A": float(optimizer.param_groups[0].get("lr_A", optimizer.param_groups[0].get("lr", 0))),
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                })
                if grad_norm is not None:
                    log_dict["train/grad_norm_before_clip"] = float(grad_norm)
                log_dict.update(adamw_lora_metrics)
                log_dict.update(lora_norm_cap_metrics)
                if optimizer_lr_scheduler is not None and used_lrs:
                    factor_lrs = {
                        group.get("lora_factor"): lr
                        for group, lr in zip(optimizer.param_groups, used_lrs)
                    }
                    log_dict["train/lr_A"] = factor_lrs.get("A", used_lrs[0])
                    log_dict["train/lr_B"] = factor_lrs.get("B", used_lrs[-1])

                if sigma_r_every > 0 and (global_step - 1) % sigma_r_every == 0:
                    mins = _min_sigma_r(optimizer)
                    if mins is not None:
                        min_A, min_B = mins
                        with open(sigma_r_path, "a") as fh:
                            fh.write(f"{global_step},{min_A:.12e},{min_B:.12e}\n")
                        print(f"sigma_r step {global_step}: "
                              f"min_A={min_A:.6e}  min_B={min_B:.6e}")

                if hasattr(optimizer, "last_logs") and optimizer.last_logs is not None:
                    layer_indices = [0, 15, 30, 45, 60, 75]
                    dual_ratios = [
                        (idx, float(group_log["ball_dual_ratio"]))
                        for idx, group_log in enumerate(optimizer.last_logs)
                        if group_log.get("ball_dual_ratio") is not None
                    ]
                    if dual_ratios:
                        if ball_dual_ratio_path is None:
                            ball_dual_ratio_dir = os.path.expanduser("~/LORA_LOGS")
                            os.makedirs(ball_dual_ratio_dir, exist_ok=True)
                            ball_dual_ratio_path = os.path.join(
                                ball_dual_ratio_dir,
                                f"ball_dual_ratio_{config['run_name']}.csv",
                            )
                            append_ball_log = (
                                resume_state is not None
                                and os.path.isfile(ball_dual_ratio_path)
                            )
                            with open(
                                ball_dual_ratio_path,
                                "a" if append_ball_log else "w",
                            ) as fh:
                                if not append_ball_log:
                                    fh.write("step,group_idx,dual_ratio\n")
                            print(f"[spectral_ball] logging dual ratio every 50 steps "
                                  f"to {ball_dual_ratio_path}")

                        with open(ball_dual_ratio_path, "a") as fh:
                            for idx, ratio in dual_ratios:
                                fh.write(f"{global_step},{idx},{ratio:.12e}\n")

                        ratio_values = [ratio for _, ratio in dual_ratios]
                        log_dict.update(
                            {
                                "spectral_ball/dual_ratio_mean": (
                                    sum(ratio_values) / len(ratio_values)
                                ),
                                "spectral_ball/dual_ratio_min": min(ratio_values),
                                "spectral_ball/dual_ratio_max": max(ratio_values),
                            }
                        )
                        print(
                            f"spectral_ball dual ratio step {global_step}: "
                            f"mean={log_dict['spectral_ball/dual_ratio_mean']:.6e}  "
                            f"min={log_dict['spectral_ball/dual_ratio_min']:.6e}  "
                            f"max={log_dict['spectral_ball/dual_ratio_max']:.6e}"
                        )

                    for idx in layer_indices:
                        if idx >= len(optimizer.last_logs):
                            continue

                        g = optimizer.last_logs[idx]
                        prefix = f"lora{idx}"

                        log_dict.update(
                            {
                                f"{prefix}/A_F_norm": g.get("A_F_norm", None),
                                f"{prefix}/B_F_norm": g.get("B_F_norm", None),
                                f"{prefix}/G_A_F_norm": g.get("G_A_F_norm", None),
                                f"{prefix}/G_B_F_norm": g.get("G_B_F_norm", None),
                                f"{prefix}/dA_F_norm": g.get("dA_F_norm", None),
                                f"{prefix}/dB_F_norm": g.get("dB_F_norm", None),
                                f"{prefix}/lr_A": g.get("lr_A", None),
                                f"{prefix}/lr_B": g.get("lr_B", None),
                                f"{prefix}/rho": g.get("rho", None),
                                f"{prefix}/f_start": g.get("f_start", None),
                                f"{prefix}/f_end": g.get("f_end", None),
                            }
                        )

                        # spectral-ball specific diagnostics (None for other opts)
                        if g.get("ball_flatness", None) is not None:
                            log_dict[f"{prefix}/ball_flatness_sv1_over_svr"] = g.get("ball_flatness")
                        if g.get("ball_cos_grad", None) is not None:
                            log_dict[f"{prefix}/ball_cos_grad"] = g.get("ball_cos_grad")
                        if g.get("ball_dual_ratio", None) is not None:
                            log_dict[f"{prefix}/ball_dual_ratio"] = g.get("ball_dual_ratio")
                        if g.get("dW_F_norm", None) is not None:
                            log_dict[f"{prefix}/dW_F_norm"] = g.get("dW_F_norm")

                        s_spec = g.get("singular_values_spec_upd", None)
                        s_sgd = g.get("singular_values_sgd_upd", None)
                        s_muon = g.get("singular_values_muon_upd", None)

                        if s_spec is not None and s_sgd is not None and s_muon is not None:
                            for k in range(1, min(len(s_spec), len(s_sgd))):
                                log_dict[f"{prefix}/sv_ratio_{k}_over_0/spec"] = float(s_spec[k]) / float(s_spec[0])
                                log_dict[f"{prefix}/sv_ratio_{k}_over_0/sgd"]  = float(s_sgd[k])  / float(s_sgd[0])
                                log_dict[f"{prefix}/sv_ratio_{k}_over_0/muon"]  = float(s_muon[k])  / float(s_muon[0])

                        if g.get("f_losses", None) is not None:
                            fig, ax = plt.subplots()
                            ax.plot(g["f_losses"])
                            ax.set_xlabel("inner_step")
                            ax.set_ylabel("f")
                            ax.set_title(f"f_losses, step {global_step}, group {idx}")
                            ax.grid(True)

                            log_dict[f"{prefix}/f_losses_plot"] = wandb.Image(fig)
                            plt.close(fig)

                    ns_gap_fro_sum = None
                    if "ns_gap_fro" in g and g["ns_gap_fro"] is not None:
                        ns_gap_fro_sum = 0
                        for g in optimizer.last_logs:
                            if "ns_gap_fro" in g:
                                ns_gap_fro_sum += g["ns_gap_fro"]

                if config["log_wandb"]:
                    wandb.log(log_dict, step=global_step)
                    if hasattr(optimizer, "last_logs") and optimizer.last_logs is not None and ns_gap_fro_sum:
                        wandb.log({"ns_gap_fro_sum": ns_gap_fro_sum}, step=global_step)
                else:
                    print(f"loss: {loss_value:.4f}, step: {global_step}")

                if config["log_grads"] and hasattr(optimizer, "last_logs") and optimizer.last_logs is not None:
                    if global_step % config.get("log_grads_every", 100) == 0:
                        n_groups = len(optimizer.last_logs)
                        mod_names = config.get("lora_target_modules", [])
                        n_mods = max(len(mod_names), 1)
                        mid_start = (n_groups // 2 // n_mods) * n_mods
                        for offset, mod_name in enumerate(mod_names):
                            gi = mid_start + offset
                            if gi >= n_groups:
                                break
                            g_mid = optimizer.last_logs[gi]
                            g_raw_A = g_mid.get("G_A")
                            g_raw_B = g_mid.get("G_B")
                            if g_raw_A is None or g_raw_B is None:
                                break
                            logged_grads.append({
                                "step": global_step,
                                "group_idx": gi,
                                "module": mod_name,
                                "G_A": g_raw_A,
                                "G_B": g_raw_B,
                                "A": g_mid.get("A"),
                                "B": g_mid.get("B"),
                            })
                            if config["log_wandb"]:
                                wandb.log({
                                    f"grads/{mod_name}/G_A_hist": wandb.Histogram(g_raw_A.float().numpy()),
                                    f"grads/{mod_name}/G_B_hist": wandb.Histogram(g_raw_B.float().numpy()),
                                    f"grads/{mod_name}/G_A_norm": g_raw_A.norm().item(),
                                    f"grads/{mod_name}/G_B_norm": g_raw_B.norm().item(),
                                }, step=global_step)

                # ---------------------------         ---------------------------

                pbar.set_postfix({"loss": f"{loss_value:.4f}", "step": global_step})

        if config["log_grads"]:
            torch.save(logged_grads, os.path.expanduser("~/LORA_LOGS/grads.pt"))

        epoch += 1
        first_epoch = False
        resume_batch_index = 0

    pbar.close()
    return losses
