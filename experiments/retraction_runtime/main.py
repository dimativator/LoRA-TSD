import sys
import json
import time
try:
    import wandb
except ImportError:
    wandb = None
import torch
from datetime import date
from args_parser import parse_config
from peft import LoraConfig
from pathlib import Path

import run
import models
import optimizers
from data_pipelines import get_dataset_functions
from optimizers import schedulers
from determinism import set_seed


def save_torch_model(model, save_dir, filename) -> Path:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    file_path = save_path / filename
    torch.save(model.state_dict(), file_path)
    return file_path


def main(config):
    set_seed(config["seed"])

    _riemannian_opts = {"riemannian", "riemannian_adam", "riemannianadam",
                        "riemannian_sgd", "riemanniansgd", "riemannion",
                        "riemannionoriginal", "riemannion_original"}
    _full_finetune_opts = {"muon_full", "sgd_full", "muon_topk"}
    normalized_opt = config["optimizer"].strip().lower()

    print("Building model...\n")
    if normalized_opt in _full_finetune_opts:
        model, tokenizer = models.get_full_finetune_model(
            config["model"],
            config["lora_target_modules"],
        )
        param_groups = models.get_muon_full_param_groups(model, config["lora_target_modules"])
        print(f"Full fine-tuning ({normalized_opt}): {len(param_groups)} weight matrices unfrozen "
              f"({', '.join(sorted(set(config['lora_target_modules'])))})\n")
    else:
        lora_config = LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            target_modules=config["lora_target_modules"],
            lora_dropout=config["lora_dropout"],
            # PEFT treats None as "skip initialization", leaving both A and B
            # at nn.Linear defaults and changing the base model before training.
            # The intended default LoRA initialization is A=Kaiming, B=0.
            init_lora_weights=(
                True if config["lora_init"] is None else config["lora_init"]
            ),
            bias=config["lora_bias"],
            task_type="CAUSAL_LM",
        )
        model, tokenizer = models.get_lora_model(
            config["model"], lora_config, to_float32=True, add_lora=config["steps"] > 0
        )

        if normalized_opt in _riemannian_opts:
            print("Applying Riemannian LoRA parametrization...\n")
            model = models.apply_riemannian_lora(
                model,
                r=config["lora_r"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
            )
            param_groups = models.get_riemannian_param_groups(model)
        else:
            param_groups = models.get_lora_param_groups(model, config["add_W"])

    if config.get("grad_checkpointing", False):
        # use_cache must be off with checkpointing; also cast norm/embedding inputs
        # to require grad so checkpointed blocks receive a grad-tracking input.
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print("Gradient checkpointing enabled (use_cache=False).\n")

    print("Getting data...\n")
    get_train_dl, compute_test_metric = get_dataset_functions(config["dataset"])
    train_dataloader = get_train_dl(tokenizer, config)

    print("Creating scheduler...\n")
    scheduler_total_steps = config.get("scheduler_total_steps") or config["steps"]
    min_lr = config.get("min_lr", 1e-5)
    if config["lr_scheduler"] == "linear":
        lrA_sched = schedulers.make_linear_warmup_decay(base_lr=config["lr_A"], total_steps=scheduler_total_steps, warmup_frac=0.1, min_lr=min_lr)
        lrB_sched = schedulers.make_linear_warmup_decay(base_lr=config["lr_B"], total_steps=scheduler_total_steps, warmup_frac=0.1, min_lr=min_lr)
        config["lr_A_scheduler"] = lrA_sched
        config["lr_B_scheduler"] = lrB_sched

    resuming = run.checkpoint_exists(config)
    if resuming:
        print("Resumable checkpoint found; skipping RSVD initialization.\n")

    if (config.get("rsvd_init", False)
            and normalized_opt not in _full_finetune_opts
            and not resuming):
        if normalized_opt in _riemannian_opts:
            print("Running RSVD initialization...\n")
            models.rsvd_init(
                model,
                train_dataloader,
                q=config["rsvd_q"],
                device="cuda",
                scale=config["rsvd_scale"],
            )
        else:
            print("Running RSVD (LOI) initialization for standard LoRA...\n")
            models.rsvd_init_standard_lora(
                model,
                train_dataloader,
                q=config["rsvd_q"],
                device="cuda",
                scale=config["rsvd_scale"],
            )

    if normalized_opt in {"riemannionoriginal", "riemannion_original"}:
        # Preserve our existing initialization before enabling auxiliary gradients.
        for module in model.modules():
            if isinstance(module, models.RiemannianLoRALinear):
                module.tangent_forward = True

    # RSVD consumes model RNG (random probes/dropout) and advances the DataLoader
    # generator. Reset both so RSVD/no-RSVD ablations see the same training order
    # and dropout stream after initialization.
    set_seed(config["seed"])
    if getattr(train_dataloader, "generator", None) is not None:
        train_dataloader.generator.manual_seed(config["seed"])

    print("Creating optimizer...\n")
    optimizer = optimizers.OptimizersFabric.get_optimizer(param_groups, config)
    optimizer_lr_scheduler = None
    if normalized_opt in {"adamw", "riemannionoriginal", "riemannion_original"} and config["lr_scheduler"] == "linear":
        optimizer_lr_scheduler = schedulers.make_torch_linear_warmup_decay(
            optimizer,
            total_steps=scheduler_total_steps,
            warmup_frac=0.1,
            min_lr=min_lr,
        )

    print("Training...\n")
    start = time.time()
    losses = run.train(
        config,
        model,
        optimizer,
        train_dataloader,
        tokenizer=tokenizer,
        compute_test_metric=compute_test_metric,
        optimizer_lr_scheduler=optimizer_lr_scheduler,
    )
    end = time.time()

    if config["steps"] > 0:
        if config["log_wandb"]:
            wandb.log({"avg_time_per_step": (end - start) / config["steps"]})
            wandb.log({"total_train_time": end - start})
        else:
            print({"avg_time_per_step": (end - start) / config["steps"]})
            print({"total_train_time": end - start})

    if config.get("grad_checkpointing", False):
        # Re-enable the KV cache and disable checkpointing for generation, otherwise
        # eval sampling runs without a cache and is catastrophically slow.
        model.gradient_checkpointing_disable()
        model.config.use_cache = True

    if config.get("eval_datasets"):
        # Train/eval decoupled: evaluate on each requested benchmark independently
        # of the training set (e.g. train MetaMathQA -> eval gsm8k/math/mathqa).
        from data_pipelines.math_reasoning_eval import make_eval_fn

        print(f"Evaluating on {config['eval_datasets']} (mode={config['eval_mode']})...\n")
        results = {}
        final_eval_max_samples = config.get("final_eval_max_samples")
        if final_eval_max_samples is None:
            final_eval_max_samples = config["eval_max_samples"]
        for ds_name in config["eval_datasets"]:
            eval_fn = make_eval_fn(ds_name)
            acc = eval_fn(
                model, tokenizer, config["eval_batch_size"],
                mode=config["eval_mode"],
                num_samples=config["eval_num_samples"],
                max_samples=(final_eval_max_samples or None),
            )
            results[ds_name] = acc
            if config["log_wandb"]:
                wandb.log({f"eval/{ds_name}": acc})

        print("-------------- Results --------------")
        for ds_name, acc in results.items():
            print(f"{ds_name}: {acc:.4f}")
        if results:
            avg = sum(results.values()) / len(results)
            print(f"avg: {avg:.4f}")
            if config["log_wandb"]:
                wandb.log({"eval/avg": avg})
    else:
        print("Computing Test metric...\n")
        test_metric = compute_test_metric(model, tokenizer, config["train_batch_size"] // 2)
        results = {config["dataset"]: float(test_metric)}

        if config["log_wandb"]:
            wandb.log({"test_metric": test_metric})
        else:
            print(f"-------------- Results --------------")
            print(f"test_metric: {test_metric}")

            if len(losses) >= 100:
                avg_last_loss = sum(losses[-100:]) / 100
            else:
                avg_last_loss = sum(losses) / 100

            print(f"average last 100 steps loss: {avg_last_loss}")

    if config.get("result_json"):
        result_path = Path(config["result_json"])
        result_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_name": config["run_name"],
            "optimizer": config["optimizer"],
            "retraction": config.get("retraction", "native"),
            "retraction_gauge": config.get("retraction_gauge", "native"),
            "retraction_momentum": config.get("retraction_momentum", "factor"),
            "seed": config["seed"],
            "steps": config["steps"],
            "final_metrics": {key: float(value) for key, value in results.items()},
            "mean_last_100_losses": sum(losses[-100:]) / len(losses[-100:]) if losses else None,
            "training_wall_seconds_this_invocation": end - start,
        }
        temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
        temporary_path.write_text(json.dumps(summary, indent=2) + "\n")
        temporary_path.replace(result_path)

    if config["save_to"] is not None:
        print("Saving...\n")
        res_path = save_torch_model(model, config["save_to"], config["run_name"])
        print(f"Model saved to {res_path}")

    if config.get("delete_checkpoint_on_success", False):
        run.delete_training_checkpoint(config)


if __name__ == "__main__":
    print("Parsing arguments...\n")
    config = parse_config(sys.argv[1:])

    print(config)

    if config["log_wandb"]:
        wandb_run = wandb.init(
            entity="andrey",
            project="LoRA-Muon",
            name=f"{date.today().isoformat()}_{config['run_name']}",
            config=config,
            tags=config.get("wandb_tags"),
        )

    main(config)

    if config["log_wandb"]:
        wandb_run.finish()
