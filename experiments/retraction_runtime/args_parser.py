import argparse


def _csv_or_space_list(values):
    out = []
    for v in values:
        out.extend([x.strip() for x in v.split(",") if x.strip()])
    return out


def float_or_str(x: str):
    try:
        return float(x)
    except ValueError:
        return x


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parse training config from CLI args.")

    # Core
    p.add_argument("--run-name", dest="run_name", type=str, default="UNNAMED")

    p.add_argument("--optimizer", type=str, default="SpectralGD")
    p.add_argument("--retraction", choices=["native", "factor", "svd", "orthographic", "ksl"],
                   default="native", help="Retraction for spectral_ball, riemannion or RiemannionOriginal (native=SVD for Riemannion).")
    p.add_argument("--retraction-gauge", choices=["native", "left_orthogonal"],
                   default="native", help="Common factor gauge for momentum-free ablations.")
    p.add_argument("--retraction-momentum", choices=["factor", "projected"], default="factor",
                   help="Use shared ambient projection transport across retraction arms.")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-wandb", dest="log_wandb", action="store_true", default=False)
    p.add_argument("--no-optimizer-stats", dest="log_optimizer_stats", action="store_false", default=True)
    p.add_argument(
        "--wandb-tags",
        dest="wandb_tags",
        nargs="+",
        type=str,
        default=None,
        help="List of W&B tags (space-separated) or comma-separated.",
    )
    p.add_argument("--block-size", dest="block_size", type=int, default=512)
    p.add_argument("--save-to", dest="save_to", type=str, default=None)
    p.add_argument("--result-json", type=str, default=None,
                   help="Save final metrics and training time as a JSON artifact.")
    p.add_argument("--metrics-jsonl", type=str, default=None,
                   help="Write local per-step loss and evaluation metrics without W&B.")
    p.add_argument(
        "--checkpoint-dir",
        dest="checkpoint_dir",
        type=str,
        default=None,
        help="Directory containing the rolling resumable latest.pt checkpoint.",
    )
    p.add_argument(
        "--checkpoint-every",
        dest="checkpoint_every",
        type=int,
        default=0,
        help="Overwrite latest.pt every N optimizer updates (0 disables).",
    )
    p.add_argument(
        "--resume-from",
        dest="resume_from",
        type=str,
        default=None,
        help="Resume from this latest.pt when it exists; otherwise start fresh.",
    )
    p.add_argument(
        "--delete-checkpoint-on-success",
        dest="delete_checkpoint_on_success",
        action="store_true",
        default=False,
        help="Delete latest.pt only after training and final evaluation complete.",
    )
    p.add_argument("--grad-checkpointing", dest="grad_checkpointing",
                   action="store_true", default=False,
                   help="Enable gradient checkpointing on the base model (use_cache=False) "
                        "to cut activation memory, e.g. to fit Qwen3-32B on an A100-80GB.")

    p.add_argument("--add-W", dest="add_W", action="store_true", default=False)

    p.add_argument("--lr-a", dest="lr_A", type=float, default=1e-2)
    p.add_argument("--lr-b", dest="lr_B", type=float, default=5e-3)
    p.add_argument("--lr-inner", dest="lr_inner", type=float, default=1e-2)
    p.add_argument("--loss-alpha", dest="alpha", type=float, default=None)

    # Adam
    p.add_argument("--adam-beta1", dest="adam_beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", dest="adam_beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", dest="adam_eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0)

    # RSVD initialization
    p.add_argument("--rsvd-init", dest="rsvd_init", action="store_true", default=False,
                   help="Run RSVD gradient-subspace initialization before training "
                        "(only for riemannian_adam / riemannian_sgd optimizers).")
    p.add_argument("--rsvd-q", dest="rsvd_q", type=int, default=2,
                   help="Number of power-iteration rounds for RSVD init (default 2). "
                        "Total forward/backward passes = 2*q + 1.")
    p.add_argument("--rsvd-scale", dest="rsvd_scale", type=float, default=0.0,
                   help="Scale for B_eff after RSVD init. "
                        "0 (default) = zero B, safe warm-start; "
                        "1 = full gradient-aligned init.")

    # Riemannian LoRA
    p.add_argument("--riemannian-momentum", dest="riemannian_momentum", type=float, default=0.9,
                   help="Momentum coefficient for RiemannianSGD (beta1 for RiemannianAdam "
                        "is controlled by --adam-beta1)")

    # Riemannion (Muon-on-manifold)
    p.add_argument("--riemannion-nesterov", dest="riemannion_nesterov",
                   action="store_true", default=False,
                   help="Use Nesterov momentum in Riemannion optimizer.")
    p.add_argument("--riemannion-nuclear-scale", dest="riemannion_nuclear_scale",
                   action="store_true", default=False,
                   help="Scale the Muon step by the nuclear norm of momentum "
                        "(disables the sqrt(mn/r) lr adjustment).")

    # Muon
    p.add_argument("--muon-momentum", dest="muon_momentum", type=float, default=0.95)
    p.add_argument("--muon-nesterov", dest="muon_nesterov", action="store_true", default=True)
    p.add_argument("--muon-no-nesterov", dest="muon_nesterov", action="store_false")
    p.add_argument("--muon-ns-steps", dest="muon_ns_steps", type=int, default=6)

    # LoRAMuonManifold (arXiv:2606.12921)
    p.add_argument("--lmm-momentum", dest="lmm_momentum", type=float, default=0.95,
                   help="Momentum beta in m <- beta*m + (1-beta)*g for LoRAMuonManifold.")
    p.add_argument("--lmm-ns-steps", dest="lmm_ns_steps", type=int, default=8,
                   help="Newton-Schulz orthogonalisation steps (T_o) for LoRAMuonManifold.")
    p.add_argument("--lmm-inv-sqrt-steps", dest="lmm_inv_sqrt_steps", type=int, default=7,
                   help="Newton-Schulz inverse-sqrt steps (T_r) for the Gram roots R_A, R_B.")
    p.add_argument("--lmm-eps", dest="lmm_eps", type=float, default=1e-5,
                   help="Gram damping added before the inverse sqrt (handles B=0 init).")
    p.add_argument("--lmm-exact-inv-sqrt", dest="lmm_exact_inv_sqrt",
                   action="store_true", default=False,
                   help="Use eigh instead of Newton-Schulz for R_A, R_B (exact, small r).")

    # MuonTopR
    p.add_argument("--muon-topk-rank", dest="muon_topk_rank", type=int, default=16,
                   help="Number of top singular components to keep in MuonTopR (default: lora_r).")
    p.add_argument("--muon-topk-rsvd", dest="muon_topk_rsvd", action="store_true", default=False,
                   help="Use randomized SVD in MuonTopR (faster for large matrices).")
    p.add_argument("--muon-topk-rsvd-n-iter", dest="muon_topk_rsvd_n_iter", type=int, default=2,
                   help="Power iterations for randomized SVD in MuonTopR.")
    p.add_argument("--muon-topk-rsvd-oversample", dest="muon_topk_rsvd_oversample", type=int, default=8,
                   help="Oversampling for randomized SVD in MuonTopR.")

    p.add_argument(
        "--use-momentum", dest="use_momentum", action="store_true", default=False
    )
    p.add_argument("--momentum-cf", dest="momentum_cf", type=float, default=0.9)
    p.add_argument(
        "--use-svd", dest="use_svd", action="store_true", default=False
    )
    p.add_argument("--num-vectors", dest="num_vectors", type=int, default=1)

    # LoRA-Pro (arxiv:2407.18242)
    p.add_argument("--lora-pro-eps-inv", dest="lora_pro_eps_inv", type=float, default=1e-6,
                   help="Regularization ε for (B^T B + ε I)^{-1} and (A A^T + ε I)^{-1} "
                        "in the LoRA-Pro gradient reconstruction and projection steps.")

    # LoFT (arxiv:2505.21289)
    p.add_argument("--loft-alternate-update", dest="loft_alternate_update",
                   action="store_true", default=True,
                   help="Alternate A/B updates each step (LoFT default: True)")
    p.add_argument("--loft-no-alternate-update", dest="loft_alternate_update",
                   action="store_false")
    p.add_argument("--loft-rescale-grads", dest="loft_rescale_grads",
                   action="store_true", default=True,
                   help="Precondition gradients by inverse Gram of other factor (LoFT default: True)")
    p.add_argument("--loft-no-rescale-grads", dest="loft_rescale_grads",
                   action="store_false")
    p.add_argument("--loft-reproject-momentum", dest="loft_reproject_momentum",
                   action="store_true", default=True,
                   help="Reproject momentum when other factor changes (LoFT default: True)")
    p.add_argument("--loft-no-reproject-momentum", dest="loft_reproject_momentum",
                   action="store_false")
    p.add_argument("--loft-reproject-second-moment", dest="loft_reproject_second_moment",
                   action="store_true", default=True,
                   help="Use row-product second moment with reprojection (LoFT default: True)")
    p.add_argument("--loft-no-reproject-second-moment", dest="loft_reproject_second_moment",
                   action="store_false")

    # LoRA-Rite (arxiv:2410.20625)
    p.add_argument("--lora-rite-beta1", dest="lora_rite_beta1", type=float, default=0.9)
    p.add_argument("--lora-rite-beta2", dest="lora_rite_beta2", type=float, default=0.999)
    p.add_argument("--lora-rite-eps", dest="lora_rite_eps", type=float, default=1e-6)
    p.add_argument("--lora-rite-clip", dest="lora_rite_clip", type=float, default=1.0,
                   help="Clip threshold for unmagnified gradient norm (0 = disabled)")
    p.add_argument("--lora-rite-cap", dest="lora_rite_cap", type=float, default=0.0,
                   help="Update capping threshold (0 = disabled)")
    p.add_argument("--lora-rite-skip", dest="lora_rite_skip", type=float, default=1.0,
                   help="Update skipping threshold (0 = disabled)")
    p.add_argument("--lora-rite-escape", dest="lora_rite_escape", action="store_true", default=False,
                   help="Enable escape mass term in preconditioner")
    p.add_argument("--lora-rite-balance", dest="lora_rite_balance", action="store_true", default=False,
                   help="Enable parameter balancing between A and B")

    p.add_argument("--lr-scheduler", dest="lr_scheduler", type=str, default=None)
    p.add_argument(
        "--min-lr",
        dest="min_lr",
        type=float,
        default=1e-5,
        help="Final LR floor for linear decay (default: 1e-5).",
    )
    p.add_argument(
        "--scheduler-total-steps",
        dest="scheduler_total_steps",
        type=int,
        default=None,
        help="LR-schedule horizon. Defaults to --steps; useful for evaluating an "
             "exact prefix of a longer training trajectory.",
    )

    p.add_argument("--rho", type=float_or_str, default=10.0)

    p.add_argument("--y-step-admm", dest="y_step_admm", type=str, default="power_iteration")
    p.add_argument("--y-svd-rank", type=int, default=8)
    p.add_argument("--y-svd-n-iter", type=int, default=2)
    p.add_argument("--y-svd-oversample", type=int, default=2)

    p.add_argument("--y-relax-p", type=int, default=2)
    p.add_argument("--y-relax-steps", type=int, default=3)
    p.add_argument("--y-relax-eta", type=float, default=0.5)

    p.add_argument("--dykstra-iters", dest="dykstra_iters", type=int, default=3)

    # --- spectral-ball (constraint-form) optimizer ---
    p.add_argument("--ball-iters", dest="ball_iters", type=int, default=10,
                   help="# of (msign -> proj_T) alternations in the spectral-ball solver.")
    p.add_argument("--ball-svd-n-iter", dest="ball_svd_n_iter", type=int, default=2,
                   help="Randomized-SVD power iterations used inside msign.")
    p.add_argument("--ball-svd-oversample", dest="ball_svd_oversample", type=int, default=8,
                   help="Randomized-SVD oversampling used inside msign.")
    p.add_argument("--ball-ridge-eps", dest="ball_ridge_eps", type=float, default=1e-8,
                   help="Relative ridge in (B^T B)^-1 / (A A^T)^-1 for the tangent projection.")
    p.add_argument("--ball-balance", dest="ball_balance", action="store_true", default=False,
                   help="Rebalance A,B (gauge) each step to stop ||A|| blow-up; W=BA unchanged.")
    p.add_argument("--ball-balance-mode", dest="ball_balance_mode", type=str, default="norm",
                   choices=["norm", "whiten"],
                   help="'norm' makes ||A||=||B||; 'whiten' makes A Aᵀ = Bᵀ B (per-direction).")
    p.add_argument("--ball-rebalance-every", dest="ball_rebalance_every", type=int, default=1,
                   help="Apply the gauge rebalance every N optimizer steps.")

    p.add_argument("--lambda-l2-a", dest="lambda_l2_A", type=float, default=0.0)
    p.add_argument("--lambda-l2-b", dest="lambda_l2_B", type=float, default=0.0)

    p.add_argument("--power-iter-steps", type=int, default=2)
    p.add_argument("--inner-steps", type=int, default=3)
    p.add_argument("--max-delta-norm", type=float, default=0.5)

    # Logging flags (default False, enable with flag)
    p.add_argument(
        "--log-ns-gap", dest="log_ns_gap", action="store_true", default=False
    )
    p.add_argument(
        "--log-f-inner", dest="log_f_inner", action="store_true", default=False
    )
    p.add_argument(
        "--log-grads", dest="log_grads", action="store_true", default=False
    )
    p.add_argument(
        "--log-grads-every", dest="log_grads_every", type=int, default=100
    )
    p.add_argument(
        "--log-sigma-r-every", dest="log_sigma_r_every", type=int, default=0,
        help="Every K steps, write min over LoRA layers of sigma_r(A) and sigma_r(B) "
             "(exact SVD) to a CSV, i.e. probe assumption (A3). 0 disables.",
    )
    p.add_argument(
        "--sigma-r-log-dir", dest="sigma_r_log_dir", type=str, default="~/LORA_LOGS",
        help="Directory for the --log-sigma-r-every CSV (sigma_r_<run_name>.csv).",
    )

    # Training
    p.add_argument("--train-batch-size", type=int, default=32)
    p.add_argument("--max-train-samples", dest="max_train_samples", type=int, default=0,
                   help="Cap the training set to this many examples (0 = use all). "
                        "Mainly to avoid tokenizing all 395k MetaMathQA rows in smoke tests.")
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument(
        "--eval-at-start", dest="eval_at_start", action="store_true", default=False,
        help="Run the configured evaluation once at step 0, before any optimizer update.",
    )
    p.add_argument("--grad-clip-norm", dest="grad_clip_norm", type=float, default=None)

    # Post-training evaluation on math-reasoning benchmarks (train/eval decoupled).
    p.add_argument("--eval-datasets", dest="eval_datasets", nargs="+", type=str,
                   default=None,
                   help="Benchmarks to evaluate after training, e.g. "
                        "gsm8k math math500 asdiv svamp mathqa. "
                        "Independent of --dataset (the training set).")
    p.add_argument("--eval-mode", dest="eval_mode", type=str, default="greedy",
                   choices=["greedy", "majority"],
                   help="greedy: 1 deterministic sample (LR tuning). "
                        "majority: --eval-num-samples samples, correct if > half correct.")
    p.add_argument("--eval-num-samples", dest="eval_num_samples", type=int, default=8,
                   help="Samples per question in majority mode.")
    p.add_argument("--eval-max-samples", dest="eval_max_samples", type=int, default=0,
                   help="Subsample the test set to this many questions (0 = full set).")
    p.add_argument(
        "--final-eval-max-samples",
        dest="final_eval_max_samples",
        type=int,
        default=None,
        help="Final post-training sample cap per benchmark. Defaults to "
             "--eval-max-samples when omitted; 0 means the full split.",
    )
    p.add_argument("--eval-batch-size", dest="eval_batch_size", type=int, default=8,
                   help="Prompts per generate() call during evaluation.")

    # LoRA
    p.add_argument("--lora-r", type=int, default=16)
    # PEFT applies alpha/r as a floating-point adapter scale.  Allow alpha < 1
    # for preservation-sensitive SFT instead of imposing an artificial integer
    # floor at an effective scale of 1/r.
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument(
        "--lora-effective-norm-cap",
        dest="lora_effective_norm_cap",
        type=float,
        default=0.0,
        help="Project each LoRA adapter to (alpha/r)*||BA||_F <= cap after "
             "every AdamW update. Values <= 0 disable projection.",
    )

    # Accept: --lora-target-modules k_proj q_proj v_proj
    # or:     --lora-target-modules k_proj,q_proj,v_proj
    p.add_argument(
        "--lora-target-modules",
        nargs="+",
        type=str,
        default=["k_proj", "q_proj", "v_proj"],
        help="List of module names (space-separated) or comma-separated.",
    )

    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-init", type=str, default=None)
    p.add_argument(
        "--lora-bias",
        type=str,
        choices=["none", "all", "lora_only"],
        default="none",
    )

    return p


def parse_config(argv):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    lora_target_modules = _csv_or_space_list(args.lora_target_modules)
    wandb_tags = _csv_or_space_list(args.wandb_tags) if args.wandb_tags else None

    config = {
        "run_name": args.run_name,
        "log_optimizer_stats": args.log_optimizer_stats,
        "seed": args.seed,
        "optimizer": args.optimizer,
        "retraction": args.retraction,
        "retraction_gauge": args.retraction_gauge,
        "retraction_momentum": args.retraction_momentum,
        "model": args.model,
        "dataset": args.dataset,
        "steps": args.steps,
        "block_size": args.block_size,
        "save_to": args.save_to,
        "result_json": args.result_json,
        "metrics_jsonl": args.metrics_jsonl,
        "checkpoint_dir": args.checkpoint_dir,
        "checkpoint_every": args.checkpoint_every,
        "resume_from": args.resume_from,
        "delete_checkpoint_on_success": args.delete_checkpoint_on_success,
        "add_W": args.add_W,
        "lr_A": args.lr_A,
        "lr_B": args.lr_B,
        "lr_inner": args.lr_inner,
        "use_momentum": args.use_momentum,
        "momentum_cf": args.momentum_cf,
        "use_svd": args.use_svd,
        "num_vectors": args.num_vectors,
        "lr_scheduler": args.lr_scheduler,
        "min_lr": args.min_lr,
        "scheduler_total_steps": args.scheduler_total_steps,
        "alpha": args.alpha,
        "adam_beta1": args.adam_beta1,
        "adam_beta2": args.adam_beta2,
        "adam_eps": args.adam_eps,
        "weight_decay": args.weight_decay,
        "lora_pro_eps_inv": args.lora_pro_eps_inv,
        "loft_alternate_update": args.loft_alternate_update,
        "loft_rescale_grads": args.loft_rescale_grads,
        "loft_reproject_momentum": args.loft_reproject_momentum,
        "loft_reproject_second_moment": args.loft_reproject_second_moment,
        "lora_rite_beta1": args.lora_rite_beta1,
        "lora_rite_beta2": args.lora_rite_beta2,
        "lora_rite_eps": args.lora_rite_eps,
        "lora_rite_clip": args.lora_rite_clip,
        "lora_rite_cap": args.lora_rite_cap,
        "lora_rite_skip": args.lora_rite_skip,
        "lora_rite_escape": args.lora_rite_escape,
        "lora_rite_balance": args.lora_rite_balance,
        "muon_momentum": args.muon_momentum,
        "muon_nesterov": args.muon_nesterov,
        "muon_ns_steps": args.muon_ns_steps,
        "lmm_momentum": args.lmm_momentum,
        "lmm_ns_steps": args.lmm_ns_steps,
        "lmm_inv_sqrt_steps": args.lmm_inv_sqrt_steps,
        "lmm_eps": args.lmm_eps,
        "lmm_exact_inv_sqrt": args.lmm_exact_inv_sqrt,
        "muon_topk_rank": args.muon_topk_rank,
        "muon_topk_rsvd": args.muon_topk_rsvd,
        "muon_topk_rsvd_n_iter": args.muon_topk_rsvd_n_iter,
        "muon_topk_rsvd_oversample": args.muon_topk_rsvd_oversample,
        "rsvd_init": args.rsvd_init,
        "rsvd_q": args.rsvd_q,
        "rsvd_scale": args.rsvd_scale,
        "riemannian_momentum": args.riemannian_momentum,
        "riemannion_nesterov": args.riemannion_nesterov,
        "riemannion_nuclear_scale": args.riemannion_nuclear_scale,
        "rho": args.rho,
        "y_step_admm": args.y_step_admm,
        "y_svd_rank": args.y_svd_rank,
        "y_svd_n_iter": args.y_svd_n_iter,
        "y_svd_oversample": args.y_svd_oversample,
        "y_relax_p": args.y_relax_p,
        "y_relax_steps": args.y_relax_steps,
        "y_relax_eta": args.y_relax_eta,
        "dykstra_iters": args.dykstra_iters,
        "ball_iters": args.ball_iters,
        "ball_svd_n_iter": args.ball_svd_n_iter,
        "ball_svd_oversample": args.ball_svd_oversample,
        "ball_ridge_eps": args.ball_ridge_eps,
        "ball_balance": args.ball_balance,
        "ball_balance_mode": args.ball_balance_mode,
        "ball_rebalance_every": args.ball_rebalance_every,
        "lambda_l2_A": args.lambda_l2_A,
        "lambda_l2_B": args.lambda_l2_B,
        "power_iter_steps": args.power_iter_steps,
        "inner_steps": args.inner_steps,
        "max_delta_norm": args.max_delta_norm,
        "log_wandb": args.log_wandb,
        "wandb_tags": wandb_tags,
        "log_ns_gap": args.log_ns_gap,
        "log_f_inner": args.log_f_inner,
        "log_grads": args.log_grads,
        "log_grads_every": args.log_grads_every,
        "log_sigma_r_every": args.log_sigma_r_every,
        "sigma_r_log_dir": args.sigma_r_log_dir,
        "train_batch_size": args.train_batch_size,
        "max_train_samples": args.max_train_samples,
        "grad_checkpointing": args.grad_checkpointing,
        "eval_datasets": args.eval_datasets,
        "eval_mode": args.eval_mode,
        "eval_num_samples": args.eval_num_samples,
        "eval_max_samples": args.eval_max_samples,
        "final_eval_max_samples": args.final_eval_max_samples,
        "eval_batch_size": args.eval_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "eval_every": args.eval_every,
        "eval_at_start": args.eval_at_start,
        "grad_clip_norm": args.grad_clip_norm,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_effective_norm_cap": args.lora_effective_norm_cap,
        "lora_target_modules": lora_target_modules,
        "lora_init": args.lora_init,
        "lora_dropout": args.lora_dropout,
        "lora_bias": args.lora_bias,
    }
    return config
