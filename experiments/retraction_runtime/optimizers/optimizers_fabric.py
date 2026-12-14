from .spectral_ball import LoRANormSpectralBall as SpectralBall
from .riemannion_original import RiemannionOriginal
from .riemannian_lora import Riemannion

class OptimizersFabric:
    @staticmethod
    def _build_spectral_ball(params, config):
        return SpectralBall(
            params,
            retraction=config.get("retraction", "native"),
            retraction_gauge=config.get("retraction_gauge", "native"),
            retraction_momentum=config.get("retraction_momentum", "factor"),
            norm_ord=2,
            use_momentum=config["use_momentum"],
            momentum_cf=config["momentum_cf"],
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            lr_A_scheduler=config["lr_A_scheduler"],
            lr_B_scheduler=config["lr_B_scheduler"],
            alpha=config["alpha"],
            lambda_l2_A=config["lambda_l2_A"],
            lambda_l2_B=config["lambda_l2_B"],
            ball_iters=config["ball_iters"],
            ball_svd_n_iter=config["ball_svd_n_iter"],
            ball_svd_oversample=config["ball_svd_oversample"],
            ridge_eps=config["ball_ridge_eps"],
            max_delta_norm=config["max_delta_norm"],
            ns_steps=config["muon_ns_steps"],
            balance=config["ball_balance"],
            balance_mode=config["ball_balance_mode"],
            rebalance_every=config["ball_rebalance_every"],
            log_ns_gap=config["log_ns_gap"],
            log_f_inner=config["log_f_inner"],
            log_grads=config["log_grads"],
            log_optimizer_stats=config.get("log_optimizer_stats", True),
        )

    @staticmethod
    def _build_riemannion(params, config):
        optimizer_cls = (RiemannionOriginal
                         if config["optimizer"].strip().lower() in
                         {"riemannionoriginal", "riemannion_original"}
                         else Riemannion)
        return optimizer_cls(
            params,
            lr=config["lr_A"],
            momentum=config["riemannian_momentum"],
            nesterov=config["riemannion_nesterov"],
            nuclear_scale=config["riemannion_nuclear_scale"],
            weight_decay=config["weight_decay"],
            retraction=config.get("retraction", "native"),
            transport_snapshot=config.get("retraction_momentum") == "projected",
        )

    @staticmethod
    def get_optimizer(params, config):
        name = config["optimizer"].lower()
        if name in {"spectral_ball", "lora_tsd"}:
            return OptimizersFabric._build_spectral_ball(params, config)
        if name in {"riemannion_original", "riemannionoriginal"}:
            return OptimizersFabric._build_riemannion(params, config)
        raise ValueError(f"Unsupported retraction-ablation optimizer: {name}")
