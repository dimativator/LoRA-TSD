import torch
from torch.optim import Optimizer

from .utils import *
from .retractions import RETRACTIONS, retract_lora


@torch.no_grad()
def _ns_sq(T: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalization for a square matrix T (stays in T's dtype)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = T / (T.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        X = a * X + (b * A + c * A @ A) @ X
    return X


@torch.no_grad()
def _proj_T_factored(L: torch.Tensor, R: torch.Tensor,
                     U_B: torch.Tensor, V_A: torch.Tensor):
    """
    proj_T(L @ R) in factored form, where T = {dB A + B dA} is the tangent space at W = B A.
    Grouping the projector as
        proj_T Z = P_B Z + Z P_A - P_B Z P_A = P_B Z (I - P_A) + Z P_A,
    with P_B = U_B U_B^T, P_A = V_A V_A^T, keeps the P_B Z and P_B Z P_A terms in a
    single block of col(U_B).  Tangent vectors have rank <= 2r, so 2r blocks are
    enough (and tight) — a 3r split is rank-deficient and makes the downstream QR /
    Newton-Schulz work on a singular matrix.

    L: (m, k), R: (k, n),  U_B: (m, r),  V_A: (n, r).
    Returns L_new (m, 2r), R_new (2r, n) such that L_new @ R_new = proj_T(L @ R).
    """
    C  = U_B.t() @ L           # (r, k)
    D  = R @ V_A               # (k, r)
    L_new = torch.cat([U_B, L @ D], dim=1)                          # (m, 2r)
    R_new = torch.cat([C @ R - (C @ D) @ V_A.t(), V_A.t()], dim=0)  # (2r, n)
    return L_new, R_new


def randomized_svd(mat, rank, n_iter=2, oversample=5):
    m, n = mat.shape
    k = min(rank, m, n)

    l = k + oversample
    Omega = torch.randn((n, l), device=mat.device, dtype=mat.dtype)
    Y = mat @ Omega

    for _ in range(n_iter):
        Y = mat @ (mat.t() @ Y)

    Q, _ = torch.linalg.qr(Y, mode="reduced")
    B = Q.t() @ mat
    Ub, S, Wt = torch.linalg.svd(B, full_matrices=False)
    U = Q @ Ub

    return U[:, :k], S[:k], Wt[:k, :]


@torch.no_grad()
def f(A, B, dA, dB, G_A, G_B, alpha, lambda_l2_A, lambda_l2_B, norm_ord):
    """Same inner objective as spectral_admm.f (for diagnostics / log_f_inner)."""
    if norm_ord == 2:
        norm_term, _, _ = top_singular_triplet_lora(A, B, dA, dB, iters=10)
    elif norm_ord == "fro":
        norm_term = torch.linalg.norm(dB @ A + B @ dA, ord=norm_ord)

    loss = (
        torch.trace(G_A.T @ dA)
        + torch.trace(G_B.T @ dB)
        + alpha * norm_term ** 2
        + lambda_l2_A * dA.pow(2).sum()
        + lambda_l2_B * dB.pow(2).sum()
    )
    return loss


@torch.no_grad()
def _spd_inv(M: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Inverse of a small SPD matrix with a relative ridge for stability
    (B^T B is near-singular early in training when B is still tiny)."""
    r = M.shape[0]
    ridge = eps * M.diagonal().mean().clamp_min(1e-12)
    return torch.linalg.inv(M + ridge * torch.eye(r, device=M.device, dtype=M.dtype))


@torch.no_grad()
def tangent_projected_grad(A, B, G_A, G_B, BtB_i=None, AAt_i=None):
    """
    Projection g = P_T(G_W) of the (unobservable) full-weight gradient onto the
    tangent space T = {dB A + B dA} at W = B A.  The bare G_W cancels and g is
    expressed purely through the factor gradients (uses G_A = B^T G_W,
    G_B = G_W A^T):

        g = P_B G_W + G_W P_A - P_B G_W P_A
          = B (B^T B)^{-1} G_A
          + G_B (A A^T)^{-1} A
          - B (B^T B)^{-1} (G_A A^T) (A A^T)^{-1} A.
    """
    if BtB_i is None:
        BtB_i = _spd_inv(B.t() @ B)
    if AAt_i is None:
        AAt_i = _spd_inv(A @ A.t())

    g = (
        B @ (BtB_i @ G_A)
        + (G_B @ AAt_i) @ A
        - B @ (BtB_i @ (G_A @ A.t()) @ AAt_i) @ A
    )
    return g


class LoRANormSpectralBall(Optimizer):
    """
    Constraint-form (spectral-ball) steepest descent in the LoRA tangent space.

    For each LoRA pair (A, B) it produces the update ΔW = dB A + B dA that solves

        min_{ΔW ∈ T}  <G_W, ΔW>   s.t.   σ_1(ΔW) <= 1,

    i.e. the LoRA-tangent analogue of Muon's steepest descent under the spectral
    norm.  Unlike spectral ADMM / GD (which penalise α·σ_1(ΔW)^2 and therefore
    only *shave the top* singular value -> spiky ΔW that reproduces the projected
    gradient), the hard ball lets every singular direction rise to σ=1, so the
    spectrum of ΔW *flattens*.

    Algorithm.  The tangent-projected gradient g = P_T(G_W) is built in closed
    form from the factor gradients (no G_W needed).  Naive orthogonalisation of g
    leaves T, so we alternate "orthogonalise (msign) <-> project back to T":

        X_{0} = g,   X_{k+1} = P_T( msign(X_k) ),

    with msign(Z) = U V^T computed cheaply on the rank-<=2r iterate via
    randomized SVD.  The result is rescaled to spectral-norm radius lr_A
    (trust region) and factored back to (dA, dB) exactly.

    Each param group must contain exactly two tensors: [A, B].
    Shapes: A: (r, n), B: (m, r).
    """

    def __init__(
        self,
        params,
        norm_ord: int = 2,
        use_momentum: bool = True,
        momentum_cf: float = 0.9,
        lr_A: float = 1e-3,           # spectral-norm radius of the step (trust region)
        lr_B: float = 1e-4,           # kept for logging / SGD reference
        lr_A_scheduler=None,
        lr_B_scheduler=None,
        alpha=None,                   # only used for the diagnostic f(·)
        lambda_l2_A: float = 0.0,
        lambda_l2_B: float = 0.0,
        ball_iters: int = 10,         # # of (msign -> proj_T) alternations
        ball_svd_n_iter: int = 2,     # randomized-SVD power iters for msign
        ball_svd_oversample: int = 8, # randomized-SVD oversampling for msign
        ridge_eps: float = 1e-8,      # relative ridge in (B^T B)^{-1}, (A A^T)^{-1}
        max_delta_norm: float = 1.0,
        ns_steps: int = 6,            # Newton-Schulz steps for the Muon reference
        ns_eps: float = 1e-7,
        balance: bool = False,        # rebalance A,B (gauge) to keep factors conditioned
        balance_mode: str = "norm",   # "norm" (||A||=||B||) or "whiten" (AAᵀ=BᵀB)
        rebalance_every: int = 1,     # apply the gauge fix every N steps
        balance_eps: float = 1e-12,   # skip rebalance if a factor norm is below this
        log_ns_gap: bool = False,     # log singular-value ratios + NS gap
        log_f_inner: bool = False,
        log_grads: bool = False,
        log_optimizer_stats: bool = True,
        retraction: str = "native",
        retraction_gauge: str = "native",
        retraction_momentum: str = "factor",
    ):
        retraction = "factor" if retraction == "native" else retraction
        if retraction not in RETRACTIONS:
            raise ValueError(f"Unknown retraction: {retraction}")
        if retraction_gauge not in ("native", "left_orthogonal"):
            raise ValueError(f"Unknown retraction gauge: {retraction_gauge}")
        if retraction_momentum not in ("factor", "projected"):
            raise ValueError(f"Unknown momentum policy: {retraction_momentum}")
        if use_momentum and retraction_momentum == "factor" and (retraction != "factor" or retraction_gauge != "native"):
            raise ValueError("Retraction ablations require use_momentum=False: "
                             "factor momentum is not transported across refactorizations.")
        defaults = dict(
            retraction=retraction,
            retraction_gauge=retraction_gauge,
            retraction_momentum=retraction_momentum,
            norm_ord=norm_ord,
            lr_A=lr_A,
            lr_B=lr_B,
            alpha=(1 / lr_A + 1 / lr_B) / 2 if not alpha else alpha,
            lambda_l2_A=lambda_l2_A,
            lambda_l2_B=lambda_l2_B,
            ball_iters=ball_iters,
            ball_svd_n_iter=ball_svd_n_iter,
            ball_svd_oversample=ball_svd_oversample,
            ridge_eps=ridge_eps,
            max_delta_norm=max_delta_norm,
            ns_steps=ns_steps,
            ns_eps=ns_eps,
            log_ns_gap=log_ns_gap,
            log_f_inner=log_f_inner,
            log_grads=log_grads,
            log_optimizer_stats=log_optimizer_stats,
        )
        self.last_logs = None
        self.last_retraction_fallbacks = 0

        self.use_momentum = use_momentum
        self.momentum_cf = momentum_cf

        self.balance = balance
        self.balance_mode = balance_mode
        self.rebalance_every = max(1, int(rebalance_every))
        self.balance_eps = balance_eps

        self.lr_A_scheduler = lr_A_scheduler
        self.lr_B_scheduler = lr_B_scheduler
        self._sched_step = 0

        super().__init__(params, defaults)

        for g in self.param_groups:
            g.setdefault("base_lr_A", float(g["lr_A"]))
            g.setdefault("base_lr_B", float(g["lr_B"]))

    # --- lr scheduler plumbing (identical to spectral_admm) ------------------
    def _apply_scheduler_to_key(self, sched, key: str, step_idx: int, group_idx: int):
        if sched is None:
            return

        if callable(sched) and not hasattr(sched, "step"):
            base_key = "base_lr_A" if key == "lr_A" else "base_lr_B"
            base_lr = float(self.param_groups[group_idx].get(base_key, self.param_groups[group_idx][key]))
            try:
                new_lr = sched(step_idx, base_lr, group_idx)
            except TypeError:
                new_lr = sched(step_idx)
            self.param_groups[group_idx][key] = float(new_lr)
            return

        for g in self.param_groups:
            g["_saved_lr"] = g.get("lr", None)
            g["lr"] = float(g[key])
        sched.step()
        for g in self.param_groups:
            g[key] = float(g["lr"])
            saved = g.pop("_saved_lr")
            if saved is None:
                g.pop("lr", None)
            else:
                g["lr"] = saved

    @torch.no_grad()
    def _rebalance_group(self, A, B):
        """
        Gauge transform  A <- M A,  B <- B M^{-1}  (W = B A unchanged) that keeps the
        factorization conditioned, preventing the ||A|| blow-up that a flat ΔW forces
        when B is tiny.  Momentum buffers transform consistently with the gradients
        (Ĝ_A = M^{-1} G_A, Ĝ_B = G_B M):  buf_A <- M^{-1} buf_A,  buf_B <- buf_B M.
        """
        A32 = A.data.float()
        B32 = B.data.float()
        nA = A32.norm()
        nB = B32.norm()
        if nA < self.balance_eps or nB < self.balance_eps:
            return  # not enough signal in a factor yet -> skip

        bufA = self.state[A].get("momentum_buffer", None) if self.use_momentum else None
        bufB = self.state[B].get("momentum_buffer", None) if self.use_momentum else None

        if self.balance_mode == "norm":
            c = (nB / nA).sqrt()                       # ||cA|| = ||B/c||
            A.data.mul_(c.to(A.dtype))
            B.data.div_(c.to(B.dtype))
            if bufA is not None:
                bufA.div_(c)                            # M^{-1} = 1/c
            if bufB is not None:
                bufB.mul_(c)                            # M = c
        elif self.balance_mode == "whiten":
            r = A32.shape[0]
            I = torch.eye(r, device=A32.device, dtype=A32.dtype)

            def _sym_pow(S, p):
                S = 0.5 * (S + S.t())
                w, V = torch.linalg.eigh(S)
                w = w.clamp_min(1e-12)
                return (V * w.pow(p)) @ V.t()

            S_A = A32 @ A32.t()
            S_B = B32.t() @ B32
            SA_h = _sym_pow(S_A, 0.5)
            SA_ih = _sym_pow(S_A, -0.5)
            P = SA_ih @ _sym_pow(SA_h @ S_B @ SA_h, 0.5) @ SA_ih   # P S_A P = S_B
            M = _sym_pow(P, 0.5)
            Minv = _sym_pow(P, -0.5)
            A.data.copy_((M @ A32).to(A.dtype))
            B.data.copy_((B32 @ Minv).to(B.dtype))
            if bufA is not None:
                bufA.copy_(Minv @ bufA)                 # Ĝ_A = M^{-1} G_A
            if bufB is not None:
                bufB.copy_(bufB @ M)                    # Ĝ_B = G_B M
        else:
            raise ValueError(f"Unknown balance_mode: {self.balance_mode}")

    @torch.no_grad()
    def step(self, closure=None):
        self.last_retraction_fallbacks = 0
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._sched_step += 1
        for gi in range(len(self.param_groups)):
            self._apply_scheduler_to_key(self.lr_A_scheduler, "lr_A", self._sched_step, gi)
            self._apply_scheduler_to_key(self.lr_B_scheduler, "lr_B", self._sched_step, gi)

        step_logs = [] if any(
            group.get("log_optimizer_stats", True)
            or group.get("log_ns_gap", False)
            or group.get("log_f_inner", False)
            or group.get("log_grads", False)
            for group in self.param_groups
        ) else None

        for group_idx, group in enumerate(self.param_groups):
            params = list(group["params"])
            if len(params) != 2:
                raise ValueError(
                    "Each param group for LoRANormSpectralBall must contain "
                    "exactly two tensors: [A, B]."
                )

            A, B = params  # A: (r, n), B: (m, r)
            if A.grad is None or B.grad is None:
                continue

            A32 = A.float()
            B32 = B.float()
            G_A32 = A.grad.float()
            G_B32 = B.grad.float()

            raw_G_A = G_A32.detach().cpu() if group.get("log_grads") else None
            raw_G_B = G_B32.detach().cpu() if group.get("log_grads") else None

            # --- momentum ---------------------------------------------------
            if self.use_momentum and group.get("retraction_momentum", "factor") == "factor":
                stA = self.state[A]
                bufA = stA.get("momentum_buffer", None)
                if bufA is None:
                    bufA = torch.zeros_like(G_A32)
                bufA.mul_(self.momentum_cf).add_(G_A32, alpha=(1.0 - self.momentum_cf))
                stA["momentum_buffer"] = bufA
                G_A32 = bufA

                stB = self.state[B]
                bufB = stB.get("momentum_buffer", None)
                if bufB is None:
                    bufB = torch.zeros_like(G_B32)
                bufB.mul_(self.momentum_cf).add_(G_B32, alpha=(1.0 - self.momentum_cf))
                stB["momentum_buffer"] = bufB
                G_B32 = bufB

            if group.get("log_ns_gap", False):
                W = group.get("W", None)
                G_W32 = W.grad.float() if (W is not None and getattr(W, "grad", None) is not None) else None
            else:
                G_W32 = None

            r = A32.shape[0]
            lr_A = group["lr_A"]
            lr_B = group["lr_B"]

            # --- tangent-space geometry ------------------------------------
            U_B = torch.linalg.qr(B32, mode="reduced")[0]      # (m, r) basis of col(B)
            V_A = torch.linalg.qr(A32.t(), mode="reduced")[0]  # (n, r) basis of row(A)
            BtB_i = _spd_inv(B32.t() @ B32, group["ridge_eps"])
            AAt_i = _spd_inv(A32 @ A32.t(), group["ridge_eps"])

            # --- g = P_T(G_W) in factored form (m, 2r) @ (2r, n) ----------
            # g = B (BtB)^{-1} G_A + G_B (AAt)^{-1} A - B M A,  M = (BtB)^{-1}(G_A A^T)(AAt)^{-1}
            # The 1st and 3rd terms share col(B), so they collapse into one block.
            M   = BtB_i @ (G_A32 @ A32.t()) @ AAt_i                 # (r, r)
            L_g = torch.cat([B32, G_B32 @ AAt_i], dim=1)            # (m, 2r)
            R_g = torch.cat([BtB_i @ G_A32 - M @ A32, A32], dim=0)  # (2r, n)

            if self.use_momentum and group.get("retraction_momentum") == "projected":
                # Projection transport of the ambient tangent momentum. Its
                # low-rank representation is independent of the factor gauge.
                state = self.state[A]
                previous = state.get("tangent_momentum")
                beta = self.momentum_cf
                if previous is None:
                    L_g, R_g = (1.0 - beta) * L_g, R_g
                else:
                    L_g, R_g = _proj_T_factored(
                        torch.cat([beta * previous[0], (1.0 - beta) * L_g], dim=1),
                        torch.cat([previous[1], R_g], dim=0), U_B, V_A,
                    )
                state["tangent_momentum"] = (L_g, R_g)

            # diagnostic f at the plain-SGD init (for log_f_inner comparison)
            if group["log_f_inner"]:
                dA_sgd = -lr_A * G_A32
                dB_sgd = -lr_B * G_B32
                f_start = f(A32, B32, dA_sgd, dB_sgd, G_A32, G_B32,
                            group["alpha"], group["lambda_l2_A"],
                            group["lambda_l2_B"], group["norm_ord"]).cpu()
            else:
                f_start = None

            # --- spectral-ball steepest descent in factored space ----------
            # msign(L@R):  QR-reduce to small square T = R_L R_R^T, then NS on T.
            # proj_T stays O(mr + nr) — no O(mn) materialization.
            ns_steps = max(group["ball_svd_n_iter"], 5)
            L, R = L_g, R_g
            for _ in range(group["ball_iters"]):
                Q_L, R_L = torch.linalg.qr(L, mode="reduced")      # (m,k),(k,k)
                Q_R, R_R = torch.linalg.qr(R.t(), mode="reduced")  # (n,k),(k,k)
                T_orth = _ns_sq(R_L @ R_R.t(), steps=ns_steps)     # msign of (k,k) matrix
                L, R = _proj_T_factored(Q_L @ T_orth, Q_R.t(), U_B, V_A)  # → (m,2r),(2r,n)

            # ||X||_F = ||L R||_F from the (small) Gram factors — no O(mn) build.
            # Reused below for the trust-region ΔW norm and (if logging) cos_grad.
            GLL = L.t() @ L                                # (2r, 2r)
            GRR = R @ R.t()                                # (2r, 2r)
            X_fro = (GLL * GRR).sum().clamp_min(0).sqrt()  # ||L R||_F

            cos_grad = None
            dual_ratio = None
            if group.get("log_optimizer_stats", True):
                # cosine alignment <g, X>_F / (||g||_F ||X||_F) — all O(mr+nr)
                M1 = L_g.t() @ L                              # (2r, 2r)
                dot_gX = (R_g * (M1 @ R)).sum()               # trace(R_g^T M1 R)
                _, R_Lg = torch.linalg.qr(L_g, mode="reduced")
                _, R_Rg = torch.linalg.qr(R_g.t(), mode="reduced")
                g_core = R_Lg @ R_Rg.t()
                g_norm = g_core.norm()
                cos_grad = dot_gX / (g_norm * X_fro + 1e-12)
                if self._sched_step % 50 == 0:
                    # Q_L and Q_R are orthonormal, so ||g||_* equals the
                    # nuclear norm of the small 2r x 2r QR core exactly.
                    g_nuclear_norm = torch.linalg.svdvals(g_core).sum()
                    dual_ratio = dot_gX / (g_nuclear_norm + 1e-12)

            # trust region: spectral-norm radius = lr_A  (σ_1(X) ≈ 1 after NS)
            # exact factorization  dB A + B dA = dW = -lr_A * L @ R  (dW ∈ T)
            RA_t = R @ A32.t()                             # (2r, r)
            dB32 = -lr_A * (L @ RA_t) @ AAt_i             # (m, r)
            BtL  = B32.t() @ L                             # (r, 2r)
            BtdB = B32.t() @ dB32                          # (r, r)
            dA32 = BtB_i @ (-lr_A * (BtL @ R) - BtdB @ A32)  # (r, n)

            if group["log_f_inner"]:
                f_end = f(A32, B32, dA32, dB32, G_A32, G_B32,
                          group["alpha"], group["lambda_l2_A"],
                          group["lambda_l2_B"], group["norm_ord"]).cpu()
            else:
                f_end = None

            # --- diagnostics: singular-value spectra + NS gap --------------
            S_spec = S_sgd = S_muon = None
            ball_flatness = None
            if group.get("log_ns_gap", False):
                G_A_ns = zeropower_via_newtonschulz5(
                    -G_A32, steps=group["ns_steps"], eps=group["ns_eps"]).float()
                G_B_ns = zeropower_via_newtonschulz5(
                    -G_B32, steps=group["ns_steps"], eps=group["ns_eps"]).float()

                _, S_spec, _ = lowrank_update_top_svd(A32, B32, dA32, dB32, k=r)
                _, S_sgd, _ = lowrank_update_top_svd(
                    A32, B32, -lr_A * G_A32, -lr_B * G_B32, k=r)
                _, S_muon, _ = lowrank_update_top_svd(
                    A32, B32, -lr_A * G_A_ns, -lr_B * G_B_ns, k=r)

                if S_spec is not None and S_spec.numel() > 1:
                    ball_flatness = float(S_spec[0] / S_spec[-1].clamp_min(1e-12))

            ns_gap_fro = None
            if group.get("log_ns_gap", False) and G_W32 is not None:
                # only consumer of the dense ΔW (m×n) — build it lazily here
                deltaW_lin32 = dB32 @ A32 + B32 @ dA32
                ns_gw32 = zeropower_via_newtonschulz5(
                    -G_W32, steps=max(group["ns_steps"], 10), eps=group["ns_eps"]).float()
                Nn = ns_gw32 / (ns_gw32.norm("fro") + 1e-12)
                Dn = deltaW_lin32 / (deltaW_lin32.norm("fro") + 1e-12)
                ns_gap_fro = torch.linalg.norm(Nn - Dn, ord="fro").item()

            # --- optional global F-norm clip (consistency with admm) -------
            # ||ΔW||_F = ||-lr_A · L R||_F = lr_A · ||L R||_F  (factored, no O(mn))
            dW_norm = lr_A * X_fro
            dW_clip_scale = torch.ones((), device=dW_norm.device, dtype=dW_norm.dtype)
            if dW_norm > group["max_delta_norm"]:
                dW_clip_scale = group["max_delta_norm"] / dW_norm
                dA32.mul_(dW_clip_scale)
                dB32.mul_(dW_clip_scale)

            retraction = group.get("retraction", "factor")
            gauge = group.get("retraction_gauge", "native")
            if retraction == "factor" and gauge == "native":
                A.add_(dA32.to(A.dtype))
                B.add_(dB32.to(B.dtype))
            else:
                new_A, new_B, fallback = retract_lora(
                    A32, B32, dA32, dB32, retraction, gauge,
                )
                A.copy_(new_A.to(A.dtype))
                B.copy_(new_B.to(B.dtype))
                self.last_retraction_fallbacks += int(fallback)

            # rebalance the gauge so the flat-ΔW step does not blow ||A|| up
            if self.balance and (self._sched_step % self.rebalance_every == 0):
                self._rebalance_group(A, B)

            if step_logs is not None:
                group_logs = {
                    "group_idx": group_idx,
                    "G_A": raw_G_A,
                    "G_B": raw_G_B,
                    "A": A32.detach().cpu() if group.get("log_grads") else None,
                    "B": B32.detach().cpu() if group.get("log_grads") else None,
                    "rho": None,
                    "f_start": f_start,
                    "f_end": f_end,
                    "f_losses": None,
                    "ns_gap_fro": ns_gap_fro,
                    "singular_values_spec_upd": S_spec,
                    "singular_values_sgd_upd": S_sgd,
                    "singular_values_muon_upd": S_muon,
                    "ball_flatness": ball_flatness,
                    "ball_dual_ratio": (
                        float(dual_ratio) if dual_ratio is not None else None
                    ),
                }
                if group.get("log_optimizer_stats", True):
                    group_logs.update(
                        {
                            "A_F_norm": A32.norm().item(),
                            "B_F_norm": B32.norm().item(),
                            "G_A_F_norm": G_A32.norm().item(),
                            "G_B_F_norm": G_B32.norm().item(),
                            "dA_F_norm": dA32.norm().item(),
                            "dB_F_norm": dB32.norm().item(),
                            "lr_A": lr_A,
                            "lr_B": lr_B,
                            "ball_cos_grad": float(cos_grad),
                            "dW_F_norm": dW_norm.item(),
                            "dW_clip_scale": dW_clip_scale.item(),
                            "dW_F_norm_applied": (dW_norm * dW_clip_scale).item(),
                        }
                    )
                step_logs.append(group_logs)

        self.last_logs = step_logs
        return loss
