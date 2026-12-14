"""
RSVD (Randomized SVD) initialization for RiemannianLoRALinear modules.

Algorithm (2q + 1 forward-backward passes total):

  Phase 1 — q rounds of alternating QR subspace iteration:
    Sub-step A (B_eff = 0, A_eff = current):
      ∂L/∂B_eff = A_eff.T @ ∇_ΔW  (non-zero)
      B_eff ← QR(∂L/∂B_eff.T).Q / √in_features   (orthonormal rows)
      A_eff ← 0

    Sub-step B (A_eff = 0, B_eff = current):
      ∂L/∂A_eff = ∇_ΔW @ B_eff.T  (non-zero)
      A_eff ← QR(∂L/∂A_eff).Q / √out_features   (orthonormal columns)
      B_eff ← 0

  Phase 2 — final SVD pass (A_eff = orthogonal, B_eff = 0):
    ∂L/∂B_eff = A_eff.T @ ∇_ΔW  (non-zero)
    SVD(∂L/∂B_eff) = U S Vt
    A_eff_final = A_eff @ U          (stays on Stiefel manifold)
    B_eff_final = scale * Vt         (principal right singular directions)

After initialization the Riemannian doubled-rank storage is rebuilt.
B_eff scale defaults to 0 so the initial LoRA contribution is zero
(safe warm-start: subspace found, magnitude zero).

Reference: Bogachevv/RiemanianFinetune — src/initializers/optimal_projection.py
"""

import torch
from .riemannian_lora_layer import RiemannianLoRALinear


# ─── helpers ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def _zero_B_eff(mod: RiemannianLoRALinear):
    """Zero the effective B factor (first r columns of lora_B.weight)."""
    mod.lora_B.weight.data[:, :mod.r] = 0.0


@torch.no_grad()
def _zero_A_eff(mod: RiemannianLoRALinear):
    """Zero the effective A factor (first r rows of lora_A.weight)."""
    mod.lora_A.weight.data[:mod.r, :] = 0.0


@torch.no_grad()
def _get_grad_B_eff(mod: RiemannianLoRALinear) -> torch.Tensor:
    """
    Return ∂L/∂B_eff.
    B_eff = lora_B.weight.T[:r, :] = lora_B.weight[:, :r].T
    → lora_B.weight.grad[:, :r] = (∂L/∂B_eff).T
    → ∂L/∂B_eff = lora_B.weight.grad[:, :r].T   shape (r, in)
    """
    r = mod.r
    g = mod.lora_B.weight.grad
    if g is None:
        return None
    return g[:, :r].T.clone()   # (r, in)


@torch.no_grad()
def _get_grad_A_eff(mod: RiemannianLoRALinear) -> torch.Tensor:
    """
    Return ∂L/∂A_eff.
    A_eff = lora_A.weight.T[:, :r] = lora_A.weight[:r, :].T
    → lora_A.weight.grad[:r, :] = (∂L/∂A_eff).T
    → ∂L/∂A_eff = lora_A.weight.grad[:r, :].T   shape (out, r)
    """
    r = mod.r
    g = mod.lora_A.weight.grad
    if g is None:
        return None
    return g[:r, :].T.clone()   # (out, r)


@torch.no_grad()
def _set_A_eff_orth(mod: RiemannianLoRALinear, grad_A: torch.Tensor):
    """
    Set A_eff = QR(grad_A).Q / √out,  zero B_eff.
    grad_A shape: (out, r)
    """
    r = mod.r
    if grad_A is None or grad_A.norm() < 1e-12:
        # Fallback: random Stiefel init
        Q, _ = torch.linalg.qr(torch.randn_like(grad_A))
    else:
        Q, _ = torch.linalg.qr(grad_A)                 # (out, r)
    Q = Q / (Q.shape[0] ** 0.5)

    mod.lora_A.weight.data.zero_()
    mod.lora_A.weight.data[:r, :] = Q.T                # A_param[:r, :] = A_eff.T
    mod.lora_B.weight.data.zero_()                      # zero B_eff and complement


@torch.no_grad()
def _set_B_eff_orth(mod: RiemannianLoRALinear, grad_B: torch.Tensor):
    """
    Set B_eff = QR(grad_B.T).Q.T / √in,  zero A_eff.
    grad_B shape: (r, in)
    """
    r = mod.r
    if grad_B is None or grad_B.norm() < 1e-12:
        Q, _ = torch.linalg.qr(torch.randn(grad_B.shape[1], r,
                                            dtype=grad_B.dtype, device=grad_B.device))
    else:
        Q, _ = torch.linalg.qr(grad_B.T)               # (in, r)
    Q = Q / (Q.shape[0] ** 0.5)

    mod.lora_B.weight.data.zero_()
    mod.lora_B.weight.data[:, :r] = Q                  # B_param[:, :r] = B_eff.T  (= Q)
    mod.lora_A.weight.data[:r, :] = 0.0                # zero A_eff only


# ─── main function ─────────────────────────────────────────────────────────────

def rsvd_init(model, dataloader, q: int = 2, device: str = "cuda", scale: float = 0.0):
    """
    RSVD initialization for all RiemannianLoRALinear modules in *model*.

    Args:
        model      : Model with RiemannianLoRALinear layers (must already be applied).
        dataloader : Training dataloader; the first (2*q + 1) batches are consumed.
        q          : Number of power-iteration rounds in phase 1. q=0 skips phase 1
                     and runs only the final SVD pass on the initial random state.
        device     : Device string for batch transfer.
        scale      : Multiplier for B_eff after initialization.
                     0.0 (default) → B_eff = 0, LoRA contribution starts at zero.
                     1.0           → B_eff = Vt (full gradient-aligned init).
    """
    riem_modules = [m for m in model.modules() if isinstance(m, RiemannianLoRALinear)]
    if not riem_modules:
        print("[rsvd_init] No RiemannianLoRALinear modules found — skipping.")
        return

    print(f"[rsvd_init] Initializing {len(riem_modules)} modules, q={q}, scale={scale}")
    model.train()
    data_iter = iter(dataloader)

    def _forward_backward():
        batch = next(data_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad()
        outputs = model(**batch)
        outputs.loss.backward()

    # ── Phase 1: 2*q alternating QR sub-steps ─────────────────────────────────
    # Starting state (from _init_weights): A_eff = random orthogonal, B_eff = 0
    for _ in range(q):
        # Sub-step A: B_eff = 0, A_eff = current orthogonal
        #   → ∂L/∂B_eff = A_eff.T @ ∇_ΔW  (non-zero)
        for mod in riem_modules:
            _zero_B_eff(mod)

        _forward_backward()

        for mod in riem_modules:
            grad_B = _get_grad_B_eff(mod)
            _set_B_eff_orth(mod, grad_B)    # updates B_eff, zeros A_eff

        # Sub-step B: A_eff = 0, B_eff = current orthogonal
        #   → ∂L/∂A_eff = ∇_ΔW @ B_eff.T  (non-zero)
        _forward_backward()

        for mod in riem_modules:
            grad_A = _get_grad_A_eff(mod)
            _set_A_eff_orth(mod, grad_A)    # updates A_eff, zeros B_eff

    # ── Phase 2: final SVD pass ────────────────────────────────────────────────
    # State: A_eff = orthogonal, B_eff = 0
    #   → ∂L/∂B_eff = A_eff.T @ ∇_ΔW  (non-zero)
    for mod in riem_modules:
        _zero_B_eff(mod)

    _forward_backward()

    with torch.no_grad():
        for mod in riem_modules:
            r = mod.r

            grad_B  = _get_grad_B_eff(mod)             # (r, in)
            A_eff   = mod.lora_A.weight.data[:r, :].T  # (out, r) — may be scaled by 1/√out

            if grad_B is None or grad_B.norm() < 1e-12:
                print(f"[rsvd_init] Warning: zero gradient for module {mod}, skipping SVD step.")
                continue

            # Re-orthogonalise A_eff (phase-1 divides by √out, taking it off Stiefel).
            # QR of a scaled Stiefel matrix returns the original orthogonal factor.
            A_eff_orth, _ = torch.linalg.qr(A_eff)    # (out, r) — proper Stiefel

            U, S, Vt = torch.linalg.svd(grad_B, full_matrices=False)
            # U: (r, r),  S: (r,),  Vt: (r, in)

            A_eff_new = A_eff_orth @ U  # (out, r) — product of two orthogonals → Stiefel
            B_eff_new = Vt            # (r, in)  — orthonormal rows

            # ── Store Riemannian doubled-rank representation ──────────────────
            # lora_A.weight (2r, out):
            #   [:r, :] = A_eff_new.T
            #   [r:, :] = 0
            mod.lora_A.weight.data.zero_()
            mod.lora_A.weight.data[:r, :] = A_eff_new.T

            # lora_B.weight (in, 2r):
            #   [:, :r] = (scale * B_eff_new).T
            #   [:, r:] = orthogonal complement (needed for retraction)
            mod.lora_B.weight.data.zero_()
            mod.lora_B.weight.data[:, :r] = (scale * B_eff_new).T
            # Orthogonal complement: QR of B_eff_new.T gives an (in, r) orthogonal matrix
            B_orth, _ = torch.linalg.qr(B_eff_new.T)  # (in, r)
            mod.lora_B.weight.data[:, r:] = B_orth

    model.zero_grad()
    print("[rsvd_init] Done.")


def rsvd_init_standard_lora(model, dataloader, q: int = 2, device: str = "cuda", scale: float = 0.0):
    """
    RSVD (LOI) initialization for standard PEFT LoRA modules.

    Same alternating-QR + final-SVD algorithm as rsvd_init, adapted to the
    standard (non-doubled) LoRA parameterization:
        lora_A.weight : (r, in_features)  — right factor, orthonormal rows
        lora_B.weight : (out_features, r) — left factor, starts at zero

    Algorithm (2q + 1 forward-backward passes total):

      Phase 1 — q rounds of alternating QR subspace iteration:
        Sub-step A (B = 0, A = current orthonormal rows):
          ∂L/∂B = G @ A.T   shape (out, r)    (non-zero)
          B ← QR(∂L/∂B).Q / √out             (orthonormal columns)
          A ← 0

        Sub-step B (A = 0, B = current orthonormal columns):
          ∂L/∂A = B.T @ G   shape (r, in)    (non-zero)
          A ← QR((∂L/∂A).T).Q.T / √in        (orthonormal rows)
          B ← 0

      Phase 2 — final SVD pass (A = orthonormal rows, B = 0):
        ∂L/∂B = G @ A.T   shape (out, r)
        SVD(∂L/∂B) = U S Vt
        B_new = scale * U      (left singular vectors of G in A's subspace)
        A_new = Vt @ A         (right singular vectors, stays orthonormal)

    Args:
        model      : Model with standard PEFT LoRA layers.
        dataloader : Training dataloader; the first (2*q + 1) batches are consumed.
        q          : Number of power-iteration rounds (default 2).
        device     : Device string for batch transfer.
        scale      : Multiplier for B after init.
                     0.0 (default) → B = 0, safe warm-start (subspace found, no contribution).
                     1.0           → B = U, full gradient-aligned init.
    """
    # Collect (A.weight, B.weight) pairs from standard PEFT LoRA layers.
    # Skip RiemannianLoRALinear — those are handled by rsvd_init.
    lora_pairs = []
    for module in model.modules():
        if isinstance(module, RiemannianLoRALinear):
            continue
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            for adapter_name, A_layer in module.lora_A.items():
                B_layer = module.lora_B[adapter_name]
                lora_pairs.append((A_layer.weight, B_layer.weight))

    if not lora_pairs:
        print("[rsvd_init_standard_lora] No standard PEFT LoRA modules found — skipping.")
        return

    print(f"[rsvd_init_standard_lora] Initializing {len(lora_pairs)} modules, q={q}, scale={scale}")
    model.train()
    data_iter = iter(dataloader)

    def _forward_backward():
        batch = next(data_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad()
        outputs = model(**batch)
        outputs.loss.backward()

    # Seed A with orthonormal rows, B = 0.
    with torch.no_grad():
        for A, B in lora_pairs:
            r, in_features = A.shape
            Q, _ = torch.linalg.qr(torch.randn(in_features, r, dtype=A.dtype, device=A.device))
            A.data.copy_(Q.T)   # (r, in) — orthonormal rows
            B.data.zero_()

    # ── Phase 1: 2*q alternating QR sub-steps ─────────────────────────────────
    for _ in range(q):
        # Sub-step A: B = 0, A = current orthonormal rows → update B from grad
        with torch.no_grad():
            for A, B in lora_pairs:
                B.data.zero_()

        _forward_backward()

        with torch.no_grad():
            for A, B in lora_pairs:
                if B.grad is None:
                    continue
                grad_B = B.grad.clone()                     # (out, r)
                Q, _ = torch.linalg.qr(grad_B)             # (out, r)
                B.data.copy_(Q / (Q.shape[0] ** 0.5))      # orthonormal columns
                A.data.zero_()

        # Sub-step B: A = 0, B = current orthonormal columns → update A from grad
        _forward_backward()

        with torch.no_grad():
            for A, B in lora_pairs:
                if A.grad is None:
                    continue
                grad_A = A.grad.clone()                     # (r, in)
                Q, _ = torch.linalg.qr(grad_A.T)           # (in, r)
                A.data.copy_((Q / (Q.shape[0] ** 0.5)).T)  # (r, in) orthonormal rows
                B.data.zero_()

    # ── Phase 2: final SVD pass ────────────────────────────────────────────────
    # State: A = orthonormal rows, B = 0
    with torch.no_grad():
        for A, B in lora_pairs:
            B.data.zero_()

    _forward_backward()

    with torch.no_grad():
        for A, B in lora_pairs:
            if B.grad is None:
                print("[rsvd_init_standard_lora] Warning: zero gradient, skipping SVD step.")
                continue

            grad_B = B.grad.clone()     # (out, r) = G @ A.T
            A_current = A.data.clone()  # (r, in), orthonormal rows

            if grad_B.norm() < 1e-12:
                print("[rsvd_init_standard_lora] Warning: near-zero gradient, skipping.")
                continue

            # Re-orthogonalise A (phase-1 scaling may have drifted it off orthonormality)
            Q, _ = torch.linalg.qr(A_current.T)    # (in, r)
            A_orth = Q.T                             # (r, in), orthonormal rows

            U, S, Vt = torch.linalg.svd(grad_B, full_matrices=False)
            # U: (out, r),  S: (r,),  Vt: (r, r)

            B.data.copy_(scale * U)     # (out, r) — left singular vectors
            A.data.copy_(Vt @ A_orth)   # (r, in)  — right singular vectors rotated

    model.zero_grad()
    print("[rsvd_init_standard_lora] Done.")
