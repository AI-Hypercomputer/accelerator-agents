"""PyTorch reference for TileGym FLA Chunked Gated DeltaNet (`suites/fla/cutile/linear_attention_gdn_chunk.py`).

Differentiable pure-PyTorch recurrent reference (supporting both forward and backward via
`torch.autograd`) matching the full FLA Gated DeltaNet contract in
`tests/suites/fla/test_linear_attention_gdn_chunk.py`:
    S_t = exp(g_t) * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
    o_t = (scale * q_t)^T S_t

Supported op features:
    - Training (fwd + bwd) with gradients w.r.t. `q, k, v, g, beta`, `initial_state`,
      and optional `A_log, dt_bias`.
    - Grouped-Value Attention (GVA): `q, k` have `H` heads, `v, g, beta` have `HV` heads
      (`HV % H == 0`).
    - Optional in-kernel Q/K L2 normalization (`use_qk_l2norm_in_kernel=True`, eps=1e-6).
    - Optional in-kernel beta sigmoid (`use_beta_sigmoid_in_kernel=True`) with optional
      `allow_neg_eigval=True` (scales sigmoid by 2.0).
    - Optional fused gate (`use_gate_in_kernel=True`):
      `g_step = -exp(A_log) * softplus(g + dt_bias)`.
    - Optional `state_v_first=True` (state layout `(B, HV, V, K)` instead of `(B, HV, K, V)`).
    - Optional packed variable-length sequences (`cu_seqlens`, `B == 1`).

Tensor shapes:
    q:             (B, T, H,  K)
    k:             (B, T, H,  K)
    v:             (B, T, HV, V)    (HV % H == 0)
    g:             (B, T, HV)       log-decay (or raw gate if `use_gate_in_kernel=True`)
    beta:          (B, T, HV)       step size (or raw logit if `use_beta_sigmoid_in_kernel=True`)
    initial_state: (N, HV, K, V)    optional fp32 state (`N = B`, or `len(cu_seqlens) - 1`;
                                    transposed to `(N, HV, V, K)` if `state_v_first=True`)
    returns:       `(o, final_state)` where `o` has shape `(B, T, HV, V)` in `q.dtype` and
                   `final_state` is fp32 (or `None` if `output_final_state=False`).

Precision & TileGym notes:
    - Argument order matches the TileGym op: `(q, k, v, g, beta, ...)`. Note that
      `naive_recurrent_gated_delta_rule` inside TileGym's test file uses `(q, k, v, beta, g)`.
    - TileGym tests bf16 inputs against this fp32 recurrence using RMS error ratio
      `||test - ref||_2 / ||ref||_2`: `< 2e-2` for fwd (`< 1e-2` for large K/V),
      `< 5e-2` for all backward gradients (`dq, dk, dv, dg, dbeta, dh0`).
"""

from typing import Optional

import torch
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _gdn_recurrent_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    *,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Differentiable float32 Gated DeltaNet recurrence core."""
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True.")
    if use_gate_in_kernel and A_log is None:
        raise ValueError("A_log must be provided when use_gate_in_kernel=True.")
    if q.shape[2] != k.shape[2]:
        raise ValueError(f"q and k must have the same head count, got {q.shape[2]} and {k.shape[2]}.")

    h_qk, h_v = q.shape[2], v.shape[2]
    if h_v % h_qk != 0:
        raise ValueError(f"HV ({h_v}) must be divisible by H ({h_qk}).")

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    betaf = beta.float()

    if use_qk_l2norm_in_kernel:
        qf = _l2norm(qf, eps=1e-6)
        kf = _l2norm(kf, eps=1e-6)

    if h_v != h_qk:
        group = h_v // h_qk
        qf = qf.repeat_interleave(group, dim=2)
        kf = kf.repeat_interleave(group, dim=2)

    if use_beta_sigmoid_in_kernel:
        sig_scale = 2.0 if allow_neg_eigval else 1.0
        betaf = sig_scale * torch.sigmoid(betaf)

    if use_gate_in_kernel:
        gate_in = gf + dt_bias.float() if dt_bias is not None else gf
        gf = -torch.exp(A_log.float()) * F.softplus(gate_in)

    if scale is None:
        scale = kf.shape[-1] ** -0.5

    def _run_sequence(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        gs: torch.Tensor,
        betas: torch.Tensor,
        h0: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Inputs: (B, T, HV, *) -> transpose to (B, HV, T, *)
        qs_t = qs.transpose(1, 2) * scale
        ks_t = ks.transpose(1, 2)
        vs_t = vs.transpose(1, 2)
        gs_t = gs.transpose(1, 2)
        betas_t = betas.transpose(1, 2)

        bsz, nh, seq_len, dk = ks_t.shape
        dv = vs_t.shape[-1]
        if h0 is None:
            h = qs_t.new_zeros((bsz, nh, dk, dv))
        else:
            h = h0.float()
            if state_v_first:
                h = h.transpose(-1, -2)

        outs = []
        for t in range(seq_len):
            q_t = qs_t[:, :, t]
            k_t = ks_t[:, :, t]
            v_t = vs_t[:, :, t]
            g_t = gs_t[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
            beta_t = betas_t[:, :, t].unsqueeze(-1)

            h = h * g_t
            v_mem = (h * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - v_mem) * beta_t
            h = h + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            o_t = torch.einsum("bhd,bhdm->bhm", q_t, h)
            outs.append(o_t)

        o_seq = torch.stack(outs, dim=2).transpose(1, 2)  # (B, T, HV, V)
        if state_v_first:
            h = h.transpose(-1, -2)
        return o_seq, h

    if cu_seqlens is not None:
        if qf.shape[0] != 1:
            raise ValueError(f"Batch size must be 1 when using cu_seqlens, got {qf.shape[0]}.")
        num_seqs = len(cu_seqlens) - 1
        out_parts = []
        final_states = []
        for s in range(num_seqs):
            bos = int(cu_seqlens[s].item())
            eos = int(cu_seqlens[s + 1].item())
            h0_s = None if initial_state is None else initial_state[s : s + 1]
            o_s, h_s = _run_sequence(
                qf[:, bos:eos], kf[:, bos:eos], vf[:, bos:eos], gf[:, bos:eos], betaf[:, bos:eos], h0_s
            )
            out_parts.append(o_s)
            final_states.append(h_s)
        o_out = torch.cat(out_parts, dim=1)
        final_state = torch.cat(final_states, dim=0) if output_final_state else None
        return o_out, final_state

    o_out, final_h = _run_sequence(qf, kf, vf, gf, betaf, initial_state)
    final_state = final_h if output_final_state else None
    return o_out, final_state


def linear_attention_gdn_chunk_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    *,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Differentiable reference for `linear_attention_gdn_chunk`. Returns `(o, final_state)`."""
    o_f32, final_state = _gdn_recurrent_fp32(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        cu_seqlens=cu_seqlens,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    return o_f32.to(q.dtype), final_state


def linear_attention_gdn_chunk_bwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    *,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Reference backward pass via `torch.autograd.grad`.

    Returns `(dq, dk, dv, dg, dbeta, dh0)` (with `dh0=None` when `initial_state is None`).
    """
    qr = q.detach().float().requires_grad_(True)
    kr = k.detach().float().requires_grad_(True)
    vr = v.detach().float().requires_grad_(True)
    gr = g.detach().float().requires_grad_(True)
    betar = beta.detach().float().requires_grad_(True)
    h0r = initial_state.detach().float().requires_grad_(True) if initial_state is not None else None

    o_f32, ht_f32 = _gdn_recurrent_fp32(
        q=qr,
        k=kr,
        v=vr,
        g=gr,
        beta=betar,
        scale=scale,
        initial_state=h0r,
        output_final_state=dht is not None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        cu_seqlens=cu_seqlens,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
    )

    outputs = (o_f32, ht_f32) if dht is not None else (o_f32,)
    grad_outputs = (do.float(), dht.float()) if dht is not None else (do.float(),)
    diff_inputs = (qr, kr, vr, gr, betar, h0r) if h0r is not None else (qr, kr, vr, gr, betar)
    grads = torch.autograd.grad(outputs, diff_inputs, grad_outputs=grad_outputs)

    dq, dk, dv, dg, dbeta = grads[:5]
    dh0 = grads[5] if h0r is not None else None
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype), dbeta.to(beta.dtype), dh0


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, partial tail T=96, GVA H=2/HV=4, with initial state)."""
    torch.manual_seed(0)
    b, t, h, hv, k, v = 2, 96, 2, 4, 32, 32
    dtype = torch.bfloat16

    q = torch.randn(b, t, h, k).to(dtype)
    k_t = torch.randn(b, t, h, k).to(dtype)
    v_t = torch.randn(b, t, hv, v).to(dtype)
    beta = torch.rand(b, t, hv).to(dtype)
    g = torch.rand(b, t, hv).clamp_min_(1e-6).log().to(dtype)
    initial_state = torch.randn(b, hv, k, v, dtype=torch.float32) * 0.1
    return {
        "q": q,
        "k": k_t,
        "v": v_t,
        "g": g,
        "beta": beta,
        "scale": k**-0.5,
        "initial_state": initial_state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out, final_state = linear_attention_gdn_chunk_ref(**inputs)
    assert out.shape == inputs["v"].shape and out.dtype == inputs["q"].dtype
    assert final_state is not None and final_state.shape == inputs["initial_state"].shape
    assert final_state.dtype == torch.float32
    assert torch.isfinite(out).all(), "linear_attention_gdn_chunk_ref out has non-finite values"
    assert torch.isfinite(final_state).all(), "linear_attention_gdn_chunk_ref final_state has non-finite values"
    print(
        f"linear_attention_gdn_chunk_ref fwd: out.shape={tuple(out.shape)} ({out.dtype}), "
        f"max_abs={out.abs().max().item():.4f}; final_state.shape={tuple(final_state.shape)}, "
        f"max_abs={final_state.abs().max().item():.4f}"
    )

    torch.manual_seed(1)
    do = torch.randn_like(out)
    dht = torch.randn_like(final_state) * 0.1
    dq, dk, dv, dg, dbeta, dh0 = linear_attention_gdn_chunk_bwd_ref(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["beta"],
        do,
        dht=dht,
        scale=inputs["scale"],
        initial_state=inputs["initial_state"],
        use_qk_l2norm_in_kernel=inputs["use_qk_l2norm_in_kernel"],
    )
    for name, grad, orig in (
        ("dq", dq, inputs["q"]),
        ("dk", dk, inputs["k"]),
        ("dv", dv, inputs["v"]),
        ("dg", dg, inputs["g"]),
        ("dbeta", dbeta, inputs["beta"]),
        ("dh0", dh0, inputs["initial_state"]),
    ):
        assert grad is not None and grad.shape == orig.shape, f"{name} shape mismatch"
        assert grad.dtype == orig.dtype, f"{name} dtype mismatch"
        assert torch.isfinite(grad).all(), f"{name} has non-finite values"
        assert grad.abs().max().item() > 0.0, f"{name} is all zero"
        print(f"linear_attention_gdn_chunk_bwd_ref {name}: shape={tuple(grad.shape)}, max_abs={grad.abs().max().item():.4f}")

    # Also verify fused gate + beta sigmoid + allow_neg_eigval + state_v_first
    torch.manual_seed(2)
    b, t, h, k, v = 1, 33, 2, 16, 16
    q2 = torch.randn(b, t, h, k, dtype=torch.bfloat16)
    k2 = torch.randn(b, t, h, k, dtype=torch.bfloat16)
    v2 = torch.randn(b, t, h, v, dtype=torch.bfloat16)
    g_raw = torch.rand(b, t, h, dtype=torch.bfloat16)
    beta_raw = torch.randn(b, t, h, dtype=torch.bfloat16)
    a_log = torch.randn(h, dtype=torch.float32)
    dt_bias = torch.randn(h, dtype=torch.float32)
    h0_vf = torch.randn(b, h, v, k, dtype=torch.float32) * 0.1
    o2, ht2 = linear_attention_gdn_chunk_ref(
        q2,
        k2,
        v2,
        g_raw,
        beta_raw,
        initial_state=h0_vf,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=True,
        state_v_first=True,
        use_gate_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
    )
    assert ht2.shape == (b, h, v, k) and torch.isfinite(o2).all() and torch.isfinite(ht2).all()
    print(f"linear_attention_gdn_chunk_ref (fused gate+sigmoid+v_first): max_abs={o2.abs().max().item():.4f}")
