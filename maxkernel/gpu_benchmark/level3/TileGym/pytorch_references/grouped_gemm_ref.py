"""PyTorch reference for TileGym suites/unsloth grouped_gemm (ragged MoE grouped GEMM, fwd + bwd).

Computes per-expert matrix multiplication Y_e = X_e @ W_e^T over contiguous ragged token slices
defined by m_sizes, with optional input gather (permute_x) or output scatter (permute_y):
    - Default (permute_x=False, permute_y=False):
        X is pre-grouped in expert order; Y[off_e : off_e + m_e] = X[off_e : off_e + m_e] @ W[e]^T
    - permute_x=True (first MoE GEMM):
        X_grouped[i] = X[gather_indices[i] // topk]; Y is stored in expert-grouped order
    - permute_y=True (second MoE GEMM):
        X is in expert-grouped order; Y[gather_indices[i]] = Y_grouped[i]

Backward (via torch.autograd):
    dX_e = dY_e @ W_e          (accumulated across topk slots when permute_x=True)
    dW_e = dY_e^T @ X_e        (zeros for experts with m_sizes[e] == 0)

Shapes:
    X:              (total_tokens, K) — or (num_tokens, K) when permute_x=True where total_tokens = num_tokens * topk
    W:              (num_experts, N, K) or flattened (num_experts * N, K)
    m_sizes:        (num_experts,), int32/int64 token counts per expert (sum(m_sizes) == total_tokens)
    topk:           int, number of experts routed per token
    gather_indices: optional (total_tokens,) int32/int64 permutation indices (required if permute_x or permute_y)
    output Y:       (total_tokens, N), dtype X.dtype

Precision:
    Accumulates per-expert GEMMs in float32 and casts output back to X.dtype (matching cuTile
    ct.mma float32 accumulation).
"""

from typing import Optional, Tuple

import torch


def grouped_gemm_ref(
    X: torch.Tensor,
    W: torch.Tensor,
    m_sizes: torch.Tensor,
    topk: int = 1,
    gather_indices: Optional[torch.Tensor] = None,
    permute_x: bool = False,
    permute_y: bool = False,
) -> torch.Tensor:
    """Differentiable pure-PyTorch reference for TileGym unsloth grouped_gemm."""
    if permute_x and permute_y:
        raise ValueError("Cannot set both permute_x=True and permute_y=True")
    if (permute_x or permute_y) and gather_indices is None:
        raise ValueError("gather_indices is required when permute_x or permute_y is True")

    num_experts = int(m_sizes.numel())
    X_2d = X.reshape(-1, X.shape[-1])
    K = X_2d.shape[1]
    if W.ndim == 3:
        N = W.shape[1]
        W_3d = W
    else:
        N = W.shape[0] // num_experts
        W_3d = W.reshape(num_experts, N, K)

    if permute_x:
        assert gather_indices is not None
        g_idx = gather_indices.reshape(-1).long()
        X_grouped = X_2d[g_idx // topk]
    else:
        X_grouped = X_2d

    sizes = [int(m) for m in m_sizes.reshape(-1).tolist()]
    total_tokens = sum(sizes)
    if total_tokens == 0:
        return torch.empty((0, N), device=X.device, dtype=X.dtype)

    out_chunks = []
    offset = 0
    W_f = W_3d.float()
    X_f = X_grouped.float()
    for e, m in enumerate(sizes):
        if m > 0:
            out_chunks.append(X_f[offset : offset + m] @ W_f[e].t())
            offset += m

    Y_grouped = torch.cat(out_chunks, dim=0)

    if permute_y:
        assert gather_indices is not None
        g_idx = gather_indices.reshape(-1).long()
        Y_scattered = torch.zeros_like(Y_grouped).index_copy(0, g_idx, Y_grouped)
        return Y_scattered.to(X.dtype)

    return Y_grouped.to(X.dtype)


def grouped_gemm_bwd_ref(
    dY: torch.Tensor,
    X: torch.Tensor,
    W: torch.Tensor,
    m_sizes: torch.Tensor,
    topk: int = 1,
    gather_indices: Optional[torch.Tensor] = None,
    permute_x: bool = False,
    permute_y: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (dX, dW) via torch.autograd in float32, cast back to (X.dtype, W.dtype)."""
    X_p = X.detach().float().requires_grad_(True)
    W_p = W.detach().float().requires_grad_(True)
    Y = grouped_gemm_ref(
        X_p,
        W_p,
        m_sizes,
        topk=topk,
        gather_indices=gather_indices,
        permute_x=permute_x,
        permute_y=permute_y,
    )
    dX, dW = torch.autograd.grad(Y, (X_p, W_p), grad_outputs=dY.float())
    return dX.to(X.dtype), dW.to(W.dtype)


def get_inputs(
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Return deterministic CPU inputs with ragged expert sizes (including zero-token experts)."""
    torch.manual_seed(0)
    m_sizes = torch.tensor([32, 0, 16, 24, 8, 16, 0, 32], dtype=torch.int32)
    num_experts = int(m_sizes.numel())
    total_tokens = int(m_sizes.sum().item())  # 128
    N, K, topk = 128, 64, 2
    X = torch.randn(total_tokens, K, dtype=dtype) * 0.1
    W = torch.randn(num_experts, N, K, dtype=dtype) * 0.1
    gather_indices = torch.arange(total_tokens, dtype=torch.int32)
    return X, W, m_sizes, topk, gather_indices


if __name__ == "__main__":
    X, W, m_sizes, topk, gather_indices = get_inputs()
    X_req = X.detach().clone().requires_grad_(True)
    W_req = W.detach().clone().requires_grad_(True)
    Y = grouped_gemm_ref(X_req, W_req, m_sizes, topk=topk, gather_indices=gather_indices)
    assert Y.shape == (X.shape[0], W.shape[1]) and Y.dtype == X.dtype
    assert torch.isfinite(Y).all() and Y.abs().max().item() > 0.0

    torch.manual_seed(1)
    dY = torch.randn_like(Y) * 0.1
    Y.backward(dY)
    assert X_req.grad is not None and W_req.grad is not None
    assert torch.isfinite(X_req.grad).all() and X_req.grad.abs().max().item() > 0.0
    assert torch.isfinite(W_req.grad).all() and W_req.grad.abs().max().item() > 0.0
    # Zero-token experts (indices 1 and 6) must have exact zero dW
    assert (W_req.grad[1] == 0).all() and (W_req.grad[6] == 0).all()

    dX_bwd, dW_bwd = grouped_gemm_bwd_ref(dY, X, W, m_sizes, topk=topk, gather_indices=gather_indices)
    torch.testing.assert_close(X_req.grad.float(), dX_bwd.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(W_req.grad.float(), dW_bwd.float(), rtol=2e-2, atol=2e-2)

    # Also verify permute_x=True and permute_y=True modes (forward + backward)
    perm = torch.randperm(X.shape[0], dtype=torch.int32)
    num_orig_tokens = X.shape[0] // topk
    X_orig = (torch.randn(num_orig_tokens, X.shape[1], dtype=X.dtype) * 0.1).requires_grad_(True)
    W_px = W.detach().clone().requires_grad_(True)
    Y_px = grouped_gemm_ref(X_orig, W_px, m_sizes, topk=topk, gather_indices=perm, permute_x=True)
    Y_px.backward(dY)
    assert torch.isfinite(Y_px).all() and torch.isfinite(X_orig.grad).all() and X_orig.grad.abs().max().item() > 0.0

    X_py = X.detach().clone().requires_grad_(True)
    W_py = W.detach().clone().requires_grad_(True)
    Y_py = grouped_gemm_ref(X_py, W_py, m_sizes, topk=topk, gather_indices=perm, permute_y=True)
    Y_py.backward(dY)
    assert torch.isfinite(Y_py).all() and torch.isfinite(X_py.grad).all() and X_py.grad.abs().max().item() > 0.0

    print(
        f"grouped_gemm_ref OK: Y={tuple(Y.shape)} max_abs={Y.abs().max().item():.6f}, "
        f"dX={tuple(X_req.grad.shape)} max_abs={X_req.grad.abs().max().item():.6f}, "
        f"dW={tuple(W_req.grad.shape)} max_abs={W_req.grad.abs().max().item():.6f}"
    )
