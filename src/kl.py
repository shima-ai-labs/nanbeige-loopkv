"""Full-vocab KL analytic backward helpers.

The 166K-vocab softmax graph is too large to differentiate with autograd at
long sequence lengths, so the training scripts compute dL/d(student hidden)
in chunks and call ``h_student.backward(grad_h)`` manually.

There are two directions:

* Forward KL (teacher || student), used by the offline Stage 1/2 distillation:
  ``L = sum_v q_v (log q_v - log p_v)``, gradient ``p - q``.
* Reverse KL (student || teacher), used by Stage 3 on-policy distillation:
  ``L = sum_v p_v (log p_v - log q_v)``, gradient
  ``p_v (log p_v - log q_v - L)``.

Both helpers return per-token averages over the weighted positions, and both
scale the gradient by ``grad_scale`` (pass ``1.0 / grad_accum`` when
accumulating).
"""

from typing import Optional

import torch
import torch.nn.functional as F


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> float:
    return (values * weights).sum().item()


def online_full_vocab_kl_analytic_backward(
    teacher_lm_head,
    student_lm_head,
    h_teacher: torch.Tensor,   # [1, L, H] detached
    h_student: torch.Tensor,   # [1, L, H] requires_grad
    targets: Optional[torch.Tensor],  # [L-1] or None when ce_weight == 0
    pos_weights: torch.Tensor,  # [L-1]
    ce_weight: float = 0.05,
    hidden_cos_weight: float = 0.10,
    lm_chunk: int = 1024,
    grad_scale: float = 1.0,
):
    """Exact analytic dL/d(s_logits) for forward KL (teacher || student) + CE.

    Kept here so Stage 3 replay batches share the same implementation as the
    Stage 2 scripts.
    """
    n_pos = pos_weights.shape[0]
    w_sum = pos_weights.sum().clamp(min=1e-6)
    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)
    w_mat = student_lm_head.weight
    total_kl = 0.0
    total_ce = 0.0
    total_cos = 0.0

    for s in range(0, n_pos, lm_chunk):
        e = min(n_pos, s + lm_chunk)
        wp = pos_weights[s:e]
        if wp.sum().item() <= 0:
            continue
        with torch.no_grad():
            t_logits = teacher_lm_head(h_teacher[:, s:e, :]).squeeze(0).float()
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_prob = t_logp.exp()

            s_logits = student_lm_head(h_det[:, s:e, :].squeeze(0)).float()
            s_logp = F.log_softmax(s_logits, dim=-1)
            s_prob = s_logp.exp()

            kl_vec = (t_prob * (t_logp - s_logp)).sum(dim=-1)
            total_kl += _weighted_mean(kl_vec, wp)

            # Exact d/d(s_logits) [ forward KL + ce_weight * CE ]
            d_sl = s_prob - t_prob
            if ce_weight > 0:
                if targets is None:
                    raise ValueError("targets are required when ce_weight > 0")
                tgt = targets[s:e]
                ce_vec = -s_logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                total_ce += _weighted_mean(ce_vec, wp)
                d_sl = d_sl + ce_weight * s_prob
                row_idx = torch.arange(e - s, device=d_sl.device)
                d_sl[row_idx, tgt] -= ce_weight
            d_sl *= (wp / w_sum * grad_scale).unsqueeze(-1)
            gh = d_sl.to(w_mat.dtype) @ w_mat

        if hidden_cos_weight > 0:
            hc = h_det[:, s:e, :].squeeze(0).clone().requires_grad_(True)
            cos_vec = 1.0 - F.cosine_similarity(
                hc.float(), h_teacher[:, s:e, :].squeeze(0).float(), dim=-1
            )
            total_cos += _weighted_mean(cos_vec, wp)
            (hidden_cos_weight * (cos_vec * wp).sum() / w_sum * grad_scale).backward()
            grad_h[:, s:e, :] = gh + hc.grad.to(grad_h.dtype)
        else:
            grad_h[:, s:e, :] = gh.to(grad_h.dtype)

    h_student.backward(grad_h)
    w_s = w_sum.item()
    return total_kl / w_s, total_ce / w_s, total_cos / w_s


def online_reverse_kl_analytic_backward(
    teacher_lm_head,
    student_lm_head,
    h_teacher: torch.Tensor,   # [1, L, H] detached
    h_student: torch.Tensor,   # [1, L, H] requires_grad
    targets: Optional[torch.Tensor],  # [L-1] or None when ce_weight == 0
    pos_weights: torch.Tensor,  # [L-1]
    ce_weight: float = 0.0,
    lm_chunk: int = 1024,
    grad_scale: float = 1.0,
    top_k: int = 0,
    fkl_weight: float = 0.0,
):
    """Exact analytic dL/d(s_logits) for reverse KL (student || teacher).

    Per-token loss ``L_j = sum_v p_j(v) * (log p_j(v) - log p_t(v))`` with
    ``p = softmax(student_logits)``, ``p_t = softmax(teacher_logits)``.
    Because ``log p_t`` does not depend on the student logits,

        dL_j / dz_{j,k} = p_{j,k} * (log p_{j,k} - log p_{t,k} - L_j).

    Optional stability extensions (backward compatible when left at defaults):
      * ``top_k > 0``: Local Support Matching (LSM). Renormalize both teacher
        and student distributions over the teacher's top-``top_k`` tokens per
        position before computing reverse KL (and optional forward KL). Tokens
        outside the teacher top-K receive zero KL gradient, preventing noisy
        penalties under large SWA-vs-full-attention divergence.
      * ``fkl_weight > 0``: blend in forward KL (teacher || student) with
        weight ``fkl_weight`` (total KL = ``(1 - fkl_weight) * rKL + fkl_weight * fKL``),
        providing a directional pull when the student diverges past window ``W``.

    The weighted objective is ``sum_j w_j L_j / sum_j w_j``; the gradient is
    additionally multiplied by ``grad_scale``.

    When ``ce_weight > 0`` the token-level cross-entropy term is added with
    gradient ``ce_weight * (p - one_hot(target))`` over the full vocabulary.

    Returns ``(mean_reverse_kl, mean_ce)`` over weighted positions.
    """
    n_pos = pos_weights.shape[0]
    w_sum = pos_weights.sum().clamp(min=1e-6)
    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)
    w_mat = student_lm_head.weight
    total_kl = 0.0
    total_ce = 0.0
    rkl_w = 1.0 - float(fkl_weight)
    fkl_w = float(fkl_weight)
    use_topk = top_k is not None and int(top_k) > 0

    for s in range(0, n_pos, lm_chunk):
        e = min(n_pos, s + lm_chunk)
        wp = pos_weights[s:e]
        if wp.sum().item() <= 0:
            continue
        with torch.no_grad():
            t_logits = teacher_lm_head(h_teacher[:, s:e, :]).squeeze(0).float()
            s_logits = student_lm_head(h_det[:, s:e, :].squeeze(0)).float()
            vocab = t_logits.shape[-1]

            if use_topk and int(top_k) < vocab:
                k = int(top_k)
                t_top_vals, top_idx = torch.topk(t_logits, k, dim=-1)
                s_top_vals = s_logits.gather(dim=-1, index=top_idx)
                t_top_logp = F.log_softmax(t_top_vals, dim=-1)
                s_top_logp = F.log_softmax(s_top_vals, dim=-1)
                s_top_prob = s_top_logp.exp()

                kl_vec = (s_top_prob * (s_top_logp - t_top_logp)).sum(dim=-1)
                total_kl += _weighted_mean(kl_vec, wp)

                d_top = rkl_w * (s_top_prob * (s_top_logp - t_top_logp - kl_vec.unsqueeze(-1)))
                if fkl_w != 0.0:
                    t_top_prob = t_top_logp.exp()
                    d_top = d_top + fkl_w * (s_top_prob - t_top_prob)

                d_sl = torch.zeros_like(s_logits)
                d_sl.scatter_(dim=-1, index=top_idx, src=d_top)
                if ce_weight > 0:
                    if targets is None:
                        raise ValueError("targets are required when ce_weight > 0")
                    s_logp = F.log_softmax(s_logits, dim=-1)
                    s_prob = s_logp.exp()
                    tgt = targets[s:e]
                    ce_vec = -s_logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                    total_ce += _weighted_mean(ce_vec, wp)
                    d_sl = d_sl + ce_weight * s_prob
                    row_idx = torch.arange(e - s, device=d_sl.device)
                    d_sl[row_idx, tgt] -= ce_weight
            else:
                t_logp = F.log_softmax(t_logits, dim=-1)
                s_logp = F.log_softmax(s_logits, dim=-1)
                s_prob = s_logp.exp()

                # Per-token reverse KL: E_p[log p - log q].
                kl_vec = (s_prob * (s_logp - t_logp)).sum(dim=-1)
                total_kl += _weighted_mean(kl_vec, wp)

                # Exact d/d(s_logits) [ (1 - fkl_w) * reverse KL + fkl_w * forward KL ].
                d_sl = rkl_w * (s_prob * (s_logp - t_logp - kl_vec.unsqueeze(-1)))
                if fkl_w != 0.0:
                    t_prob = t_logp.exp()
                    d_sl = d_sl + fkl_w * (s_prob - t_prob)
                if ce_weight > 0:
                    if targets is None:
                        raise ValueError("targets are required when ce_weight > 0")
                    tgt = targets[s:e]
                    ce_vec = -s_logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                    total_ce += _weighted_mean(ce_vec, wp)
                    d_sl = d_sl + ce_weight * s_prob
                    row_idx = torch.arange(e - s, device=d_sl.device)
                    d_sl[row_idx, tgt] -= ce_weight
            d_sl *= (wp / w_sum * grad_scale).unsqueeze(-1)
            gh = d_sl.to(w_mat.dtype) @ w_mat

        grad_h[:, s:e, :] = gh.to(grad_h.dtype)

    h_student.backward(grad_h)
    w_s = w_sum.item()
    return total_kl / w_s, total_ce / w_s
