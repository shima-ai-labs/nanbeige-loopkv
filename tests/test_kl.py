"""Unit tests for full-vocab KL analytic backward functions."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kl import online_full_vocab_kl_analytic_backward, online_reverse_kl_analytic_backward


def _make_case(seed=0, n_pos=37, hidden=16, vocab=53):
    torch.manual_seed(seed)
    teacher_head = torch.nn.Linear(hidden, vocab, bias=False)
    student_head = torch.nn.Linear(hidden, vocab, bias=False)
    h_teacher = torch.randn(1, n_pos, hidden) * 0.5
    h_student = (torch.randn(1, n_pos, hidden) * 0.5).requires_grad_(True)
    targets = torch.randint(0, vocab, (n_pos,))
    pos_weights = torch.rand(n_pos)
    # Make some positions zero-weight to exercise the skip path.
    pos_weights[3] = 0.0
    pos_weights[10] = 0.0
    return teacher_head, student_head, h_teacher, h_student, targets, pos_weights


def _ref_reverse_kl(student_head, h_teacher, h_student, teacher_head, pos_weights, ce_weight):
    t_logp = F.log_softmax(teacher_head(h_teacher).squeeze(0).float(), dim=-1)
    s_logp = F.log_softmax(student_head(h_student).squeeze(0).float(), dim=-1)
    s_prob = s_logp.exp()
    kl = (s_prob * (s_logp - t_logp)).sum(dim=-1)
    w_sum = pos_weights.sum().clamp(min=1e-6)
    loss = (kl * pos_weights).sum() / w_sum
    if ce_weight > 0:
        tgt = _ref_reverse_kl.targets
        ce = -s_logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        loss = loss + ce_weight * (ce * pos_weights).sum() / w_sum
    return loss


def test_reverse_kl_gradient_matches_autograd():
    (teacher_head, student_head, h_teacher, h_student,
     targets, pos_weights) = _make_case(seed=1)

    h_ref = h_student.detach().clone().requires_grad_(True)
    loss = _ref_reverse_kl(student_head, h_teacher, h_ref, teacher_head, pos_weights, 0.0)
    loss.backward()

    h_analytic = h_student.detach().clone().requires_grad_(True)
    kl_val, ce_val = online_reverse_kl_analytic_backward(
        teacher_head, student_head, h_teacher, h_analytic,
        targets, pos_weights, ce_weight=0.0, lm_chunk=7, grad_scale=1.0,
    )

    assert ce_val == 0.0
    assert abs(kl_val - loss.item()) < 1e-5, (kl_val, loss.item())
    max_diff = (h_analytic.grad - h_ref.grad).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"
    print(f"reverse KL: kl={kl_val:.6f} max_diff={max_diff:.2e}")


def test_reverse_kl_gradient_with_ce_and_grad_scale():
    (teacher_head, student_head, h_teacher, h_student,
     targets, pos_weights) = _make_case(seed=2)
    ce_weight = 0.05
    grad_scale = 0.5

    h_ref = h_student.detach().clone().requires_grad_(True)
    _ref_reverse_kl.targets = targets
    loss = _ref_reverse_kl(student_head, h_teacher, h_ref, teacher_head, pos_weights, ce_weight)
    loss.backward()

    h_analytic = h_student.detach().clone().requires_grad_(True)
    kl_val, ce_val = online_reverse_kl_analytic_backward(
        teacher_head, student_head, h_teacher, h_analytic,
        targets, pos_weights, ce_weight=ce_weight, lm_chunk=5, grad_scale=grad_scale,
    )

    max_diff = (h_analytic.grad - grad_scale * h_ref.grad).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"
    print(f"reverse KL + CE: kl={kl_val:.6f} ce={ce_val:.6f} max_diff={max_diff:.2e}")


def test_forward_kl_gradient_matches_autograd():
    (teacher_head, student_head, h_teacher, h_student,
     targets, pos_weights) = _make_case(seed=3)
    ce_weight = 0.1
    grad_scale = 1.0 / 3.0

    h_ref = h_student.detach().clone().requires_grad_(True)
    t_logp = F.log_softmax(teacher_head(h_teacher).squeeze(0).float(), dim=-1)
    t_prob = t_logp.exp()
    s_logp = F.log_softmax(student_head(h_ref).squeeze(0).float(), dim=-1)
    w_sum = pos_weights.sum().clamp(min=1e-6)
    kl = (t_prob * (t_logp - s_logp)).sum(dim=-1)
    ce = -s_logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    loss = ((kl + ce_weight * ce) * pos_weights).sum() / w_sum
    loss.backward()

    h_analytic = h_student.detach().clone().requires_grad_(True)
    kl_val, ce_val, _ = online_full_vocab_kl_analytic_backward(
        teacher_head, student_head, h_teacher, h_analytic,
        targets, pos_weights, ce_weight=ce_weight, hidden_cos_weight=0.0,
        lm_chunk=6, grad_scale=grad_scale,
    )

    max_diff = (h_analytic.grad - grad_scale * h_ref.grad).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"
    print(f"forward KL: kl={kl_val:.6f} ce={ce_val:.6f} max_diff={max_diff:.2e}")


def test_reverse_kl_zero_when_identical():
    teacher_head, _, h_teacher, _, targets, pos_weights = _make_case(seed=4)
    # Deep-copy head so the student logits equal the teacher logits exactly.
    student_head = torch.nn.Linear(teacher_head.in_features, teacher_head.out_features, bias=False)
    student_head.load_state_dict(teacher_head.state_dict())
    h_student = h_teacher.clone().requires_grad_(True)
    kl_val, _ = online_reverse_kl_analytic_backward(
        teacher_head, student_head, h_teacher, h_student,
        targets, pos_weights, ce_weight=0.0, lm_chunk=16,
    )
    assert 0.0 <= kl_val < 1e-6, kl_val
    assert h_student.grad.abs().max().item() < 1e-5
    print(f"identical distribution: kl={kl_val:.2e}")


def test_reverse_kl_topk_and_hybrid_match_autograd():
    (teacher_head, student_head, h_teacher, h_student,
     targets, pos_weights) = _make_case(seed=5, n_pos=29, hidden=16, vocab=53)
    top_k = 11
    fkl_weight = 0.25
    ce_weight = 0.05
    grad_scale = 0.5

    h_ref = h_student.detach().clone().requires_grad_(True)
    t_logits = teacher_head(h_teacher).squeeze(0).float()
    s_logits = student_head(h_ref).squeeze(0).float()
    t_top_vals, top_idx = torch.topk(t_logits, top_k, dim=-1)
    s_top_vals = s_logits.gather(dim=-1, index=top_idx)
    t_top_logp = F.log_softmax(t_top_vals, dim=-1)
    t_top_prob = t_top_logp.exp()
    s_top_logp = F.log_softmax(s_top_vals, dim=-1)
    s_top_prob = s_top_logp.exp()
    rkl = (s_top_prob * (s_top_logp - t_top_logp)).sum(dim=-1)
    fkl = (t_top_prob * (t_top_logp - s_top_logp)).sum(dim=-1)
    s_logp_full = F.log_softmax(s_logits, dim=-1)
    ce = -s_logp_full.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    w_sum = pos_weights.sum().clamp(min=1e-6)
    loss = (((1.0 - fkl_weight) * rkl + fkl_weight * fkl + ce_weight * ce) * pos_weights).sum() / w_sum
    loss.backward()

    h_analytic = h_student.detach().clone().requires_grad_(True)
    kl_val, ce_val = online_reverse_kl_analytic_backward(
        teacher_head, student_head, h_teacher, h_analytic,
        targets, pos_weights, ce_weight=ce_weight, lm_chunk=6,
        grad_scale=grad_scale, top_k=top_k, fkl_weight=fkl_weight,
    )

    ref_rkl = ((rkl * pos_weights).sum() / w_sum).item()
    ref_ce = ((ce * pos_weights).sum() / w_sum).item()
    assert abs(kl_val - ref_rkl) < 1e-5, (kl_val, ref_rkl)
    assert abs(ce_val - ref_ce) < 1e-5, (ce_val, ref_ce)
    max_diff = (h_analytic.grad - grad_scale * h_ref.grad).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"
    print(f"reverse KL topk+hybrid: kl={kl_val:.6f} ce={ce_val:.6f} max_diff={max_diff:.2e}")


def test_reverse_kl_full_hybrid_matches_autograd():
    (teacher_head, student_head, h_teacher, h_student,
     targets, pos_weights) = _make_case(seed=6, n_pos=23, hidden=16, vocab=53)
    fkl_weight = 0.3

    h_ref = h_student.detach().clone().requires_grad_(True)
    t_logp = F.log_softmax(teacher_head(h_teacher).squeeze(0).float(), dim=-1)
    t_prob = t_logp.exp()
    s_logp = F.log_softmax(student_head(h_ref).squeeze(0).float(), dim=-1)
    s_prob = s_logp.exp()
    rkl = (s_prob * (s_logp - t_logp)).sum(dim=-1)
    fkl = (t_prob * (t_logp - s_logp)).sum(dim=-1)
    w_sum = pos_weights.sum().clamp(min=1e-6)
    loss = (((1.0 - fkl_weight) * rkl + fkl_weight * fkl) * pos_weights).sum() / w_sum
    loss.backward()

    h_analytic = h_student.detach().clone().requires_grad_(True)
    kl_val, _ = online_reverse_kl_analytic_backward(
        teacher_head, student_head, h_teacher, h_analytic,
        targets, pos_weights, ce_weight=0.0, lm_chunk=8,
        grad_scale=1.0, top_k=0, fkl_weight=fkl_weight,
    )
    max_diff = (h_analytic.grad - h_ref.grad).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"
    print(f"reverse KL full hybrid: kl={kl_val:.6f} max_diff={max_diff:.2e}")


if __name__ == "__main__":
    test_reverse_kl_gradient_matches_autograd()
    test_reverse_kl_gradient_with_ce_and_grad_scale()
    test_forward_kl_gradient_matches_autograd()
    test_reverse_kl_zero_when_identical()
    test_reverse_kl_topk_and_hybrid_match_autograd()
    test_reverse_kl_full_hybrid_matches_autograd()
    print("all KL tests passed")
