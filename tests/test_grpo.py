"""Unit tests for Stage 3B GRPO analytic backward (clipped surrogate + reverse KL)."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from stage3_grpo import online_grpo_analytic_backward


def _make_case(seed=0, n_pos=37, hidden=16, vocab=53):
    torch.manual_seed(seed)
    teacher_head = torch.nn.Linear(hidden, vocab, bias=False)
    student_head = torch.nn.Linear(hidden, vocab, bias=False)
    old_head = torch.nn.Linear(hidden, vocab, bias=False)
    h_ref = torch.randn(1, n_pos, hidden) * 0.5
    h_student = (torch.randn(1, n_pos, hidden) * 0.5).requires_grad_(True)
    targets = torch.randint(0, vocab, (n_pos,))
    pos_weights = torch.rand(n_pos)
    pos_weights[3] = 0.0
    pos_weights[10] = 0.0
    old_logp_targets = F.log_softmax(old_head(h_ref).squeeze(0).float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).detach()
    advantages = [0.9, -0.7, 1.4, 0.0, -1.1]
    return teacher_head, student_head, old_head, h_ref, h_student, targets, pos_weights, old_logp_targets, advantages


def test_grpo_gradient_matches_autograd():
    (teacher_head, student_head, old_head, h_ref, h_student,
     targets, pos_weights, old_logp_targets, advantages) = _make_case(seed=1)

    for adv_i in advantages:
        beta = 0.03
        clip_eps = 0.2
        grad_scale = 0.5

        # Autograd reference.
        h_ref_copy = h_ref.detach().clone()
        h_analytic = h_student.detach().clone().requires_grad_(True)

        s_logits = student_head(h_analytic).squeeze(0).float()
        s_logp = F.log_softmax(s_logits, dim=-1)
        r_logits = teacher_head(h_ref_copy).squeeze(0).float()
        r_logp = F.log_softmax(r_logits, dim=-1)
        cur_tok = s_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ratio = (cur_tok - old_logp_targets).exp()
        clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
        min_obj = torch.minimum(ratio * adv_i, clipped * adv_i)
        kl_vec = (s_logp.exp() * (s_logp - r_logp)).sum(dim=-1)
        w_sum = pos_weights.sum().clamp(min=1e-6)
        loss = (((-min_obj) + beta * kl_vec) * pos_weights).sum() / w_sum * grad_scale
        loss.backward()

        h_grad = h_analytic.detach().clone().requires_grad_(True)
        st = online_grpo_analytic_backward(
            student_head, teacher_head, h_ref_copy, h_grad, targets,
            pos_weights, old_logp_targets, advantage=float(adv_i),
            beta=beta, clip_eps=clip_eps, lm_chunk=7, grad_scale=grad_scale,
        )
        max_diff = (h_grad.grad - h_analytic.grad).abs().max().item()
        assert max_diff < 1e-5, f"adv={adv_i} max_diff={max_diff}"
        print(f"GRPO adv={adv_i:+.1f}: policy_loss={st['policy_loss']:.6f} kl={st['kl']:.6f} max_diff={max_diff:.2e}")

        # Stats should also match the autograd reference.
        assert abs(st["policy_loss"] - (-min_obj * pos_weights).sum().item() / w_sum.item()) < 1e-5
        assert abs(st["kl"] - (kl_vec * pos_weights).sum().item() / w_sum.item()) < 1e-5
        assert 0.0 <= st["clip_frac"] <= 1.0
        assert st["mean_ratio"] > 0.0


def test_grpo_zero_weights_skip():
    (teacher_head, student_head, old_head, h_ref, h_student,
     targets, pos_weights, old_logp_targets, _) = _make_case(seed=2)
    pos_weights = torch.zeros_like(pos_weights)
    h_analytic = h_student.detach().clone().requires_grad_(True)
    st = online_grpo_analytic_backward(
        teacher_head, student_head, h_ref, h_analytic, targets,
        pos_weights, old_logp_targets, advantage=1.0,
        beta=0.03, clip_eps=0.2, lm_chunk=5, grad_scale=1.0,
    )
    # Zero-weight positions must not contribute any gradient.
    assert h_analytic.grad is None or h_analytic.grad.abs().max().item() < 1e-6
    assert all(v == 0.0 for v in st.values())
    print("GRPO zero weights: skipped cleanly")


if __name__ == "__main__":
    test_grpo_gradient_matches_autograd()
    test_grpo_zero_weights_skip()
    print("all GRPO tests passed")