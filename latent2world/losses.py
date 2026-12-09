"""Training objectives: L = L_action + lambda * L_transition (paper Eq. 5).
"""
import torch
import torch.nn.functional as F


def action_loss(action_logits, target):
    """L_action (Eq. 2): cross-entropy over the K candidate scores; `target` is the position in the prompt."""
    y = torch.tensor([target], device=action_logits.device)
    return F.cross_entropy(action_logits.unsqueeze(0), y)


class MemoryBank:
    """FIFO bank of the (z_next, z_now) pairs of the `size` most recent examples; both serve as negatives."""

    def __init__(self, size=192):
        self.size = size
        self.z_next, self.z_now = [], []

    def __len__(self):
        return len(self.z_next)

    def negatives(self):
        if not self.z_next:
            return []
        return [torch.stack(self.z_next), torch.stack(self.z_now)]

    def push(self, z_next, z_now):
        self.z_next.append(F.normalize(z_next, dim=-1).detach())
        self.z_now.append(F.normalize(z_now, dim=-1).detach())
        if len(self.z_next) > self.size:
            self.z_next.pop(0)
            self.z_now.pop(0)


def contrastive_transition_loss(z_hat, z_next, z_now, bank=None, tau=0.07):
    """L_transition (Eq. 4): InfoNCE, anchor z_hat, positive z_next, negatives {z_now} + bank.

    z_now as a negative penalises copying the current state. The bank is only read: push after the loss.
    """
    e = F.normalize(z_hat, dim=-1)
    pos = F.normalize(z_next, dim=-1)
    negs = [F.normalize(z_now, dim=-1).unsqueeze(0)]
    if bank is not None:
        negs += bank.negatives()
    cand = torch.cat([pos.unsqueeze(0)] + negs, 0)             # row 0 is the positive
    logits = (e.unsqueeze(0) @ cand.T) / tau
    return F.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device=logits.device))


def cosine_transition_loss(z_hat, z_next):
    """Ablation (Group III): 1 - cos(z_hat, z_next), no negatives."""
    return 1 - (F.normalize(z_hat, dim=-1) * F.normalize(z_next, dim=-1)).sum()
