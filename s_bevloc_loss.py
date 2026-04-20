import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftCosLoss(nn.Module):
    def __init__(self, tau=0.1, eps=1e-6):
        super().__init__()
        self.tau = float(tau)
        self.eps = float(eps)

    def forward(self, query_desc, positive_desc, negative_desc):
        if negative_desc.ndim != 3:
            raise ValueError(
                f'negative_desc must have shape [B, M, D], got {tuple(negative_desc.shape)}'
            )

        positive_sim = torch.sum(query_desc * positive_desc, dim=1, keepdim=True)
        negative_sim = torch.sum(query_desc.unsqueeze(1) * negative_desc, dim=2)

        diff = negative_sim - positive_sim
        losses = F.softplus(diff / self.tau) * self.tau
        hardest_losses, _ = torch.max(losses, dim=1)
        loss = hardest_losses.mean()

        stats = {
            'positive_sim': float(positive_sim.mean().detach().cpu()),
            'negative_sim': float(negative_sim.mean().detach().cpu()),
            'hardest_negative_sim': float(negative_sim.max(dim=1).values.mean().detach().cpu()),
        }
        return loss, stats
