import torch
from torch import nn
import torch.nn.functional as F


class AstreaRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_routed_experts
        self.top_k = config.num_active_routed_experts
        self.jitter = config.router_jitter
        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)

    def forward(self, hidden_states):
        if self.training and self.jitter > 0:
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
                1.0 - self.jitter, 1.0 + self.jitter
            )

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            router_logits = F.linear(hidden_states.float(), self.gate.weight.float())
        top_logits, top_indices = torch.topk(router_logits, k=self.top_k, dim=-1)
        top_weights = F.softmax(top_logits, dim=-1, dtype=torch.float32)

        density = F.softmax(router_logits, dim=-1)
        expert_mask = F.one_hot(top_indices, num_classes=self.num_experts).float()
        expert_mask = expert_mask.sum(dim=1)
        tokens_per_expert = expert_mask.mean(dim=0) / self.top_k
        routing_probabilities = density.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(
            routing_probabilities * tokens_per_expert
        )

        z_loss = torch.mean(torch.logsumexp(router_logits, dim=-1).pow(2))

        return top_indices, top_weights, router_logits, aux_loss, z_loss

    @torch.no_grad()
    def utilization(self, top_indices):
        counts = torch.bincount(top_indices.reshape(-1), minlength=self.num_experts)
        return counts
