import torch
from torch import nn

from .experts import AstreaExpert
from .router import AstreaRouter


class AstreaSparseMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_routed_experts
        self.top_k = config.num_active_routed_experts
        self.router = AstreaRouter(config)
        self.experts = nn.ModuleList(
            [
                AstreaExpert(config.hidden_size, config.expert_intermediate_size)
                for _ in range(config.num_routed_experts)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                AstreaExpert(config.hidden_size, config.expert_intermediate_size)
                for _ in range(config.num_shared_experts)
            ]
        )

    def forward(self, hidden_states):
        original_shape = hidden_states.shape
        flat_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        top_indices, top_weights, router_logits, aux_loss, z_loss = self.router(flat_states)

        output = torch.zeros_like(flat_states)
        for expert_id in range(self.num_experts):
            token_ids, slot_ids = torch.where(top_indices == expert_id)
            if token_ids.numel() == 0:
                continue
            expert_input = flat_states[token_ids]
            expert_output = self.experts[expert_id](expert_input)
            weights = top_weights[token_ids, slot_ids].to(expert_output.dtype).unsqueeze(-1)
            output.index_add_(0, token_ids, expert_output * weights)

        for shared_expert in self.shared_experts:
            output = output + shared_expert(flat_states)

        output = output.view(original_shape)
        utilization = self.router.utilization(top_indices)
        return output, {
            "aux_loss": aux_loss,
            "z_loss": z_loss,
            "router_logits": router_logits,
            "top_indices": top_indices,
            "top_weights": top_weights,
            "expert_utilization": utilization,
        }
