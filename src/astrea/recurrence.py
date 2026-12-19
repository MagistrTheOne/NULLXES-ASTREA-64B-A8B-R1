import torch
from torch import nn
from .normalization import AstreaRMSNorm

class AstreaRecurrentBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        r = config.recurrent_reasoning
        self.start_layer = r["start_layer"]
        self.end_layer = r["end_layer"]
        self.iteration_conditioning = r["iteration_conditioning"]
        self.iteration_embedding = nn.Embedding(r["max_iterations"], config.hidden_size) if self.iteration_conditioning else None
        self.iteration_norm = AstreaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, decoder_layers, iterations=1, **kwargs):
        router_info_all = []
        for iteration in range(1, iterations + 1):
            hidden_states = self.iteration_norm(hidden_states)
            if self.iteration_embedding is not None:
                hidden_states = hidden_states + self.iteration_embedding.weight[iteration].to(hidden_states.dtype)
            for layer_idx in range(self.start_layer, self.end_layer + 1):
                hidden_states, _, info = decoder_layers[layer_idx](hidden_states, **kwargs)
                router_info_all.append({**info, "iteration": iteration, "layer": layer_idx})
        return hidden_states, {"recurrent_router_info": router_info_all}
