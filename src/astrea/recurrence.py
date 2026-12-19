import torch
from torch import nn


class AstreaRecurrentBlock(nn.Module):
    def __init__(self, start_layer: int, end_layer: int):
        super().__init__()
        self.start_layer = start_layer
        self.end_layer = end_layer

    def forward(self, hidden_states, decoder_layers, iterations=1, **kwargs):
        if iterations < 1:
            return hidden_states, {}

        router_losses = []
        for _ in range(iterations):
            for layer_idx in range(self.start_layer, self.end_layer + 1):
                hidden_states, layer_cache, router_info = decoder_layers[layer_idx](
                    hidden_states,
                    **kwargs,
                )
                if router_info:
                    router_losses.append(router_info)
        return hidden_states, {"recurrent_router_info": router_losses}
