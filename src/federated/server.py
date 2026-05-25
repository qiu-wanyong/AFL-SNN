from typing import List

import torch
from torch import nn

from src.federated.strategy import AdaptiveFedAvg


class FederatedServer:
    def __init__(
        self,
        global_model: nn.Module,
        config: dict,
        strategy: AdaptiveFedAvg = None,
    ):
        self.global_model = global_model
        self.config = config
        self.strategy = strategy or AdaptiveFedAvg(alpha=config['federated'].get('adapter_alpha', 0.5))

    def get_global_state(self):
        return {k: v.clone() for k, v in self.global_model.state_dict().items()}

    def aggregate(
        self,
        client_states: List[dict],
        client_losses: List[float],
        client_sizes: List[int],
    ):
        global_state = self.get_global_state()
        aggregated_state = self.strategy.aggregate(global_state, client_states, client_losses, client_sizes)
        self.global_model.load_state_dict(aggregated_state)
