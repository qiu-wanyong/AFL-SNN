from typing import List

import torch
from torch import nn


class AdaptiveFedAvg:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def aggregate(
        self,
        global_state: dict,
        client_states: List[dict],
        client_losses: List[float],
        client_sizes: List[int],
    ) -> dict:
        device = next(iter(global_state.values())).device
        num_clients = len(client_states)
        losses = torch.tensor(client_losses, dtype=torch.float32, device=device)
        sizes = torch.tensor(client_sizes, dtype=torch.float32, device=device)

        if losses.sum() <= 0 or torch.isnan(losses).any():
            priorities = sizes / sizes.sum()
        else:
            priorities = torch.softmax(-losses, dim=0)
            priorities = self.alpha * priorities + (1.0 - self.alpha) * (sizes / sizes.sum())
            priorities = priorities / priorities.sum()

        aggregated = {}
        for key in global_state.keys():
            aggregated[key] = sum(
                priorities[i] * client_states[i][key].to(device)
                for i in range(num_clients)
            )
        return aggregated
