from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return (input > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad = grad_output.clone()
        slope = 0.3
        temp = torch.exp(-slope * input.abs())
        return grad * slope * temp


def surrogate_spike(input: torch.Tensor) -> torch.Tensor:
    return SurrogateSpike.apply(input)


class AdaptiveLIF(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        threshold: float = 1.0,
        decay: float = 0.25,
        adaptive: bool = True,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(threshold, dtype=torch.float32))
        self.decay = decay
        self.adaptive = adaptive
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        batch_size, time_steps, channels = x.shape
        mem = torch.zeros(batch_size, channels, device=x.device)
        spikes = []
        threshold = self.threshold

        for t in range(time_steps):
            mem = mem * self.decay + x[:, t, :]
            activation = mem - threshold
            spike = surrogate_spike(activation)
            mem = mem * (1.0 - spike)
            if self.adaptive:
                threshold = self.threshold + self.alpha * spike.mean(dim=0, keepdim=True)
            spikes.append(spike)

        return torch.stack(spikes, dim=1)


class AFL_SNN(nn.Module):
    def __init__(
        self,
        input_channels: int = 1,
        time_steps: int = 32,
        features: int = 40,
        hidden_channels: int = 32,
        num_classes: int = 2,
        threshold: float = 1.0,
        decay: float = 0.25,
        adaptive_threshold: bool = True,
    ):
        super().__init__()
        self.time_steps = time_steps
        self.features = features

        self.backbone = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=(3, 3), padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=(3, 3), padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )

        reduced_time = (time_steps + 1) // 2 // 2
        reduced_features = (features + 1) // 2 // 2
        self.reduced_channels = hidden_channels * 2
        self.reduced_time = reduced_time
        self.reduced_features = reduced_features

        self.spike_layer = AdaptiveLIF(
            hidden_size=self.reduced_channels,
            threshold=threshold,
            decay=decay,
            adaptive=adaptive_threshold,
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.reduced_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        x = x.unsqueeze(1)
        features = self.backbone(x)
        features = features.mean(dim=-1)
        features = features.permute(0, 2, 1)
        spiking_output = self.spike_layer(features)
        pooled = spiking_output.mean(dim=1)
        logits = self.classifier(pooled)
        return logits
