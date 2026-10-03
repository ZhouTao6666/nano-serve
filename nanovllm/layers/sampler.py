import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        sampling_mode: str,
    ):
        if sampling_mode == "greedy":
            return self.forward_greedy(logits)

        if sampling_mode == "random":
            return self.forward_random(
                logits,
                temperatures,
            )

        if sampling_mode == "mixed":
            return self.forward_mixed(
                logits,
                temperatures,
            )

        raise ValueError(
            f"unknown sampling mode: {sampling_mode}"
        )

    @torch.compile
    def forward_greedy(
        self,
        logits: torch.Tensor,
    ):
        return logits.argmax(dim=-1)

    @torch.compile
    def forward_random(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ):
        logits = logits.float()

        noise = (
            torch.empty_like(logits)
            .exponential_()
            .clamp_min_(1e-10)
        )

        scores = (
            logits / temperatures.unsqueeze(1)
            - noise.log()
        )

        return scores.argmax(dim=-1)

    @torch.compile
    def forward_mixed(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ):
        logits = logits.float()

        greedy_mask = (
            temperatures == 0
        ).unsqueeze(1)

        safe_temperatures = torch.where(
            temperatures == 0,
            torch.ones_like(temperatures),
            temperatures,
        )

        noise = (
            torch.empty_like(logits)
            .exponential_()
            .clamp_min_(1e-10)
        )

        random_scores = (
            logits / safe_temperatures.unsqueeze(1)
            - noise.log()
        )

        final_scores = torch.where(
            greedy_mask,
            logits,
            random_scores,
        )

        return final_scores.argmax(dim=-1)