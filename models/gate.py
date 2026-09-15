"""
The gate.

Decides how far to rely on each expert. Its input describes the evidence
available rather than the user's preferences, which keeps the weighting
decision separate from the personalisation the experts perform.

Four features, computed in data/features.py:

  log(1 + k)   how many ratings exist, on a logarithmic scale
  age          days since the first rating
  recency      days since the most recent rating
  complete     the proportion of registration fields filled in

A small feed-forward network maps these to one score per expert, and a
tempered softmax turns the scores into weights.
"""

import torch
import torch.nn as nn


class Gate(nn.Module):
    """
    Weights over the experts, conditioned on the evidence available.

    The temperature controls how evenly the weights are spread. A small
    value puts nearly all the weight on one expert, which is selection
    under another name; a large value spreads it almost equally, which
    wastes the differences between the experts. Varying it turns the
    framework towards a selection-based design without changing anything
    else, so the resulting change in accuracy measures what that design
    costs.
    """

    def __init__(self, n_features=4, n_experts=3, hidden=32,
                 temperature=1.0):
        super().__init__()

        self.temperature = temperature

        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_experts),
        )

        # Starting from zero scores means the weights begin uniform, so
        # no expert is favoured before any of them has learned anything.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state):
        """
        state: (B, n_features) standardised lifecycle features

        Returns (B, n_experts), non-negative and summing to one along the
        expert dimension.
        """
        scores = self.net(state) / self.temperature
        return torch.softmax(scores, dim=-1)


def entropy(weights, eps=1e-8):
    """
    How evenly the weights are spread.

    Highest when every expert has an equal share, lowest when one has all
    of it. Rewarding this during early training keeps every expert
    receiving gradient.

    The difficulty it guards against is documented: Cold & Warm Net
    reports its gate assigning the cold expert a weight of 0.041 before
    distillation intervenes, and the risk is greater with three experts
    than with two, since the expert serving the sparsest condition sees
    the fewest training examples.

    weights: (B, n_experts)
    Returns: (B,) one entropy per example
    """
    return -(weights * torch.log(weights + eps)).sum(dim=-1)