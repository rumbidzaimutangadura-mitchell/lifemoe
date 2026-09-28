"""
LifeMoE.

Three experts, one for each phase of the user lifecycle, combined by a
gate that reads how much information the system holds about the user.

    z_u = sum_e w_e * z_e
    r_ui = mu + b_u + b_i + z_u . e_i

Because the experts share the item table and the gate weights sum to one,
averaging the experts' vectors and averaging their predictions give the
same answer. The framework therefore performs one inner product per
candidate item however many experts are active, and the combination is a
true mixture rather than an ensemble of separately scored models.
"""

import torch
import torch.nn as nn

from models.experts import ExpertA, ExpertB, ExpertC
from models.gate import Gate, entropy


class LifeMoE(nn.Module):

    def __init__(self, n_items, n_attributes, item_vectors, mu,
                 hidden=256, gate_hidden=32, temperature=1.0,
                 dropout=0.1, use_experts=("A", "B", "C"),
                 n_factors=None, bias_shrinkage=5.0):
        """
        n_factors       Expert C's factor dimension. None matches the item
                        vector dimension; a smaller value adds a projection
                        up to the item space.
        bias_shrinkage  the lambda in the user-bias estimate. Larger values
                        pull the estimate harder towards zero when few
                        ratings support it.
        """
        super().__init__()

        d = item_vectors.shape[1]
        self.use_experts = tuple(use_experts)
        self.n_experts = len(self.use_experts)
        self.bias_shrinkage = float(bias_shrinkage)

        # The item table every expert is scored against. Initialised from
        # the sentence encoder so a film has a sensible position before
        # anyone has rated it, then refined during training.
        self.item_table = nn.Embedding.from_pretrained(
            torch.as_tensor(item_vectors, dtype=torch.float32),
            freeze=False,
        )

        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.item_bias.weight)

        self.register_buffer("mu", torch.tensor(float(mu)))

        # Experts are held in a dictionary so that ablations can leave one
        # out without the rest of the code changing.
        experts = {}
        if "A" in self.use_experts:
            experts["A"] = ExpertA(n_attributes, d, hidden, dropout)
        if "B" in self.use_experts:
            experts["B"] = ExpertB(d, hidden, dropout)
        if "C" in self.use_experts:
            experts["C"] = ExpertC(n_items, d, n_factors=n_factors)
        self.experts = nn.ModuleDict(experts)

        self.gate = Gate(
            n_features=4,
            n_experts=self.n_experts,
            hidden=gate_hidden,
            temperature=temperature,
        )

    # ------------------------------------------------------------------
    # Pieces shared by the experts
    # ------------------------------------------------------------------

    def user_bias(self, support_items, support_ratings, mask):
        """
        Estimate how generously this user rates.

        Ordinary factorisation stores this as a parameter, which a user
        absent from training does not have. Here it is estimated from the
        support: the average amount by which their ratings exceed what the
        global mean and the item biases predict. With no ratings the
        estimate is zero and the prediction falls back to mu + b_i.

        The divisor is k + lambda rather than k, which pulls the estimate
        towards zero when few ratings support it. This is the standard
        treatment for a mean estimated from little data: with one rating
        the estimate is a sixth of its raw value at lambda = 5, and with
        fifty it is barely changed.
        """
        item_b = self.item_bias(support_items).squeeze(-1)
        residual = (support_ratings - self.mu - item_b) * mask
        k = mask.sum(dim=1, keepdim=True)
        return residual.sum(dim=1, keepdim=True) / (k + self.bias_shrinkage)

    def residuals(self, support_items, support_ratings, mask, bu):
        """
        How far each rating departed from what the baseline expected.

        This is what Experts B and C read, rather than the raw ratings. A
        film rated above expectation pulls the user's vector towards it,
        one rated below pushes it away, and one rated as expected
        contributes nothing.
        """
        item_b = self.item_bias(support_items).squeeze(-1)
        return (support_ratings - self.mu - bu - item_b) * mask

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch):
        """
        batch: the dictionary produced by data/dataset.py collate

        Returns
          predictions  (B, Q) a rating for each target item
          weights      (B, n_experts) the gate's weights, for analysis
        """
        support_items = batch["support_items"]
        support_ratings = batch["support_ratings"]
        mask = batch["support_mask"]

        bu = self.user_bias(support_items, support_ratings, mask)
        res = self.residuals(support_items, support_ratings, mask, bu)

        # Each expert returns a vector in the item space.
        vectors = []
        for name in self.use_experts:
            expert = self.experts[name]
            if name == "A":
                vectors.append(expert(batch["attributes"]))
            elif name == "B":
                support_vectors = self.item_table(support_items)
                vectors.append(
                    expert(support_vectors, res, mask, batch["state"])
                )
            else:
                vectors.append(expert(support_items, res, mask))

        stacked = torch.stack(vectors, dim=1)          # (B, n_experts, d)

        weights = self.gate(batch["state"])            # (B, n_experts)

        # The blend. unsqueeze adds a trailing dimension so each weight
        # multiplies across its expert's whole vector.
        z = (stacked * weights.unsqueeze(-1)).sum(dim=1)   # (B, d)

        predictions = self.score(z, bu, batch["query_items"])
        return predictions, weights

    def score(self, z, bu, query_items):
        """
        One inner product per candidate item.

        z            (B, d)
        bu           (B, 1)
        query_items  (B, Q)
        """
        e = self.item_table(query_items)                  # (B, Q, d)
        item_b = self.item_bias(query_items).squeeze(-1)  # (B, Q)
        interaction = (e * z.unsqueeze(1)).sum(dim=-1)    # (B, Q)
        return self.mu + bu + item_b + interaction


def loss_function(predictions, targets, mask, weights,
                  entropy_coefficient=0.0):
    """
    Squared error over the real targets, less an entropy reward.

    The entropy term keeps the gate's weights spread during early
    training, so that every expert receives gradient and has a chance to
    become useful. Its coefficient is annealed to zero once they have,
    after which the gate is free to specialise on the merits.

    Returns the total loss and the prediction error separately, so that
    the reported accuracy is not confounded by the regulariser.
    """
    error = ((predictions - targets) ** 2) * mask
    mse = error.sum() / mask.sum().clamp(min=1.0)

    if entropy_coefficient > 0.0:
        reward = entropy(weights).mean()
        total = mse - entropy_coefficient * reward
    else:
        total = mse

    return total, mse