"""
The experts.

Each takes what is known about a user and returns a vector in the item
space, so that their outputs are comparable and can be blended. Only
Expert C is implemented here; A and B follow at the next stage.
"""

import torch
import torch.nn as nn


class ExpertC(nn.Module):
    """
    Asymmetric factorisation.

    Ordinary matrix factorisation stores a vector for each user, learned
    during training. That fails twice over here: a user who registers
    afterwards has no vector at all, and a user who was present has one
    that is frozen until the next training run, so it does not reflect the
    ratings they add in the meantime.

    The asymmetric formulation drops the stored user vector and builds one
    from the items the user has rated:

        z_u = |R(u)|^(-1/2) * sum_j (r_uj - b_uj) * x_j

    Each rated item contributes its factor, scaled by how far the rating
    departed from what the baseline expected. An item rated above
    expectation is added, one rated below is subtracted, and one rated as
    expected contributes nothing. Dislike therefore carries information,
    which is what explicit feedback provides and binary interaction data
    cannot.

    Two consequences. The vector is built rather than stored, so it exists
    for any user and is recomputed the moment a rating arrives. And it is
    defined at every history length: with no ratings the sum is empty and
    the prediction falls back to the bias terms.
    """

    def __init__(self, n_items, item_vectors, mu):
        super().__init__()

        d = item_vectors.shape[1]

        # E, the table every expert scores against. Initialised from the
        # sentence encoder so that a film has a sensible position before
        # anyone has rated it, then refined during training.
        self.item_table = nn.Embedding.from_pretrained(
            torch.as_tensor(item_vectors, dtype=torch.float32),
            freeze=False,
        )

        # x_j, the factors summed to build the user vector. A separate
        # table from E: one describes an item for scoring, the other
        # describes what rating it says about the person who rated it.
        self.item_factors = nn.Embedding(n_items, d)
        nn.init.normal_(self.item_factors.weight, std=0.01)

        # b_i, how much better or worse an item is received than average.
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.item_bias.weight)

        # The global mean rating. Fixed, not learned, so it is registered
        # as a buffer rather than a parameter. Buffers move to the GPU
        # with the model and are saved alongside the weights.
        self.register_buffer("mu", torch.tensor(float(mu)))

    def user_bias(self, support_items, support_ratings, support_mask):
        """
        Estimate how generously this user rates.

        Ordinary factorisation stores b_u as a parameter, which a user
        absent from training does not have. Here it is estimated from the
        support: the average amount by which their ratings exceed what the
        global mean and the item biases would predict.

        With no ratings there is nothing to estimate from and the estimate
        is zero, which leaves the prediction at mu + b_i.
        """
        k = support_mask.sum(dim=1, keepdim=True)          # (B, 1)

        item_b = self.item_bias(support_items).squeeze(-1)  # (B, L)
        residual = support_ratings - self.mu - item_b       # (B, L)

        # Padding must not contribute, so it is zeroed before summing.
        residual = residual * support_mask

        # clamp keeps the division safe when k is zero.
        return residual.sum(dim=1, keepdim=True) / k.clamp(min=1.0)

    def forward(self, support_items, support_ratings, support_mask):
        """
        Build the user vector from the support.

        support_items    (B, L) row numbers of the rated items
        support_ratings  (B, L) the ratings given
        support_mask     (B, L) 1 where an entry is real, 0 where padding

        Returns
          z   (B, d) the user vector
          bu  (B, 1) the estimated user bias
        """
        bu = self.user_bias(support_items, support_ratings, support_mask)

        item_b = self.item_bias(support_items).squeeze(-1)      # (B, L)
        residual = support_ratings - self.mu - bu - item_b      # (B, L)
        residual = residual * support_mask

        factors = self.item_factors(support_items)              # (B, L, d)

        # Weight each item's factor by its residual and sum. unsqueeze
        # adds a trailing dimension so the (B, L) residuals multiply
        # across the (B, L, d) factors.
        z = (factors * residual.unsqueeze(-1)).sum(dim=1)       # (B, d)

        # Divide by the square root of the history length, which lets the
        # vector grow with more evidence without growing without limit.
        k = support_mask.sum(dim=1, keepdim=True)               # (B, 1)
        z = z / k.clamp(min=1.0).sqrt()

        # A user with no ratings gets the zero vector, so this expert
        # contributes nothing and the prediction rests on the biases.
        z = z * (k > 0).float()

        return z, bu

    def score(self, z, bu, query_items):
        """
        Predict a rating for each target item.

        z            (B, d) the user vector
        bu           (B, 1) the user bias
        query_items  (B, Q) row numbers of the items to predict

        Returns (B, Q) predicted ratings.
        """
        e = self.item_table(query_items)                  # (B, Q, d)
        item_b = self.item_bias(query_items).squeeze(-1)  # (B, Q)

        # The dot product of the user vector with each item vector.
        # unsqueeze(1) turns z into (B, 1, d) so it multiplies across
        # every target, and the sum runs over the d dimensions.
        interaction = (e * z.unsqueeze(1)).sum(dim=-1)    # (B, Q)

        return self.mu + bu + item_b + interaction