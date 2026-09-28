"""
The three experts.

Each takes what is known about a user and returns a vector in the item
space, so their outputs are comparable and can be blended. None of them
scores anything: the blend and the single inner product happen in
lifemoe.py, which is what makes the framework a mixture rather than an
ensemble of separately scored models.

  Expert A   attribute mapping
  Expert B   meta-learned modulation
  Expert C   asymmetric factorisation
"""

import torch
import torch.nn as nn


class ExpertA(nn.Module):
    """
    Attribute mapping.

    The only component available before any rating exists. It maps the
    one-hot registration record into the item space through a small
    feed-forward network, so that training places a user near the items
    that people with similar records rate highly.

    Nothing user-specific is stored, so a user seen for the first time at
    prediction is handled exactly like one seen during training.
    """

    def __init__(self, n_attributes, d, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_attributes, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d),
        )

    def forward(self, attributes):
        """attributes: (B, n_attributes) -> (B, d)"""
        return self.net(attributes)


class ExpertB(nn.Module):
    """
    Meta-learned modulation.

    Addresses the phase in which a few ratings exist but are too sparse
    for a representation to be estimated from them directly. It does not
    estimate one. Instead it is meta-learned across users: training
    exposes it to many short histories and teaches it how a preference is
    inferred from one, so the knowledge required to interpret three
    ratings comes from other users rather than from the three ratings
    themselves.

    The history is summarised, a hypernetwork turns that summary into a
    scale and a shift, and those modulate a shared transformation:

        z_B = gamma * phi(h) + beta,   (gamma, beta) = g(h, s)

    The lifecycle state is passed to the hypernetwork alongside the
    summary, so the modulation can depend on how many ratings that summary
    rests on. Without it the expert treats a summary of three ratings
    exactly as it treats a summary of thirty, and cannot discount evidence
    it has too little of.

    Only the scale and shift are user-specific, and both are produced in a
    forward pass, so no gradient computation is required when a user is
    served. This is what distinguishes amortised adaptation from the
    gradient-step meta-learning it replaces.
    """

    def __init__(self, d, hidden=256, dropout=0.1, n_state=4):
        super().__init__()

        # The shared transformation that the modulation acts on.
        self.phi = nn.Sequential(
            nn.Linear(d, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d),
        )

        # The hypernetwork. It reads the history summary together with the
        # lifecycle state and produces two vectors of length d, packed into
        # one output of length 2d and split afterwards.
        self.hyper = nn.Sequential(
            nn.Linear(d + n_state, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * d),
        )

        # The scale starts at one and the shift at zero, so an untrained
        # modulation leaves phi's output unchanged rather than destroying
        # it. Without this the expert begins by multiplying its own
        # transformation by noise.
        nn.init.zeros_(self.hyper[-1].weight)
        nn.init.zeros_(self.hyper[-1].bias)

    def summarise(self, item_vectors, residuals, mask):
        """
        Reduce a variable-length history to a single vector.

        Each rated item contributes its vector, weighted by how far the
        rating departed from the baseline, and the result is averaged.
        Averaging rather than summing keeps the summary on the same scale
        whether the history holds three ratings or fifty, which matters
        because the hypernetwork reading it is shared across all lengths.

        item_vectors  (B, L, d)
        residuals     (B, L)
        mask          (B, L)
        """
        weighted = item_vectors * (residuals * mask).unsqueeze(-1)
        total = weighted.sum(dim=1)                       # (B, d)
        count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return total / count

    def forward(self, item_vectors, residuals, mask, state):
        """Returns (B, d)."""
        h = self.summarise(item_vectors, residuals, mask)

        # Split the hypernetwork's output into a scale and a shift. The
        # scale is offset by one so that zero output means no change.
        gamma_beta = self.hyper(torch.cat([h, state], dim=-1))
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = 1.0 + gamma

        z = gamma * self.phi(h) + beta

        # With no ratings the summary is zero, the modulation is inert,
        # and the expert would contribute a constant. Zeroing it makes
        # that explicit rather than leaving a learned bias in place.
        has_history = (mask.sum(dim=1, keepdim=True) > 0).float()
        return z * has_history


class ExpertC(nn.Module):
    """
    Asymmetric factorisation.

    Ordinary matrix factorisation stores a vector for each user, learned
    during training. That fails twice here: a user who registers
    afterwards has no vector at all, and a user who was present has one
    frozen until the next training run, so it does not reflect the ratings
    they add in the meantime.

    The asymmetric formulation drops the stored user vector and builds one
    from the items the user has rated:

        z_C = |R(u)|^(-1/2) * sum_j (r_uj - b_uj) * x_j

    An item rated above expectation is added, one rated below is
    subtracted, and one rated as expected contributes nothing. Dislike
    therefore carries information, which is what explicit feedback
    provides and binary interaction data cannot.

    The factors x_j are a separate table from the item vectors E used for
    scoring. One describes what an item is like; the other describes what
    rating it says about the person who rated it.

    The factor dimension is independent of the item table's. The encoder
    produces 384-dimensional item vectors, but asymmetric factorisation on
    MovieLens conventionally uses far fewer factors, and 384 may be more
    capacity than the training data supports. When a smaller number is
    given, a projection maps the factor space up to the item space so the
    output stays comparable with the other experts.
    """

    def __init__(self, n_items, d, n_factors=None):
        super().__init__()

        n_factors = d if n_factors is None else n_factors

        self.item_factors = nn.Embedding(n_items, n_factors)
        nn.init.normal_(self.item_factors.weight, std=0.01)

        if n_factors == d:
            self.project = nn.Identity()
        else:
            self.project = nn.Linear(n_factors, d, bias=False)

    def forward(self, support_items, residuals, mask):
        """
        support_items  (B, L) row numbers of the rated items
        residuals      (B, L) rating minus baseline expectation
        mask           (B, L) 1 where real, 0 where padding

        Returns (B, d).
        """
        factors = self.item_factors(support_items)      # (B, L, n_factors)
        weighted = factors * (residuals * mask).unsqueeze(-1)
        z = weighted.sum(dim=1)                         # (B, n_factors)

        # Dividing by the square root of the history length lets the
        # vector grow with more evidence without growing without limit.
        k = mask.sum(dim=1, keepdim=True)
        z = z / k.clamp(min=1.0).sqrt()
        z = z * (k > 0).float()

        return self.project(z)                          # (B, d)