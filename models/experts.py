"""
The experts.

    Expert A   attribute prior mean      reads the registration record
    Expert B   the few-shot component    two variants, see below
    Expert C   evidence from ratings     reads this user's own ratings

Expert B exists in two forms, selected at the command line:

    hyper      meta-learned modulation. The history is summarised, a
               hypernetwork turns that summary and the lifecycle state
               into a scale and a shift, and those modulate a shared
               transformation. Amortised: no gradient steps at serving.

    neighbour  differentiable nearest-neighbour retrieval over a bank of
               reference users. The target's few ratings are used as a
               lookup key rather than as data, and the matched users'
               estimated vectors are borrowed.

Both can be placed in parallel with the other experts, where Expert B
contributes to the prior, or in sequence, where it fits only what Experts
A and C leave unexplained. lifemoe.py holds that choice.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(y):
    """Return x such that softplus(x) = y, for y > 0."""
    y = float(y)
    return y if y > 20.0 else math.log(math.expm1(y))


# ----------------------------------------------------------------------
# Expert A
# ----------------------------------------------------------------------

class ExpertA(nn.Module):
    """
    Attribute mapping, and the mean of the prior.

    The only component available before any rating exists. It maps the
    one-hot registration record into the item space, so training places a
    user near the items that people with similar records rate highly.
    Nothing user-specific is stored, so a user seen for the first time at
    prediction is handled exactly like one seen during training.
    """

    def __init__(self, n_attributes, d, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_attributes, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, d),
        )
        # Start at zero so an untrained model predicts the bias baseline
        # rather than a random point in a high-dimensional space.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, attributes):
        return self.net(attributes)


# ----------------------------------------------------------------------
# Expert B, variant one: meta-learned modulation
# ----------------------------------------------------------------------

class ExpertBHyper(nn.Module):
    """
    Meta-learned modulation.

        z_B = gamma * phi(h) + beta,   (gamma, beta) = g(h, s)

    The history is summarised into h, a hypernetwork reads that summary
    together with the lifecycle state s and emits a scale and a shift,
    and those modulate a shared transformation phi. Only the scale and
    the shift are user-specific, and both come out of a forward pass, so
    nothing is optimised when a user is served.

    The scale starts at one and the shift at zero, so an untrained
    modulation leaves phi's output unchanged rather than destroying it.
    """

    def __init__(self, d, hidden=256, dropout=0.1, n_state=4):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, d),
        )
        self.hyper = nn.Sequential(
            nn.Linear(d + n_state, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * d),
        )
        nn.init.zeros_(self.hyper[-1].weight)
        nn.init.zeros_(self.hyper[-1].bias)

    def summarise(self, item_vectors, residuals, mask):
        """
        Reduce a variable-length history to one vector.

        Each rated item contributes its vector weighted by how far the
        rating departed from the baseline, averaged rather than summed so
        the summary keeps the same scale whether the history holds three
        ratings or fifty.
        """
        weighted = item_vectors * (residuals * mask).unsqueeze(-1)
        count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return weighted.sum(dim=1) / count

    def forward(self, item_vectors, residuals, mask, state, **unused):
        h = self.summarise(item_vectors, residuals, mask)

        gamma, beta = self.hyper(torch.cat([h, state], dim=-1)).chunk(2, dim=-1)
        z = (1.0 + gamma) * self.phi(h) + beta

        has_history = (mask.sum(dim=1, keepdim=True) > 0).float()
        return z * has_history, has_history


# ----------------------------------------------------------------------
# Expert B, variant two: neighbourhood retrieval
# ----------------------------------------------------------------------

class ExpertBNeighbour(nn.Module):
    """
    Differentiable nearest-neighbour retrieval.

    The only component that reads data belonging to other people. With
    three ratings Expert C has three data points; this expert uses those
    same three as a lookup key into a bank of reference users whose
    vectors rest on hundreds of ratings each.

    The bank holds a unit-length key, the direction of a reference user's
    evidence, and a value, their estimated vector. It is recomputed
    between epochs and held fixed within one, so a training step does not
    back propagate through the whole reference population. The reference
    users are a held-out slice of the training split, so a user can never
    retrieve itself.
    """

    def __init__(self, d, n_neighbours=20, temperature=0.1):
        super().__init__()
        self.n_neighbours = int(n_neighbours)
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(float(temperature))))
        self.register_buffer("keys", torch.zeros(0, d), persistent=False)
        self.register_buffer("values", torch.zeros(0, d), persistent=False)

    @property
    def ready(self):
        return self.keys.shape[0] > 0

    @torch.no_grad()
    def set_bank(self, keys, values):
        self.keys = F.normalize(keys.detach(), dim=-1).to(self.keys.device)
        self.values = values.detach().to(self.values.device)

    def forward(self, item_vectors, residuals, mask, state,
                information=None, **unused):
        batch = mask.shape[0]
        device = mask.device
        d = self.keys.shape[1] if self.ready else (
            information.shape[1] if information is not None else 0)

        if not self.ready or information is None:
            return (torch.zeros(batch, d, device=device),
                    torch.zeros(batch, 1, device=device))

        # Cosine similarity in vector space rather than by shared item
        # identifiers: two users who rated different but similar films
        # still match, and with three ratings exact overlap is rare.
        similarity = F.normalize(information, dim=-1) @ self.keys.t()
        m = min(self.n_neighbours, self.keys.shape[0])
        top, index = similarity.topk(m, dim=1)

        weights = F.softmax(
            top / self.log_temperature.exp().clamp(min=1e-3), dim=1)
        z = (self.values[index] * weights.unsqueeze(-1)).sum(dim=1)

        # No ratings means no query, so nothing to match. Poor matches
        # mean low average similarity and correspondingly low trust.
        has_history = (mask.sum(dim=1, keepdim=True) > 0).float()
        confidence = top.mean(dim=1, keepdim=True).clamp(min=0.0) * has_history
        return z * has_history, confidence


# ----------------------------------------------------------------------
# Expert C
# ----------------------------------------------------------------------

class ExpertC(nn.Module):
    """
    Evidence from the user's own ratings, as sufficient statistics.

        information   sum_j  tau_j * y_uj * e_j
        precision     sum_j  tau_j * e_j e_j^T

    Returning these rather than a vector is what lets the combination be
    derived rather than guessed: a vector carries no indication of how
    much it should be trusted, an information and precision pair carries
    both.

    tau_j is learned, one scalar per item: how informative a rating of
    that film is about the person who gave it. Fitted across the whole
    population and applied to a new user in one forward pass, which is
    the amortised meta-learning component of the framework. With
    learn_noise off every tau is held at one.
    """

    def __init__(self, n_items, learn_noise=True):
        super().__init__()
        self.learn_noise = bool(learn_noise)
        self.item_log_precision = nn.Embedding(n_items, 1)
        nn.init.constant_(self.item_log_precision.weight, inverse_softplus(1.0))

    def rating_precision_raw(self, support_items):
        """Strictly positive, before masking, so its square root is safe."""
        if self.learn_noise:
            raw = self.item_log_precision(support_items).squeeze(-1)
        else:
            raw = torch.full(support_items.shape, inverse_softplus(1.0),
                             device=support_items.device, dtype=torch.float32)
        return F.softplus(raw)

    def rating_precision(self, support_items, mask):
        return self.rating_precision_raw(support_items) * mask

    def forward(self, support_vectors, residuals, mask, support_items):
        tau = self.rating_precision(support_items, mask)
        information = (support_vectors * (tau * residuals).unsqueeze(-1)).sum(1)
        precision = ((support_vectors ** 2) * tau.unsqueeze(-1)).sum(1)
        return information, precision, tau