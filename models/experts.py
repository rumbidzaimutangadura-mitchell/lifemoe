"""
The three experts.

Each expert supplies one ingredient of a single Bayesian estimate of the
user's latent vector. None of them produces a prediction on its own and
none of them is scored separately: the combination happens in lifemoe.py
and one inner product per candidate item follows it.

    Expert A   attribute prior mean      reads the registration record
    Expert B   neighbourhood prior       reads other users in the bank
    Expert C   evidence from ratings     reads this user's own ratings

The three read three different sources. That is what stops any one of
them from substituting for another, which is the defect that made an
earlier form of Expert B redundant: when B and C both read the target
user's own ratings and both returned a vector, nothing in the data could
distinguish them, and the combination collapsed to an arbitrary split.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(y):
    """Return x such that softplus(x) = y, for y > 0.

    Used so that a parameter which must stay positive can be initialised
    at a chosen value rather than at whatever softplus(0) happens to be.
    """
    y = float(y)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


# ----------------------------------------------------------------------
# Expert A: the prior mean, from the registration record
# ----------------------------------------------------------------------

class ExpertA(nn.Module):
    """
    Attribute mapping.

    The only component available before any rating exists. It maps the
    one-hot registration record into the item space through a small
    feed-forward network, so training places a user near the items that
    people with similar records rate highly.

    Nothing user-specific is stored, so a user seen for the first time at
    prediction is handled exactly like one seen during training.

    In the probabilistic reading of the framework this network supplies
    the mean of the prior over the user's latent vector.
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

        # The output layer starts at zero, so an untrained model predicts
        # the bias baseline rather than a random point in the item space.
        # Without this the first epochs are spent undoing an arbitrary
        # displacement, which on a 384-dimensional table is large.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, attributes):
        """attributes: (B, n_attributes) -> (B, d)"""
        return self.net(attributes)


# ----------------------------------------------------------------------
# Expert B: the prior refined by similar users
# ----------------------------------------------------------------------

class ExpertB(nn.Module):
    """
    Neighbourhood prior.

    The component that addresses the phase in which a few ratings exist
    but are too sparse for a representation to be estimated from them
    directly. It does not attempt to estimate one. It is the only expert
    that reads data belonging to other people.

    With three ratings Expert C has three data points to work with.
    Expert B uses those same three ratings not as data but as a lookup
    key: it finds users whose evidence points in the same direction and
    borrows their well estimated vectors, each of which may rest on
    hundreds of ratings. That information is not present in the target
    user's own history, so no amount of capacity in Expert C could
    reproduce it. This is what makes the expert non-substitutable, and it
    is the property the earlier modulation-based version lacked.

    The bank holds two things for every reference user:

        key    the direction of their evidence vector, unit length
        value  their estimated latent vector

    Both are recomputed between epochs from the current item table and
    held fixed within an epoch, so a training step does not back
    propagate through the whole reference population.

    The reference users are a held-out slice of the training split and
    are never used as targets, so a user can never retrieve itself. That
    separation is the guard against leakage and is enforced in train.py.
    """

    def __init__(self, d, n_neighbours=20, temperature=0.1):
        super().__init__()
        self.n_neighbours = int(n_neighbours)

        # The softmax temperature over neighbour similarity, learned in
        # log space so it stays positive. Small values concentrate the
        # borrowed vector on the closest matches.
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(float(temperature)))
        )

        # The bank is not part of the model's learned state, so it is not
        # written into checkpoints.
        self.register_buffer("keys", torch.zeros(0, d), persistent=False)
        self.register_buffer("values", torch.zeros(0, d), persistent=False)

    @property
    def ready(self):
        return self.keys.shape[0] > 0

    @torch.no_grad()
    def set_bank(self, keys, values):
        """Install a freshly computed reference bank."""
        self.keys = F.normalize(keys.detach(), dim=-1).to(self.keys.device)
        self.values = values.detach().to(self.values.device)

    def forward(self, query, mask):
        """
        query  (B, d) the target user's information vector from Expert C
        mask   (B, L) the support mask, used only to detect an empty history

        Returns
          z_b         (B, d) the borrowed vector
          confidence  (B, 1) how much this borrowing should be trusted
        """
        batch, d = query.shape[0], query.shape[1]

        if not self.ready:
            zero = query.new_zeros(batch, d)
            return zero, query.new_zeros(batch, 1)

        # Cosine similarity. Matching in vector space rather than by
        # shared item identifiers matters: two users who rated different
        # but similar films still land near each other, and with three
        # ratings exact overlap would almost never occur.
        q = F.normalize(query, dim=-1)
        similarity = q @ self.keys.t()                       # (B, N)

        m = min(self.n_neighbours, self.keys.shape[0])
        top, index = similarity.topk(m, dim=1)               # (B, m)

        temperature = self.log_temperature.exp().clamp(min=1e-3)
        weights = F.softmax(top / temperature, dim=1)        # (B, m)

        neighbours = self.values[index]                      # (B, m, d)
        z = (neighbours * weights.unsqueeze(-1)).sum(dim=1)  # (B, d)

        # With no ratings there is no query, so nothing can be matched
        # and the expert must contribute nothing. When there are ratings
        # but the closest matches are poor, the average similarity is low
        # and the borrowed vector is trusted correspondingly less.
        has_history = (mask.sum(dim=1, keepdim=True) > 0).float()
        confidence = top.mean(dim=1, keepdim=True).clamp(min=0.0) * has_history

        return z * has_history, confidence


# ----------------------------------------------------------------------
# Expert C: the likelihood, from the user's own ratings
# ----------------------------------------------------------------------

class ExpertC(nn.Module):
    """
    Evidence from the user's own ratings.

    Ordinary matrix factorisation stores a vector for each user, learned
    during training. That fails twice here: a user who registers
    afterwards has no vector at all, and a user who was present has one
    frozen until the next training run, so it does not reflect the
    ratings they add in the meantime. The asymmetric formulation drops
    the stored user vector and builds the estimate from the items the
    user has rated.

    This expert does not return a user vector. It returns the two
    quantities a Gaussian likelihood contributes to a posterior:

        information   sum_j  tau_j * y_uj * e_j
        precision     sum_j  tau_j * e_j^2

    where y_uj is the residual of rating j after the global mean, the
    user bias and the item bias have been removed, e_j is the item
    vector, and tau_j is the precision of that observation, that is, one
    over its noise variance. An item rated above expectation is added,
    one rated below is subtracted, and one rated as expected contributes
    nothing. Dislike therefore carries information, which is what
    explicit feedback provides and binary interaction data cannot.

    Returning sufficient statistics rather than a vector is what allows
    the combination in lifemoe.py to be derived rather than guessed. A
    vector carries no indication of how much it should be trusted; an
    information and precision pair carries both.

    tau_j is a learned quantity, one scalar per item. It says how
    informative a rating of that item is as evidence about the person who
    gave it. A rating of a film that almost everyone scores alike says
    little; a rating of a divisive film says a lot. Because tau is fitted
    across the whole user population and applied to a new user in a
    single forward pass, this is the amortised meta-learning component of
    the framework.

    Setting learn_noise to False freezes every tau at one, which turns
    the posterior into ordinary count-based shrinkage. That is the
    ablation which tests whether learning the noise model earns its
    place.
    """

    def __init__(self, n_items, learn_noise=True):
        super().__init__()
        self.learn_noise = bool(learn_noise)

        # One raw parameter per item, pushed through softplus so the
        # precision it represents can never go negative. Initialised so
        # that every item starts at precision exactly one, which makes
        # the untrained model identical to the fixed-noise ablation.
        self.item_log_precision = nn.Embedding(n_items, 1)
        nn.init.constant_(self.item_log_precision.weight, inverse_softplus(1.0))

    def rating_precision_raw(self, support_items):
        """
        The precision of a rating of each item, before masking.

        Strictly positive everywhere, which matters because the posterior
        takes its square root. Taking the root of a masked value would
        mean taking the root of exactly zero on the padded positions,
        where the derivative is not finite.

        support_items  (B, L) -> (B, L)
        """
        if self.learn_noise:
            raw = self.item_log_precision(support_items).squeeze(-1)
        else:
            raw = torch.full(support_items.shape, inverse_softplus(1.0),
                             device=support_items.device,
                             dtype=torch.float32)
        return F.softplus(raw)

    def rating_precision(self, support_items, mask):
        """
        support_items  (B, L) row numbers of the rated items
        mask           (B, L) one where real, zero where padding

        Returns (B, L), the precision of each observation, zero on the
        padded positions so they contribute nothing to either statistic.
        """
        return self.rating_precision_raw(support_items) * mask

    def forward(self, support_vectors, residuals, mask, support_items):
        """
        support_vectors  (B, L, d) the item vectors of the rated items
        residuals        (B, L)    rating minus baseline expectation
        mask             (B, L)
        support_items    (B, L)

        Returns
          information  (B, d)
          precision    (B, d)
          tau          (B, L)  kept for diagnostics
        """
        tau = self.rating_precision(support_items, mask)

        weighted = support_vectors * (tau * residuals).unsqueeze(-1)
        information = weighted.sum(dim=1)

        precision = ((support_vectors ** 2) * tau.unsqueeze(-1)).sum(dim=1)

        return information, precision, tau