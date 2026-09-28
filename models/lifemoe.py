"""
LifeMoE.

A hierarchical mixture of experts in which the gating is derived rather
than learned as a separate network.

The model assumed is:

    prior        z_u  ~  Normal( m_u , diag(p0)^-1 )
    likelihood   y_uj =  z_u . e_j  +  noise,   noise ~ Normal(0, 1/tau_j)

with y_uj the residual of rating j after the global mean, the user bias
and the item bias have been removed. Under a diagonal treatment of the
posterior precision the estimate is available in closed form:

    z_u = ( p0 * m_u + sum_j tau_j y_uj e_j )
          / ( p0 + sum_j tau_j e_j^2 )

The prior mean is itself a combination of two sources, which is what
makes the model hierarchical:

    m_u = ( pA * m_A + pN * z_N ) / ( pA + pN )

Three properties follow directly from the arithmetic rather than from
training, and they are what the framework claims:

  1  With no ratings both sums are empty, so z_u = m_u exactly. Zero-shot
     behaviour is guaranteed by construction.
  2  Every term added to the denominator is non-negative, so posterior
     precision never decreases when evidence arrives. Adaptation is
     monotone and continuous, with no discrete switch between regimes.
  3  As the number of ratings grows the prior term becomes negligible and
     the estimate converges on the weighted least squares solution, so
     nothing is given up at the warm end.

Because the experts are combined before scoring rather than after, the
framework performs one inner product per candidate item however many
experts are active. It is a mixture, not an ensemble of separately
scored models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.experts import ExpertA, ExpertC, ExpertN, inverse_softplus


class LifeMoE(nn.Module):

    def __init__(self, n_items, n_attributes, item_vectors, mu,
                 hidden=256, dropout=0.1,
                 use_experts=("A", "C", "N"),
                 bias_shrinkage=5.0,
                 n_neighbours=20,
                 neighbour_temperature=0.1,
                 learn_noise=True,
                 combine="posterior",
                 crossover=5.0):
        """
        use_experts     which of A, C and N are active
        bias_shrinkage  the lambda in the user-bias estimate; larger values
                        pull it harder towards zero when few ratings
                        support it
        learn_noise     whether Expert C fits a precision per item, or
                        holds every precision at one
        combine         "posterior" uses the derived precision; "count"
                        replaces it with the number of ratings, which is
                        the fixed-rule ablation
        crossover       the history length at which prior and evidence are
                        intended to carry roughly equal weight at the
                        start of training; used only to initialise the
                        prior precision at a sensible scale
        """
        super().__init__()

        item_vectors = torch.as_tensor(item_vectors, dtype=torch.float32)
        d = item_vectors.shape[1]

        self.d = d
        self.use_experts = tuple(use_experts)
        self.bias_shrinkage = float(bias_shrinkage)
        self.combine = combine

        # The item table every expert is scored against. Initialised from
        # the sentence encoder so a film has a sensible position before
        # anyone has rated it, then refined during training.
        #
        # The same table serves as the basis of the likelihood. Tying the
        # two keeps the derivation honest: the vectors that explain a
        # rating are the vectors a prediction is made against.
        self.item_table = nn.Embedding.from_pretrained(item_vectors.clone(),
                                                       freeze=False)

        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.item_bias.weight)

        self.register_buffer("mu", torch.tensor(float(mu)))

        self.expert_a = (ExpertA(n_attributes, d, hidden, dropout)
                         if "A" in self.use_experts else None)
        self.expert_c = (ExpertC(n_items, learn_noise=learn_noise)
                         if "C" in self.use_experts else None)
        self.expert_n = (ExpertN(d, n_neighbours, neighbour_temperature)
                         if "N" in self.use_experts else None)

        # The prior precision is initialised from the scale of the item
        # vectors so that the handover happens in a sensible range
        # whatever that scale turns out to be. One rating contributes
        # roughly mean(e^2) to the denominator per dimension, so setting
        # the prior precision to crossover times that puts the halfway
        # point near crossover ratings. Training is free to move it.
        mean_square = float((item_vectors ** 2).mean())
        p0 = max(crossover * mean_square, 1e-4)

        # Kept so that the count-based ablation can be placed on the same
        # scale as the derived precision. One rating contributes about
        # mean_square per dimension, so a bare count would otherwise make
        # the prior look far weaker than it does in the full model and
        # the comparison would be measuring the scale rather than the
        # mechanism.
        self.register_buffer("mean_square",
                             torch.tensor(max(mean_square, 1e-8)))

        self.raw_prior_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(p0)))
        self.raw_attribute_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(1.0)))
        self.raw_neighbour_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(1.0)))

    # ------------------------------------------------------------------
    # Baseline pieces shared by the experts
    # ------------------------------------------------------------------

    def user_bias(self, support_items, support_ratings, mask):
        """
        Estimate how generously this user rates.

        Ordinary factorisation stores this as a parameter, which a user
        absent from training does not have. Here it is estimated from the
        support: the average amount by which their ratings exceed what
        the global mean and the item biases predict.

        The divisor is k + lambda rather than k, which pulls the estimate
        towards zero when few ratings support it. With one rating at
        lambda = 5 the estimate is a sixth of its raw value; with fifty
        it is barely changed. With no ratings it is exactly zero and the
        prediction falls back to mu + b_i.
        """
        item_b = self.item_bias(support_items).squeeze(-1)
        residual = (support_ratings - self.mu - item_b) * mask
        k = mask.sum(dim=1, keepdim=True)
        return residual.sum(dim=1, keepdim=True) / (k + self.bias_shrinkage)

    def residuals(self, support_items, support_ratings, mask, bu):
        """
        How far each rating departed from what the baseline expected.

        A film rated above expectation pulls the user's vector towards
        it, one rated below pushes it away, and one rated as expected
        contributes nothing. Dislike therefore carries information, which
        is what explicit feedback provides and binary interaction data
        cannot.
        """
        item_b = self.item_bias(support_items).squeeze(-1)
        return (support_ratings - self.mu - bu - item_b) * mask

    # ------------------------------------------------------------------
    # The two halves of the estimate
    # ------------------------------------------------------------------

    def evidence(self, support_items, support_ratings, mask):
        """
        The likelihood contribution from the user's own ratings.

        Returns
          bu           (B, 1) the shrunk user bias
          information  (B, d)
          precision    (B, d)
        """
        bu = self.user_bias(support_items, support_ratings, mask)
        res = self.residuals(support_items, support_ratings, mask, bu)
        vectors = self.item_table(support_items)

        if self.expert_c is None:
            zeros = vectors.new_zeros(vectors.shape[0], self.d)
            return bu, zeros, zeros

        information, precision, _ = self.expert_c(
            vectors, res, mask, support_items)
        return bu, information, precision

    def prior(self, attributes, information, mask):
        """
        The prior mean, and the two precisions that produced it.

        When Expert A is absent the attribute mean is zero, which turns
        the estimate into shrinkage towards the origin. That is the
        correct degenerate case rather than a special one, so no branch
        is needed for it.

        Returns
          m   (B, d)
          pa  (B, d)
          pn  (B, d)
        """
        batch = information.shape[0]

        pa = F.softplus(self.raw_attribute_precision).unsqueeze(0)
        pa = pa.expand(batch, self.d)

        if self.expert_a is None:
            m_a = information.new_zeros(batch, self.d)
        else:
            m_a = self.expert_a(attributes)

        if self.expert_n is None:
            pn = information.new_zeros(batch, self.d)
            return m_a, pa, pn

        z_n, confidence = self.expert_n(information, mask)
        pn = F.softplus(self.raw_neighbour_precision).unsqueeze(0) * confidence

        m = (pa * m_a + pn * z_n) / (pa + pn)
        return m, pa, pn

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch):
        """
        batch: the dictionary produced by data/dataset.py collate

        Returns
          predictions  (B, Q) a rating for each target item
          weights      (B, 3) how the estimate was composed, in the order
                       attribute, neighbour, own ratings. Diagnostic only;
                       nothing in the model consumes it.
        """
        support_items = batch["support_items"]
        support_ratings = batch["support_ratings"]
        mask = batch["support_mask"]

        bu, information, precision = self.evidence(
            support_items, support_ratings, mask)

        m, pa, pn = self.prior(batch["attributes"], information, mask)

        p0 = F.softplus(self.raw_prior_precision).unsqueeze(0)

        if self.combine == "count" and self.expert_c is not None:
            # The fixed-rule ablation: the handover depends only on how
            # many ratings there are, not on what they were.
            k = mask.sum(dim=1, keepdim=True)
            data_precision = (k * self.mean_square).expand(-1, self.d)
        else:
            data_precision = precision

        z = (p0 * m + information) / (p0 + data_precision)

        predictions = self.score(z, bu, batch["query_items"])
        weights = self.blend_weights(p0, data_precision, pa, pn)
        return predictions, weights

    def blend_weights(self, p0, data_precision, pa, pn):
        """
        The share of the estimate contributed by each source.

        The three columns sum to one. The first two are the split of the
        prior between attributes and neighbours; the third is the share
        taken by the user's own ratings. Averaging over dimensions gives
        one number per source per user, which is what the lifecycle
        figure plots.
        """
        alpha = (p0 / (p0 + data_precision)).mean(dim=1)
        frac_a = (pa / (pa + pn + 1e-8)).mean(dim=1)
        return torch.stack(
            [alpha * frac_a, alpha * (1.0 - frac_a), 1.0 - alpha], dim=1)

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

    # ------------------------------------------------------------------
    # Reference bank
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_bank(self, support_items, support_ratings, mask, attributes):
        """
        Encode reference users for Expert N's bank.

        The key is the direction of their evidence, which is what a
        target user's short history is matched against. The value is
        their estimated vector, computed from the attribute prior and
        their full history, which is what gets borrowed.

        Expert N is deliberately not used here. A reference user's vector
        must not depend on other reference users, or the bank would be
        defined in terms of itself.
        """
        bu, information, precision = self.evidence(
            support_items, support_ratings, mask)

        batch = information.shape[0]
        if self.expert_a is None:
            m_a = information.new_zeros(batch, self.d)
        else:
            m_a = self.expert_a(attributes)

        p0 = F.softplus(self.raw_prior_precision).unsqueeze(0)
        z = (p0 * m_a + information) / (p0 + precision)

        return information, z


def loss_function(predictions, targets, mask, weights=None,
                  entropy_coefficient=0.0):
    """
    Squared error over the real targets.

    The earlier design needed an entropy reward to stop a learned gate
    collapsing onto one expert before the others had a chance to become
    useful. There is no such gate now: the combination is arithmetic, and
    every expert receives gradient at the lifecycle positions where it
    can help. The two trailing arguments are accepted and ignored so that
    older calling code does not break.

    Returns the total loss and the prediction error separately, so that
    reported accuracy is never confounded by a regulariser.
    """
    error = ((predictions - targets) ** 2) * mask
    mse = error.sum() / mask.sum().clamp(min=1.0)
    return mse, mse