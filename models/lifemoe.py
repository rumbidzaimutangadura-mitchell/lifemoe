"""
LifeMoE.

A hierarchical mixture of experts in which the gating is derived rather
than learned as a separate network.

The model assumed is:

    prior        z_u  ~  Normal( m_u , P0^-1 )
    likelihood   y_uj =  z_u . e_j  +  noise,   noise ~ Normal(0, 1/tau_j)

with y_uj the residual of rating j after the global mean, the user bias
and the item bias have been removed. The posterior mean is available in
closed form:

    Lambda_u = P0 + sum_j tau_j e_j e_j^T
    z_u      = Lambda_u^-1 ( P0 m_u + sum_j tau_j y_uj e_j )

This is computed exactly, not approximately. Inverting a 384 by 384
matrix per user would be prohibitive, but the number of ratings is small,
so the Woodbury identity turns it into a solve of size k by k, where k is
the length of the support. The cost is O(k^2 d + k^3) per user, constant
in the number of users, with no stored per-user parameters.

An earlier version treated Lambda_u as diagonal. That is wrong at this
dimensionality: it makes every one of the 384 coordinates account for the
whole residual independently, and the inner product used for scoring then
sums all of them, so a single rating is over-explained by a factor of
order d. Training responded by suppressing the evidence path entirely,
and accuracy fell as histories grew. The off-diagonal terms are what
couple the coordinates, and they cannot be dropped.

The prior mean is itself a combination of two sources, which is what
makes the model hierarchical:

    m_u = ( pA * m_A + pB * z_B ) / ( pA + pB )

Three properties follow from the arithmetic rather than from training,
and they are what the framework claims:

  1  With no ratings the sum is empty, so z_u = m_u exactly. Zero-shot
     behaviour is guaranteed by construction.
  2  Every term added to Lambda_u is positive semidefinite, so posterior
     precision never decreases when evidence arrives. Adaptation is
     monotone and continuous, with no discrete switch between regimes.
  3  As the number of ratings grows the prior term becomes negligible and
     the estimate converges on the weighted least squares solution, so
     nothing is given up at the warm end.

Because the experts are combined before scoring rather than after, the
framework performs one inner product per candidate item however many
experts are active. It is a mixture, not an ensemble of separately scored
models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.experts import ExpertA, ExpertB, ExpertC, inverse_softplus


class LifeMoE(nn.Module):

    def __init__(self, n_items, n_attributes, item_vectors, mu,
                 hidden=256, dropout=0.1,
                 use_experts=("A", "B", "C"),
                 bias_shrinkage=5.0,
                 n_neighbours=20,
                 neighbour_temperature=0.1,
                 learn_noise=True,
                 combine="posterior",
                 crossover=5.0):
        """
        use_experts     which of A, B and C are active
        bias_shrinkage  the lambda in the user-bias estimate; larger values
                        pull it harder towards zero when few ratings
                        support it
        learn_noise     whether Expert C fits a precision per item, or
                        holds every precision at one
        combine         "posterior" solves the exact posterior;
                        "isotropic" uses the count-based approximation
                        that assumes every item vector is orthogonal and
                        of equal length, which is the fixed-rule ablation
        crossover       sets the initial prior precision relative to the
                        information a single rating carries. At the
                        default, one rating moves the estimate about a
                        sixth of the way along its own direction.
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
        self.expert_b = (ExpertB(d, n_neighbours, neighbour_temperature)
                         if "B" in self.use_experts else None)
        self.expert_c = (ExpertC(n_items, learn_noise=learn_noise)
                         if "C" in self.use_experts else None)

        # A single rating contributes tau * ||e||^2 of precision along its
        # own direction. Setting the prior precision to a multiple of the
        # mean squared norm therefore fixes how far one rating is allowed
        # to move the estimate, whatever scale the encoder happens to
        # produce. Training is free to move it afterwards.
        norm_square = float((item_vectors ** 2).sum(dim=1).mean())
        self.register_buffer("norm_square",
                             torch.tensor(max(norm_square, 1e-8)))

        p0 = max(crossover * norm_square, 1e-6)
        self.raw_prior_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(p0)))
        self.raw_a_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(1.0)))
        self.raw_b_precision = nn.Parameter(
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
    # The prior
    # ------------------------------------------------------------------

    def prior(self, attributes, information, mask):
        """
        The prior mean, split into the part each expert contributed.

        When Expert A is absent the attribute mean is zero, which turns
        the estimate into shrinkage towards the origin. That is the
        correct degenerate case rather than a special one, so no branch
        is needed for it.

        Returns
          part_a  (B, d)
          part_b  (B, d)
        whose sum is the prior mean.
        """
        batch = information.shape[0]

        pa = F.softplus(self.raw_a_precision).unsqueeze(0).expand(batch, self.d)

        if self.expert_a is None:
            m_a = information.new_zeros(batch, self.d)
        else:
            m_a = self.expert_a(attributes)

        if self.expert_b is None:
            return m_a, information.new_zeros(batch, self.d)

        z_b, confidence = self.expert_b(information, mask)
        pb = F.softplus(self.raw_b_precision).unsqueeze(0) * confidence

        total = pa + pb
        return pa * m_a / total, pb * z_b / total

    # ------------------------------------------------------------------
    # The posterior
    # ------------------------------------------------------------------

    def posterior(self, m, support_vectors, residuals, mask, support_items):
        """
        The exact posterior mean.

        Writing S for the diagonal matrix of sqrt(tau) with zeros on the
        padded positions, F = S E for the scaled support vectors and
        g = S y for the scaled residuals, the Woodbury identity gives

            A  = P0^-1                      (diagonal, so free)
            u  = m + A F^T g
            z  = u - A F^T (I + F A F^T)^-1 F u

        The matrix inverted is k by k rather than d by d, and the zeros
        that padding puts into S leave the identity on those rows, so the
        system stays well conditioned and padded ratings contribute
        nothing.

        With no ratings F is zero, u is m and z is m exactly.
        """
        if self.expert_c is None:
            return m

        # The floor keeps the reciprocal finite if training ever drives the
        # prior precision towards zero. Without it a single bad step turns
        # every later forward pass into NaN with no trace of the cause.
        p0 = F.softplus(self.raw_prior_precision).clamp(min=1e-4)  # (d,)
        a = 1.0 / p0                                              # (d,)

        # The square root is taken before the mask is applied, so it is
        # never evaluated at exactly zero. softplus is strictly positive,
        # so the derivative stays finite, and the mask then sets the
        # padded positions to exact zeros in the forward pass.
        tau = self.expert_c.rating_precision_raw(support_items)    # (B, L)
        s = tau.sqrt() * mask

        scaled = support_vectors * s.unsqueeze(-1)                # (B, L, d)
        g = residuals * s                                         # (B, L)

        if self.combine == "isotropic":
            # The fixed-rule ablation. Every item vector is treated as
            # orthogonal to every other and of the mean length, so the
            # handover depends only on how many ratings there are.
            information = (scaled * g.unsqueeze(-1)).sum(dim=1)
            k = mask.sum(dim=1, keepdim=True)
            return (p0 * m + information) / (p0 + k * self.norm_square)

        u = m + (scaled * g.unsqueeze(-1)).sum(dim=1) * a         # (B, d)

        scaled_a = scaled * a                                     # (B, L, d)
        gram = torch.bmm(scaled_a, scaled.transpose(1, 2))        # (B, L, L)

        length = gram.shape[1]
        eye = torch.eye(length, device=gram.device, dtype=gram.dtype)
        system = gram + eye

        rhs = torch.bmm(scaled, u.unsqueeze(-1))                  # (B, L, 1)

        # The system is symmetric and positive definite by construction,
        # so a Cholesky factorisation is both cheaper and better behaved
        # than a general solve. On CUDA a general solve that meets an
        # ill-conditioned matrix returns NaN silently rather than raising,
        # which is exactly the failure that is hardest to trace. The
        # fallback covers the case where the factorisation itself fails.
        factor, info = torch.linalg.cholesky_ex(system)
        if int(info.max()) != 0:
            system = system + 1e-4 * eye
            factor, info = torch.linalg.cholesky_ex(system)
        if int(info.max()) == 0:
            solution = torch.cholesky_solve(rhs, factor)
        else:
            solution = torch.linalg.solve(system, rhs)            # (B, L, 1)

        return u - (scaled_a * solution).sum(dim=1)               # (B, d)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch):
        """
        batch: the dictionary produced by data/dataset.py collate

        Returns
          predictions  (B, Q) a rating for each target item
          weights      (B, 3) how much of the personalised part of the
                       prediction came from Expert A, Expert B and
                       Expert C. Diagnostic only; nothing consumes it.
        """
        support_items = batch["support_items"]
        support_ratings = batch["support_ratings"]
        mask = batch["support_mask"]

        bu = self.user_bias(support_items, support_ratings, mask)
        res = self.residuals(support_items, support_ratings, mask, bu)
        support_vectors = self.item_table(support_items)

        if self.expert_c is None:
            information = support_vectors.new_zeros(
                support_vectors.shape[0], self.d)
        else:
            information, _, _ = self.expert_c(
                support_vectors, res, mask, support_items)

        part_a, part_b = self.prior(batch["attributes"], information, mask)
        m = part_a + part_b

        z = self.posterior(m, support_vectors, res, mask, support_items)

        query_vectors = self.item_table(batch["query_items"])      # (B, Q, d)
        item_b = self.item_bias(batch["query_items"]).squeeze(-1)  # (B, Q)

        interaction = (query_vectors * z.unsqueeze(1)).sum(dim=-1)
        predictions = self.mu + bu + item_b + interaction

        weights = self.blend_weights(
            query_vectors, batch["query_mask"], part_a, part_b, z - m)
        return predictions, weights

    def blend_weights(self, query_vectors, query_mask, part_a, part_b, delta):
        """
        Decompose the personalised part of the prediction.

        The inner product is linear in the user vector, so the score each
        query item receives splits exactly into what the attribute prior
        contributed, what the borrowed neighbourhood vector contributed,
        and what the user's own ratings moved it by. Reporting the shares
        of the absolute contributions, averaged over the real query items,
        gives one number per expert per user.

        Measuring this on the predictions rather than on the precision
        matrix matters. With 384 latent dimensions and at most eighty
        ratings, most directions are never touched by any evidence, so a
        precision-based share would be dominated by dimensions that play
        no part in the answer.
        """
        def share(vector):
            contribution = (query_vectors * vector.unsqueeze(1)).sum(dim=-1)
            return (contribution.abs() * query_mask).sum(dim=1)

        a = share(part_a)
        b = share(part_b)
        c = share(delta)
        total = a + b + c

        # At initialisation every contribution is exactly zero, because
        # Expert A's output layer starts at zero and there is nothing to
        # move the estimate. Report that as the prior holding everything,
        # which is what it means, rather than as three zeros.
        empty = total < 1e-8
        a = torch.where(empty, torch.ones_like(a), a)
        total = torch.where(empty, torch.ones_like(total), total)
        return torch.stack([a / total, b / total, c / total], dim=1)

    # ------------------------------------------------------------------
    # Reference bank
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_bank(self, support_items, support_ratings, mask, attributes):
        """
        Encode reference users for Expert B's bank.

        The key is the direction of their evidence, which is what a
        target user's short history is matched against. The value is
        their estimated vector, computed from the attribute prior and
        their full history, which is what gets borrowed.

        Expert B is deliberately not used here. A reference user's vector
        must not depend on other reference users, or the bank would be
        defined in terms of itself.
        """
        bu = self.user_bias(support_items, support_ratings, mask)
        res = self.residuals(support_items, support_ratings, mask, bu)
        support_vectors = self.item_table(support_items)

        batch = support_items.shape[0]

        if self.expert_c is None:
            information = support_vectors.new_zeros(batch, self.d)
        else:
            information, _, _ = self.expert_c(
                support_vectors, res, mask, support_items)

        if self.expert_a is None:
            m = information.new_zeros(batch, self.d)
        else:
            m = self.expert_a(attributes)

        z = self.posterior(m, support_vectors, res, mask, support_items)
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