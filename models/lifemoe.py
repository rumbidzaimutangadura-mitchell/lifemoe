"""
LifeMoE.

The model assumed is:

    prior        z_u  ~  Normal( m_u , P0^-1 )
    likelihood   y_uj =  z_u . e_j  +  noise,   noise ~ Normal(0, 1/tau_j)

with y_uj the residual of rating j after the global mean, the user bias
and the item bias have been removed. The posterior mean is exact:

    Lambda_u = P0 + sum_j tau_j e_j e_j^T
    z_u      = Lambda_u^-1 ( P0 m_u + sum_j tau_j y_uj e_j )

computed through the Woodbury identity, so the matrix actually inverted
is k by k rather than d by d.

Expert B enters in one of two architectures.

  parallel   it contributes to the prior mean, alongside Expert A:
                 m_u = ( pA m_A + pB z_B ) / ( pA + pB )
             so Expert A and Expert B share the prior between them and
             Expert C then updates it.

  sequence   it fits what the other two leave unexplained:
                 z_u = posterior(m_A, evidence) + w * z_B
             where w starts at exactly zero, so the model begins
             identical to the two-expert version and the correction only
             grows if it earns its place against weight decay.

Three properties hold by arithmetic rather than by training:

  1  With no ratings the likelihood sum is empty and Expert B is inert,
     so z_u = m_A exactly. Zero-shot behaviour is guaranteed.
  2  Every term added to Lambda_u is positive semidefinite, so posterior
     precision never decreases as evidence arrives.
  3  As the history grows the prior term becomes negligible and the
     estimate converges on the weighted least squares solution.

The latent dimension is configurable. The encoder produces 384
dimensions, but at most k directions can be constrained by k ratings, so
a large latent space leaves most directions sitting on the prior however
long the history. A smaller space lets the evidence reach further and
cuts the item table from 1.5 million parameters to a fraction of that.
When one is given, the item table is initialised from the leading
principal components of the encoder vectors rather than at random.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.experts import (
    ExpertA, ExpertBHyper, ExpertBNeighbour, ExpertC, inverse_softplus,
)


class LifeMoE(nn.Module):

    def __init__(self, n_items, n_attributes, item_vectors, mu,
                 hidden=256, dropout=0.1,
                 use_experts=("A", "C"),
                 expert_b="neighbour",
                 architecture="parallel",
                 latent_dim=None,
                 bias_shrinkage=5.0,
                 n_neighbours=20,
                 neighbour_temperature=0.1,
                 learn_noise=True,
                 combine="posterior",
                 crossover=5.0):
        super().__init__()

        raw = torch.as_tensor(item_vectors, dtype=torch.float32)
        d = raw.shape[1] if latent_dim is None else int(latent_dim)

        self.d = d
        self.use_experts = tuple(use_experts)
        self.architecture = architecture
        self.bias_shrinkage = float(bias_shrinkage)
        self.combine = combine

        # The item table. Every expert is scored against it and the
        # likelihood is written in terms of it, so the vectors that
        # explain a rating are the vectors a prediction is made against.
        if latent_dim is None:
            table = raw.clone()
        else:
            centred = raw - raw.mean(dim=0, keepdim=True)
            _, _, components = torch.pca_lowrank(centred, q=min(d + 8, raw.shape[1]))
            table = centred @ components[:, :d]
            table = table / table.norm(dim=1, keepdim=True).clamp(min=1e-8)
        self.item_table = nn.Embedding.from_pretrained(table, freeze=False)

        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.item_bias.weight)
        self.register_buffer("mu", torch.tensor(float(mu)))

        self.expert_a = (ExpertA(n_attributes, d, hidden, dropout)
                         if "A" in self.use_experts else None)
        self.expert_c = (ExpertC(n_items, learn_noise=learn_noise)
                         if "C" in self.use_experts else None)

        if "B" not in self.use_experts or expert_b == "none":
            self.expert_b = None
            self.expert_b_kind = "none"
        elif expert_b == "hyper":
            self.expert_b = ExpertBHyper(d, hidden, dropout)
            self.expert_b_kind = "hyper"
        else:
            self.expert_b = ExpertBNeighbour(d, n_neighbours,
                                             neighbour_temperature)
            self.expert_b_kind = "neighbour"

        # One rating contributes tau * ||e||^2 of precision along its own
        # direction, so setting the prior precision to a multiple of the
        # mean squared norm fixes how far one rating may move the
        # estimate, whatever scale the encoder happens to produce.
        norm_square = float((table ** 2).sum(dim=1).mean())
        self.register_buffer("norm_square",
                             torch.tensor(max(norm_square, 1e-8)))

        self.raw_prior_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(max(crossover * norm_square, 1e-6))))
        self.raw_a_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(1.0)))
        self.raw_b_precision = nn.Parameter(
            torch.full((d,), inverse_softplus(1.0)))

        # The sequence correction. Exactly zero at initialisation, free to
        # take either sign, and subject to weight decay, so it has to earn
        # its magnitude rather than being handed one.
        self.sequence_gate = nn.Parameter(torch.zeros(d))

    # ------------------------------------------------------------------
    # Baseline pieces
    # ------------------------------------------------------------------

    def user_bias(self, support_items, support_ratings, mask):
        """
        How generously this user rates, estimated from the support.

        The divisor is k + lambda rather than k, which pulls the estimate
        towards zero when few ratings support it. With no ratings it is
        exactly zero and the prediction falls back to mu + b_i.
        """
        item_b = self.item_bias(support_items).squeeze(-1)
        residual = (support_ratings - self.mu - item_b) * mask
        k = mask.sum(dim=1, keepdim=True)
        return residual.sum(dim=1, keepdim=True) / (k + self.bias_shrinkage)

    def residuals(self, support_items, support_ratings, mask, bu):
        """How far each rating departed from what the baseline expected."""
        item_b = self.item_bias(support_items).squeeze(-1)
        return (support_ratings - self.mu - bu - item_b) * mask

    # ------------------------------------------------------------------
    # The posterior
    # ------------------------------------------------------------------

    def posterior(self, m, support_vectors, residuals, mask, support_items):
        """
        The exact posterior mean, by Woodbury.

        With S the diagonal of sqrt(tau), zero on the padded positions,
        F = S E and g = S y:

            A = P0^-1,  u = m + A F^T g,  z = u - A F^T (I + F A F^T)^-1 F u

        The padding leaves the identity on its rows, so the system stays
        well conditioned and padded ratings contribute nothing. With no
        ratings F is zero and z is m exactly.
        """
        if self.expert_c is None:
            return m

        p0 = F.softplus(self.raw_prior_precision).clamp(min=1e-4)
        a = 1.0 / p0

        tau = self.expert_c.rating_precision_raw(support_items)
        s = tau.sqrt() * mask

        scaled = support_vectors * s.unsqueeze(-1)
        g = residuals * s

        if self.combine == "isotropic":
            information = (scaled * g.unsqueeze(-1)).sum(dim=1)
            k = mask.sum(dim=1, keepdim=True)
            return (p0 * m + information) / (p0 + k * self.norm_square)

        u = m + (scaled * g.unsqueeze(-1)).sum(dim=1) * a
        scaled_a = scaled * a
        gram = torch.bmm(scaled_a, scaled.transpose(1, 2))

        eye = torch.eye(gram.shape[1], device=gram.device, dtype=gram.dtype)
        system = gram + eye
        rhs = torch.bmm(scaled, u.unsqueeze(-1))

        # Symmetric positive definite by construction, so Cholesky is both
        # cheaper and better behaved than a general solve, which on CUDA
        # returns NaN silently when it cannot cope.
        factor, info = torch.linalg.cholesky_ex(system)
        if int(info.max()) != 0:
            system = system + 1e-4 * eye
            factor, info = torch.linalg.cholesky_ex(system)
        solution = (torch.cholesky_solve(rhs, factor) if int(info.max()) == 0
                    else torch.linalg.solve(system, rhs))

        return u - (scaled_a * solution).sum(dim=1)

    # ------------------------------------------------------------------
    # The user vector
    # ------------------------------------------------------------------

    def user_vector(self, batch):
        """
        Returns the user vector, the user bias, and the three parts of the
        vector attributable to Experts A, B and C, for diagnostics.
        """
        support_items = batch["support_items"]
        mask = batch["support_mask"]
        n = support_items.shape[0]

        bu = self.user_bias(support_items, batch["support_ratings"], mask)
        res = self.residuals(support_items, batch["support_ratings"], mask, bu)
        support_vectors = self.item_table(support_items)

        if self.expert_c is None:
            information = support_vectors.new_zeros(n, self.d)
        else:
            information, _, _ = self.expert_c(
                support_vectors, res, mask, support_items)

        m_a = (self.expert_a(batch["attributes"]) if self.expert_a is not None
               else information.new_zeros(n, self.d))

        if self.expert_b is None:
            z = self.posterior(m_a, support_vectors, res, mask, support_items)
            return z, bu, m_a, information.new_zeros(n, self.d), z - m_a

        z_b, confidence = self.expert_b(
            support_vectors, res, mask, batch["state"], information=information)

        if self.architecture == "sequence":
            # Expert B sees only what the other two leave unexplained.
            base = self.posterior(m_a, support_vectors, res, mask, support_items)
            part_b = self.sequence_gate * z_b * confidence
            return base + part_b, bu, m_a, part_b, base - m_a

        # Parallel: Expert B shares the prior with Expert A.
        pa = F.softplus(self.raw_a_precision).unsqueeze(0).expand(n, self.d)
        pb = F.softplus(self.raw_b_precision).unsqueeze(0) * confidence
        total = pa + pb
        part_a, part_b = pa * m_a / total, pb * z_b / total

        m = part_a + part_b
        z = self.posterior(m, support_vectors, res, mask, support_items)
        return z, bu, part_a, part_b, z - m

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, z, bu, items):
        """One inner product per candidate item. items: (B, Q) -> (B, Q)."""
        e = self.item_table(items)
        item_b = self.item_bias(items).squeeze(-1)
        return self.mu + bu + item_b + (e * z.unsqueeze(1)).sum(dim=-1)

    def forward(self, batch):
        """
        Returns
          predictions  (B, Q)
          weights      (B, 3) the share of the personalised part of the
                       prediction contributed by Experts A, B and C
        """
        z, bu, part_a, part_b, part_c = self.user_vector(batch)
        predictions = self.score(z, bu, batch["query_items"])
        weights = self.blend_weights(
            self.item_table(batch["query_items"]), batch["query_mask"],
            part_a, part_b, part_c)
        return predictions, weights

    def blend_weights(self, query_vectors, query_mask, part_a, part_b, part_c):
        """
        Decompose the personalised part of the prediction.

        The inner product is linear in the user vector, so each query
        item's score splits exactly into what each expert contributed.
        Measuring this on the predictions rather than on the precision
        matrix matters: most latent directions are never touched by any
        evidence, and a precision-based share would be dominated by
        directions that play no part in the answer.
        """
        def share(vector):
            contribution = (query_vectors * vector.unsqueeze(1)).sum(dim=-1)
            return (contribution.abs() * query_mask).sum(dim=1)

        a, b, c = share(part_a), share(part_b), share(part_c)
        total = a + b + c
        empty = total < 1e-8
        a = torch.where(empty, torch.ones_like(a), a)
        total = torch.where(empty, torch.ones_like(total), total)
        return torch.stack([a / total, b / total, c / total], dim=1)

    # ------------------------------------------------------------------
    # Reference bank for the neighbourhood expert
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_bank(self, support_items, support_ratings, mask, attributes):
        """
        Encode reference users: a key, the direction of their evidence,
        and a value, their estimated vector.

        Expert B is deliberately not used here. A reference user's vector
        must not depend on other reference users, or the bank would be
        defined in terms of itself.
        """
        bu = self.user_bias(support_items, support_ratings, mask)
        res = self.residuals(support_items, support_ratings, mask, bu)
        support_vectors = self.item_table(support_items)
        n = support_items.shape[0]

        if self.expert_c is None:
            information = support_vectors.new_zeros(n, self.d)
        else:
            information, _, _ = self.expert_c(
                support_vectors, res, mask, support_items)

        m = (self.expert_a(attributes) if self.expert_a is not None
             else information.new_zeros(n, self.d))

        return information, self.posterior(
            m, support_vectors, res, mask, support_items)


def loss_function(predictions, targets, mask, weights=None,
                  entropy_coefficient=0.0):
    """
    Squared error over the real targets.

    The trailing arguments are accepted and ignored. An earlier design
    needed an entropy reward to stop a learned gate collapsing; there is
    no learned gate now, so there is nothing to regularise.
    """
    error = ((predictions - targets) ** 2) * mask
    mse = error.sum() / mask.sum().clamp(min=1.0)
    return mse, mse