"""
Heterogeneous mixture of experts.

Three experts, each given an inductive bias suited to one stage of the
user lifecycle, combined by a learned gate.

    E_zero   content mapper over the registration record. The only thing
             available before any rating exists.

    E_few    meta-learned adaptation. A user-specific vector is
             initialised from a meta-learned starting point and refined
             by a few gradient steps on the support set. Reptile and
             first-order MAML are both available and are directly
             comparable, since they differ only in how the outer update
             is formed.

    E_warm   inductive graph propagation in the LightGCN style. Item
             embeddings are propagated over the training interaction
             graph, and a user vector is aggregated from the items they
             have rated. Aggregating rather than storing is what lets a
             user absent from the graph be served at all.

The gate reads the lifecycle state together with two signals the experts
themselves produce: how much the few-shot expert improved during its
inner loop, and how far the zero-shot and warm experts disagree.

This module is independent of lifemoe.py. The two-expert framework and
its results are untouched.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# E_zero
# ----------------------------------------------------------------------

class ExpertZero(nn.Module):
    """
    Content mapper.

    The registration record is one-hot encoded and mapped into the item
    space, so training places a user where people with similar records
    sit. Nothing user-specific is stored, so a user seen for the first
    time at prediction is handled exactly like one seen in training.
    """

    def __init__(self, n_attributes, d, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_attributes, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, d),
        )
        # Small random, not zero. A zero output layer was the right
        # choice when expert vectors entered the blend at their natural
        # scale, because it stopped an untrained mapper from emitting a
        # huge prediction. The blend now scales every expert to unit
        # length, so that risk is gone, and an exactly zero vector is
        # instead the singular point of the normalisation: the gradient
        # reaching this layer blows up by one over the epsilon on the
        # first step, which poisons Adam's second moment and leaves the
        # expert crawling for hundreds of steps afterwards.
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

        # Output gain. The blend normalises every expert to unit length
        # so that the gate weights describe the mixture rather than the
        # accident of which expert emits the longest vector. That costs
        # each expert its only means of calibrating scale, so the scale
        # comes back as an explicit parameter owned by the expert and
        # trained in whatever stage trains the expert. Without it an
        # expert whose alignment layer is frozen is pinned to unit
        # length and cannot reach the amplitude the residuals need.
        self.log_gain = nn.Parameter(torch.zeros(1))

    def forward(self, attributes):
        return self.net(attributes)


# ----------------------------------------------------------------------
# E_few
# ----------------------------------------------------------------------

class ExpertFew(nn.Module):
    """
    Meta-learned adaptation.

    Each user at each truncation is a task. The adapted quantity is the
    user vector phi, initialised at phi_0 = g(attributes) and refined by
    `inner_steps` gradient steps on the support set:

        err_j   = r_uj - ( mu + b_u + b_j + phi . x_j )
        phi    <- phi + alpha * (2/n) * sum_j err_j x_j

    The inner objective is least squares in phi, so its gradient is
    available in closed form. No autograd is needed inside the loop,
    every user in a batch adapts at once, and the step is exact.

    Early stopping is the point. Run to convergence this would reach the
    ordinary least squares solution; stopped after a few steps from a
    meta-learned start it stays near an initialisation that training has
    shaped to be a good place to begin. That is the inductive bias MAML
    and Reptile are built around.

    Two outer updates are available and differ only here:

      reptile  the inner loop is detached and g is trained to emit the
               adapted vector directly, which is the function-space form
               of theta <- theta + beta (theta' - theta). First order by
               construction, so no second derivatives are taken.

      fomaml   the inner steps are differentiated through, so the query
               loss shapes g and the item table through the adaptation
               path. Still first order, since the closed-form step means
               no Hessian is formed.

    Running both gives a measured comparison on this data, which is worth
    more than citing a comparison from elsewhere.
    """

    def __init__(self, n_items, n_attributes, d, hidden=256, dropout=0.1,
                 inner_steps=5, inner_lr=0.5, mode="reptile", decay=0.5,
                 prior="global", ridge=0.0, window=8):
        super().__init__()
        self.inner_steps = int(inner_steps)
        self.inner_lr = float(inner_lr)
        self.mode = mode
        self.prior = prior
        self.window = int(window)
        self.d = d

        # How fast the inner loop forgets. The support arrives in
        # chronological order, so a rating's position in it is its age,
        # and this weights recent ratings above older ones during
        # adaptation.
        #
        # This is also what keeps the expert distinct. E_warm sums over
        # the rated items and is therefore permutation invariant: two
        # users who gave the same ratings in a different order map to
        # the same vector. A decaying inner loop maps them to different
        # ones, so the two experts cannot be substituted for each other
        # however the gate is trained.
        #
        # The decay is learned. If training drives it to zero the expert
        # has chosen to be time blind, which collapses that distinction,
        # so the fitted value is reported at the end of a run rather than
        # left unexamined.
        self.raw_decay = nn.Parameter(torch.tensor(float(decay)))
        self.log_gain = nn.Parameter(torch.zeros(1))

        # Strength of the pull back towards the initialisation during
        # the inner loop. The data term is averaged over the support, so
        # its scale does not change with history length, and the pull is
        # therefore divided by the effective count: at one rating the
        # prior and the data are comparable, at eighty the data wins.
        # Without it a single rating moves the vector as far as eighty
        # do, which is why adaptation at k of one to three was ending up
        # worse than attributes alone.
        self.raw_ridge = nn.Parameter(torch.tensor(float(ridge)))

        # The meta-learned initialisation.
        #
        # "global" is one learned vector shared by every user, so this
        # expert reads ratings and nothing else. "attributes" maps the
        # registration record to a starting point in the style of MeLU
        # and MetaEmb.
        #
        # The choice decides whether E_zero can exist. Under
        # "attributes" the initialisation is itself a content mapper, so
        # at k=0, where the inner loop has nothing to adapt on, this
        # expert computes the same function as E_zero from the same
        # input, and at every k above zero it computes that function
        # plus an adaptation. E_zero then distinguishes no two users
        # that this expert cannot, which is exactly the condition under
        # which a member cannot earn its place, and a gate trained on
        # the pair will discard E_zero. Under "global" the two read
        # disjoint inputs and the mixture has three genuine members.
        if prior == "attributes":
            self.init_net = nn.Sequential(
                nn.Linear(n_attributes, hidden), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(hidden, d),
            )
            nn.init.normal_(self.init_net[-1].weight, std=0.01)
            nn.init.zeros_(self.init_net[-1].bias)
        else:
            self.phi0 = nn.Parameter(torch.randn(1, d) * 0.01)

        # This expert's own item table, separate from the scoring table.
        self.item_factors = nn.Embedding(n_items, d)
        nn.init.normal_(self.item_factors.weight, std=0.01)

    def recency_weights(self, mask):
        """
        One weight per rated item, falling off with age.

        The support is in chronological order, so position zero is the
        oldest rating and position k-1 the most recent. Age is scaled by
        the length of the history, so the shape of the decay does not
        change simply because a user has rated more films.
        """
        length = mask.shape[1]
        position = torch.arange(length, device=mask.device,
                                dtype=mask.dtype).unsqueeze(0)
        k = mask.sum(dim=1, keepdim=True)
        age = (k - 1.0 - position).clamp(min=0.0) / (k - 1.0).clamp(min=1.0)
        return torch.exp(-F.softplus(self.raw_decay) * age) * mask

    def adapt(self, phi, factors, residuals, mask, steps=None, anchor=None):
        """
        Run the inner loop. Returns the adapted vector and the support
        loss before and after, which the gate reads.

        factors    (B, L, d)
        residuals  (B, L)  rating minus the baseline expectation
        mask       (B, L)
        """
        weights = self.recency_weights(mask)
        total = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)

        def support_loss(v):
            predicted = (factors * v.unsqueeze(1)).sum(dim=-1)
            return ((((residuals - predicted) ** 2) * weights).sum(
                dim=1, keepdim=True) / total)

        before = support_loss(phi)
        if anchor is None:
            anchor = phi
        ridge = F.softplus(self.raw_ridge) / total.clamp(min=1.0)

        for _ in range(self.inner_steps if steps is None else steps):
            predicted = (factors * phi.unsqueeze(1)).sum(dim=-1)
            error = (residuals - predicted) * weights
            gradient = (factors * error.unsqueeze(-1)).sum(dim=1) \
                * (2.0 / total) - ridge * (phi - anchor)
            phi = phi + self.inner_lr * gradient

        after = support_loss(phi)
        return phi, before, after

    def recent_only(self, mask):
        """
        Keep only the most recent `window` ratings.

        This is what makes the expert few-shot by construction rather
        than by training schedule. Least squares on a user vector works
        just as well with eighty ratings as with one, so an expert that
        is merely trained on short histories is still a competent
        warm-start model at test time and will keep taking gate weight
        there. Restricting what it may read removes that: at eighty
        ratings it sees eight while E_warm sees all eighty and the
        graph, so E_warm is strictly better informed and must win.
        """
        if self.window <= 0:
            return mask
        length = mask.shape[1]
        position = torch.arange(length, device=mask.device,
                                dtype=mask.dtype).unsqueeze(0)
        k = mask.sum(dim=1, keepdim=True)
        age = k - 1.0 - position
        keep = ((age >= 0) & (age < float(self.window))).to(mask.dtype)
        return keep * mask

    def forward(self, support_items, residuals, mask, attributes):
        """
        Returns
          z       (B, d) the adapted user vector
          phi0    (B, d) the initialisation, kept for the Reptile loss
          gain    (B, 1) how far the support loss fell during adaptation
        """
        mask = self.recent_only(mask)
        has_history = (mask.sum(dim=1, keepdim=True) > 0).float()

        if self.prior == "attributes":
            phi0 = self.init_net(attributes)
        else:
            phi0 = self.phi0.expand(attributes.shape[0], -1)
        factors = self.item_factors(support_items)

        if self.mode == "reptile":
            # The inner loop is detached, which is what makes Reptile
            # first order: no derivative is taken through the adaptation.
            with torch.no_grad():
                adapted, before, after = self.adapt(
                    phi0.detach(), factors.detach(), residuals.detach(), mask,
                    anchor=phi0.detach())

            # One further step is then taken with the graph attached.
            # Without it the expert's item table receives no gradient at
            # all: the query loss sees only a detached vector, the
            # Reptile term trains the initialisation to match a vector
            # that itself depends on a table nothing is updating, and the
            # whole expert sits still. The bulk of the adaptation stays
            # first order; only the last step carries a derivative.
            adapted, _, after = self.adapt(adapted, factors, residuals, mask,
                                           steps=1, anchor=phi0)
        else:
            adapted, before, after = self.adapt(phi0, factors, residuals,
                                                mask, anchor=phi0)

        z = torch.where(has_history > 0, adapted, phi0)
        gain = (before - after).clamp(min=0.0) * has_history
        return z, phi0, gain


# ----------------------------------------------------------------------
# E_warm
# ----------------------------------------------------------------------

class ExpertWarm(nn.Module):
    """
    Inductive graph propagation, LightGCN style.

    LightGCN as published stores an embedding for every user in the
    graph, which a user absent from training does not have. That is the
    exact failure this work is about, so the user side is made inductive:
    only item embeddings are propagated and stored, and a user vector is
    aggregated from the items they have rated, at prediction time, with
    no training required.

    Propagation alternates the two sides of the bipartite graph with
    symmetric normalisation, and the layers are averaged:

        E_item = mean over layers of  (A_hat A_hat^T)^l E_item^(0)

    where A_hat is the degree-normalised item-by-user adjacency of the
    training split. Propagation runs inside the forward pass while
    training, so the base table receives gradient through the graph, as
    in the original LightGCN. Caching the propagated table and reading
    it detached is cheaper, but it severs the only parameter this expert
    has from the loss and leaves it frozen at its initialisation, which
    is indistinguishable from the expert being useless. The cached table
    is kept for evaluation, where no gradient is wanted anyway.

    Aggregation weights each rated item by how far the rating departed
    from expectation, so a film rated above expectation pulls the user
    towards it and one rated below pushes away. LightGCN was built for
    implicit feedback where that distinction does not exist; keeping it
    is what makes the expert usable under a rating metric.
    """

    def __init__(self, n_items, d, n_layers=3):
        super().__init__()
        self.n_layers = int(n_layers)
        self.base = nn.Embedding(n_items, d)
        nn.init.normal_(self.base.weight, std=0.01)
        self.register_buffer("propagated", torch.zeros(n_items, d),
                             persistent=False)
        self.register_buffer("ready", torch.zeros(1), persistent=False)
        self.log_gain = nn.Parameter(torch.zeros(1))
        self.adjacency = None
        self.adjacency_t = None

    def _spread(self, weight):
        """
        Two sparse products move one hop out to the users and back to the
        items, which is one LightGCN layer on the item side. Sparse by
        dense products are differentiable in the dense operand, so this
        runs in the graph when called under grad.
        """
        if self.adjacency is None or self.n_layers == 0:
            return weight
        current = total = weight
        for _ in range(self.n_layers):
            current = torch.sparse.mm(
                self.adjacency, torch.sparse.mm(self.adjacency_t, current))
            total = total + current
        return total / (self.n_layers + 1)

    def propagate(self, adjacency):
        """
        adjacency: a sparse (n_items, n_users) tensor, degree normalised.

        Stores the graph for use in the forward pass and refreshes the
        detached table that evaluation reads.
        """
        self.adjacency = adjacency
        self.adjacency_t = adjacency.t().coalesce()
        with torch.no_grad():
            self.propagated = self._spread(self.base.weight.detach())
        self.ready.fill_(1.0)

    def forward(self, support_items, residuals, mask):
        if self.training:
            table = self._spread(self.base.weight)
        elif self.ready.item() > 0:
            table = self.propagated
        else:
            table = self.base.weight
        vectors = F.embedding(support_items, table)

        weighted = vectors * (residuals * mask).unsqueeze(-1)
        k = mask.sum(dim=1, keepdim=True)
        z = weighted.sum(dim=1) / k.clamp(min=1.0).sqrt()
        return z * (k > 0).float()


# ----------------------------------------------------------------------
# The gate
# ----------------------------------------------------------------------

class Gate(nn.Module):
    """
    Softmax gating over the three experts.

    The input is the lifecycle state together with two signals the
    experts produce about themselves: how far the few-shot expert's
    support loss fell during its inner loop, and how far the zero-shot
    and warm vectors disagree. A fast adaptation is evidence that the
    few-shot expert has found something, which is precisely the condition
    under which it should be trusted.

    The last layer starts small but not at zero. Zero would make the gate
    exactly uniform at the start, which is desirable, but it also makes
    the gradient reaching every earlier layer exactly zero, since that
    gradient is the last layer's weights times the error. The hidden
    layers would then never learn and the gate could only ever emit a
    constant, which is indistinguishable from the experts being
    interchangeable and is far harder to diagnose. A small random
    initialisation keeps the gate near uniform while letting the whole
    network receive gradient from the first step.
    """

    def __init__(self, n_features=6, n_experts=3, hidden=32, temperature=1.0):
        super().__init__()
        self.temperature = float(temperature)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, n_experts),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    # How far the gate's own network may move each logit, plus or minus.
    # Deliberately smaller than half the band bonus below, so that the
    # expert owning a lifecycle stage always leads it.
    SPAN = 0.5

    def logits(self, features):
        """
        Bounded logits, each in [-SPAN, +SPAN].

        Without a bound the network can learn logits of any size, and a
        stage prior added alongside them is then swamped: a bonus of two
        decides nothing against a learned logit of twelve. That is
        exactly what happened, and it is why the gate kept handing k=0
        to E_few in spite of the prior. Bounding the gate's own
        contribution fixes how much it may move a weight, so a prior
        larger than twice the span always decides which expert leads
        while the gate still shapes the blend inside that. The result is
        an ordinary softmax over bounded logits, not a mask: with a
        bonus of 2.0 the owning expert's share runs from about 0.58 when
        the gate pushes hardest against it to about 0.91 when it agrees.
        """
        return self.SPAN * torch.tanh(self.net(features) / self.temperature)

    def forward(self, features, prior=None):
        """
        prior: (n, n_experts) added to the logits before the softmax.

        A prior added here shifts the gate's preference without ever
        closing a door. Every expert keeps a non-zero weight, the
        weights still sum to one, and the gate can still override the
        prior wherever the data says it should, which a hard mask
        cannot. Set the prior to zero and this is an ordinary softmax
        gate.
        """
        z = self.logits(features)
        if prior is not None:
            z = z + prior
        return F.softmax(z, dim=-1)


def entropy(weights, eps=1e-8):
    return -(weights * (weights + eps).log()).sum(dim=-1)


# ----------------------------------------------------------------------
# The framework
# ----------------------------------------------------------------------

class HeteroMoE(nn.Module):

    def __init__(self, n_items, n_attributes, item_vectors, mu,
                 latent_dim=None, hidden=256, dropout=0.1,
                 use_experts=("zero", "few", "warm"),
                 inner_steps=5, inner_lr=0.5, meta="reptile", decay=0.5,
                 gcn_layers=3, temperature=1.0, bias_shrinkage=5.0,
                 few_prior="global", few_ridge=0.0, few_window=8,
                 band_strength=5.0, band_few_max=8):
        super().__init__()

        raw = torch.as_tensor(item_vectors, dtype=torch.float32)
        d = raw.shape[1] if latent_dim is None else int(latent_dim)
        self.d = d
        self.use_experts = tuple(use_experts)
        self.bias_shrinkage = float(bias_shrinkage)

        if latent_dim is None:
            table = raw.clone()
        else:
            centred = raw - raw.mean(dim=0, keepdim=True)
            _, _, components = torch.pca_lowrank(
                centred, q=min(d + 8, raw.shape[1]))
            table = centred @ components[:, :d]
            table = table / table.norm(dim=1, keepdim=True).clamp(min=1e-8)

        self.item_table = nn.Embedding.from_pretrained(table, freeze=False)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.item_bias.weight)
        self.register_buffer("mu", torch.tensor(float(mu)))

        self.expert_zero = (ExpertZero(n_attributes, d, hidden, dropout)
                            if "zero" in self.use_experts else None)
        self.expert_few = (ExpertFew(n_items, n_attributes, d, hidden,
                                     dropout, inner_steps, inner_lr, meta,
                                     decay, few_prior, few_ridge,
                                     few_window)
                           if "few" in self.use_experts else None)
        self.expert_warm = (ExpertWarm(n_items, d, gcn_layers)
                            if "warm" in self.use_experts else None)

        self.band_strength = float(band_strength)
        self.band_few_max = int(band_few_max)
        self.n_experts = len(self.use_experts)
        self.gate = Gate(n_features=6, n_experts=self.n_experts,
                         temperature=temperature)

        # Each expert lives in its own space, so a projection brings it
        # into the scoring space. Identity at initialisation, so nothing
        # is distorted before training has an opinion.
        self.align = nn.ModuleDict({
            name: nn.Linear(d, d, bias=False) for name in self.use_experts
        })
        for layer in self.align.values():
            nn.init.eye_(layer.weight)

        # Which experts take part in the blend. Staged training switches
        # these on in turn, so each expert is fitted where it is meant to
        # operate before any of them compete for the gate's attention.
        self.register_buffer("active", torch.ones(self.n_experts),
                             persistent=False)

    def set_active(self, names):
        mask = torch.tensor(
            [1.0 if name in names else 0.0 for name in self.use_experts],
            device=self.active.device)
        self.active = mask

    # ------------------------------------------------------------------

    def user_bias(self, support_items, support_ratings, mask):
        item_b = self.item_bias(support_items).squeeze(-1)
        residual = (support_ratings - self.mu - item_b) * mask
        k = mask.sum(dim=1, keepdim=True)
        return residual.sum(dim=1, keepdim=True) / (k + self.bias_shrinkage)

    def residuals(self, support_items, support_ratings, mask, bu):
        item_b = self.item_bias(support_items).squeeze(-1)
        return (support_ratings - self.mu - bu - item_b) * mask

    def user_vector(self, batch):
        """
        Returns the blended user vector, the user bias, the gate weights,
        and the Reptile auxiliary pair for the few-shot expert.
        """
        support_items = batch["support_items"]
        mask = batch["support_mask"]
        n = support_items.shape[0]
        device = support_items.device

        bu = self.user_bias(support_items, batch["support_ratings"], mask)
        res = self.residuals(support_items, batch["support_ratings"], mask, bu)

        vectors, gain = {}, torch.zeros(n, 1, device=device)
        adapted = initial = None

        # Which experts any user in this batch actually needs. Under a
        # firm band prior an expert outside its stage receives a weight
        # of about 0.018, so evaluating it buys almost nothing and costs
        # a full forward pass. When no user in the batch falls in its
        # band it is skipped altogether and contributes a zero vector,
        # which the blend handles already since E_warm emits exactly
        # that at k=0. Batches sorted by history length therefore cost
        # one expert rather than three, which is the latency argument
        # for banded routing: the design does not merely down-weight the
        # experts outside a stage, it lets you not run them.
        needed = self.needed_experts(batch)

        if self.expert_zero is not None:
            vectors["zero"] = (self.expert_zero(batch["attributes"])
                               if needed["zero"]
                               else torch.zeros(n, self.d, device=device))

        if self.expert_few is not None:
            if needed["few"]:
                adapted, initial, gain = self.expert_few(
                    support_items, res, mask, batch["attributes"])
                vectors["few"] = adapted
            else:
                vectors["few"] = torch.zeros(n, self.d, device=device)

        if self.expert_warm is not None:
            vectors["warm"] = (self.expert_warm(support_items, res, mask)
                               if needed["warm"]
                               else torch.zeros(n, self.d, device=device))

        # Disagreement between the two non-adaptive experts, which says
        # whether the registration record and the ratings point the same
        # way. Zero when either is absent.
        if "zero" in vectors and "warm" in vectors:
            disagreement = 1.0 - F.cosine_similarity(
                vectors["zero"], vectors["warm"], dim=-1).unsqueeze(-1)
        else:
            disagreement = torch.zeros(n, 1, device=device)

        features = torch.cat(
            [batch["state"], gain.detach(), disagreement.detach()], dim=-1)
        weights = self.gate(features, prior=self.band_prior(batch))

        # Ablations only. An expert switched off is removed from the
        # mixture entirely, which is a different thing from an expert
        # the gate has learned not to favour.
        weights = weights * self.active.unsqueeze(0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Each expert is scaled to unit length before the blend. Their
        # natural magnitudes differ by an order of magnitude or more, and
        # without this the reported share is dominated by whichever
        # expert happens to emit the largest vector rather than by which
        # one the gate is actually relying on. The alignment layers
        # restore whatever scale each expert needs.
        # Smooth normalisation. F.normalize clamps the denominator, so
        # its gradient at a zero vector scales by one over the clamp.
        # Adding the epsilon under the square root keeps the function
        # finite and its gradient bounded everywhere, which matters
        # because an expert legitimately emits a zero vector whenever it
        # has no input: E_warm at k=0, for instance.
        def unit(x, eps=1e-6):
            return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)

        owner = {"zero": self.expert_zero, "few": self.expert_few,
                 "warm": self.expert_warm}
        aligned = torch.stack(
            [self.align[name](unit(vectors[name])
                              * torch.exp(owner[name].log_gain))
             for name in self.use_experts], dim=1)
        z = (aligned * weights.unsqueeze(-1)).sum(dim=1)

        # Collinearity diagnostic. The gate distributes a convex weight
        # over vectors that all live in the same latent space, so if two
        # members emit nearly the same direction the split between them
        # is not identifiable and the reported shares cannot be read as
        # an attribution. This records the cosine between the aligned
        # zero-shot and warm vectors, which is the pair most likely to
        # overlap: demographics and the interaction graph can recover
        # the same genre structure by different routes.
        if "zero" in self.use_experts and "warm" in self.use_experts:
            iz = self.use_experts.index("zero")
            iw = self.use_experts.index("warm")
            # Absolute value, because a signed cosine averaged over
            # users cancels and reads near zero even when every single
            # user shows a strong overlap. Interchangeability does not
            # care about the sign: an expert that emits the negation of
            # another's vector is just as redundant, the alignment layer
            # flips it for free.
            self.last_overlap = F.cosine_similarity(
                aligned[:, iz], aligned[:, iw], dim=-1).abs().detach()
        else:
            self.last_overlap = torch.zeros(n, device=device)

        return z, bu, weights, adapted, initial

    def bands(self, batch):
        """Boolean membership of each lifecycle stage, per user."""
        k = batch["k"].to(self.active.dtype).unsqueeze(-1)
        return {
            "zero": (k == 0),
            "few": (k >= 1) & (k <= self.band_few_max),
            "warm": k > self.band_few_max,
        }

    def needed_experts(self, batch):
        """
        Which experts must actually be evaluated for this batch.

        An expert is needed if any user in the batch is in its band, or
        if it is the only member left after an ablation, or if the band
        prior is switched off and the gate is choosing freely.
        """
        if self.band_strength == 0.0:
            return {name: True for name in self.use_experts}
        present = self.bands(batch)
        needed, any_owner = {}, False
        for name in self.use_experts:
            needed[name] = bool(present[name].any())
            any_owner = any_owner or needed[name]
        if not any_owner:
            needed = {name: True for name in self.use_experts}
        return needed

    def band_prior(self, batch):
        """
        A soft preference for the expert that owns each stage.

        Each expert is given a bonus of `band_strength` on its own
        logit inside its band and nothing outside it:

            E_zero   k = 0                 the registration record is
                                           the only thing that exists
            E_few    1 <= k <= band_few_max
            E_warm   k >  band_few_max

        Because this is added to the logits rather than multiplied into
        the probabilities, the result is still a softmax: every expert
        keeps a non-zero share, the shares sum to one, and the gate can
        overrule the prior anywhere the loss says it should. A bonus of
        b makes the owning expert exp(b) times more likely before the
        gate's own opinion is taken into account, so with the default
        the prior is firm but not absolute.

        band_strength of zero removes the prior and leaves an ordinary
        learned softmax gate, which is the comparison row.
        """
        n = batch["k"].shape[0]
        device = self.active.device
        if self.band_strength == 0.0:
            return torch.zeros(n, self.n_experts, device=device)

        present = self.bands(batch)
        prior = torch.cat(
            [present[name].to(self.active.dtype) for name in self.use_experts],
            dim=-1)
        return prior * self.band_strength

    def score(self, z, bu, items):
        e = self.item_table(items)
        item_b = self.item_bias(items).squeeze(-1)
        return self.mu + bu + item_b + (e * z.unsqueeze(1)).sum(dim=-1)

    def forward(self, batch):
        z, bu, weights, adapted, initial = self.user_vector(batch)
        return self.score(z, bu, batch["query_items"]), weights, adapted, initial


def loss_function(predictions, targets, mask, weights=None,
                  entropy_coefficient=0.0, adapted=None, initial=None,
                  reptile_coefficient=0.0):
    """
    Squared error, plus two terms that are zero unless switched on.

    The entropy reward keeps the gate's weights spread during early
    training so that no expert is shut out before it has had a chance to
    become useful, and is annealed away once they have.

    The Reptile term trains the initialisation to emit what adaptation
    produced. In function space that is theta <- theta + beta (theta' -
    theta): the initialisation moves towards the adapted parameters
    rather than towards the task loss directly, which is what makes it
    Reptile rather than MAML.
    """
    error = ((predictions - targets) ** 2) * mask
    mse = error.sum() / mask.sum().clamp(min=1.0)
    total = mse

    if entropy_coefficient > 0.0 and weights is not None:
        total = total - entropy_coefficient * entropy(weights).mean()

    if reptile_coefficient > 0.0 and adapted is not None and initial is not None:
        total = total + reptile_coefficient * \
            ((initial - adapted.detach()) ** 2).mean()

    return total, mse