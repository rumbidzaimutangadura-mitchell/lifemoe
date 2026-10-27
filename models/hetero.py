"""

Three experts:

    E_zero   content mapper over the registration record. The only thing
             available before any rating exists.

    E_few    meta-learned adaptation using reptile. A user-specific vector is
             initialised from a meta-learned starting point and refined
             by a few gradient steps on the support set. 

    E_warm   inductive graph propagation in the LightGCN style. Item
             embeddings are propagated over the training interaction
             graph, and a user vector is aggregated from the items they
             have rated. Aggregating rather than storing is what lets a
             user absent from the graph be served at all.

The gate reads the lifecycle state together with two signals the experts
themselves produce: how much the few-shot expert improved during its
inner loop, and how far the zero-shot and warm experts disagree.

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
        
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

        
        self.log_gain = nn.Parameter(torch.zeros(1))

    def forward(self, attributes):
        return self.net(attributes)


# ----------------------------------------------------------------------
# E_few
# ----------------------------------------------------------------------

class ExpertFew(nn.Module):
    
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

       
        self.raw_decay = nn.Parameter(torch.tensor(float(decay)))
        self.log_gain = nn.Parameter(torch.zeros(1))

        self.raw_ridge = nn.Parameter(torch.tensor(float(ridge)))

       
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
       
        length = mask.shape[1]
        position = torch.arange(length, device=mask.device,
                                dtype=mask.dtype).unsqueeze(0)
        k = mask.sum(dim=1, keepdim=True)
        age = (k - 1.0 - position).clamp(min=0.0) / (k - 1.0).clamp(min=1.0)
        return torch.exp(-F.softplus(self.raw_decay) * age) * mask

    def adapt(self, phi, factors, residuals, mask, steps=None, anchor=None):
       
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
       
        mask = self.recent_only(mask)
        has_history = (mask.sum(dim=1, keepdim=True) > 0).float()

        if self.prior == "attributes":
            phi0 = self.init_net(attributes)
        else:
            phi0 = self.phi0.expand(attributes.shape[0], -1)
        factors = self.item_factors(support_items)

        if self.mode == "reptile":
            
            with torch.no_grad():
                adapted, before, after = self.adapt(
                    phi0.detach(), factors.detach(), residuals.detach(), mask,
                    anchor=phi0.detach())

          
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
        
        if self.adjacency is None or self.n_layers == 0:
            return weight
        current = total = weight
        for _ in range(self.n_layers):
            current = torch.sparse.mm(
                self.adjacency, torch.sparse.mm(self.adjacency_t, current))
            total = total + current
        return total / (self.n_layers + 1)

    def propagate(self, adjacency):
        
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
   

    def __init__(self, n_features=6, n_experts=3, hidden=32, temperature=1.0):
        super().__init__()
        self.temperature = float(temperature)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, n_experts),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    SPAN = 0.5

    def logits(self, features):
       
        return self.SPAN * torch.tanh(self.net(features) / self.temperature)

    def forward(self, features, prior=None):
       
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
                 band_strength=5.0, band_few_max=8,
                 band_shape="soft", zero_scale=1.5, warm_scale=6.0):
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
        self.band_shape = str(band_shape)
        self.zero_scale = float(zero_scale)
        self.warm_scale = float(warm_scale)
        self.n_experts = len(self.use_experts)
        self.gate = Gate(n_features=6, n_experts=self.n_experts,
                         temperature=temperature)

       
        self.align = nn.ModuleDict({
            name: nn.Linear(d, d, bias=False) for name in self.use_experts
        })
        for layer in self.align.values():
            nn.init.eye_(layer.weight)

        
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

        
        if "zero" in vectors and "warm" in vectors:
            disagreement = 1.0 - F.cosine_similarity(
                vectors["zero"], vectors["warm"], dim=-1).unsqueeze(-1)
        else:
            disagreement = torch.zeros(n, 1, device=device)

        features = torch.cat(
            [batch["state"], gain.detach(), disagreement.detach()], dim=-1)
        weights = self.gate(features, prior=self.band_prior(batch))

       
        weights = weights * self.active.unsqueeze(0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        
        def unit(x, eps=1e-6):
            return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)

        owner = {"zero": self.expert_zero, "few": self.expert_few,
                 "warm": self.expert_warm}
        aligned = torch.stack(
            [self.align[name](unit(vectors[name])
                              * torch.exp(owner[name].log_gain))
             for name in self.use_experts], dim=1)
        z = (aligned * weights.unsqueeze(-1)).sum(dim=1)

    
        if "zero" in self.use_experts and "warm" in self.use_experts:
            iz = self.use_experts.index("zero")
            iw = self.use_experts.index("warm")
           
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
        Every expert computes a real vector for every batch.

        A band shortcut stood here. It asked, per expert, whether ANY user
        in the batch fell inside that expert's lifecycle band, and if none
        did it replaced that expert's output with zeros for the whole
        batch. Under per-k evaluation every user shares one k, so only the
        owning expert produced a real vector and the other gate weights
        multiplied nothing: the mixture was a selection, not a blend, at
        any band strength above zero.

        It is removed. The weights the gate produces are the shares the
        experts actually receive, and --band-strength now controls how
        peaked the blend is rather than whether blending happens at all.
        """
        return {name: True for name in self.use_experts}

    def band_prior(self, batch):
        """
        The logit bonus given to each expert, as a function of k.

        hard  the whole bonus goes to the expert whose band contains k.
              E_zero therefore falls from 0.844 of the mixture at k=0 to
              0.018 at k=1, on the strength of a single rating.

        soft  the bonus is graded, so each expert gives way gradually:

                m_zero = exp(-k / zero_scale)          1 at k=0, decaying
                m_warm = k / (k + warm_scale)          0 at k=0, rising
                m_few  = (1 - m_zero) * (1 - m_warm)   peaking between

              With zero_scale 1.5 and warm_scale 6, E_zero still holds
              about 0.30 at k=1 and the hand-over to E_warm falls near
              k=13, which is band_few_max under the hard shape.
        """
        n = batch["k"].shape[0]
        device = self.active.device
        if self.band_strength == 0.0:
            return torch.zeros(n, self.n_experts, device=device)

        if self.band_shape == "soft":
            k = batch["k"].to(self.active.dtype).unsqueeze(-1).to(device)
            m = {"zero": torch.exp(-k / self.zero_scale),
                 "warm": k / (k + self.warm_scale)}
            m["few"] = (1.0 - m["zero"]) * (1.0 - m["warm"])
            soft = torch.cat([m[name] for name in self.use_experts], dim=-1)
            return soft * self.band_strength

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
   
    error = ((predictions - targets) ** 2) * mask
    mse = error.sum() / mask.sum().clamp(min=1.0)
    total = mse

    if entropy_coefficient > 0.0 and weights is not None:
        total = total - entropy_coefficient * entropy(weights).mean()

    if reptile_coefficient > 0.0 and adapted is not None and initial is not None:
        total = total + reptile_coefficient * \
            ((initial - adapted.detach()) ** 2).mean()

    return total, mse