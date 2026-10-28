#!/usr/bin/env python3
"""
Four classic baselines, evaluated under LifeMoE's own protocol.

The point of this script is that it does NOT reimplement the evaluation.
It loads the data exactly as train_hetero.main() does, builds an object
that exposes the two methods train_hetero.evaluate() calls, and then
calls that same evaluate(). The split, the truncation curriculum, the
101-item candidate shelf, the negative sampling generator, the relevance
threshold and every metric are therefore identical to the ones the
mixture is measured with, by construction rather than by agreement.

The four baselines:

  popularity   mu + b_i. No user term at all. This is the ordering the
               paper already reports at k = 0, made available at every k.

  bias         mu + b_u + b_i, with b_u estimated from the truncated
               support, not stored per user. Reduces to popularity at
               k = 0, since an empty support gives b_u = 0.

  mf           Biased matrix factorisation. Item factors are trained on
               the training users; the test user's factor is folded in
               from the support by ridge regression, which is what ALS
               does for an unseen user. Reduces to bias at k = 0.

  itemknn      Item-item cosine over shrunk, item-centred residuals,
               top-N neighbours, scored against the support. Needs no
               training. Reduces to popularity at k = 0.

One property is worth stating before the numbers are read, because it
looks like a defect and is not. A user bias is the same for every
candidate, so adding it cannot reorder a shelf. The bias baseline
therefore returns exactly the HR@10 and NDCG@10 of the popularity
baseline, and differs from it on RMSE and MAE alone. Only mf and
itemknn, which attach something item-specific to the user, can move a
ranking at all.

Every baseline is inductive in the same sense the framework is: no
parameter is stored for a test user, and everything the baseline knows
about that user comes from the k ratings the protocol allows it.

Hyperparameters are selected on the validation split, by the same
criterion the framework uses, so no baseline is handicapped relative to
it. The chosen values are recorded in the output file.

Usage
-----
    python train_baselines.py --dataset ml-100k --baseline popularity --seed 0 --tag ml100k_pop_s0
    python train_baselines.py --dataset ml-100k --baseline bias       --seed 0 --tag ml100k_bias_s0
    python train_baselines.py --dataset ml-100k --baseline mf         --seed 0 --tag ml100k_mf_s0
    python train_baselines.py --dataset ml-100k --baseline itemknn    --seed 0 --tag ml100k_knn_s0

Output goes to results/<tag>.json in the same shape train_hetero.py
writes, so the existing parser reads it with no change.
"""

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.movielens import load_ratings, set_dataset
from data.splits import build_histories, split_users, truncate, K_VALUES
from data.features import (
    encode_items, build_user_attributes, lifecycle_state, StateScaler
)
from data.dataset import (
    LifecycleDataset, collate, build_item_index, build_user_row
)
from train_hetero import evaluate, RESULTS


# ----------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Classic baselines under the LifeMoE protocol.")
    p.add_argument("--dataset", choices=["ml-1m", "ml-100k"], default="ml-1m")
    p.add_argument("--baseline",
                   choices=["popularity", "bias", "svd", "svdpp",
                            "itemknn", "userknn", "fm", "melu",
                            "dropoutnet", "gcmc", "mf"],
                   required=True,
                   help="'mf' is accepted as an alias for 'svd'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--negatives", type=int, default=100)

    # Search grids. Each is selected on validation RMSE.
    p.add_argument("--item-shrink", type=float, nargs="+",
                   default=[1.0, 5.0, 10.0, 25.0],
                   help="lambda_i for the shrunk item bias")
    p.add_argument("--user-shrink", type=float, nargs="+",
                   default=[1.0, 5.0, 10.0, 25.0],
                   help="lambda_u for the support-estimated user bias")
    p.add_argument("--rank", type=int, default=64,
                   help="MF rank. Matches the framework's latent dimension.")
    p.add_argument("--mf-ridge", type=float, nargs="+",
                   default=[1.0, 5.0, 20.0],
                   help="ridge on the test-time fold-in")
    p.add_argument("--mf-reg", type=float, default=0.02)
    p.add_argument("--mf-lr", type=float, default=0.01)
    p.add_argument("--mf-epochs", type=int, default=60)
    p.add_argument("--mf-patience", type=int, default=5)
    p.add_argument("--knn-neighbours", type=int, nargs="+",
                   default=[20, 50, 100, 200])
    p.add_argument("--knn-shrink", type=float, nargs="+",
                   default=[10.0, 50.0, 100.0])
    p.add_argument("--fm-rank", type=int, nargs="+", default=[8, 16])
    p.add_argument("--fm-reg", type=float, default=1e-5)
    p.add_argument("--fm-lr", type=float, default=0.005)
    p.add_argument("--fm-epochs", type=int, default=30)
    p.add_argument("--fm-patience", type=int, default=4)
    # MeLU defaults follow options.py in the authors' release: embedding 32
    # per field over 8 fields, two hidden layers of 64, one local update,
    # outer 5e-5, inner 5e-6. The embedding here is 128 per side so the
    # decision network sees the same 256 inputs their 8 fields give.
    p.add_argument("--melu-emb", type=int, default=128)
    p.add_argument("--melu-hidden", type=int, default=64)
    p.add_argument("--melu-inner-lr", type=float, nargs="+",
                   default=[5e-6, 5e-5, 5e-4])
    p.add_argument("--melu-inner-steps", type=int, default=1)
    p.add_argument("--melu-lr", type=float, default=5e-5)
    p.add_argument("--melu-epochs", type=int, default=20)
    p.add_argument("--melu-patience", type=int, default=4)
    p.add_argument("--melu-first-order", action="store_true",
                   help="FOMAML. The authors' release always sets "
                        "create_graph=True, so full MAML is the default.")
    # DropoutNet defaults follow the authors' release: two tanh blocks of
    # 800 and 400 with batch normalisation, momentum SGD at 0.005 with a
    # step decay, dropout 0.5 applied to both sides.
    p.add_argument("--dn-hidden", type=int, nargs="+", default=[800, 400])
    p.add_argument("--dn-drop", type=float, nargs="+", default=[0.3, 0.5])
    p.add_argument("--dn-lr", type=float, default=0.005)
    p.add_argument("--dn-momentum", type=float, default=0.9)
    p.add_argument("--dn-step", type=int, default=15)
    p.add_argument("--dn-gamma", type=float, default=0.1)
    p.add_argument("--dn-epochs", type=int, default=40)
    p.add_argument("--dn-batch", type=int, default=8192)
    p.add_argument("--dn-patience", type=int, default=5)
    # GC-MC defaults follow the authors' release: dropout 0.7, two basis
    # matrices in the decoder, ordinal weight accumulation, symmetric
    # normalisation, hidden sizes 500 then 75.
    p.add_argument("--gcmc-dim", type=int, nargs="+", default=[32, 64])
    p.add_argument("--gcmc-hidden", type=int, default=500)
    p.add_argument("--gcmc-levels", type=int, default=5)
    p.add_argument("--gcmc-bases", type=int, default=2)
    p.add_argument("--gcmc-dropout", type=float, default=0.7)
    p.add_argument("--gcmc-lr", type=float, default=0.01)
    p.add_argument("--gcmc-decay", type=float, default=0.0)
    p.add_argument("--gcmc-epochs", type=int, default=30)
    p.add_argument("--gcmc-patience", type=int, default=4)
    p.add_argument("--mode", default="pairs", choices=["pairs", "sample"],
                   help="curriculum mode for baselines that train on the "
                        "truncated histories. Matches train_hetero.py.")
    return p.parse_args()


# ----------------------------------------------------------------------
# The duck type train_hetero.evaluate() consumes
# ----------------------------------------------------------------------
class Baseline:
    """
    evaluate() calls model.eval(), then per batch
    model.user_vector(batch) -> (z, bu, weights, _, _)
    model.score(z, bu, items) -> (B, n)
    and reads model.last_overlap, shape (B,).

    A baseline has no experts, so weights is a single zero column and
    the overlap is zero. Those two columns are ignored when the results
    are tabulated; they exist so evaluate() needs no modification.
    """

    def __init__(self, mu, item_bias):
        self.mu = float(mu)
        self.bi = item_bias
        self.device = item_bias.device

    def eval(self):
        return self

    def _stub(self, size):
        self.last_overlap = torch.zeros(size, device=self.device)
        return torch.zeros(size, 1, device=self.device)

    def support_bias(self, batch, shrink):
        """
        b_u from the truncated support only:
            b_u = sum(r - mu - b_i) / (lambda_u + |support|)
        An empty support gives exactly zero, which is the behaviour that
        makes every baseline collapse to the next simpler one at k = 0.
        """
        mask = batch["support_mask"]
        residual = (batch["support_ratings"]
                    - self.mu
                    - self.bi[batch["support_items"]]) * mask
        return residual.sum(dim=1) / (shrink + mask.sum(dim=1))


class Popularity(Baseline):
    """mu + b_i. Identical at every k, since it never reads the support."""

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        zero = torch.zeros(size, 1, device=self.device)
        return zero, torch.zeros(size, device=self.device), weights, None, None

    def score(self, z, bu, items):
        return self.mu + self.bi[items]


class BiasOnly(Baseline):
    """mu + b_u + b_i, with b_u estimated from the support."""

    def __init__(self, mu, item_bias, user_shrink):
        super().__init__(mu, item_bias)
        self.user_shrink = float(user_shrink)

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        bu = self.support_bias(batch, self.user_shrink)
        zero = torch.zeros(size, 1, device=self.device)
        return zero, bu, weights, None, None

    def score(self, z, bu, items):
        return self.mu + bu.unsqueeze(1) + self.bi[items]


class FoldInMF(Baseline):
    """
    Biased MF with a test-time fold-in.

    Item factors Q come from training on the training users. The test
    user's factor solves the ridge problem
        p_u = (Qs' Qs + ridge I)^-1 Qs' (r_s - mu - b_u - b_i)
    over the support only. With an empty support the system is
    ridge * I p = 0, so p = 0 and the model becomes a bias-only
    predictor. It is not identical to the bias baseline at k = 0, since
    it carries the item bias fitted during MF training rather than the
    shrunk one.
    """

    def __init__(self, mu, item_bias, factors, user_shrink, ridge):
        super().__init__(mu, item_bias)
        self.Q = factors
        self.rank = factors.shape[1]
        self.user_shrink = float(user_shrink)
        self.ridge = float(ridge)

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        bu = self.support_bias(batch, self.user_shrink)

        mask = batch["support_mask"]                        # (B, S)
        qs = self.Q[batch["support_items"]] * mask.unsqueeze(-1)
        residual = (batch["support_ratings"]
                    - self.mu
                    - bu.unsqueeze(1)
                    - self.bi[batch["support_items"]]) * mask

        gram = torch.einsum("bsd,bse->bde", qs, qs)
        eye = torch.eye(self.rank, device=self.device).expand(size, -1, -1)
        gram = gram + self.ridge * eye
        rhs = torch.einsum("bs,bsd->bd", residual, qs)
        p = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
        return p, bu, weights, None, None

    def score(self, z, bu, items):
        dot = (self.Q[items] * z.unsqueeze(1)).sum(dim=-1)
        return self.mu + bu.unsqueeze(1) + self.bi[items] + dot


class ItemKNN(Baseline):
    """
    Item-item cosine over item-centred residuals.

        score(u, i) = mu + b_i
                      + sum_j s_ij (r_uj - mu - b_j) / (sum_j |s_ij| + eps)

    with j running over the support. The whole adjustment is computed as
    two matrix products against the similarity matrix, so the user
    vector is a length n_items vector of per-item adjustments and
    score() is a gather. With an empty support both sums are zero and
    the model becomes the popularity ordering, at whichever item
    shrinkage this run selected.
    """

    def __init__(self, mu, item_bias, similarity):
        super().__init__(mu, item_bias)
        self.sim = similarity
        self.abs_sim = similarity.abs()
        self.n_items = similarity.shape[0]

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)

        mask = batch["support_mask"]
        items = batch["support_items"]
        residual = (batch["support_ratings"]
                    - self.mu
                    - self.bi[items]) * mask

        # Scatter the support into dense item space so the neighbour sums
        # become two matrix products rather than a per-user gather.
        spread = torch.zeros(size, self.n_items, device=self.device)
        spread.scatter_add_(1, items, residual)
        present = torch.zeros(size, self.n_items, device=self.device)
        present.scatter_add_(1, items, mask)

        numerator = spread @ self.sim
        denominator = present @ self.abs_sim
        adjustment = numerator / (denominator + 1e-8)
        return adjustment, torch.zeros(size, device=self.device), weights, None, None

    def score(self, z, bu, items):
        return self.mu + self.bi[items] + torch.gather(z, 1, items)


class UserKNN(Baseline):
    """
    The mirror of ItemKNN. The test user has no stored profile, so the
    support IS the profile, and similarity is computed against every
    training user at prediction time:

        s_uv = cos(support_u, profile_v) * n_uv / (n_uv + beta)

    with n_uv the number of items both rated. Prediction is the
    neighbour-weighted residual:

        r_ui = mu + b_i + sum_v s_uv (r_vi - mu - b_i) / sum_v |s_uv|

    restricted to the top-N neighbours and to those who rated i. With an
    empty support no user has anything in common with u, so there are no
    neighbours and the prediction is the popularity ordering.

    This one cannot precompute its similarities the way ItemKNN can,
    because they depend on the support, so each batch is compared
    against the whole training set.
    """

    def __init__(self, mu, item_bias, profiles, seen, neighbours, shrink):
        super().__init__(mu, item_bias)
        self.R = profiles                       # (n_train, n_items)
        self.seen = seen                        # (n_train, n_items) 0/1
        self.row_norm = profiles.pow(2).sum(dim=1).clamp(min=1e-8).sqrt()
        self.neighbours = int(neighbours)
        self.shrink = float(shrink)
        self.n_items = profiles.shape[1]

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)

        mask = batch["support_mask"]
        items = batch["support_items"]
        residual = (batch["support_ratings"]
                    - self.mu
                    - self.bi[items]) * mask

        spread = torch.zeros(size, self.n_items, device=self.device)
        spread.scatter_add_(1, items, residual)
        present = torch.zeros(size, self.n_items, device=self.device)
        present.scatter_add_(1, items, mask)

        dot = spread @ self.R.T                              # (B, n_train)
        norm = spread.pow(2).sum(dim=1).clamp(min=1e-8).sqrt()
        cosine = dot / (norm.unsqueeze(1) * self.row_norm.unsqueeze(0))

        overlap = present @ self.seen.T
        similarity = cosine * (overlap / (overlap + self.shrink))

        if self.neighbours < similarity.shape[1]:
            cut = similarity.topk(self.neighbours, dim=1).values[:, -1:]
            similarity = torch.where(similarity >= cut, similarity,
                                     torch.zeros_like(similarity))

        numerator = similarity @ self.R
        denominator = similarity.abs() @ self.seen
        adjustment = numerator / (denominator + 1e-8)
        return (adjustment, torch.zeros(size, device=self.device),
                weights, None, None)

    def score(self, z, bu, items):
        return self.mu + self.bi[items] + torch.gather(z, 1, items)


class SVDpp(FoldInMF):
    """
    SVD++. The user vector gains a term built from WHICH items were
    rated, independent of the scores given:

        r_ui = mu + b_u + b_i + q_i . ( p_u + |S|^-1/2 sum_{j in S} y_j )

    y is a second item-factor table learned alongside q. At prediction
    time the implicit term is read straight off the support, and p_u is
    folded in by ridge on what the implicit term leaves unexplained.
    With an empty support both terms are zero and this is bias-only.
    """

    def __init__(self, mu, item_bias, factors, implicit, user_shrink, ridge):
        super().__init__(mu, item_bias, factors, user_shrink, ridge)
        self.Y = implicit

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        bu = self.support_bias(batch, self.user_shrink)

        mask = batch["support_mask"]
        items = batch["support_items"]
        counts = mask.sum(dim=1).clamp(min=1.0)

        # |S|^-1/2 sum y_j, zero when the support is empty.
        pooled = (self.Y[items] * mask.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / counts.sqrt().unsqueeze(-1)
        pooled = pooled * (mask.sum(dim=1) > 0).float().unsqueeze(-1)

        qs = self.Q[items] * mask.unsqueeze(-1)
        residual = (batch["support_ratings"]
                    - self.mu
                    - bu.unsqueeze(1)
                    - self.bi[items]
                    - (qs * pooled.unsqueeze(1)).sum(dim=-1)) * mask

        gram = torch.einsum("bsd,bse->bde", qs, qs)
        eye = torch.eye(self.rank, device=self.device).expand(size, -1, -1)
        rhs = torch.einsum("bs,bsd->bd", residual, qs)
        p = torch.linalg.solve(gram + self.ridge * eye,
                               rhs.unsqueeze(-1)).squeeze(-1)
        return p + pooled, bu, weights, None, None


class FM(Baseline):
    """
    Factorisation machine over three feature blocks:

        A   the user's attribute vector
        B   the candidate item, one-hot
        C   the support, as a multi-hot normalised by |S|

    Block C is what lets the model read a history at all, and it is also
    what makes it inductive: no user id appears anywhere, so a user
    unseen in training is described entirely by their attributes and
    their k ratings. Rendle showed SVD++ is a special case of this form.

    The prediction is the usual second-order expansion

        y = w0 + <w, x> + 0.5 * ( ||sum_f v_f x_f||^2 - sum_f ||v_f||^2 x_f^2 )

    with the user-side parts of both sums computed once per batch and
    the item-side parts gathered per candidate.
    """

    def __init__(self, mu, item_bias, params, rank):
        super().__init__(mu, item_bias)
        (self.w0, self.wA, self.wB, self.wC,
         self.VA, self.VB, self.VC) = params
        self.rank = rank
        self.n_items = self.wB.shape[0]

    def _user_side(self, batch):
        mask = batch["support_mask"]
        items = batch["support_items"]
        counts = mask.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        attributes = batch["attributes"]

        weight = (mask / counts).unsqueeze(-1)               # (B, S, 1)
        linear = (attributes @ self.wA
                  + (self.wC[items] * weight.squeeze(-1)).sum(dim=1)
                  + self.w0)
        sum_v = (attributes @ self.VA
                 + (self.VC[items] * weight).sum(dim=1))
        sum_v2 = ((attributes ** 2) @ (self.VA ** 2)
                  + ((self.VC[items] ** 2) * (weight ** 2)).sum(dim=1))
        return linear, sum_v, sum_v2

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        linear, sum_v, sum_v2 = self._user_side(batch)
        self._sum_v2 = sum_v2
        return sum_v, linear, weights, None, None

    def score(self, z, bu, items):
        total_v = z.unsqueeze(1) + self.VB[items]
        total_v2 = self._sum_v2.unsqueeze(1) + self.VB[items] ** 2
        interaction = 0.5 * (total_v ** 2 - total_v2).sum(dim=-1)
        return self.mu + bu.unsqueeze(1) + self.wB[items] + interaction


class MeLU(Baseline):
    """
    MeLU, Lee et al., KDD 2019.

    Two components. An embedding part theta_e projecting the user's
    attribute vector and the item's content vector into a shared space,
    and a decision network theta_d mapping the concatenated pair to a
    rating. Users are tasks: the support adapts theta_d, the query
    trains both.

        inner   theta_d^u = theta_d - alpha * grad_{theta_d} L(S_u)
        outer   theta_e, theta_d  <- step on grad L(Q_u ; theta_e, theta_d^u)

    Only theta_d adapts. The embeddings are shared across all users,
    which is the paper's choice and the reason a single user's handful
    of ratings does not have to fit an embedding table.

    The inner loop is run for every user in the batch at once. The
    per-user weights are a repeat of the shared ones, and because each
    user's support loss touches only that user's slice, the gradient of
    the summed loss with respect to the repeated tensor is exactly the
    stack of per-user gradients.

    At k=0 the support is empty, no adaptation happens, and the
    prediction comes from the attribute embedding alone. That makes this
    row directly comparable to E_zero.

    Two notes on faithfulness. The item side uses the same sentence
    embedding of title and genres that the framework uses, rather than
    the paper's separate categorical embeddings, so both read the same
    item information. Second order is available but first order is the
    default, which is what RecBole-MetaRec evaluates.
    """

    def __init__(self, mu, item_bias, item_vectors, theta_e, theta_d,
                 inner_lr, inner_steps, second_order=False):
        super().__init__(mu, item_bias)
        self.item_vectors = item_vectors
        self.user_proj, self.item_proj = theta_e
        self.theta_d = theta_d
        self.inner_lr = float(inner_lr)
        self.inner_steps = int(inner_steps)
        self.second_order = bool(second_order)
        self.train_mode = False

    def eval(self):
        self.train_mode = False
        return self

    def _decide(self, user_emb, item_emb, fast):
        """Functional forward of the decision network, per user.

        user_emb (B, e), item_emb (B, n, e), fast holds per-user weights
        with a leading batch dimension.
        """
        w1, b1, w2, b2, w3, b3 = fast
        x = torch.cat([user_emb.unsqueeze(1).expand_as(item_emb), item_emb],
                      dim=-1)
        h = torch.relu(torch.einsum("bni,bhi->bnh", x, w1) + b1.unsqueeze(1))
        h = torch.relu(torch.einsum("bnh,bgh->bng", h, w2) + b2.unsqueeze(1))
        return torch.einsum("bng,bg->bn", h, w3) + b3

    def _adapt(self, user_emb, batch):
        size = user_emb.shape[0]
        fast = [p.unsqueeze(0).repeat(size, *([1] * p.dim()))
                for p in self.theta_d]

        mask = batch["support_mask"]
        if mask.numel() == 0:
            return fast
        support_emb = self.item_proj(
            self.item_vectors[batch["support_items"]])
        targets = batch["support_ratings"]

        for _ in range(self.inner_steps):
            prediction = self._decide(user_emb, support_emb, fast)
            # Per-user mean, so a user with two ratings and a user with
            # fifty take comparably sized steps. Users with an empty
            # support contribute exactly zero.
            per_user = ((((prediction - targets) ** 2) * mask).sum(dim=1)
                        / mask.sum(dim=1).clamp(min=1.0))
            loss = per_user.sum()
            create = self.second_order and self.train_mode
            grads = torch.autograd.grad(loss, fast, create_graph=create,
                                        allow_unused=True)
            fast = [f if g is None else f - self.inner_lr * g
                    for f, g in zip(fast, grads)]
        return fast

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        # evaluate() runs under no_grad, but the inner loop needs
        # gradients, so they are switched back on for the adaptation.
        with torch.enable_grad():
            user_emb = self.user_proj(batch["attributes"])
            fast = self._adapt(user_emb, batch)
        if not self.train_mode:
            user_emb = user_emb.detach()
            fast = [f.detach() for f in fast]
        self._fast = fast
        return user_emb, torch.zeros(size, device=self.device), weights, None, None

    def score(self, z, bu, items):
        item_emb = self.item_proj(self.item_vectors[items])
        return self._decide(z, item_emb, self._fast)


class DropoutNetModel(Baseline):
    """
    DropoutNet, Volkovs et al., NeurIPS 2017.

    An add-on to an existing latent model rather than a model of its
    own. Two networks map a concatenation of content and preference
    input to a latent vector:

        u = f_U([ p_u ; attributes_u ])      v = f_V([ q_i ; content_i ])

    During training the preference input p_u is zeroed at random, which
    is the whole idea: the network is forced to produce a usable vector
    from content alone, so it degrades gracefully instead of failing
    when a user has no history. The pretrained latent model here is the
    SVD baseline, so the two share item factors.

    At prediction time p_u is the support fold-in, which at k=0 is
    exactly the zero vector the dropout trained for.

    Following the authors' release, each tower is a stack of
    Linear -> BatchNorm -> tanh blocks of width 800 then 400, with a
    bare linear read-out, and the preference inputs are standardised
    column-wise and clipped at five standard deviations before they
    enter. The standardiser fitted on the training users is reused for
    the test-time fold-in, so both sit on one scale.

    Two adaptations, stated for the record. The paper fits the networks
    to reproduce the latent model's own scores, since its task is
    implicit top-k; here they are fitted to the observed ratings, so the
    baseline is measured on the loss this protocol evaluates. And the
    paper draws 2500 top-scoring plus 2500 random items per user, while
    this protocol supplies observed ratings only.
    """

    def __init__(self, mu, item_bias, factors, item_vectors,
                 user_net, item_net, user_shrink, ridge, scaler):
        super().__init__(mu, item_bias)
        self.Q = factors
        self.rank = factors.shape[1]
        self.item_vectors = item_vectors
        self.user_net, self.item_net = user_net, item_net
        self.user_shrink = float(user_shrink)
        self.ridge = float(ridge)
        self.user_scaler, self.item_scaler = scaler

    def eval(self):
        self.user_net.eval()
        self.item_net.eval()
        return self

    def fold_in(self, batch, bu):
        size = batch["query_items"].shape[0]
        mask = batch["support_mask"]
        qs = self.Q[batch["support_items"]] * mask.unsqueeze(-1)
        residual = (batch["support_ratings"]
                    - self.mu
                    - bu.unsqueeze(1)
                    - self.bi[batch["support_items"]]) * mask
        gram = torch.einsum("bsd,bse->bde", qs, qs)
        eye = torch.eye(self.rank, device=self.device).expand(size, -1, -1)
        rhs = torch.einsum("bs,bsd->bd", residual, qs)
        return torch.linalg.solve(gram + self.ridge * eye,
                                  rhs.unsqueeze(-1)).squeeze(-1)

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)
        bu = self.support_bias(batch, self.user_shrink)
        preference = standardise(self.fold_in(batch, bu), self.user_scaler)
        latent = self.user_net(
            torch.cat([preference, batch["attributes"]], dim=-1))
        return latent, bu, weights, None, None

    def score(self, z, bu, items):
        shape = items.shape
        preference = standardise(self.Q[items].reshape(-1, self.rank),
                                 self.item_scaler)
        item_input = torch.cat(
            [preference, self.item_vectors[items].reshape(shape[0] * shape[1], -1)],
            dim=-1)
        latent = self.item_net(item_input).reshape(shape[0], shape[1], -1)
        dot = (latent * z.unsqueeze(1)).sum(dim=-1)
        return self.mu + bu.unsqueeze(1) + self.bi[items] + dot


class GCMCNet(torch.nn.Module):
    """Parameters for GC-MC. Kept as a module so the trained state can be
    saved and restored in one call."""

    def __init__(self, n_items, content_dim, dim, levels, hidden,
                 bases, dropout):
        super().__init__()
        import torch.nn as nn
        self.levels, self.dropout = levels, dropout
        self.identity = nn.Embedding(n_items, hidden)
        # Side information runs through its own relu dense layer and is
        # concatenated after the convolution, as in the reference's
        # side-information model, rather than added to the node features.
        self.side = nn.Linear(content_dim, dim)
        self.message = nn.Parameter(torch.empty(levels, hidden, hidden))
        self.user_dense = nn.Linear(hidden + dim, dim, bias=False)
        self.item_dense = nn.Linear(hidden + dim, dim, bias=False)
        # Decoder by basis decomposition: a few shared matrices combined
        # by per-level scalars, which is what the paper uses in place of
        # one independent matrix per rating.
        self.basis = nn.Parameter(torch.empty(bases, dim, dim))
        self.combination = nn.Parameter(torch.empty(bases, levels))

        for tensor in (self.identity.weight, self.message):
            glorot(tensor)
        for index in range(bases):
            orthogonal(self.basis.data[index], scale=1.1)
        nn.init.uniform_(self.combination, -0.1, 0.1)
        glorot(self.side.weight)
        nn.init.zeros_(self.side.bias)
        glorot(self.user_dense.weight)
        glorot(self.item_dense.weight)

    def ordinal(self):
        """Ordinal weight accumulation: the matrix used for level r is
        the running sum of the matrices up to r, which ties adjacent
        rating levels together and encodes their order."""
        return torch.cumsum(self.message, dim=0)

    def identity_features(self, items):
        return self.identity(items)

    def content_features(self, items, content):
        return torch.relu(self.side(content[items]))


def glorot(tensor):
    rows, columns = tensor.shape[-2], tensor.shape[-1]
    bound = (6.0 / (rows + columns)) ** 0.5
    torch.nn.init.uniform_(tensor, -bound, bound)


def orthogonal(tensor, scale=1.1):
    flat = torch.randn(tensor.shape[-2], tensor.shape[-1])
    u, _, v = torch.linalg.svd(flat, full_matrices=False)
    tensor.copy_(scale * (u if u.shape == tensor.shape else v))


class GCMC(Baseline):
    """
    Graph convolutional matrix completion, Berg, Kipf and Welling.

    Two defining elements are kept. Message passing is rating-specific,
    so an item rated 5 and an item rated 1 reach the user through
    different weight matrices:

        m_r = (1/|S|) sum_{i in S, r_ui = r} x_i
        h_u = relu( sum_r m_r W_r ) ,      z_u = dense(h_u)

    And the decoder is bilinear over rating levels rather than a single
    inner product:

        p(r | u, i) = softmax_r ( z_u Q_r z_i ) ,   r_ui = sum_r r p(r)

    trained by cross-entropy over the five levels, which is the paper's
    loss. There are no explicit bias terms, as in the paper; the decoder
    carries that information through z_i.

    One adaptation, stated for the record. In the published model both
    sides of the bipartite graph are convolved, which requires a stored
    representation for every user and so cannot serve a user absent at
    training time. Here the user side is convolved over the support at
    prediction time, which is the same message passing evaluated on the
    neighbourhood the protocol allows, while the item side carries an
    identity embedding plus the content channel. The graph convolution
    and the bilinear decoder are unchanged; what changes is that the
    user's neighbourhood is read rather than looked up.

    With an empty support every message is zero, so z_u is the same for
    all users and the ordering depends on the item alone.
    """

    def __init__(self, mu, item_bias, net, content, levels, item_degree):
        super().__init__(mu, item_bias)
        self.net = net
        self.content = content
        self.levels = int(levels)
        # Symmetric normalisation needs the item degree from the
        # training graph; the user degree is the support size.
        self.item_degree = item_degree
        self.scale = torch.arange(
            1, levels + 1, dtype=torch.float32, device=item_bias.device)

    def eval(self):
        self.net.eval()
        return self

    def drop(self, tensor):
        if not self.net.training or self.net.dropout <= 0.0:
            return tensor
        keep = 1.0 - self.net.dropout
        mask = (torch.rand_like(tensor) < keep).float()
        return tensor * mask / keep

    def user_vector(self, batch):
        size = batch["query_items"].shape[0]
        weights = self._stub(size)

        mask = batch["support_mask"]
        items = batch["support_items"]
        features = self.drop(self.net.identity_features(items))

        # Symmetric normalisation: 1/sqrt(d_u) on the user side, where
        # d_u is the support size, and 1/sqrt(d_v) per neighbouring item.
        counts = mask.sum(dim=1).clamp(min=1.0).view(-1, 1, 1)
        weighting = mask / self.item_degree[items].clamp(min=1.0).sqrt()

        levels = torch.round(batch["support_ratings"]).clamp(1, self.levels)
        selector = torch.stack(
            [((levels == r + 1).float() * weighting)
             for r in range(self.levels)], dim=1)           # (B, R, S)
        messages = (torch.einsum("brs,bsd->brd", selector, features)
                    / counts.sqrt())

        accumulated = torch.einsum("brd,rde->be", messages, self.net.ordinal())
        hidden = torch.relu(accumulated)
        pooled = self.net.content_features(items, self.content)
        pooled = (pooled * mask.unsqueeze(-1)).sum(dim=1) / counts.squeeze(-1)
        joined = self.drop(torch.cat([hidden, pooled], dim=-1))
        return (self.net.user_dense(joined),
                torch.zeros(size, device=self.device), weights, None, None)

    def logits(self, z, items):
        joined = torch.cat([self.net.identity_features(items),
                            self.net.content_features(items, self.content)],
                           dim=-1)
        features = self.net.item_dense(self.drop(joined))
        # Basis decomposition: shared matrices, per-level scalars.
        projected = torch.einsum("bd,sde->bse", z, self.net.basis)
        per_basis = torch.einsum("bse,bne->bns", projected, features)
        return torch.einsum("bns,sr->bnr", per_basis, self.net.combination)

    def score(self, z, bu, items):
        probability = torch.softmax(self.logits(z, items), dim=-1)
        return (probability * self.scale).sum(dim=-1)


# ----------------------------------------------------------------------
# Fitting the pieces on the training users
# ----------------------------------------------------------------------
def item_bias(ratings, train_users, item_index, n_items, mu, shrink, device):
    """
    Shrunk item bias from the training users only:
        b_i = sum(r - mu) / (lambda_i + count_i)
    Unrated items get exactly zero, which leaves them at mu.
    """
    frame = ratings[ratings["user"].isin(set(train_users))]
    rows = np.array([item_index[int(i)] for i in frame["item"]], dtype=np.int64)
    values = frame["rating"].to_numpy(dtype=np.float64) - mu

    total = np.zeros(n_items)
    count = np.zeros(n_items)
    np.add.at(total, rows, values)
    np.add.at(count, rows, 1.0)
    bias = total / (shrink + count)
    return torch.tensor(bias, dtype=torch.float32, device=device)


def residual_matrix(ratings, train_users, item_index, n_items, mu, bias):
    """Training users x items, holding r - mu - b_i, zero where unrated."""
    users = sorted(set(train_users))
    user_row = {u: i for i, u in enumerate(users)}
    frame = ratings[ratings["user"].isin(set(users))]

    rows = np.array([user_row[int(u)] for u in frame["user"]], dtype=np.int64)
    cols = np.array([item_index[int(i)] for i in frame["item"]], dtype=np.int64)
    values = (frame["rating"].to_numpy(dtype=np.float32)
              - mu - bias.cpu().numpy()[cols])

    matrix = np.zeros((len(users), n_items), dtype=np.float32)
    matrix[rows, cols] = values
    seen = np.zeros((len(users), n_items), dtype=np.float32)
    seen[rows, cols] = 1.0
    return matrix, seen, rows, cols, frame["rating"].to_numpy(dtype=np.float32)


def cosine_similarity(matrix, seen, neighbours, shrink, device):
    """
    Shrunk cosine between item columns, top-N per row, zero diagonal.

        s_ij = (n_ij / (n_ij + beta)) * cos(i, j)

    n_ij is the number of training users who rated both, which is what
    the shrinkage term discounts: two items sharing three raters should
    not be called similar on the strength of three numbers.
    """
    R = torch.tensor(matrix, device=device)
    S = torch.tensor(seen, device=device)

    gram = R.T @ R
    norm = gram.diagonal().clamp(min=1e-8).sqrt()
    cosine = gram / (norm.unsqueeze(0) * norm.unsqueeze(1))

    overlap = S.T @ S
    sim = cosine * (overlap / (overlap + shrink))
    sim.fill_diagonal_(0.0)

    if neighbours < sim.shape[0]:
        cut = sim.topk(neighbours, dim=1).values[:, -1:]
        sim = torch.where(sim >= cut, sim, torch.zeros_like(sim))
    return sim.contiguous()


def train_factors(rows, cols, values, n_users, n_items, mu, args, device):
    """
    Biased MF on the training users by Adam, with the user factors kept
    only to fit the item factors. Early stopping is on a held-out tenth
    of the training interactions, so no validation user is touched here.
    """
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(values), generator=generator).numpy()
    cut = int(0.9 * len(order))
    fit, check = order[:cut], order[cut:]

    u = torch.tensor(rows, dtype=torch.long, device=device)
    i = torch.tensor(cols, dtype=torch.long, device=device)
    r = torch.tensor(values, dtype=torch.float32, device=device)

    torch.manual_seed(args.seed)
    P = torch.zeros(n_users, args.rank, device=device).normal_(0, 0.05).requires_grad_()
    Q = torch.zeros(n_items, args.rank, device=device).normal_(0, 0.05).requires_grad_()
    bu = torch.zeros(n_users, device=device).requires_grad_()
    bi = torch.zeros(n_items, device=device).requires_grad_()

    optimiser = torch.optim.Adam([P, Q, bu, bi], lr=args.mf_lr)
    fit_idx = torch.tensor(fit, dtype=torch.long, device=device)
    check_idx = torch.tensor(check, dtype=torch.long, device=device)

    best, best_state, waited = float("inf"), None, 0
    for epoch in range(args.mf_epochs):
        optimiser.zero_grad()
        uu, ii = u[fit_idx], i[fit_idx]
        prediction = (mu + bu[uu] + bi[ii]
                      + (P[uu] * Q[ii]).sum(dim=1))
        error = ((prediction - r[fit_idx]) ** 2).mean()
        penalty = args.mf_reg * (P[uu].pow(2).sum(1).mean()
                                 + Q[ii].pow(2).sum(1).mean()
                                 + bu[uu].pow(2).mean()
                                 + bi[ii].pow(2).mean())
        (error + penalty).backward()
        optimiser.step()

        with torch.no_grad():
            uu, ii = u[check_idx], i[check_idx]
            held = (mu + bu[uu] + bi[ii] + (P[uu] * Q[ii]).sum(dim=1))
            score = ((held - r[check_idx]) ** 2).mean().sqrt().item()

        if score < best - 1e-5:
            best, waited = score, 0
            best_state = (Q.detach().clone(), bi.detach().clone(),
                          P.detach().clone())
        else:
            waited += 1
            if waited >= args.mf_patience:
                break

    print(f"  SVD held-out RMSE {best:.4f} after {epoch + 1} epochs")
    return best_state


def train_factors_pp(rows, cols, values, seen, n_items, mu, args, device):
    """
    SVD++ on the training users. Identical to train_factors except that
    each user's vector carries the implicit term |N(u)|^-1/2 sum y_j,
    recomputed every step because Y is being learned.
    """
    n_users = seen.shape[0]
    # The implicit term must not include the item being predicted. During
    # training the target is always among the user's rated items, so it is
    # subtracted from the sum and the normaliser drops to |N(u)| - 1. Left
    # in, the model learns to use "the target is one of mine", which is a
    # signal the test protocol does not provide, since the support excludes
    # the query.
    indicator = torch.tensor(seen, device=device)
    counts = torch.tensor(seen.sum(axis=1), dtype=torch.float32,
                          device=device)
    denominator = (counts - 1.0).clamp(min=1.0).sqrt()

    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(values), generator=generator).numpy()
    cut = int(0.9 * len(order))

    u = torch.tensor(rows, dtype=torch.long, device=device)
    i = torch.tensor(cols, dtype=torch.long, device=device)
    r = torch.tensor(values, dtype=torch.float32, device=device)
    fit_idx = torch.tensor(order[:cut], dtype=torch.long, device=device)
    check_idx = torch.tensor(order[cut:], dtype=torch.long, device=device)

    torch.manual_seed(args.seed)
    def new(*shape):
        return torch.zeros(*shape, device=device).normal_(0, 0.05).requires_grad_()

    P, Q, Y = new(n_users, args.rank), new(n_items, args.rank), new(n_items, args.rank)
    bu = torch.zeros(n_users, device=device).requires_grad_()
    bi = torch.zeros(n_items, device=device).requires_grad_()
    optimiser = torch.optim.Adam([P, Q, Y, bu, bi], lr=args.mf_lr)

    def predict(idx, pooled):
        uu, ii = u[idx], i[idx]
        # Leave-one-out: drop the target's own y before normalising.
        implicit = (pooled[uu] - Y[ii]) / denominator[uu].unsqueeze(-1)
        return (mu + bu[uu] + bi[ii]
                + ((P[uu] + implicit) * Q[ii]).sum(dim=1))

    best, best_state, waited = float("inf"), None, 0
    for epoch in range(args.mf_epochs):
        optimiser.zero_grad()
        pooled = indicator @ Y
        prediction = predict(fit_idx, pooled)
        error = ((prediction - r[fit_idx]) ** 2).mean()
        uu, ii = u[fit_idx], i[fit_idx]
        penalty = args.mf_reg * (P[uu].pow(2).sum(1).mean()
                                 + Q[ii].pow(2).sum(1).mean()
                                 + Y[ii].pow(2).sum(1).mean()
                                 + bu[uu].pow(2).mean()
                                 + bi[ii].pow(2).mean())
        (error + penalty).backward()
        optimiser.step()

        with torch.no_grad():
            held = predict(check_idx, indicator @ Y)
            score = ((held - r[check_idx]) ** 2).mean().sqrt().item()

        if score < best - 1e-5:
            best, waited = score, 0
            best_state = (Q.detach().clone(), bi.detach().clone(),
                          Y.detach().clone())
        else:
            waited += 1
            if waited >= args.mf_patience:
                break

    print(f"  SVD++ held-out RMSE {best:.4f} after {epoch + 1} epochs")
    return best_state


def curriculum_rmse(model, loader, device):
    """Masked RMSE over a loader. No negatives, so cheap enough to run
    every epoch for early stopping."""
    squared, count = 0.0, 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            mask = batch["query_mask"]
            z, bu, _, _, _ = model.user_vector(batch)
            prediction = model.score(z, bu, batch["query_items"]).clamp(1.0, 5.0)
            squared += (((prediction - batch["query_ratings"]) ** 2)
                        * mask).sum().item()
            count += mask.sum().item()
    return (squared / max(count, 1.0)) ** 0.5


def train_fm(train, validation, mu, bias, n_items, n_attributes,
             rank, args, device):
    """
    Factorisation machine, trained on the truncation curriculum rather
    than on full histories. That is deliberate: block C of the feature
    vector is the support, so the model has to see short supports during
    training to learn anything useful about them, exactly as the
    framework does.

    The forward pass is the FM class itself, constructed fresh each step
    around the parameters being learned, so training and evaluation
    cannot drift apart.
    """
    torch.manual_seed(args.seed)

    def new(*shape):
        return torch.zeros(*shape, device=device).normal_(0, 0.01).requires_grad_()

    w0 = torch.zeros(1, device=device).requires_grad_()
    wA, wB, wC = new(n_attributes), new(n_items), new(n_items)
    VA, VB, VC = new(n_attributes, rank), new(n_items, rank), new(n_items, rank)
    params = [w0, wA, wB, wC, VA, VB, VC]
    optimiser = torch.optim.Adam(params, lr=args.fm_lr)

    def build():
        return FM(mu, bias, (w0.squeeze(), wA, wB, wC, VA, VB, VC), rank)

    best, best_state, waited = float("inf"), None, 0
    for epoch in range(args.fm_epochs):
        for batch in train:
            batch = {k: v.to(device) for k, v in batch.items()}
            model = build()
            z, bu, _, _, _ = model.user_vector(batch)
            prediction = model.score(z, bu, batch["query_items"])
            mask = batch["query_mask"]
            error = ((((prediction - batch["query_ratings"]) ** 2) * mask).sum()
                     / mask.sum().clamp(min=1.0))
            penalty = args.fm_reg * sum(p.pow(2).sum() for p in params)
            optimiser.zero_grad()
            (error + penalty).backward()
            optimiser.step()

        score = curriculum_rmse(build(), validation, device)
        if score < best - 1e-5:
            best, waited = score, 0
            best_state = [p.detach().clone() for p in params]
        else:
            waited += 1
            if waited >= args.fm_patience:
                break

    print(f"  FM rank {rank}: validation RMSE {best:.4f} after "
          f"{epoch + 1} epochs")
    state = list(best_state)
    state[0] = state[0].squeeze()
    return FM(mu, bias, tuple(state), rank), best


def train_melu(train, validation, mu, bias, item_vectors, n_attributes,
               inner_lr, args, device):
    """
    Meta-train MeLU on the truncation curriculum, with each batch of
    users treated as a batch of tasks.
    """
    import torch.nn as nn
    torch.manual_seed(args.seed)

    emb, hidden = args.melu_emb, args.melu_hidden
    user_proj = nn.Linear(n_attributes, emb).to(device)
    item_proj = nn.Linear(item_vectors.shape[1], emb).to(device)

    def new(*shape, scale=0.1):
        return (torch.zeros(*shape, device=device)
                .normal_(0, scale).requires_grad_())

    theta_d = [new(hidden, 2 * emb), new(hidden),
               new(hidden, hidden), new(hidden),
               new(hidden), new(1)]
    # The reference starts its linear output at zero and relies on the
    # meta-optimiser to find the rating scale. At its learning rate of
    # 5e-5 that intercept cannot reach a mean rating of 3.5 in the
    # number of steps this protocol affords, so the output bias starts
    # at the global mean and the network learns deviations from it,
    # which is the role mu plays in every other baseline here.
    with torch.no_grad():
        theta_d[-1].fill_(mu)

    params = (list(user_proj.parameters()) + list(item_proj.parameters())
              + theta_d)
    optimiser = torch.optim.Adam(params, lr=args.melu_lr)

    def build():
        return MeLU(mu, bias, item_vectors, (user_proj, item_proj),
                    theta_d, inner_lr, args.melu_inner_steps,
                    not args.melu_first_order)

    best, best_state, waited = float("inf"), None, 0
    for epoch in range(args.melu_epochs):
        for batch in train:
            batch = {k: v.to(device) for k, v in batch.items()}
            model = build()
            model.train_mode = True
            z, bu, _, _, _ = model.user_vector(batch)
            prediction = model.score(z, bu, batch["query_items"])
            mask = batch["query_mask"]
            # The reference averages each task's own query MSE and then
            # takes the mean over tasks, so every user counts once
            # whatever the size of their query set.
            per_task = ((((prediction - batch["query_ratings"]) ** 2) * mask)
                        .sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
            loss = per_task.mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        score = curriculum_rmse(build().eval(), validation, device)
        if score < best - 1e-5:
            best, waited = score, 0
            best_state = ([p.detach().clone() for p in theta_d],
                          {k: v.detach().clone()
                           for k, v in user_proj.state_dict().items()},
                          {k: v.detach().clone()
                           for k, v in item_proj.state_dict().items()})
        else:
            waited += 1
            if waited >= args.melu_patience:
                break

    print(f"  MeLU inner lr {inner_lr}: validation RMSE {best:.4f} after "
          f"{epoch + 1} epochs")
    kept_d, kept_u, kept_i = best_state
    user_proj.load_state_dict(kept_u)
    item_proj.load_state_dict(kept_i)
    final = MeLU(mu, bias, item_vectors, (user_proj, item_proj),
                 [p.requires_grad_() for p in kept_d],
                 inner_lr, args.melu_inner_steps,
                 not args.melu_first_order)
    return final.eval(), best


def fit_scaler(matrix):
    """Column means and standard deviations, as the reference's
    prep_standardize computes them."""
    mean = matrix.mean(dim=0, keepdim=True)
    std = matrix.std(dim=0, keepdim=True).clamp(min=1e-8)
    return mean, std


def standardise(matrix, scaler):
    """Standardise and clip at five deviations, matching the reference.
    A dropped preference vector is then a zero in standardised space,
    which is the column mean rather than an arbitrary origin."""
    mean, std = scaler
    return ((matrix - mean) / std).clamp(-5.0, 5.0)


def tower(input_dim, widths, output_dim, device):
    """Linear -> BatchNorm -> tanh blocks, then a bare linear read-out,
    with the reference's truncated-normal initialisation."""
    import torch.nn as nn
    layers, previous = [], input_dim
    for width in widths:
        layers += [nn.Linear(previous, width),
                   nn.BatchNorm1d(width, momentum=0.01, eps=0.001),
                   nn.Tanh()]
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    net = nn.Sequential(*layers).to(device)
    for module in net:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.01, a=-0.02, b=0.02)
            nn.init.zeros_(module.bias)
    return net


def train_dropoutnet(factors, fitted_bias, user_preference, attributes_train,
                     rows, cols, values, user_bias_train, mu, item_vectors,
                     drop, args, device, validation, bias, user_shrink,
                     ridge):
    """
    Train the two DropoutNet towers against the observed ratings, with
    the preference input of BOTH sides zeroed at random, as the authors'
    release does, so each tower has to produce a usable vector from
    content alone.
    """
    torch.manual_seed(args.seed)

    rank = factors.shape[1]
    scaler = (fit_scaler(user_preference), fit_scaler(factors))
    preference_u = standardise(user_preference, scaler[0])
    preference_i = standardise(factors, scaler[1])

    user_net = tower(rank + attributes_train.shape[1], args.dn_hidden,
                     rank, device)
    item_net = tower(rank + item_vectors.shape[1], args.dn_hidden,
                     rank, device)
    parameters = list(user_net.parameters()) + list(item_net.parameters())
    optimiser = torch.optim.SGD(parameters, lr=args.dn_lr,
                                momentum=args.dn_momentum)
    schedule = torch.optim.lr_scheduler.StepLR(
        optimiser, step_size=args.dn_step, gamma=args.dn_gamma)

    u = torch.tensor(rows, dtype=torch.long, device=device)
    i = torch.tensor(cols, dtype=torch.long, device=device)
    # What the towers have to explain: the rating minus every term the
    # score already carries without them.
    target = (torch.tensor(values, dtype=torch.float32, device=device)
              - mu - user_bias_train[u] - fitted_bias[i])

    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(values), generator=generator)
    fit = order.to(device)

    def forward(idx, dropout):
        uu, ii = u[idx], i[idx]
        pu, pi = preference_u[uu], preference_i[ii]
        if dropout > 0.0:
            # Two independent subsets, one per side, as in the release.
            keep_u = (torch.rand(len(idx), 1, device=device) >= dropout).float()
            keep_i = (torch.rand(len(idx), 1, device=device) >= dropout).float()
            pu, pi = pu * keep_u, pi * keep_i
        latent_u = user_net(torch.cat([pu, attributes_train[uu]], -1))
        latent_i = item_net(torch.cat([pi, item_vectors[ii]], -1))
        return (latent_u * latent_i).sum(dim=-1)

    def current():
        return DropoutNetModel(mu, bias, factors, item_vectors,
                               user_net, item_net, user_shrink, ridge,
                               scaler)

    best, best_state, waited = float("inf"), None, 0
    for epoch in range(args.dn_epochs):
        user_net.train(); item_net.train()
        shuffled = fit[torch.randperm(len(fit), device=device)]
        for start in range(0, len(shuffled), args.dn_batch):
            idx = shuffled[start:start + args.dn_batch]
            if len(idx) < 2:
                continue            # batch normalisation needs two rows
            loss = ((forward(idx, drop) - target[idx]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()

        # Selected on the truncation curriculum, not on a warm held-out
        # split, since short supports are what the protocol reports.
        score = curriculum_rmse(current().eval(), validation, device)
        if score < best - 1e-5:
            best, waited = score, 0
            best_state = ({k: v.detach().clone()
                           for k, v in user_net.state_dict().items()},
                          {k: v.detach().clone()
                           for k, v in item_net.state_dict().items()})
        else:
            waited += 1
            if waited >= args.dn_patience:
                break

    print(f"  DropoutNet drop {drop}: validation RMSE {best:.4f} after "
          f"{epoch + 1} epochs")
    user_net.load_state_dict(best_state[0])
    item_net.load_state_dict(best_state[1])
    user_net.eval(); item_net.eval()
    return user_net, item_net, scaler, best


def train_gcmc(train, validation, mu, bias, content, n_items, dim,
               item_degree, args, device):
    """
    GC-MC on the truncation curriculum, by cross-entropy over the five
    rating levels. Training on the curriculum rather than on full
    histories is necessary here: the user side is a convolution over the
    support, so the model has to meet short supports during training.
    """
    torch.manual_seed(args.seed)
    net = GCMCNet(n_items, content.shape[1], dim, args.gcmc_levels,
                  args.gcmc_hidden, args.gcmc_bases,
                  args.gcmc_dropout).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=args.gcmc_lr,
                                 weight_decay=args.gcmc_decay)

    def build():
        return GCMC(mu, bias, net, content, args.gcmc_levels, item_degree)

    best, best_state, waited = float("inf"), None, 0
    for epoch in range(args.gcmc_epochs):
        net.train()
        for batch in train:
            batch = {k: v.to(device) for k, v in batch.items()}
            model = build()
            z, _, _, _, _ = model.user_vector(batch)
            logits = model.logits(z, batch["query_items"])
            mask = batch["query_mask"]
            target = (torch.round(batch["query_ratings"])
                      .clamp(1, args.gcmc_levels).long() - 1)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, args.gcmc_levels),
                target.reshape(-1), reduction="none")
            loss = (loss * mask.reshape(-1)).sum() / mask.sum().clamp(min=1.0)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        net.eval()
        score = curriculum_rmse(build(), validation, device)
        if score < best - 1e-5:
            best, waited = score, 0
            best_state = {k: v.detach().clone()
                          for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= args.gcmc_patience:
                break

    print(f"  GC-MC dim {dim}: validation RMSE {best:.4f} after "
          f"{epoch + 1} epochs")
    net.load_state_dict(best_state)
    net.eval()
    return build(), best


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    if args.baseline == "mf":
        args.baseline = "svd"       # the literature's name for this model
    set_dataset(args.dataset)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tag = args.tag or f"{args.dataset}_{args.baseline}_s{args.seed}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"dataset: {args.dataset}   baseline: {args.baseline}   "
          f"seed: {args.seed}   device: {device}\n")

    # --- data, loaded exactly as train_hetero.main() loads it ---------
    print("preparing data")
    ratings = load_ratings()
    histories = build_histories(ratings)
    train_users, val_users, test_users = split_users(ratings, seed=args.seed)

    item_vectors, item_ids = encode_items()
    item_index = build_item_index(item_ids)
    attributes, user_ids, _ = build_user_attributes()
    user_row = build_user_row(user_ids)
    n_items = len(item_ids)
    content = torch.tensor(np.asarray(item_vectors, dtype=np.float32),
                           device=device)

    # The framework takes mu over every rating, so the baselines take it
    # the same way. Using a training-only mean here would change the
    # intercept and confound the comparison.
    mu = float(ratings["rating"].mean())
    print(f"  global mean rating: {mu:.4f}")
    print(f"  train {len(train_users)}  val {len(val_users)}  "
          f"test {len(test_users)}")

    states = []
    for user in train_users[:1000]:
        history = histories[user]
        for k in K_VALUES:
            result = truncate(history, k)
            if result is None:
                continue
            support, query = result
            states.append(lifecycle_state(support, query["timestamp"].iloc[0]))
    scaler = StateScaler().fit(states)

    def loader(users):
        data = LifecycleDataset(
            users, histories, item_index, attributes, user_row,
            scaler=scaler, sample_targets=False, mode="pairs",
            seed=args.seed)
        return DataLoader(data, batch_size=args.batch_size,
                          collate_fn=collate)

    validation, test = loader(val_users), loader(test_users)

    def training_loader():
        """Shuffled, with targets resampled, for the baselines that train
        on the truncation curriculum rather than on full histories."""
        data = LifecycleDataset(
            train_users, histories, item_index, attributes, user_row,
            scaler=scaler, sample_targets=True, mode=args.mode,
            seed=args.seed)
        return DataLoader(data, batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate)

    def val_rmse(model):
        overall, _ = evaluate(model, validation, device, args.negatives,
                              n_items, args.seed, ("base",))
        return overall["rmse"]

    # --- select hyperparameters on validation -------------------------
    print("\nselecting on validation")
    chosen = {}
    best = (float("inf"), None)

    if args.baseline == "popularity":
        for lam in args.item_shrink:
            bias = item_bias(ratings, train_users, item_index, n_items,
                             mu, lam, device)
            score = val_rmse(Popularity(mu, bias))
            print(f"  lambda_i {lam:>6.1f}   val RMSE {score:.4f}")
            if score < best[0]:
                best = (score, Popularity(mu, bias))
                chosen = {"item_shrink": lam}

    elif args.baseline == "bias":
        for lam in args.item_shrink:
            bias = item_bias(ratings, train_users, item_index, n_items,
                             mu, lam, device)
            for mu_u in args.user_shrink:
                model = BiasOnly(mu, bias, mu_u)
                score = val_rmse(model)
                print(f"  lambda_i {lam:>6.1f}  lambda_u {mu_u:>6.1f}   "
                      f"val RMSE {score:.4f}")
                if score < best[0]:
                    best = (score, model)
                    chosen = {"item_shrink": lam, "user_shrink": mu_u}

    elif args.baseline in ("svd", "svdpp"):
        lam = args.item_shrink[len(args.item_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        _, seen, rows, cols, values = residual_matrix(
            ratings, train_users, item_index, n_items, mu, bias)

        if args.baseline == "svd":
            factors, fitted_bias, _ = train_factors(
                rows, cols, values, seen.shape[0], n_items, mu, args, device)
            implicit = None
        else:
            factors, fitted_bias, implicit = train_factors_pp(
                rows, cols, values, seen, n_items, mu, args, device)

        for mu_u in args.user_shrink:
            for ridge in args.mf_ridge:
                model = (FoldInMF(mu, fitted_bias, factors, mu_u, ridge)
                         if implicit is None else
                         SVDpp(mu, fitted_bias, factors, implicit,
                               mu_u, ridge))
                score = val_rmse(model)
                print(f"  lambda_u {mu_u:>6.1f}  ridge {ridge:>6.1f}   "
                      f"val RMSE {score:.4f}")
                if score < best[0]:
                    best = (score, model)
                    chosen = {"item_shrink": lam, "user_shrink": mu_u,
                              "ridge": ridge, "rank": args.rank}

    elif args.baseline == "userknn":
        lam = args.item_shrink[len(args.item_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        matrix, seen, _, _, _ = residual_matrix(
            ratings, train_users, item_index, n_items, mu, bias)
        profiles = torch.tensor(matrix, device=device)
        observed = torch.tensor(seen, device=device)
        for beta in args.knn_shrink:
            for n in args.knn_neighbours:
                model = UserKNN(mu, bias, profiles, observed, n, beta)
                score = val_rmse(model)
                print(f"  neighbours {n:>4d}  beta {beta:>6.1f}   "
                      f"val RMSE {score:.4f}")
                if score < best[0]:
                    best = (score, model)
                    chosen = {"item_shrink": lam, "neighbours": n,
                              "knn_shrink": beta}

    elif args.baseline == "fm":
        lam = args.item_shrink[len(args.item_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        train = training_loader()
        for rank in args.fm_rank:
            model, fitted = train_fm(
                train, validation, mu, bias, n_items,
                attributes.shape[1], rank, args, device)
            score = val_rmse(model)
            print(f"  rank {rank:>4d}   val RMSE {score:.4f}")
            if score < best[0]:
                best = (score, model)
                chosen = {"item_shrink": lam, "rank": rank,
                          "fm_reg": args.fm_reg, "fm_lr": args.fm_lr}

    elif args.baseline == "melu":
        lam = args.item_shrink[len(args.item_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        train = training_loader()
        for inner in args.melu_inner_lr:
            model, fitted = train_melu(
                train, validation, mu, bias, content,
                attributes.shape[1], inner, args, device)
            score = val_rmse(model)
            print(f"  inner lr {inner:>7.4f}   val RMSE {score:.4f}")
            if score < best[0]:
                best = (score, model)
                chosen = {"item_shrink": lam, "inner_lr": inner,
                          "inner_steps": args.melu_inner_steps,
                          "emb": args.melu_emb, "hidden": args.melu_hidden,
                          "second_order": not args.melu_first_order}

    elif args.baseline == "gcmc":
        lam = args.item_shrink[len(args.item_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        train = training_loader()
        # Item degrees from the training graph, for the symmetric
        # normalisation of the convolution.
        counted = ratings[ratings["user"].isin(set(train_users))]
        degree = np.zeros(n_items)
        np.add.at(degree,
                  np.array([item_index[int(i)] for i in counted["item"]]),
                  1.0)
        item_degree = torch.tensor(degree, dtype=torch.float32, device=device)

        for dim in args.gcmc_dim:
            model, fitted = train_gcmc(
                train, validation, mu, bias, content, n_items, dim,
                item_degree, args, device)
            score = val_rmse(model)
            print(f"  dim {dim:>4d}   val RMSE {score:.4f}")
            if score < best[0]:
                best = (score, model)
                chosen = {"dim": dim, "hidden": args.gcmc_hidden,
                          "levels": args.gcmc_levels,
                          "bases": args.gcmc_bases,
                          "dropout": args.gcmc_dropout,
                          "gcmc_lr": args.gcmc_lr}

    elif args.baseline == "dropoutnet":
        lam = args.item_shrink[len(args.item_shrink) // 2]
        lam_u = args.user_shrink[len(args.user_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        matrix, seen, rows, cols, values = residual_matrix(
            ratings, train_users, item_index, n_items, mu, bias)
        factors, fitted_bias, preference = train_factors(
            rows, cols, values, seen.shape[0], n_items, mu, args, device)

        # The towers' inputs must line up with residual_matrix's row
        # order, which is the sorted training users, not the attribute
        # matrix's own order.
        ordered = sorted(set(train_users))
        attributes_train = torch.tensor(
            np.asarray([attributes[user_row[u]] for u in ordered],
                       dtype=np.float32), device=device)
        user_bias_train = torch.tensor(
            matrix.sum(axis=1) / (lam_u + seen.sum(axis=1)),
            dtype=torch.float32, device=device)

        for drop in args.dn_drop:
            user_net, item_net, scaler, _ = train_dropoutnet(
                factors, fitted_bias, preference, attributes_train,
                rows, cols, values, user_bias_train, mu, content,
                drop, args, device, validation, fitted_bias, lam_u,
                args.mf_ridge[len(args.mf_ridge) // 2])
            for ridge in args.mf_ridge:
                model = DropoutNetModel(mu, fitted_bias, factors, content,
                                        user_net, item_net, lam_u, ridge,
                                        scaler).eval()
                score = val_rmse(model)
                print(f"  drop {drop:>4.2f}  ridge {ridge:>6.1f}   "
                      f"val RMSE {score:.4f}")
                if score < best[0]:
                    best = (score, model)
                    chosen = {"item_shrink": lam, "user_shrink": lam_u,
                              "drop": drop, "ridge": ridge,
                              "rank": args.rank, "hidden": args.dn_hidden}

    elif args.baseline == "itemknn":
        lam = args.item_shrink[len(args.item_shrink) // 2]
        bias = item_bias(ratings, train_users, item_index, n_items,
                         mu, lam, device)
        matrix, seen, _, _, _ = residual_matrix(
            ratings, train_users, item_index, n_items, mu, bias)
        for beta in args.knn_shrink:
            for n in args.knn_neighbours:
                sim = cosine_similarity(matrix, seen, n, beta, device)
                model = ItemKNN(mu, bias, sim)
                score = val_rmse(model)
                print(f"  neighbours {n:>4d}  beta {beta:>6.1f}   "
                      f"val RMSE {score:.4f}")
                if score < best[0]:
                    best = (score, model)
                    chosen = {"item_shrink": lam, "neighbours": n,
                              "knn_shrink": beta}

    score, model = best
    print(f"\nchosen: {chosen}   val RMSE {score:.4f}")

    # --- test, through the framework's own evaluate() -----------------
    overall, detail = evaluate(model, test, device, args.negatives,
                               n_items, args.seed, ("base",))

    header = f"{'k':>5}  {'RMSE':>7} {'MAE':>7} {'HR@10':>7} {'NDCG@10':>8}"
    print("\n" + header)
    print("-" * len(header))
    for k in sorted(detail):
        row = detail[k]
        print(f"{k:>5}  {row['rmse']:>7.4f} {row['mae']:>7.4f} "
              f"{row['hr']:>7.4f} {row['ndcg']:>8.4f}")
    print(f"\noverall   RMSE {overall['rmse']:.4f}   MAE {overall['mae']:.4f}"
          f"   HR@10 {overall['hr']:.4f}   NDCG@10 {overall['ndcg']:.4f}"
          f"   per-user RMSE sd {overall['per_user_sd']:.4f}")

    for row in detail.values():
        row.pop("blend", None)
        row.pop("overlap", None)

    out = RESULTS / f"{tag}.json"
    out.write_text(json.dumps(
        {"config": vars(args), "baseline": args.baseline,
         "chosen": chosen, "val_rmse": score,
         "experts": [], "test": overall, "by_k": detail}, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()