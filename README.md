# LifeMoE: a lifecycle-aware mixture of experts for recommendation

One recommender that serves a user at every stage of their lifecycle:
zero-shot, when nothing is known but the registration record; few-shot,
when a handful of ratings exist; and warm-start, when a long history is
available. A single set of weights covers all three, with no separate
cold-start pipeline and no switching rule.

Three experts, each given an inductive bias suited to one stage, are
combined by a gate that reads the user's lifecycle position.

| Expert | Reads | Mechanism |
|---|---|---|
| **E_zero** | the registration record only | content mapper over one-hot attributes |
| **E_few** | the ratings, in order | meta-learned adaptation (Reptile) |
| **E_warm** | the interaction graph | inductive graph propagation (LightGCN style) |

The three read disjoint inputs. That is deliberate: a member earns its
place in a mixture only if there exist two inputs it distinguishes that
the other members cannot, and a member that fails this test is discarded
by the gate no matter how it is trained. See **Expert redundancy** below.

## Dataset

MovieLens-1M: 1,000,209 ratings, 6,040 users, 3,706 rated films, minimum
20 ratings per user, global mean rating 3.5816.

Users are split **by user**, not by rating: 4,228 train, 604 validation,
1,208 test. A test user is never seen during training, which is what
makes the zero-shot and few-shot evaluation meaningful. Note that this
is a harder protocol than the random rating-level split used for most
published MovieLens-1M RMSE figures, where a test user's other ratings
sit in the training set.

User attributes are 40 dimensions: gender (2), age band (7), occupation
(21), region from the first digit of the postcode (10). Items are encoded
with `sentence-transformers/all-MiniLM-L6-v2` into 384 dimensions, then
reduced to the latent dimension by PCA.

## The truncation curriculum

Each user appears at several history lengths. For
`k in {0, 1, 2, 3, 5, 8, 13, 20, 35, 50, 80}` the first `k` ratings form
the support set and the rest are the query set. One user therefore
becomes eleven training tasks at eleven lifecycle positions, which is how
a single model is taught to handle all of them, and how per-stage
evaluation becomes possible from one test set.

## Install

```bash
git clone <your repository url>
cd lifemoe
pip install -r requirements.txt
```

Download MovieLens-1M from https://grouplens.org/datasets/movielens/1m/
and unpack it so that `ratings.dat`, `users.dat` and `movies.dat` sit
where `data/movielens.py` expects them. The first run encodes the items
and caches the result to `data/processed/item_vectors.npy`; later runs
reuse it.

## Repository layout

```
data/movielens.py      loading the raw files
data/splits.py         user-level split, truncation, K_VALUES
data/features.py       attribute encoding, item encoding, lifecycle state
data/dataset.py        LifecycleDataset and the collate function
models/hetero.py       the three experts, the gate, HeteroMoE    <- the model
train_hetero.py        staged trainer and evaluation             <- the entry point
collect_results.py     builds the paper's tables from results/*.json
run_experiments.sh     every experiment in the paper
models/lifemoe.py      earlier two-expert framework, kept for reference
train.py               trainer for that earlier framework
```

## Training

Reptile is the default, so no `--meta` flag is needed. One run takes
roughly fifteen minutes on a single GPU.

```bash
python train_hetero.py --entropy 0 --tag final_s0
```

Everything in the paper, in one command:

```bash
bash run_experiments.sh
```

It skips any run whose `results/<tag>.json` already exists, so it is safe
to interrupt and restart. Then:

```bash
python collect_results.py --headline final --csv
```

## Final configuration

| Setting | Value | Flag |
|---|---|---|
| Experts | E_zero, E_few, E_warm | `--experts zero,few,warm` |
| Meta-learning | Reptile | `--meta reptile` |
| Inner-loop steps | 5 | `--inner-steps 5` |
| Inner-loop rate | 0.5 | `--inner-lr 0.5` |
| E_few initialisation | one global learned vector | `--few-prior global` |
| Adaptation brake | learned, starts at 0.0 | `--few-ridge 0.0` |
| E_few fitted on | k ≤ 8 | `--few-max-k 8` |
| E_warm graph layers | 3 | `--gcn-layers 3` |
| E_warm fitted on | k ≥ 13 | `--warm-min-k 13` |
| Stage one | split by regime | `--stage1-mode split` |
| Latent dimension | 64 | `--latent-dim 64` |
| Gate entropy reward | off | `--entropy 0` |

All of these are defaults except `--entropy 0`.

## Staged training

Trained end to end from scratch, a gate settles on whichever expert
happens to be useful first and starves the rest before they have learned
anything. Four stages prevent that.

1. **1a** E_zero alone, on k=0 only, with the item table and biases.
2. **1b** E_warm alone, on long histories, with E_zero frozen.
3. **2** E_few alone, meta-trained on short histories, everything else frozen.
4. **3** the gate alone, all three experts frozen.
5. **4** everything together, at a low learning rate.

Stages 1a and 1b exist separately because fitting E_zero and E_warm
jointly across all history lengths gives the objective no reason to make
them different, and they converge on the same direction. Fitting each
where it is the only possible explainer is the member-level analogue of
the truncation curriculum.

## Reading a run

```
    k     RMSE     MAE   HR@10  NDCG@10     E_zero     E_few    E_warm   cos(A,C)
    0   0.9865  0.7840  0.5125   0.3079      0.998     0.000     0.002      0.000
   80   0.9181  0.7215  0.3692   0.1872      0.058     0.775     0.167      0.347
```

- the three expert columns are the gate's weights, which should shift
  with `k` if the mixture is doing anything
- `cos(A,C)` is the cosine between the aligned E_zero and E_warm vectors.
  Near zero means they are independent and the weights are interpretable;
  above about 0.7 means they are near duplicates and the split between
  them is not identifiable, so the weights must not be read as an
  attribution
- `fitted output gains`, printed at the end, should be above 1.0 for every
  member. One stuck at 1.000 while the others grow has not been allowed
  to calibrate its scale, which is indistinguishable from a member the
  gate has decided to ignore
- `gate spread` below 0.01 means the gate is flat
- a warning naming truncation lengths worse than the zero-rating floor
  means adaptation at those lengths is actively harmful

## Expert redundancy

`--few-prior` controls what E_few starts from, and it decides whether
E_zero can exist at all.

Under `attributes`, E_few's initialisation is itself a content mapper
over the registration record. At k=0 the inner loop has nothing to adapt
on, so E_few returns that initialisation and computes the same function
as E_zero from the same input; at every k above zero it computes that
function plus an adaptation. E_zero then distinguishes no two users that
E_few cannot, and the trained gate gives it a weight of 0.000 at k=0.

Under `global` (the default) E_few starts from a single learned vector
shared by all users, reads ratings only, and is exactly constant at k=0,
so E_zero is the only member that can serve a user with no history.

Reproduce both with `run_experiments.sh design` and compare the E_zero
column at k=0.

## Known limitations

- Ranking quality falls as history grows (HR@10 and NDCG@10 both
  decline) while rating accuracy improves. The objective is squared
  error and no ranking gains are claimed.
- The earlier two-expert framework in `models/lifemoe.py` reaches a lower
  overall RMSE. It contains no meta-learning component.
- E_zero and E_warm remain partly collinear, with `cos(A,C)` around 0.35.
- Per-user RMSE standard deviation is roughly 0.29, so some users are
  served considerably worse than the mean suggests.
- One dataset.

## References

- Jacobs, Jordan, Nowlan and Hinton (1991), Adaptive Mixtures of Local Experts
- Koren (2008), Factorization Meets the Neighborhood (asymmetric SVD)
- Nichol, Achiam and Schulman (2018), On First-Order Meta-Learning Algorithms (Reptile)
- Finn, Abbeel and Levine (2017), Model-Agnostic Meta-Learning
- Lee, Im, Jin, Cho and Chung (2019), MeLU: Meta-Learned User Preference Estimator for Cold-Start Recommendation
- He, Deng, Wang, Li, Zhang and Wang (2020), LightGCN
- Shazeer et al. (2017), Outrageously Large Neural Networks (sparsely-gated MoE)
- Zhang, Yao, Sun and Tay (2017), AutoSVD++

## Citation

```bibtex
@misc{mutangadura_lifemoe,
  title  = {LifeMoE: A Lifecycle-Aware Mixture of Experts for Recommendation},
  author = {Mutangadura, R. M. and Mutangadura, J.},
  year   = {2026},
  note   = {Stellenbosch University}
}
```