# LifeMoE

Lifecycle-aware mixture of experts. `E_zero` reads the registration record,
`E_few` a short recent window meta-learned with Reptile, `E_warm` items
propagated over the interaction graph. A gated softmax blends them, shifted by
a graded lifecycle prior.

## Install

```bash
pip install -r requirements.txt
```

## Data

```
data/raw/ml-100k/     u.data, u.item, u.user
data/raw/ml-1m/       ratings.dat, users.dat, movies.dat
```

<https://files.grouplens.org/datasets/movielens/ml-100k.zip>
<https://files.grouplens.org/datasets/movielens/ml-1m.zip>

On Kaggle the loader also searches `/kaggle/input/*/`.

```bash
python -m data.movielens ml-100k
python -m data.movielens ml-1m
```

## Run

```bash
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3 \
    --seed 0 --tag ml100k_final_s0
```

Writes `results/<tag>.json`. `results/` is shared, so every tag carries the
dataset.

## The prior

```
m_zero = exp(-k / zero_scale)
m_warm = k / (k + warm_scale)
m_few  = (1 - m_zero) * (1 - m_warm)
prior  = band_strength * (m_zero, m_few, m_warm)
```

Defaults: `--band-strength 3 --zero-scale 1.5 --warm-scale 6`

```
 k    E_zero   E_few   E_warm
 0     0.844   0.114    0.042
 1     0.297   0.605    0.098
 3     0.077   0.784    0.139
 8     0.062   0.598    0.340
13     0.063   0.444    0.493
80     0.048   0.162    0.789
```

`--band-strength 0` removes it. Gate logits are bounded at +/- 0.5, so the
leading expert holds its stage while `band_strength * (m_top - m_second) > 1`.

## Experiments

Three seeds. Swap `ml-100k` for `ml-1m`.

Main:

```bash
for s in 0 1 2; do
  python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3 \
      --seed $s --tag ml100k_final_s$s
done
```

Expert ablations:

```bash
for s in 0 1 2; do
  python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3 \
      --experts few,warm  --seed $s --tag ml100k_abl_nozero_s$s
  python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3 \
      --experts zero,warm --seed $s --tag ml100k_abl_nofew_s$s
  python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3 \
      --experts zero,few  --seed $s --tag ml100k_abl_nowarm_s$s
done
```

Single experts (prior has no effect on a one-expert softmax):

```bash
for e in zero few warm; do
  python train_hetero.py --dataset ml-100k --entropy 0 --experts $e \
      --seed 0 --tag ml100k_solo_${e}_s0
done
```

Without the prior:

```bash
for s in 0 1 2; do
  python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 0 \
      --seed $s --tag ml100k_noprior_s$s
done
```

Parameter sweep, selected on validation RMSE:

```bash
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3   --zero-scale 1.5 --warm-scale 6  --seed 0 --tag ml100k_sweep_base_s0
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 2   --zero-scale 1.5 --warm-scale 6  --seed 0 --tag ml100k_sweep_psi2_s0
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 1.5 --zero-scale 1.5 --warm-scale 6  --seed 0 --tag ml100k_sweep_psi1.5_s0
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3   --zero-scale 1.0 --warm-scale 6  --seed 0 --tag ml100k_sweep_zs1.0_s0
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3   --zero-scale 3.0 --warm-scale 6  --seed 0 --tag ml100k_sweep_zs3.0_s0
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3   --zero-scale 1.5 --warm-scale 3  --seed 0 --tag ml100k_sweep_ws3_s0
python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3   --zero-scale 1.5 --warm-scale 12 --seed 0 --tag ml100k_sweep_ws12_s0
```

## Layout

```
data/movielens.py     both datasets, set_dataset() chooses
data/splits.py        user-level split, truncation, K_VALUES
data/features.py      attribute one-hots, MiniLM item vectors, lifecycle state
data/dataset.py       batching, padding, masks
models/hetero.py      experts, gate, HeteroMoE
train_hetero.py       four-stage schedule and evaluation
make_dataset_variant.py   standalone pipeline for a third dataset
```

## Schedule

1. `E_zero` and `E_warm`, each where it is the only explainer
2. `E_few`, meta-trained on short truncations
3. gate alone, higher learning rate
4. joint fine tune, low rate

Each stage early-stops on validation RMSE.

## Evaluation

70/10/20 split by user. Each test user is evaluated at every k in `K_VALUES`:
first k ratings are the support, later ratings the targets. Ranking uses one
held-out positive against 100 uniform negatives; HR@10, NDCG@10, RMSE, MAE.