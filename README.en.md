# NumPy Autograd Engine — XOR / Digit Classification Training

An assignment deliverable that implements a Tensor autograd engine, layers, and an AdamW optimizer
using only NumPy and the Python standard library, trains on XOR and scikit-learn `load_digits`
digit classification, and verifies backpropagation with numerical differentiation.

## 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Written and verified on Python 3.10+, NumPy 2.2.6 / matplotlib 3.10.3 / scikit-learn 1.7.0.
matplotlib is used only for saving `figures/*.png`, and scikit-learn only for reading the
`load_digits()` data.

> Note: On Apple Silicon (Accelerate BLAS), normal `matmul` operations can sometimes falsely
> trigger `divide by zero` / `overflow` RuntimeWarnings, so at the top of `tensor.py` we silenced
> the warning output only with `np.seterr(divide="ignore", over="ignore", invalid="ignore")`.
> Whether actual NaN/inf propagation occurs (collapse diagnosis) can still be checked directly
> from the values themselves, regardless of `seterr`.

## 2. How to run

```bash
# 1) Gradient check (all 5 cases Pass, exit code 0)
python3 gradient_check.py --seed 0
python3 gradient_check.py --seed 42          # re-verify it passes with a different seed too

# 2) XOR training (1 hidden layer, size 6, Sigmoid+MSE)
python3 train_xor.py --init he --seed 11
python3 train_xor.py --init zero --seed 11   # comparing symmetry breaking

# 3) Digit classification training (1 hidden layer, size 64, logit+CrossEntropy)
python3 train_digits.py --init he --run-id he --seed 11
python3 train_digits.py --init zero --run-id zero --seed 11
python3 train_digits.py --init random --run-id random --seed 11

# 4) Learning rate search (sweep/selected rows of training_config.csv)
python3 train_digits.py --lr 0.001 --run-id lr0001 --seed 11
python3 train_digits.py --lr 0.003 --run-id lr0003 --seed 11
python3 train_digits.py --lr 0.01  --run-id lr001  --seed 11
python3 train_digits.py --lr 0.03  --run-id lr003  --seed 11   # selected
python3 train_digits.py --lr 0.1   --run-id lr01   --seed 11
python3 train_digits.py --lr 0.3   --run-id lr03   --seed 11
python3 train_digits.py --lr 1.0   --run-id lr1    --seed 11

# 5) Reproducing and fixing collapse (collapse / fix rows)
python3 train_digits.py --lr 0.3 --warmup 0 --schedule constant --clip 0 --run-id collapse --seed 11
python3 train_digits.py --lr 0.3 --warmup 0 --schedule cosine   --clip 0 --run-id fixcosine --seed 11

# 6) Generate graphs (produces figures/init_compare.png, figures/lr_collapse.png from logs/*.csv)
python3 make_figures.py

# 7) Bonus: Dropout, Adam/AdamW overfitting comparison, activation function (GELU/SiLU/SwiGLU)
#    comparison, Xavier initialization comparison, Lion optimizer comparison,
#    warmup/weight_decay sensitivity (experiment_report.md section 4)
python3 train_digits.py --hidden-size 256 --epochs 40 --optimizer adam  --weight-decay 0.1 --dropout 0.4 --run-id drop_adam_0.4
python3 train_digits.py --hidden-size 256 --epochs 40 --optimizer adamw --weight-decay 0.1 --dropout 0.4 --run-id drop_adamw_0.4
python3 train_digits.py --activation silu    --lr 0.03 --run-id act_silu
python3 train_digits.py --activation swiglu  --lr 0.03 --run-id act_swiglu
python3 train_digits.py --init xavier --activation sigmoid --lr 0.03 --run-id xavier_xavier_sigmoid
python3 train_digits.py --optimizer lion --lr 0.003 --run-id lion003
```

All scripts are reproducible via `--seed` (the same seed and same options always produce the same
numbers). The actual run logs (raw terminal output) are pasted as code blocks into
`verification_report.md` and `experiment_report.md`.

## 3. Command-line options ↔ `training_config.csv` column mapping

The `train_digits.py` options correspond to the config table columns as follows. Even if you
rename the options differently, matching this table alone lets you reproduce any row of the
config table exactly.

| `training_config.csv` column | CLI option | Notes |
|---|---|---|
| `run_id` | `--run-id` | Same as the `logs/<run_id>.csv` filename |
| `optimizer` | `--optimizer` | `adamw` / `adam` (bonus) / `lion` (bonus) |
| `init` | `--init` | `zero` / `random` / `he` / `xavier` |
| `peak_lr` | `--lr` | Peak learning rate of the schedule |
| `warmup_steps` | `--warmup` | 0 means no warmup (peak_lr from step 0) |
| `schedule` | `--schedule` | `constant` / `cosine` |
| `weight_decay` | `--weight-decay` | AdamW decoupled weight decay coefficient |
| `clip_norm` | `--clip` | 0 disables clipping |
| `batch_size` | `--batch-size` | Mini-batch size |
| `epoch` | `--epochs` | Total number of epochs |
| `seed` | `--seed` | Seed for initialization, data split, and shuffling |
| `val_loss`, `val_accuracy` | (output) | The "final val loss" and "final val accuracy" lines respectively |
| `role` | — | `sweep`/`selected`/`collapse`/`fix`/`bonus`, recorded manually when writing the config table |

CLI options not present in the config table columns but used in bonus comparisons:
`--activation` (`relu`/`sigmoid`/`tanh`/`gelu`/`silu`/`swiglu`, default `relu`), `--dropout`
(Dropout ratio after the hidden layer, default `0.0` = unused), `--hidden-size` (default 64,
increased to 256 for the bonus overfitting comparison).

## 4. Module structure

```
tensor.py      Tensor class: handles operator overloading for arithmetic, matrix multiplication,
               sum/mean, exp/log, etc., and broadcasting gradient reduction (unbroadcast). It only
               builds the graph (_prev, _backward) and delegates the actual backward pass execution
               to autograd.py.
autograd.py    The autograd engine that topologically sorts the computation graph and then calls
               each node's _backward() in reverse order.
layer.py       Linear, ReLU, Sigmoid, Softmax layers and MSE/CrossEntropy losses; as a bonus, also
               adds Tanh, GELU, SiLU, SwiGLU (since it's a gated structure, the hidden layer
               structure differs as 2 Linear layers + SiLU gate), and Dropout (Inverted Dropout).
               CrossEntropy avoids going through the Softmax layer and instead computes directly
               from the logit via log-sum-exp to avoid exponential overflow. Weight initialization
               (zero/random/he/xavier) is also implemented here.
optimizer.py   AdamW (applies weight decay directly as θ ← θ - lr*λ*θ), bonus Adam (adds decay to
               the gradient) and Lion, global L2-norm-based clip_grad_norm, and warmup+cosine
               learning rate schedule (lr_at_step).
gradient_check.py  An executable script that verifies backpropagation for 5 items
               (Linear/ReLU/Sigmoid/Softmax/CrossEntropy) using numerical differentiation (central
               difference).
train_xor.py   XOR (4 inputs, written directly in code) training script. Trains
               Linear-ReLU-Linear-Sigmoid, MSE, using all 4 samples in a single step (= one epoch).
train_digits.py  Training script for scikit-learn load_digits (1797 images) digit classification.
               1 hidden layer (default 64), logit+CrossEntropy, with mini-batch splitting/shuffling
               implemented directly without a DataLoader (iterate_minibatches). At every step (one
               mini-batch update), the learning rate, loss, and pre-clipping gradient L2 norm are
               logged to logs/<run_id>.csv.
make_figures.py  A helper script that generates figures/init_compare.png and
               figures/lr_collapse.png from logs/*.csv (not in the submission deliverable list, but
               included for reproducing the graphs).
```

### Tensor / autograd usage example

```python
import numpy as np
from tensor import Tensor

x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
w = Tensor(np.array([[0.5], [0.5]]), requires_grad=True)
b = Tensor(np.array([0.1]), requires_grad=True)

out = x @ w + b        # (2,1) = (2,2)@(2,1) + broadcasting
loss = (out * out).sum()
loss.backward()        # autograd.run_backward topologically sorts, then calls _backward in reverse order

print(x.grad, w.grad, b.grad)
```

## 5. Data processing and normalization (digit classification)

- Input: the 8×8 pixels (integers 0–16) from `sklearn.datasets.load_digits()` are **normalized to
  the 0–1 range by dividing by 16.0** (`X_all = digits.data / 16.0` in `train_digits.py`).
- Split: after shuffling all indices with `numpy.random.default_rng(seed).permutation(n)`, the
  first 20% is used as the validation set and the remaining 80% as the training set
  (`train_val_split`; no per-class stratification is done — since `load_digits` has a relatively
  even class distribution, we confirmed that simple random splitting does not cause significant
  class skew in each run).
- Mini-batches: at every epoch, the training set indices are reshuffled (`iterate_minibatches`)
  and cut sequentially into `batch_size` (default 32) units. If the last batch is smaller than
  `batch_size`, it is used as-is.
- Targets of weight decay: AdamW's `weight_decay` is applied identically to **all parameters,
  including weights `W` and biases `b`** (`AdamW.step` in `optimizer.py` performs
  `p.data -= lr*weight_decay*p.data` over all of `self.params`).

## 6. About the bonus assignment

In addition to the required items (1–8), all of bonus items 1–5 were implemented and the
comparison experiments were run. Detailed figures and analysis are in `experiment_report.md`
section 4, and the reproduction commands are in "7) Bonus" of section 2 above.

- **Dropout vs Adam/AdamW**: Compared `Dropout` (Inverted Dropout) in `layer.py` with `Adam` in
  `optimizer.py` (adds decay to the gradient, whereas AdamW decouples it) at the same weight decay
  value. The difference is small when the decay value is small, but when the decay is increased
  10x (0.1), Adam's convergence itself breaks down (training accuracy 0.822) while AdamW is
  unaffected (1.000) — the difference in where decay is applied becomes more pronounced as the
  decay value grows.
- **GELU/SiLU/SwiGLU**: Added to `layer.py` and added numerical differentiation verification in
  `gradient_check.py` (4/4 passed). Comparing with `train_digits.py --activation
  {gelu,silu,swiglu}` under the same conditions as ReLU showed similar performance in the
  0.975–0.981 range (SiLU slightly best).
- **Xavier comparison**: Added `xavier` (standard deviation `sqrt(2/(n_in+n_out))`) in
  `init_weight` as a fourth method alongside the He/Random/Zero comparison, and also compared it
  under Sigmoid/Tanh activations. With this engine/AdamW combination, there was almost no
  difference in final performance between He and Xavier within the same activation, and instead
  the activation function itself (especially Sigmoid's saturation) had a greater effect on the
  initial loss scale.
- **Lion vs AdamW**: Compared `Lion` (sign-based update) in `optimizer.py` under the same
  conditions. AdamW converges within 7 epochs with lower validation loss (0.098 vs 0.297), while
  Lion only gradually improves over the full 20 epochs and fails to catch up to AdamW in either
  accuracy or calibration.
- **warmup/weight decay sensitivity**: Added 4 `bonus` rows to `training_config.csv`
  (`bonus_warmup0`, `bonus_warmup200`, `bonus_wd0.0`, `bonus_wd0.1`). Unlike peak_lr, which caused
  accuracy to swing between 0.067 and 0.975 when changed by 1000x, warmup/weight decay only moved
  within the 0.972–0.978 range, confirming they have a much more marginal effect than the learning
  rate.
