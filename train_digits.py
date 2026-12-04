"""scikit-learn load_digits 숫자 분류 학습: Linear-ReLU-Linear(logit)-CrossEntropy, 은닉층 1개."""

import argparse
import csv
import os

import numpy as np
from sklearn.datasets import load_digits

from tensor import Tensor
from layer import Linear, ReLU, cross_entropy_loss
from optimizer import AdamW, Adam, Lion, clip_grad_norm, lr_at_step


def build_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "lion":
        return Lion(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"알 수 없는 옵티마이저: {name}")


def train_val_split(X, y, val_ratio, rng):
    n = X.shape[0]
    idx = rng.permutation(n)
    n_val = int(n * val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def iterate_minibatches(X, y, batch_size, rng):
    idx = rng.permutation(X.shape[0])
    for start in range(0, X.shape[0], batch_size):
        batch_idx = idx[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]


def forward(fc1, relu, fc2, x_data):
    x = Tensor(x_data)
    return fc2(relu(fc1(x)))


def evaluate(fc1, relu, fc2, X, y):
    logits = forward(fc1, relu, fc2, X)
    loss = cross_entropy_loss(logits, y)
    preds = np.argmax(logits.data, axis=1)
    acc = float(np.mean(preds == y))
    return float(loss.data), acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", choices=["zero", "random", "he", "xavier"], default="he")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--optimizer", choices=["adamw", "adam", "lion"], default="adamw")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=90)
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--run-id", type=str, default="run")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    digits = load_digits()
    X_all = digits.data.astype(np.float64) / 16.0  # 8x8 픽셀 값(0~16)을 0~1로 정규화
    y_all = digits.target.astype(np.int64)

    X_train, y_train, X_val, y_val = train_val_split(X_all, y_all, args.val_split, rng)

    fc1 = Linear(64, args.hidden_size, init=args.init, seed=args.seed)
    relu = ReLU()
    fc2 = Linear(args.hidden_size, 10, init=args.init, seed=args.seed + 1)
    params = fc1.parameters() + fc2.parameters()
    optim = build_optimizer(args.optimizer, params, args.lr, args.weight_decay)

    steps_per_epoch = max(1, int(np.ceil(X_train.shape[0] / args.batch_size)))
    total_steps = steps_per_epoch * args.epochs

    log_rows = []
    step = 0
    final_val_loss, final_val_acc = None, None

    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        for xb, yb in iterate_minibatches(X_train, y_train, args.batch_size, rng):
            for p in params:
                p.grad = None

            logits = forward(fc1, relu, fc2, xb)
            loss = cross_entropy_loss(logits, yb)
            loss.backward()

            grad_norm = clip_grad_norm(params, args.clip if args.clip > 0 else None)
            step_lr = lr_at_step(step, args.lr, args.warmup, total_steps, args.schedule)
            optim.step(lr=step_lr)

            loss_v = float(loss.data)
            epoch_losses.append(loss_v)
            clipped = int(args.clip > 0 and grad_norm > args.clip)
            log_rows.append((step, step_lr, loss_v, grad_norm, clipped))
            step += 1

        val_loss, val_acc = evaluate(fc1, relu, fc2, X_val, y_val)
        final_val_loss, final_val_acc = val_loss, val_acc
        train_loss = float(np.mean(epoch_losses))
        print(f"epoch {epoch} loss {train_loss:.4f} val accuracy {val_acc:.3f}")

    print(f"final val loss: {final_val_loss:.4f}")
    print(f"final val accuracy: {final_val_acc:.3f}")

    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", f"{args.run_id}.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "lr", "loss", "grad_norm", "clipped"])
        for s, lr, loss_v, g_norm, clipped in log_rows:
            writer.writerow([s, f"{lr:.4f}", f"{loss_v:.4f}", f"{g_norm:.4f}", clipped])


if __name__ == "__main__":
    main()
