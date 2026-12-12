"""scikit-learn load_digits 숫자 분류 학습: Linear-ReLU-Linear(logit)-CrossEntropy, 은닉층 1개."""

import argparse
import csv
import os

import numpy as np
from sklearn.datasets import load_digits

from tensor import Tensor
from layer import Linear, ReLU, Sigmoid, Tanh, GELU, SiLU, SwiGLU, Dropout, cross_entropy_loss
from optimizer import AdamW, Adam, Lion, clip_grad_norm, lr_at_step

ACTIVATIONS = {
    "relu": ReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "gelu": GELU,
    "silu": SiLU,
}


def build_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "lion":
        return Lion(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"알 수 없는 옵티마이저: {name}")


def build_model(in_features, hidden_size, out_features, init, seed, activation, dropout_p):
    """activation="swiglu"일 때만 은닉층 구조가 게이트(SwiGLU)로 바뀐다(요구사항 외 보너스)."""
    dropout = Dropout(dropout_p) if dropout_p > 0.0 else None
    if activation == "swiglu":
        hidden = SwiGLU(in_features, hidden_size, init=init, seed=seed)
        act = None
    else:
        hidden = Linear(in_features, hidden_size, init=init, seed=seed)
        act = ACTIVATIONS[activation]()
    out_layer = Linear(hidden_size, out_features, init=init, seed=seed + 1)
    params = hidden.parameters() + out_layer.parameters()

    def forward_fn(x_data):
        x = Tensor(x_data)
        h = hidden(x) if act is None else act(hidden(x))
        if dropout is not None:
            h = dropout(h)
        return out_layer(h)

    return forward_fn, params, dropout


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


def evaluate(forward_fn, dropout, X, y):
    if dropout is not None:
        dropout.training = False
    logits = forward_fn(X)
    loss = cross_entropy_loss(logits, y)
    preds = np.argmax(logits.data, axis=1)
    acc = float(np.mean(preds == y))
    if dropout is not None:
        dropout.training = True
    return float(loss.data), acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", choices=["zero", "random", "he", "xavier"], default="he")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--activation", choices=["relu", "sigmoid", "tanh", "gelu", "silu", "swiglu"],
                         default="relu", help="보너스: 은닉층 활성화 함수(기본 relu)")
    parser.add_argument("--dropout", type=float, default=0.0, help="보너스: 은닉층 뒤 Dropout 비율(기본 0=미사용)")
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

    forward_fn, params, dropout = build_model(
        64, args.hidden_size, 10, args.init, args.seed, args.activation, args.dropout,
    )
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

            logits = forward_fn(xb)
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

        val_loss, val_acc = evaluate(forward_fn, dropout, X_val, y_val)
        final_val_loss, final_val_acc = val_loss, val_acc
        train_loss = float(np.mean(epoch_losses))
        print(f"epoch {epoch} loss {train_loss:.4f} val accuracy {val_acc:.3f}")

    print(f"final val loss: {final_val_loss:.4f}")
    print(f"final val accuracy: {final_val_acc:.3f}")

    _, final_train_acc = evaluate(forward_fn, dropout, X_train, y_train)
    print(f"final train accuracy: {final_train_acc:.3f}")

    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", f"{args.run_id}.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "lr", "loss", "grad_norm", "clipped"])
        for s, lr, loss_v, g_norm, clipped in log_rows:
            writer.writerow([s, f"{lr:.4f}", f"{loss_v:.4f}", f"{g_norm:.4f}", clipped])


if __name__ == "__main__":
    main()
