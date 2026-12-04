"""XOR 학습: Linear-ReLU-Linear-Sigmoid, MSE 손실. 4개 샘플 전체를 한 스텝(=한 에폭)으로 학습한다."""

import argparse
import csv
import os

import numpy as np

from tensor import Tensor
from layer import Linear, ReLU, Sigmoid, mse_loss
from optimizer import AdamW, Adam, Lion, clip_grad_norm, lr_at_step

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([[0.0], [1.0], [1.0], [0.0]])


def build_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "lion":
        return Lion(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"알 수 없는 옵티마이저: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", choices=["zero", "random", "he", "xavier"], default="he")
    parser.add_argument("--hidden-size", type=int, default=6)
    parser.add_argument("--optimizer", choices=["adamw", "adam", "lion"], default="adamw")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--clip", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    np.random.seed(args.seed)

    fc1 = Linear(2, args.hidden_size, init=args.init, seed=args.seed)
    relu = ReLU()
    fc2 = Linear(args.hidden_size, 1, init=args.init, seed=args.seed + 1)
    sigmoid = Sigmoid()
    params = fc1.parameters() + fc2.parameters()
    optim = build_optimizer(args.optimizer, params, args.lr, args.weight_decay)

    x = Tensor(XOR_X)
    y = Tensor(XOR_Y)

    log_rows = []
    print_every = max(1, args.epochs // 4)
    final_loss = None

    for epoch in range(args.epochs):
        for p in params:
            p.grad = None

        h = relu(fc1(x))
        out = sigmoid(fc2(h))
        loss = mse_loss(out, y)
        loss.backward()

        grad_norm = clip_grad_norm(params, args.clip if args.clip > 0 else None)
        step_lr = lr_at_step(epoch, args.lr, args.warmup, args.epochs, args.schedule)
        optim.step(lr=step_lr)

        final_loss = float(loss.data)
        log_rows.append((epoch, step_lr, final_loss, grad_norm))

        if epoch % print_every == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch} loss {final_loss:.4f}")

    print(f"final loss: {final_loss:.4f}")

    if args.run_id:
        os.makedirs("logs", exist_ok=True)
        with open(os.path.join("logs", f"{args.run_id}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "lr", "loss", "grad_norm", "clipped"])
            for step, lr, loss_v, g_norm in log_rows:
                clipped = int(args.clip > 0 and g_norm > args.clip)
                writer.writerow([step, f"{lr:.4f}", f"{loss_v:.4f}", f"{g_norm:.4f}", clipped])


if __name__ == "__main__":
    main()
