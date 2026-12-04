"""logs/*.csv 로부터 figures/init_compare.png, figures/lr_collapse.png 를 생성한다.
제출 산출물 목록에는 없는 보조 스크립트이며, 실행 결과(csv)를 그래프로 저장하는 역할만 한다."""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS_PER_EPOCH = 45  # train_digits.py 기본 설정(80% 분할, batch_size=32)에서의 값


def read_log(run_id):
    rows = []
    with open(os.path.join("logs", f"{run_id}.csv")) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "step": int(row["step"]),
                "lr": float(row["lr"]),
                "loss": float(row["loss"]),
                "grad_norm": float(row["grad_norm"]),
                "clipped": int(row["clipped"]),
            })
    return rows


def epoch_losses(rows, steps_per_epoch=STEPS_PER_EPOCH):
    n_epochs = (len(rows) + steps_per_epoch - 1) // steps_per_epoch
    losses = []
    for e in range(n_epochs):
        chunk = rows[e * steps_per_epoch:(e + 1) * steps_per_epoch]
        losses.append(sum(r["loss"] for r in chunk) / len(chunk))
    return losses


def make_init_compare():
    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for run_id, label in [("zero", "Zero"), ("random", "Random"), ("he", "He")]:
        rows = read_log(run_id)
        losses = epoch_losses(rows)
        ax.plot(range(1, len(losses) + 1), losses, marker="o", markersize=3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss (epoch mean)")
    ax.set_title("Digit classification loss by weight initialization")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/init_compare.png", dpi=150)
    plt.close(fig)


def make_lr_collapse():
    os.makedirs("figures", exist_ok=True)
    collapse = read_log("collapse")
    fix = read_log("fixcosine")

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot([r["step"] for r in collapse], [r["loss"] for r in collapse], label="collapse (all guards off)")
    axes[0].plot([r["step"] for r in fix], [r["loss"] for r in fix], label="fix (cosine decay on)")
    axes[0].set_ylabel("loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot([r["step"] for r in collapse], [r["grad_norm"] for r in collapse], label="collapse grad L2 norm")
    axes[1].plot([r["step"] for r in fix], [r["grad_norm"] for r in fix], label="fix (cosine) grad L2 norm")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("grad norm (pre-clip)")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("High learning-rate collapse vs. fix (cosine decay)")
    fig.tight_layout()
    fig.savefig("figures/lr_collapse.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make_init_compare()
    print("figures/init_compare.png 저장 완료")
    make_lr_collapse()
    print("figures/lr_collapse.png 저장 완료")
