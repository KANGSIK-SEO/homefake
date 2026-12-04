"""옵티마이저(AdamW, 보너스 Adam/Lion), 학습률 스케줄(warmup+cosine), 기울기 클리핑."""

import math

import numpy as np


def clip_grad_norm(params, max_norm):
    """전역 L2 노름 기준 클리핑. 클리핑 전 노름 값을 반환한다 (로깅용)."""
    total_sq = 0.0
    for p in params:
        if p.grad is not None:
            total_sq += float(np.sum(p.grad ** 2))
    total_norm = math.sqrt(total_sq)
    if max_norm is not None and max_norm > 0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale
    return total_norm


def lr_at_step(step, peak_lr, warmup_steps, total_steps, schedule="cosine"):
    """step은 0부터 시작. warmup 동안 선형으로 peak_lr까지 올리고, 이후 schedule에 따라 감쇠한다."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if schedule == "constant":
        return peak_lr
    if schedule == "cosine":
        remain = max(total_steps - warmup_steps, 1)
        progress = min((step - warmup_steps) / remain, 1.0)
        return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"알 수 없는 스케줄: {schedule}")


class AdamW:
    """가중치 감쇠를 기울기/모멘트에 섞지 않고 theta <- theta - lr*weight_decay*theta 로 직접 적용한다."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p.data -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
            if self.weight_decay != 0.0:
                p.data -= lr * self.weight_decay * p.data


class Adam:
    """보너스 비교용: AdamW와 달리 가중치 감쇠를 기울기에 더해 모멘트 갱신에 섞는다."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p.data -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


class Lion:
    """보너스: 부호(sign)로 갱신 크기를 정하는 옵티마이저."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            update = np.sign(self.beta1 * self.m[i] + (1 - self.beta1) * g)
            if self.weight_decay != 0.0:
                p.data -= lr * self.weight_decay * p.data
            p.data -= lr * update
            self.m[i] = self.beta2 * self.m[i] + (1 - self.beta2) * g
