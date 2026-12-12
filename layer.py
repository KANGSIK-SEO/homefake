"""레이어(Linear, ReLU, Sigmoid, Softmax, Dropout, 보너스 GELU/SiLU/Tanh/SwiGLU)와
손실 함수(MSE, CrossEntropy)."""

import math

import numpy as np

from tensor import Tensor, _as_tensor


# ---------------- 가중치 초기화 ----------------
def init_weight(shape, method, rng):
    n_in = shape[0]
    n_out = shape[1] if len(shape) > 1 else shape[0]
    if method == "zero":
        return np.zeros(shape, dtype=np.float64)
    if method == "random":
        return rng.standard_normal(shape)
    if method == "he":
        return rng.standard_normal(shape) * np.sqrt(2.0 / n_in)
    if method == "xavier":
        return rng.standard_normal(shape) * np.sqrt(2.0 / (n_in + n_out))
    raise ValueError(f"알 수 없는 초기화 방식: {method}")


class Linear:
    def __init__(self, in_features, out_features, init="he", seed=None):
        rng = np.random.default_rng(seed)
        self.W = Tensor(init_weight((in_features, out_features), init, rng), requires_grad=True)
        self.b = Tensor(np.zeros(out_features, dtype=np.float64), requires_grad=True)

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


class ReLU:
    """x = 0 에서 미분값은 0으로 정한다 (x > 0 일 때만 1)."""

    def __call__(self, x):
        out = Tensor(np.maximum(x.data, 0.0), requires_grad=x.requires_grad, _prev=(x,), _op="relu")

        def _backward():
            if x.requires_grad:
                Tensor._add_grad(x, out.grad * (x.data > 0.0))

        out._backward = _backward
        return out

    def parameters(self):
        return []


class Sigmoid:
    def __call__(self, x):
        s = 1.0 / (1.0 + np.exp(-x.data))
        out = Tensor(s, requires_grad=x.requires_grad, _prev=(x,), _op="sigmoid")

        def _backward():
            if x.requires_grad:
                Tensor._add_grad(x, out.grad * s * (1.0 - s))

        out._backward = _backward
        return out

    def parameters(self):
        return []


class Softmax:
    """gradient_check 검증용. 실제 학습에서는 CrossEntropy가 logit을 직접 사용한다."""

    def __call__(self, x, axis=-1):
        shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
        exp = np.exp(shifted)
        s = exp / np.sum(exp, axis=axis, keepdims=True)
        out = Tensor(s, requires_grad=x.requires_grad, _prev=(x,), _op="softmax")

        def _backward():
            if x.requires_grad:
                g = out.grad
                inner = np.sum(g * s, axis=axis, keepdims=True)
                Tensor._add_grad(x, s * (g - inner))

        out._backward = _backward
        return out

    def parameters(self):
        return []


class Tanh:
    """보너스: Xavier 초기화 비교용 활성화 함수."""

    def __call__(self, x):
        t = np.tanh(x.data)
        out = Tensor(t, requires_grad=x.requires_grad, _prev=(x,), _op="tanh")

        def _backward():
            if x.requires_grad:
                Tensor._add_grad(x, out.grad * (1.0 - t * t))

        out._backward = _backward
        return out

    def parameters(self):
        return []


class GELU:
    """보너스: tanh 근사(GELU) 구현. 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))."""

    _C = math.sqrt(2.0 / math.pi)

    def __call__(self, x):
        xd = x.data
        inner = self._C * (xd + 0.044715 * xd ** 3)
        t = np.tanh(inner)
        cdf = 0.5 * (1.0 + t)
        out = Tensor(xd * cdf, requires_grad=x.requires_grad, _prev=(x,), _op="gelu")

        def _backward():
            if x.requires_grad:
                d_inner = self._C * (1.0 + 3.0 * 0.044715 * xd ** 2)
                local_grad = cdf + xd * 0.5 * (1.0 - t * t) * d_inner
                Tensor._add_grad(x, out.grad * local_grad)

        out._backward = _backward
        return out

    def parameters(self):
        return []


class SiLU:
    """보너스: SiLU(Swish) = x * sigmoid(x)."""

    def __call__(self, x):
        s = 1.0 / (1.0 + np.exp(-x.data))
        out = Tensor(x.data * s, requires_grad=x.requires_grad, _prev=(x,), _op="silu")

        def _backward():
            if x.requires_grad:
                local_grad = s * (1.0 + x.data * (1.0 - s))
                Tensor._add_grad(x, out.grad * local_grad)

        out._backward = _backward
        return out

    def parameters(self):
        return []


class SwiGLU:
    """보너스: 게이트 구조라 은닉층 구조가 달라진다. SiLU(xW_gate) * (xW_value)."""

    def __init__(self, in_features, hidden_features, init="he", seed=None):
        gate_seed = seed
        value_seed = None if seed is None else seed + 10_000
        self.gate = Linear(in_features, hidden_features, init=init, seed=gate_seed)
        self.value = Linear(in_features, hidden_features, init=init, seed=value_seed)
        self.silu = SiLU()

    def __call__(self, x):
        return self.silu(self.gate(x)) * self.value(x)

    def parameters(self):
        return self.gate.parameters() + self.value.parameters()


class Dropout:
    """Inverted dropout. training=True 일 때만 마스킹하고 1/(1-p)로 스케일한다."""

    def __init__(self, p=0.5):
        self.p = p
        self.training = True

    def __call__(self, x):
        if not self.training or self.p == 0.0:
            return x
        mask = (np.random.random_sample(x.shape) > self.p).astype(np.float64) / (1.0 - self.p)
        out = Tensor(x.data * mask, requires_grad=x.requires_grad, _prev=(x,), _op="dropout")

        def _backward():
            if x.requires_grad:
                Tensor._add_grad(x, out.grad * mask)

        out._backward = _backward
        return out

    def parameters(self):
        return []


# ---------------- 손실 함수 ----------------
def mse_loss(pred, target):
    target = _as_tensor(target)
    diff = pred - target
    return (diff * diff).mean()


def cross_entropy_loss(logits, targets):
    """logits: Tensor (batch, n_classes), targets: int array (batch,). logit에서 직접 계산해 수치적으로 안정하게 만든다."""
    z = logits.data
    targets = np.asarray(targets, dtype=np.int64)
    batch = z.shape[0]

    z_max = np.max(z, axis=1, keepdims=True)
    shifted = z - z_max
    exp = np.exp(shifted)
    sum_exp = np.sum(exp, axis=1, keepdims=True)
    log_sum_exp = np.log(sum_exp) + z_max  # (batch,1)
    true_logit = z[np.arange(batch), targets].reshape(batch, 1)
    losses = (log_sum_exp - true_logit)  # (batch,1)
    loss_value = np.mean(losses)

    softmax = exp / sum_exp

    out = Tensor(loss_value, requires_grad=logits.requires_grad, _prev=(logits,), _op="cross_entropy")

    def _backward():
        if logits.requires_grad:
            grad = softmax.copy()
            grad[np.arange(batch), targets] -= 1.0
            grad = grad / batch
            Tensor._add_grad(logits, out.grad * grad)

    out._backward = _backward
    return out
