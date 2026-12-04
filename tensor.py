"""Tensor class: NumPy 기반 값과 연산 그래프 노드. 역전파 실행 자체는 autograd.py 가 담당한다."""

import numpy as np

# Apple Accelerate BLAS가 정상적인 matmul에서도 divide-by-zero/overflow 플래그를
# 거짓으로 띄우는 경우가 있어 경고 출력만 끈다. 실제 NaN/inf 값 전파(붕괴 진단용)는
# seterr과 무관하게 그대로 유지된다.
np.seterr(divide="ignore", over="ignore", invalid="ignore")


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=np.float64))


def unbroadcast(grad, shape):
    """브로드캐스팅된 연산의 기울기를 원래 텐서의 shape으로 축소한다."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, (g_dim, s_dim) in enumerate(zip(grad.shape, shape)):
        if s_dim == 1 and g_dim != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, requires_grad=False, _prev=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._prev = set(_prev)
        self._op = _op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        out = Tensor(self.data.T, requires_grad=self.requires_grad, _prev=(self,), _op="T")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad.T)

        out._backward = _backward
        return out

    def zero_grad(self):
        self.grad = None

    def backward(self, grad=None):
        from autograd import run_backward
        run_backward(self, grad)

    # ---- 내부 공용: 두 입력 텐서에 대한 역전파 누적 ----
    @staticmethod
    def _add_grad(t, g):
        if g is None:
            return
        g = unbroadcast(g, t.shape)
        t.grad = g if t.grad is None else t.grad + g

    # ---------------- 사칙연산 ----------------
    def __add__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data + other.data, requires_grad=(self.requires_grad or other.requires_grad),
                     _prev=(self, other), _op="add")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad)
            if other.requires_grad:
                Tensor._add_grad(other, out.grad)

        out._backward = _backward
        return out

    __radd__ = __add__

    def __neg__(self):
        out = Tensor(-self.data, requires_grad=self.requires_grad, _prev=(self,), _op="neg")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, -out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-_as_tensor(other))

    def __rsub__(self, other):
        return _as_tensor(other) + (-self)

    def __mul__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data * other.data, requires_grad=(self.requires_grad or other.requires_grad),
                     _prev=(self, other), _op="mul")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad * other.data)
            if other.requires_grad:
                Tensor._add_grad(other, out.grad * self.data)

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data / other.data, requires_grad=(self.requires_grad or other.requires_grad),
                     _prev=(self, other), _op="div")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad / other.data)
            if other.requires_grad:
                Tensor._add_grad(other, -out.grad * self.data / (other.data ** 2))

        out._backward = _backward
        return out

    def __rtruediv__(self, other):
        return _as_tensor(other) / self

    def __pow__(self, power):
        assert isinstance(power, (int, float))
        out = Tensor(self.data ** power, requires_grad=self.requires_grad, _prev=(self,), _op="pow")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad * power * (self.data ** (power - 1)))

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data @ other.data, requires_grad=(self.requires_grad or other.requires_grad),
                     _prev=(self, other), _op="matmul")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad @ other.data.T)
            if other.requires_grad:
                Tensor._add_grad(other, self.data.T @ out.grad)

        out._backward = _backward
        return out

    # ---------------- 축약 연산 ----------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad,
                     _prev=(self,), _op="sum")

        def _backward():
            if self.requires_grad:
                g = out.grad
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis=axis)
                g = np.broadcast_to(g, self.shape)
                Tensor._add_grad(self, g)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        else:
            n = self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def exp(self):
        out = Tensor(np.exp(self.data), requires_grad=self.requires_grad, _prev=(self,), _op="exp")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad * out.data)

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), requires_grad=self.requires_grad, _prev=(self,), _op="log")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad / self.data)

        out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad, _prev=(self,), _op="reshape")

        def _backward():
            if self.requires_grad:
                Tensor._add_grad(self, out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})\n{self.data}"
