"""수치 미분(중앙 차분)으로 역전파 기울기를 검증한다. 검증에만 수치 미분을 사용한다."""

import argparse

import numpy as np

from tensor import Tensor
from layer import Linear, ReLU, Sigmoid, Softmax, Tanh, GELU, SiLU, SwiGLU, cross_entropy_loss

TOL = 1e-5
EPS = 1e-6


def relative_error(analytic, numeric):
    analytic = analytic.reshape(-1)
    numeric = numeric.reshape(-1)
    num = np.linalg.norm(analytic - numeric)
    den = max(np.linalg.norm(analytic), np.linalg.norm(numeric), 1e-12)
    return num / den


def numerical_gradient(forward_fn, variables, eps=EPS):
    grads = [np.zeros_like(v.data) for v in variables]
    for v, g in zip(variables, grads):
        flat_v = v.data.reshape(-1)
        flat_g = g.reshape(-1)
        for i in range(flat_v.size):
            orig = flat_v[i]
            flat_v[i] = orig + eps
            loss_plus = float(forward_fn().data)
            flat_v[i] = orig - eps
            loss_minus = float(forward_fn().data)
            flat_v[i] = orig
            flat_g[i] = (loss_plus - loss_minus) / (2 * eps)
    return grads


def analytic_gradient(forward_fn, variables):
    loss = forward_fn()
    loss.backward()
    return [v.grad.copy() if v.grad is not None else np.zeros_like(v.data) for v in variables]


def combined(grads):
    return np.concatenate([g.reshape(-1) for g in grads])


def run_case(name, forward_fn, variables, eps=EPS):
    analytic = analytic_gradient(forward_fn, variables)
    numeric = numerical_gradient(forward_fn, variables, eps=eps)
    rel_err = relative_error(combined(analytic), combined(numeric))
    passed = rel_err <= TOL
    tag = "Pass" if passed else "Fail"
    print(f"[{tag}] {name} 상대 오차 {rel_err:.1e} (허용 1e-5)")
    return passed, rel_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    batch, n_in, n_out, n_classes = 4, 5, 3, 4

    results = []

    # 1) Linear: 입력 x, 가중치 W, 편향 b 기울기를 함께 검증한다.
    x_data = rng.standard_normal((batch, n_in))
    lin = Linear(n_in, n_out, init="random", seed=args.seed + 1)
    x = Tensor(x_data, requires_grad=True)
    upstream = rng.standard_normal((batch, n_out))

    def forward_linear():
        out = lin(x)
        return (out * upstream).sum()

    results.append(run_case("Linear", forward_linear, [x, lin.W, lin.b]))

    # 2) ReLU: 0을 포함하지 않는 입력에서 차분 구간을 검증하고, x=0은 따로 확인한다.
    sign = rng.choice([-1.0, 1.0], size=(batch, n_out))
    magnitude = rng.uniform(0.2, 1.5, size=(batch, n_out))
    relu_x_data = sign * magnitude
    relu_x = Tensor(relu_x_data, requires_grad=True)
    relu = ReLU()
    relu_upstream = rng.standard_normal((batch, n_out))

    def forward_relu():
        out = relu(relu_x)
        return (out * relu_upstream).sum()

    results.append(run_case("ReLU", forward_relu, [relu_x]))

    zero_x = Tensor(np.array([0.0]), requires_grad=True)
    zero_out = relu(zero_x)
    zero_out.backward(np.array([1.0]))
    print(f"[Info] ReLU x=0 역전파 값: {zero_x.grad[0]:.1f} (정의: x>0일 때만 1, x<=0일 때 0)")

    # 3) Sigmoid
    sig_x_data = rng.standard_normal((batch, n_out))
    sig_x = Tensor(sig_x_data, requires_grad=True)
    sigmoid = Sigmoid()
    sig_upstream = rng.standard_normal((batch, n_out))

    def forward_sigmoid():
        out = sigmoid(sig_x)
        return (out * sig_upstream).sum()

    results.append(run_case("Sigmoid", forward_sigmoid, [sig_x]))

    # 4) Softmax: 출력마다 다른 upstream gradient로 전체 Jacobian을 검증한다.
    sm_x_data = rng.standard_normal((batch, n_classes))
    sm_x = Tensor(sm_x_data, requires_grad=True)
    softmax = Softmax()
    sm_upstream = rng.standard_normal((batch, n_classes))

    def forward_softmax():
        out = softmax(sm_x)
        return (out * sm_upstream).sum()

    results.append(run_case("Softmax", forward_softmax, [sm_x]))

    # 5) CrossEntropy: logit에서 직접 계산한 손실의 기울기를 검증한다.
    logits_data = rng.standard_normal((batch, n_classes))
    targets = rng.integers(0, n_classes, size=batch)
    logits = Tensor(logits_data, requires_grad=True)

    def forward_ce():
        return cross_entropy_loss(logits, targets)

    results.append(run_case("CrossEntropy", forward_ce, [logits]))

    passed_count = sum(1 for p, _ in results if p)
    max_err = max(e for _, e in results)
    print(f"{passed_count}/{len(results)} 항목 통과, 최대 상대 오차 {max_err:.1e}")

    # ---- 보너스: 새로 추가한 활성화 함수(GELU/SiLU/SwiGLU/Tanh)도 같은 방식으로 검증한다 ----
    bonus_results = []

    tanh_x = Tensor(rng.standard_normal((batch, n_out)), requires_grad=True)
    tanh_upstream = rng.standard_normal((batch, n_out))

    def forward_tanh():
        out = Tanh()(tanh_x)
        return (out * tanh_upstream).sum()

    bonus_results.append(run_case("Tanh(bonus)", forward_tanh, [tanh_x]))

    gelu_x = Tensor(rng.standard_normal((batch, n_out)), requires_grad=True)
    gelu_upstream = rng.standard_normal((batch, n_out))

    def forward_gelu():
        out = GELU()(gelu_x)
        return (out * gelu_upstream).sum()

    bonus_results.append(run_case("GELU(bonus)", forward_gelu, [gelu_x]))

    silu_x = Tensor(rng.standard_normal((batch, n_out)), requires_grad=True)
    silu_upstream = rng.standard_normal((batch, n_out))

    def forward_silu():
        out = SiLU()(silu_x)
        return (out * silu_upstream).sum()

    bonus_results.append(run_case("SiLU(bonus)", forward_silu, [silu_x]))

    swiglu = SwiGLU(n_in, n_out, init="random", seed=args.seed + 2)
    swiglu_x = Tensor(rng.standard_normal((batch, n_in)), requires_grad=True)
    swiglu_upstream = rng.standard_normal((batch, n_out))

    def forward_swiglu():
        out = swiglu(swiglu_x)
        return (out * swiglu_upstream).sum()

    bonus_results.append(run_case(
        "SwiGLU(bonus)", forward_swiglu,
        [swiglu_x, swiglu.gate.W, swiglu.gate.b, swiglu.value.W, swiglu.value.b],
    ))

    bonus_passed = sum(1 for p, _ in bonus_results if p)
    bonus_max_err = max(e for _, e in bonus_results)
    print(f"[보너스] {bonus_passed}/{len(bonus_results)} 항목 통과, 최대 상대 오차 {bonus_max_err:.1e}")

    raise SystemExit(0 if passed_count == len(results) else 1)


if __name__ == "__main__":
    main()
