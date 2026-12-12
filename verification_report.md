# 검증 리포트 (verification_report.md)

## 1. 수치 미분 기반 기울기 검증 (`gradient_check.py`)

검증 대상: `Linear`(입력·가중치·편향 기울기 포함), `ReLU`, `Sigmoid`, `Softmax`(출력마다 다른
upstream gradient), `CrossEntropy`(logit에서 직접 계산). 모든 항목을 수치 미분(중앙 차분,
`eps=1e-6`)과 비교해 텐서 전체 노름 기준 상대 오차 `‖analytic - numeric‖ / max(‖analytic‖, ‖numeric‖, 1e-12)`
를 계산하고 허용 기준 `1e-5` 이하인지 확인한다. 수치 미분은 검증에만 사용하고 학습에는 사용하지 않는다.

`Linear`은 입력 `x`, 가중치 `W`, 편향 `b`의 기울기를 모두 포함해 하나의 상대 오차로 묶어 비교했다.
`ReLU`는 차분 구간이 0을 포함하지 않도록 `|x| >= 0.2`인 입력으로 검증했고, `x = 0`에서의 역전파 값은
별도로 확인했다(아래 참고). `Softmax`는 출력 성분마다 다른 무작위 upstream gradient를 곱한 뒤 합산한
스칼라를 손실로 사용해, 대각 성분뿐 아니라 전체 Jacobian이 맞는지 확인했다.

### 실행 1 (seed=0)

```
$ python3 gradient_check.py --seed 0
[Pass] Linear 상대 오차 1.9e-10 (허용 1e-5)
[Pass] ReLU 상대 오차 8.7e-11 (허용 1e-5)
[Info] ReLU x=0 역전파 값: 0.0 (정의: x>0일 때만 1, x<=0일 때 0)
[Pass] Sigmoid 상대 오차 5.5e-10 (허용 1e-5)
[Pass] Softmax 상대 오차 4.0e-10 (허용 1e-5)
[Pass] CrossEntropy 상대 오차 5.1e-10 (허용 1e-5)
5/5 항목 통과, 최대 상대 오차 5.5e-10
```

### 실행 2 (seed=42, 입력과 시드를 바꾼 재실행)

```
$ python3 gradient_check.py --seed 42
[Pass] Linear 상대 오차 2.2e-10 (허용 1e-5)
[Pass] ReLU 상대 오차 1.4e-10 (허용 1e-5)
[Info] ReLU x=0 역전파 값: 0.0 (정의: x>0일 때만 1, x<=0일 때 0)
[Pass] Sigmoid 상대 오차 2.2e-10 (허용 1e-5)
[Pass] Softmax 상대 오차 2.6e-10 (허용 1e-5)
[Pass] CrossEntropy 상대 오차 5.5e-10 (허용 1e-5)
5/5 항목 통과, 최대 상대 오차 5.5e-10
```

두 시드 모두 5건 전부 통과했고(종료 코드 0), 최대 상대 오차는 `1e-5` 허용 기준보다 4~5자리 더 작다.

### ReLU의 x = 0 규칙

`layer.py`의 `ReLU`는 `grad_in = grad_out * (x.data > 0.0)` 로 구현되어 있어, `x = 0`에서의 역전파
값은 **0**으로 정의했다(>, >= 중 `>`를 선택). 위 실행 로그의 `[Info]` 줄에서 `x=0` 입력에 대해
실제로 `0.0`이 출력됨을 확인했다. 수치 미분 구간(0을 포함하지 않는 `|x| >= 0.2` 입력)과는 별개로
확인한 항목이라 5건의 통과/오차 집계에는 포함하지 않았다.

## 2. AdamW 한 단계 갱신 손 계산 검증

하이퍼파라미터: `β1=0.9`, `β2=0.999`, `ε=1e-8`, `lr=0.1`, `weight_decay(λ)=0.01`, 오차 기준 소수점
4자리. 파라미터 `θ=1.0`, 첫 스텝(`t=1`)에서 기울기 `g=0.5`를 받았다고 하자.

**손 계산**

- 1차 모멘트: `m1 = β1*0 + (1-β1)*g = 0.1 * 0.5 = 0.05`
- 2차 모멘트: `v1 = β2*0 + (1-β2)*g^2 = 0.001 * 0.25 = 0.00025`
- bias correction: `m_hat = m1 / (1 - β1^1) = 0.05 / 0.1 = 0.5`
- bias correction: `v_hat = v1 / (1 - β2^1) = 0.00025 / 0.001 = 0.25`
- Adam 갱신: `θ' = θ - lr * m_hat / (sqrt(v_hat) + ε) = 1.0 - 0.1 * 0.5 / (0.5 + 1e-8) ≈ 1.0 - 0.1 = 0.9`
- 가중치 감쇠(디커플링, 기울기·모멘트에 섞지 않음): `θ'' = θ' - lr * λ * θ' = 0.9 - 0.1*0.01*0.9 = 0.9 - 0.0009 = 0.8991`

**코드 출력**

```
$ python3 -c "
import numpy as np
from tensor import Tensor
from optimizer import AdamW

p = Tensor(np.array([1.0]), requires_grad=True)
p.grad = np.array([0.5])
opt = AdamW([p], lr=0.1, weight_decay=0.01)
opt.step()
print(p.data)
"
[0.8991]
```

손 계산 값 `0.8991`과 코드 출력 `0.8991`이 소수점 4자리까지 정확히 일치한다. 가중치 감쇠는 기울기나
모멘트 추정치에 더하지 않고, 모멘트 기반 갱신 이후 `θ ← θ - lr*λ*θ`로 파라미터에 직접 적용했다
(`optimizer.py`의 `AdamW.step`).

## 3. 보너스: 추가 연산(Tanh/GELU/SiLU/SwiGLU) 기울기 검증

보너스 과제(활성화 함수 추가, `experiment_report.md` 4.2/4.3절)를 위해 `layer.py`에 추가한 연산도
같은 방식(수치 미분, 중앙 차분, 허용 오차 `1e-5`)으로 검증했다. `SwiGLU`는 게이트용 Linear와
값용 Linear의 가중치·편향까지 모두 포함해 하나의 상대 오차로 묶어 비교했다.

```
[Pass] Tanh(bonus) 상대 오차 5.7e-11 (허용 1e-5)
[Pass] GELU(bonus) 상대 오차 2.0e-10 (허용 1e-5)
[Pass] SiLU(bonus) 상대 오차 1.3e-10 (허용 1e-5)
[Pass] SwiGLU(bonus) 상대 오차 1.5e-10 (허용 1e-5)
[보너스] 4/4 항목 통과, 최대 상대 오차 2.0e-10
```

필수 5건의 통과/종료 코드 판정과는 분리해 별도로 출력했다(`gradient_check.py`의 종료 코드는
여전히 필수 5건만으로 결정된다).
