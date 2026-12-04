# NumPy 자동 미분 엔진 — XOR / 숫자 분류 학습

NumPy와 Python 표준 라이브러리만으로 구현한 Tensor 자동 미분 엔진, 레이어, AdamW 옵티마이저로
XOR과 scikit-learn `load_digits` 숫자 분류를 학습하고, 수치 미분으로 역전파를 검증한 과제 결과물.

## 1. 설치 방법

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 이상, NumPy 2.2.6 / matplotlib 3.10.3 / scikit-learn 1.7.0 기준으로 작성·검증했다.
matplotlib은 `figures/*.png` 저장에만, scikit-learn은 `load_digits()` 데이터를 읽는 데에만 사용한다.

> 참고: Apple Silicon(Accelerate BLAS) 환경에서 정상적인 `matmul` 연산에도 `divide by zero` /
> `overflow` RuntimeWarning이 거짓으로 뜨는 경우가 있어, `tensor.py` 상단에서
> `np.seterr(divide="ignore", over="ignore", invalid="ignore")`로 경고 출력만 껐다. 실제 NaN/inf
> 전파 여부(붕괴 진단)는 `seterr`과 무관하게 값 자체로 그대로 확인할 수 있다.

## 2. 실행 방법

```bash
# 1) 기울기 검증 (5건 모두 Pass, 종료 코드 0)
python3 gradient_check.py --seed 0
python3 gradient_check.py --seed 42          # 시드를 바꿔도 통과하는지 재확인

# 2) XOR 학습 (은닉층 1개, 크기 6, Sigmoid+MSE)
python3 train_xor.py --init he --seed 11
python3 train_xor.py --init zero --seed 11   # 대칭성 붕괴 비교

# 3) 숫자 분류 학습 (은닉층 1개, 크기 64, logit+CrossEntropy)
python3 train_digits.py --init he --run-id he --seed 11
python3 train_digits.py --init zero --run-id zero --seed 11
python3 train_digits.py --init random --run-id random --seed 11

# 4) 학습률 탐색 (training_config.csv 의 sweep/selected 행)
python3 train_digits.py --lr 0.001 --run-id lr0001 --seed 11
python3 train_digits.py --lr 0.003 --run-id lr0003 --seed 11
python3 train_digits.py --lr 0.01  --run-id lr001  --seed 11
python3 train_digits.py --lr 0.03  --run-id lr003  --seed 11   # selected
python3 train_digits.py --lr 0.1   --run-id lr01   --seed 11
python3 train_digits.py --lr 0.3   --run-id lr03   --seed 11
python3 train_digits.py --lr 1.0   --run-id lr1    --seed 11

# 5) 붕괴 재현과 조치 (collapse / fix 행)
python3 train_digits.py --lr 0.3 --warmup 0 --schedule constant --clip 0 --run-id collapse --seed 11
python3 train_digits.py --lr 0.3 --warmup 0 --schedule cosine   --clip 0 --run-id fixcosine --seed 11

# 6) 그래프 생성 (logs/*.csv 로부터 figures/init_compare.png, figures/lr_collapse.png 생성)
python3 make_figures.py
```

모든 스크립트는 `--seed`로 결과가 재현된다(같은 시드·같은 옵션이면 동일한 숫자가 나온다).
실제 실행 로그(터미널 출력 원문)는 `verification_report.md`, `experiment_report.md`에 코드
블록으로 붙여 넣었다.

## 3. 명령행 옵션 ↔ `training_config.csv` 열 매핑

`train_digits.py` 옵션과 설정표 열은 다음과 같이 대응한다. 다른 옵션으로 이름을 바꾸더라도 이
표만 맞추면 설정표의 한 행을 그대로 재현할 수 있다.

| `training_config.csv` 열 | CLI 옵션 | 비고 |
|---|---|---|
| `run_id` | `--run-id` | `logs/<run_id>.csv` 파일명과 동일 |
| `optimizer` | `--optimizer` | `adamw` / `adam`(보너스) / `lion`(보너스) |
| `init` | `--init` | `zero` / `random` / `he` / `xavier` |
| `peak_lr` | `--lr` | 스케줄의 최고 학습률 |
| `warmup_steps` | `--warmup` | 0이면 warmup 없음(step 0부터 peak_lr) |
| `schedule` | `--schedule` | `constant` / `cosine` |
| `weight_decay` | `--weight-decay` | AdamW 디커플링 가중치 감쇠 계수 |
| `clip_norm` | `--clip` | 0이면 클리핑 비활성화 |
| `batch_size` | `--batch-size` | 미니배치 크기 |
| `epoch` | `--epochs` | 총 epoch 수 |
| `seed` | `--seed` | 초기화·데이터 분할·셔플 시드 |
| `val_loss`, `val_accuracy` | (출력) | 각각 "final val loss", "final val accuracy" 줄 |
| `role` | — | `sweep`/`selected`/`collapse`/`fix`/`bonus`, 설정표 작성 시 직접 기록 |

## 4. 모듈 구조

```
tensor.py      Tensor 클래스: 사칙연산·행렬곱·sum/mean·exp/log 등 연산자 오버로딩과
               브로드캐스팅 기울기 축소(unbroadcast)를 담당. 그래프 구성(_prev, _backward)만 하고
               실제 역전파 실행은 autograd.py에 위임한다.
autograd.py    계산 그래프를 위상 정렬(topological sort)한 뒤 역순으로 각 노드의 _backward()를
               호출하는 자동 미분 엔진.
layer.py       Linear, ReLU, Sigmoid, Softmax, Dropout(보너스) 레이어와 MSE/CrossEntropy 손실.
               CrossEntropy는 Softmax 레이어를 거치지 않고 logit에서 직접 log-sum-exp로 계산해
               지수 overflow를 피한다. 가중치 초기화(zero/random/he/xavier)도 여기서 구현한다.
optimizer.py   AdamW(가중치 감쇠를 θ ← θ - lr*λ*θ 로 직접 적용), 보너스 Adam(감쇠를 기울기에
               더함)·Lion, 전역 L2 노름 기준 clip_grad_norm, warmup+cosine 학습률 스케줄
               (lr_at_step).
gradient_check.py  수치 미분(중앙 차분)으로 5개 항목(Linear/ReLU/Sigmoid/Softmax/CrossEntropy)의
               역전파를 검증하는 실행 스크립트.
train_xor.py   XOR(입력 4개, 코드에 직접 작성) 학습 스크립트. Linear-ReLU-Linear-Sigmoid, MSE,
               4개 샘플 전체를 한 스텝(=한 epoch)으로 학습한다.
train_digits.py  scikit-learn load_digits(1797장) 숫자 분류 학습 스크립트. 은닉층 1개(기본 64),
               logit+CrossEntropy, 미니배치 분할·셔플을 DataLoader 없이 직접 구현했다
               (iterate_minibatches). 매 스텝(미니배치 갱신 1회)마다 학습률·loss·클리핑 전
               기울기 L2 노름을 logs/<run_id>.csv 에 기록한다.
make_figures.py  logs/*.csv 로부터 figures/init_compare.png, figures/lr_collapse.png 를 생성하는
               보조 스크립트(제출 산출물 목록에는 없으나, 그래프 재현을 위해 포함).
```

### Tensor / 자동 미분 사용 예시

```python
import numpy as np
from tensor import Tensor

x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
w = Tensor(np.array([[0.5], [0.5]]), requires_grad=True)
b = Tensor(np.array([0.1]), requires_grad=True)

out = x @ w + b        # (2,1) = (2,2)@(2,1) + 브로드캐스팅
loss = (out * out).sum()
loss.backward()        # autograd.run_backward 가 위상 정렬 후 역순으로 _backward 호출

print(x.grad, w.grad, b.grad)
```

## 5. 데이터 처리와 정규화 (숫자 분류)

- 입력: `sklearn.datasets.load_digits()`의 8×8 픽셀(0~16 정수)을 **16.0으로 나눠 0~1 범위로
  정규화**한다(`train_digits.py`의 `X_all = digits.data / 16.0`).
- 분할: `numpy.random.default_rng(seed).permutation(n)` 으로 전체 인덱스를 섞은 뒤 앞 20%를
  검증 세트, 나머지 80%를 학습 세트로 사용한다(`train_val_split`, 클래스별 층화는 하지 않음 —
  `load_digits`는 클래스 분포가 비교적 균등해 단순 무작위 분할로도 각 실행에서 클래스 쏠림이
  크지 않음을 확인했다).
- 미니배치: 매 epoch마다 학습 세트 인덱스를 다시 섞어(`iterate_minibatches`) `batch_size`(기본
  32) 단위로 순서대로 잘라 사용한다. 마지막 배치가 `batch_size`보다 작아도 그대로 사용한다.
- 가중치 감쇠 적용 대상: AdamW의 `weight_decay`는 **가중치 `W`와 편향 `b`를 포함한 모든
  파라미터**에 동일하게 적용한다(`optimizer.py`의 `AdamW.step`이 `self.params` 전체에 대해
  `p.data -= lr*weight_decay*p.data`를 수행).

## 6. 보너스 과제 관련

`layer.py`에 Dropout(Inverted Dropout), `optimizer.py`에 Adam(가중치 감쇠를 기울기에 더하는 방식)과
Lion, `layer.py`의 `init_weight`에 Xavier 초기화까지 구현은 해 두었지만, 보너스 과제가 요구하는
비교 실험(Adam vs AdamW 과적합 비교, GELU/SiLU/SwiGLU 추가, Xavier 비교 실험, Lion 수렴 속도 비교,
warmup/가중치 감쇠 민감도 비교)은 시간 관계상 수행하지 못했다. 필수 요구사항(요구사항 1~8)만
실행·기록했다.
