# 실험 기록 (experiment_report.md)

공통 환경: `requirements.txt` 기준 NumPy 2.2.6 / matplotlib 3.10.3 / scikit-learn 1.7.0, Python 3.12.
숫자 분류 데이터는 `load_digits()`(8×8, 1797장)를 0~1로 정규화(`/16.0`)해 사용했고, 검증 세트는
`--seed`로 고정한 `numpy.random.default_rng`의 `permutation`으로 20%를 떼어낸 고정 분할이다
(`train_digits.py`의 `train_val_split`). 같은 검증 세트를 여러 설정에서 반복 사용했기 때문에, 아래
학습률 탐색에서 "검증 정확도가 가장 높은 설정"은 이 고정 분할에 다소 최적화되어 있을 수 있다는
한계가 있다(요구사항 7의 권고 사항).

## 1. 가중치 초기화 비교 (Zero / Random / He)

같은 모델 구조(은닉층 1개, XOR은 6, 숫자 분류는 64), 같은 시드(11), 같은 옵티마이저(AdamW,
`--lr 0.01 --warmup 90 --schedule cosine --weight-decay 0.01 --clip 1.0`, 요구사항 6의 기본 설정)에서
초기화 방식만 바꿔 실행했다.

### XOR (`train_xor.py`, 1000 epoch 전체 배치)

```
$ python3 train_xor.py --init he --seed 11
epoch 0 loss 0.3009
epoch 250 loss 0.0003
epoch 500 loss 0.0001
epoch 750 loss 0.0000
epoch 999 loss 0.0000
final loss: 0.0000

$ python3 train_xor.py --init zero --seed 11
epoch 0 loss 0.2500
epoch 250 loss 0.2500
epoch 500 loss 0.2500
epoch 750 loss 0.2500
epoch 999 loss 0.2500
final loss: 0.2500
```

### 숫자 분류 (`train_digits.py`, 20 epoch)

| 초기화 | epoch 1 loss | final val loss | final val accuracy |
|---|---|---|---|
| Zero   | 2.3030 | 2.3079 | 0.067 |
| Random | 27.2065 | 0.3471 | 0.942 |
| He     | 1.9423 | 0.1039 | 0.972 |

전체 로그는 `logs/zero.csv`, `logs/random.csv`, `logs/he.csv`, 에폭별 Loss 곡선은
`figures/init_compare.png` 참고. He 초기화는 XOR 최종 loss 0.0000 (< 0.1 기준 충족), 숫자 분류
최종 검증 정확도 0.972 (>= 0.90 기준 충족)로 요구사항 6을 만족한다. Zero 초기화는 두 작업 모두
학습이 거의 진행되지 않는다(요구사항 6의 성공 기준이 아니라 분석 대상).

### 원인 분석: 대칭성과 기울기 전파

Zero 초기화에서는 `fc1.W`, `fc2.W`가 모두 0으로 시작한다. 은닉층 출력 `h = ReLU(x @ fc1.W + fc1.b)`도
항상 0이 되고, `logits = h @ fc2.W + fc2.b`에서 `fc2.W`가 0이므로 역전파 시 `dL/dh = dL/dlogits @ fc2.W.T`도
항상 0이다. 즉 `fc1.W`와 `fc2.W`는 **정확히 0인 기울기**만 받아 영원히 갱신되지 않고, 오직 손실에
직접 연결된 `fc2.b`(출력 편향)만 기울기를 받아 클래스 사전 확률 쪽으로 서서히 움직인다. 실제로 첫
미니배치에서 확인한 기울기는 다음과 같다(은닉층 64개 유닛 전부 동일하게 0).

```
fc1.W grad 전체가 0 (모든 유닛 동일 = 완전 대칭)
fc2.W grad 전체가 0
fc2.b grad (예시): [ 0.0688  0.0375  0.0062 -0.0562  0.0688  0.0375  0.0062  0.0062 -0.025  -0.15 ]
```

숫자 분류에서 Zero 초기화의 20 epoch 최종 손실이 2.3079(≈ln 10 = 2.3026, 10개 클래스에 대한
무작위 추측 손실)에 가깝게만 느리게 움직이는 이유가 이것으로 설명된다. 대칭이 깨지지 않으면
가중치는 전혀 분화되지 않고, 오직 출력 편향으로 표현 가능한 "클래스 사전 확률" 수준까지만
학습이 진행된다.

Random 초기화(표준정규분포, 분산 보정 없음)는 대칭은 깨지지만 은닉층 입력 분산이 He보다 커서
(`n_in=64`일 때 He는 표준편차를 `sqrt(2/64)≈0.177`로 줄이는 반면 Random은 표준편차 1을 그대로
사용) 1 epoch 손실이 27.2로 He(1.94)보다 훨씬 큰 값에서 출발한다. 기울기 노름이 초반에 크게
흔들리며(로그 `logs/random.csv` 앞부분 참고) 수렴이 늦게 시작되지만, AdamW의 적응적 스케일링
덕분에 결국 0.942까지 도달한다. He 초기화는 ReLU 비선형성을 고려해 분산을 `2/n_in`으로 맞춰
초반부터 안정적인 기울기 크기로 가장 빠르고 가장 높은 정확도(0.972)에 도달한다.

## 2. 학습률 탐색과 설정표

모델 구조, 시드(11), He 초기화, AdamW를 고정하고 `peak_lr`만 7개 값(0.001~1.0, 1000배 범위, 로그
간격)으로 바꿔 비교했다. 전체 표는 `training_config.csv` 참고.

| run_id | peak_lr | final val loss | final val accuracy | role |
|---|---|---|---|---|
| lr0001 | 0.001 | 0.2462 | 0.950 | sweep |
| lr0003 | 0.003 | 0.1334 | 0.964 | sweep |
| lr001  | 0.01  | 0.1039 | 0.972 | sweep |
| lr003  | 0.03  | 0.0984 | 0.975 | **selected** |
| lr01   | 0.1   | 0.1267 | 0.975 | sweep |
| lr03   | 0.3   | 0.3961 | 0.825 | sweep |
| lr1    | 1.0   | 2.3093 | 0.067 | sweep |

**선택 이유**: 검증 정확도 0.90 이상 기준을 만족하는 설정 중 `lr003`(peak_lr=0.03)과 `lr01`
(peak_lr=0.1)이 공동 최고(0.975)다. `lr01`은 한 단계 위인 `lr03`(0.3)에서 이미 정확도가 0.825로
크게 떨어지기 시작하는 지점에 가깝고, 최종 검증 손실도 `lr003`(0.0984)보다 `lr01`(0.1267)이 더
크다(학습 후반 과적합/진동 신호). 반대로 `lr003`은 한 단계 아래 `lr001`(0.01, 정확도 0.972)과
비교해도 성능이 더 좋으면서, 불안정 경계(`lr03`)와 여유가 더 크다. 따라서 정확도·손실·안정성
여유를 모두 고려해 `lr003`(peak_lr=0.03)을 최종 설정으로 선택했다.

## 3. 높은 학습률 붕괴의 재현과 진단

**붕괴 학습률 결정**: 보호 설정(warmup=90, cosine, clip=1.0)을 모두 켠 `lr03` 실행(peak_lr=0.3)의
검증 정확도는 0.825(>= 0.75, 학습된 것으로 판단)이다. 같은 peak_lr=0.3에서 보호 설정을 모두 끈
실행(`--warmup 0 --schedule constant --clip 0`)의 검증 정확도는 0.415(< 0.70)로 무너진다. 두 조건을
모두 만족하므로 **peak_lr = 0.3**을 붕괴 학습률로 기록했다(설정표 `collapse` 행).

```
$ python3 train_digits.py --init he --optimizer adamw --lr 0.3 --warmup 0 --schedule constant --clip 0 \
    --weight-decay 0.01 --batch-size 32 --epochs 20 --seed 11 --run-id collapse
epoch 1 loss 2.6181 val accuracy 0.460
...
epoch 20 loss 1.2904 val accuracy 0.415
final val loss: 1.3730
final val accuracy: 0.415
```

붕괴는 NaN/inf가 아니라 **Loss가 높은 수준(1.0~1.5대)에서 진동하며 내려가지 못하는 형태**로
나타난다(`logs/collapse.csv`). 단계별 기록 앞부분:

```
step,lr,loss,grad_norm,clipped
0,0.3000,2.4584,1.3690,0
1,0.3000,18.7092,13.4693,0
2,0.3000,17.2781,13.7931,0
3,0.3000,5.8414,5.5107,0
```

기울기 노름이 처음 급증한 단계는 **step 1**이다(0.3000의 학습률로 step 0 갱신을 한 직후,
grad_norm이 1.37 → 13.47로 급등하고 loss는 2.46 → 18.71로 치솟는다). warmup이 없어 step 0부터
이미 최고 학습률 0.3이 적용되었고, 클리핑도 꺼져 있어 첫 갱신이 파라미터를 손실 표면의 훨씬 가파른
영역으로 밀어낸 것이 급증의 직접적 원인으로 보인다. 이후 20 epoch(900 step) 내내 grad_norm이
0.1~3대에서 계속 크게 흔들리며 loss가 1.0~1.5 부근에서 벗어나지 못한다(`figures/lr_collapse.png`
위 패널).

**조치(fix)**: 세 가지 보호 설정 중 **cosine 감쇠**만 다시 켜고(warmup=0, clip=0은 그대로 끈 채)
동일한 peak_lr=0.3으로 재실행했다.

```
$ python3 train_digits.py --init he --optimizer adamw --lr 0.3 --warmup 0 --schedule cosine --clip 0 \
    --weight-decay 0.01 --batch-size 32 --epochs 20 --seed 11 --run-id fixcosine
epoch 1 loss 2.6178 val accuracy 0.460
...
epoch 20 loss 0.4044 val accuracy 0.816
final val loss: 0.5679
final val accuracy: 0.816
```

조치 결과 최종 검증 정확도가 0.415 → 0.816으로, 손실은 1.3730 → 0.5679로 크게 개선됐다(보호
설정을 모두 켠 기준치 0.825에는 못 미치지만 "학습된 것으로 보는" 0.75 기준은 넘는다). 분석:
warmup이 없어 step 0~1의 급등(위와 동일한 패턴)은 fixcosine 로그(`logs/fixcosine.csv`)에도 그대로
나타나지만, cosine 스케줄이 이후 학습률을 점차 낮추면서 큰 갱신이 반복적으로 재발하는 것을
막아 손실이 낮은 수준으로 수렴한다. 반면 collapse 실행은 학습률이 0.3으로 고정돼 있어 매 스텝
비슷한 크기의 큰 갱신이 계속 발생하고, 손실이 한 번도 안정적으로 내려가지 못한다
(`figures/lr_collapse.png` 아래 패널에서 collapse의 grad norm이 전 구간에서 fix보다 높고 변동폭도
크다). 즉 이 경우 "조치의 효과"는 **첫 스텝의 급등 자체를 막는 것(warmup의 역할)이 아니라, 급등
이후 학습률을 낮춰 재발을 억제하는 것(cosine 감쇠의 역할)**이었다.

## 4. 보너스 과제

모든 보너스 실행은 `train_digits.py`에 `--activation`(relu/sigmoid/tanh/gelu/silu/swiglu)과
`--dropout` 옵션을 추가해 재사용했다(기본값은 `relu`/`0.0`이라 기존 필수 실행 결과는 그대로
재현된다 — `--init he --lr 0.03`으로 리팩터 전후 로그를 바이트 단위로 비교해 확인했다). 새로
추가한 연산(Tanh/GELU/SiLU/SwiGLU)은 `gradient_check.py`에 보너스 섹션으로 추가해 수치 미분과
비교했다(4/4 통과, 최대 상대 오차 2.0e-10, `python3 gradient_check.py --seed 0` 출력 참고).

### 4.1 Dropout — Adam(감쇠를 기울기에 더함) vs AdamW(디커플링) 과적합 억제 비교

은닉층을 64 → 256으로 키우고 40 epoch(요구사항 6의 기본 설정보다 과적합이 쉬운 조건)로 늘려
Dropout 유무 × 옵티마이저를 비교했다(`--hidden-size 256 --epochs 40 --lr 0.03 --warmup 90
--schedule cosine --clip 1.0`, 시드 11).

| optimizer | weight_decay | dropout | final train acc | final val acc | final val loss |
|---|---|---|---|---|---|
| adamw | 0.01 | 0.0 | 1.000 | 0.981 | 0.1058 |
| adam  | 0.01 | 0.0 | 0.979 | 0.961 | 0.2388 |
| adamw | 0.1  | 0.0 | 1.000 | 0.981 | 0.0752 |
| adamw | 0.1  | 0.4 | 1.000 | 0.978 | 0.0731 |
| adam  | 0.1  | 0.0 | 0.822 | 0.766 | 1.3401 |
| adam  | 0.1  | 0.4 | 0.811 | 0.769 | 1.4087 |

(로그: `logs/drop_adamw_wd001.csv`, `logs/drop_adam_wd001.csv`, `logs/drop_adamw_0.0.csv`,
`logs/drop_adamw_0.4.csv`, `logs/drop_adam_0.0.csv`, `logs/drop_adam_0.4.csv`)

`weight_decay=0.01`(기본값)에서는 Adam이 AdamW보다 약간 못 미치는 정도다(검증 정확도 0.961 vs
0.981, 학습 정확도도 0.979로 AdamW의 1.000에 못 미친다 — 감쇠가 기울기에 섞여 모멘트 추정치를
왜곡해 수렴이 살짝 덜 된 상태). `weight_decay=0.1`로 감쇠를 10배 키우면 차이가 **질적으로**
달라진다: AdamW는 여전히 학습 정확도 1.000·검증 정확도 0.981로 잘 수렴하지만, Adam은 학습
정확도조차 0.822에 머물러 **수렴 자체가 깨진다**(검증 손실도 1.34까지 치솟는다). 감쇠를 기울기에
더하면 그 값이 1·2차 모멘트 추정치(특히 2차 모멘트)에 들어가 유효 학습률을 왜곡하는데,
AdamW는 감쇠를 모멘트와 분리해 파라미터에 직접(`θ -= lr·λ·θ`) 적용하므로 이 왜곡이 없다. 즉
**"같은 감쇠값이라도 적용 위치에 따라 결과가 달라지는 정도"는 감쇠값이 커질수록 더 크게 드러난다.**

Dropout(0.4) 자체의 효과는 이 데이터셋(`load_digits`, 1797장, 은닉 256개)에서는 뚜렷하지 않았다
(AdamW 기준 학습/검증 정확도가 dropout 유무에 따라 0.981→0.978로 오차 범위 안에서만 달라짐).
은닉층 256개로도 이미 1797장을 거의 완벽히 분류할 수 있는 쉬운 과제라 과적합 격차(학습 100% vs
검증 97~98%) 자체가 크지 않아, Dropout이 줄여줄 여지가 적었던 것으로 보인다. 즉 이 비교에서는
Dropout의 효과보다 **Adam/AdamW의 감쇠 적용 위치 차이가 훨씬 지배적인 변수**였다.

### 4.2 활성화 함수 비교 (GELU / SiLU / SwiGLU vs ReLU)

He 초기화, `--lr 0.03 --warmup 90 --schedule cosine --weight-decay 0.01 --clip 1.0`(선택된
설정)을 고정하고 은닉층 활성화만 바꿨다(`logs/lr003.csv`=ReLU, `logs/act_gelu.csv`,
`logs/act_silu.csv`, `logs/act_swiglu.csv`).

| activation | final val loss | final val accuracy |
|---|---|---|
| ReLU (기준)  | 0.0984 | 0.975 |
| GELU         | 0.0978 | 0.975 |
| SiLU         | 0.1000 | 0.981 |
| SwiGLU       | 0.1159 | 0.978 |

네 활성화 모두 비슷한 수준(0.975~0.981)에 도달했다. SiLU가 가장 높은 검증 정확도(0.981)를
보였고, SwiGLU는 게이트 구조 때문에 파라미터(선형 변환 2개)가 늘어난 만큼 학습 손실은 가장
낮았지만(0.0003) 검증 손실은 오히려 ReLU/GELU보다 높아(0.1159) 약간의 과적합 신호를 보였다.
GELU/SiLU는 ReLU와 달리 음수 입력에서도 매끄럽게 음의 기울기를 전달하는데, AdamW + 적당한 깊이의
얕은 네트워크에서는 이 차이가 최종 성능에 큰 영향을 주지 않음을 확인했다(활성화 함수보다 학습률·
초기화가 더 지배적인 변수였다는 뜻).

### 4.3 Xavier 초기화 비교 (요구사항 6 비교에 네 번째 방식으로 추가)

같은 "선택된" 설정(He 비교와 동일 조건)에서 초기화(He/Xavier) × 활성화(ReLU/Sigmoid/Tanh)를
모두 바꿔가며 비교했다(`logs/xavier_he_*.csv`, `logs/xavier_xavier_*.csv`).

| init | activation | epoch 1 loss | final val accuracy |
|---|---|---|---|
| He     | ReLU    | 1.4363 | 0.975 |
| He     | Sigmoid | 1.9205 | 0.969 |
| He     | Tanh    | 1.3263 | 0.975 |
| Xavier | ReLU    | 1.4294 | 0.975 |
| Xavier | Sigmoid | 1.9534 | 0.972 |
| Xavier | Tanh    | 1.3129 | 0.975 |

같은 활성화 안에서 He와 Xavier의 최종 검증 정확도 차이는 0.003 이하로 사실상 없었다. 이는
"ReLU엔 He, Sigmoid/Tanh엔 Xavier가 유리하다"는 일반적 통념과 달리 보이는데, 원인은 AdamW의
파라미터별 적응적 스케일링(2차 모멘트로 나누는 정규화)이 초기화 스케일 차이를 몇 스텝 만에
흡수하기 때문으로 보인다(SGD처럼 고정 학습률로 원시 기울기를 그대로 쓰는 옵티마이저였다면 초기화
스케일이 훨씬 오래 영향을 미쳤을 것이다). 오히려 초기화보다 **활성화 함수 자체**가 1 epoch째
손실에 더 뚜렷한 영향을 줬다: Sigmoid는 He/Xavier 어느 쪽이든 epoch 1 loss가 1.9대로 ReLU/Tanh(약
1.3~1.4)보다 훨씬 높다. 이는 초기화 스케일 문제가 아니라, 출력이 [0,1]로 포화되는 Sigmoid 특유의
구조 때문에 교차 엔트로피 손실의 초기 스케일 자체가 ReLU/Tanh([−∞,∞] 또는 대칭)보다 크게
나오는 현상이다. 즉 이 엔진·이 네트워크 규모·이 옵티마이저 조합에서는 "활성화 함수에 따라 최종
성능에 유리한 초기화가 갈린다"는 효과보다, "활성화 함수 자체가 초기 손실 스케일과 수렴 모양을
바꾼다"는 효과가 더 컸다 — 둘 다 같은 자동 미분 엔진의 곡선(위 표)으로 확인할 수 있었다.

### 4.4 Lion 옵티마이저 vs AdamW 수렴 속도 비교

Lion은 부호(sign) 기반 갱신이라 적정 학습률 스케일이 AdamW와 다르다. `--lr`을 0.001/0.003/
0.01/0.03으로 바꿔 먼저 탐색했다(`logs/lion_0.001.csv` 등). `lr=0.003`이 검증 정확도 0.964로
가장 균형 잡힌 지점이었고(0.01 이상은 검증 손실이 0.3~3.3까지 치솟아 정확도는 유지돼도 확신도가
무너진다), 이를 AdamW "selected" 설정(`lr003`, peak_lr=0.03)과 같은 조건(He 초기화, warmup 90,
cosine, weight_decay 0.01, clip 1.0, seed 11)에서 epoch별로 비교했다.

| epoch | AdamW(lr003) val acc | Lion(lr=0.003) val acc |
|---|---|---|
| 2  | 0.930 | 0.880 |
| 5  | 0.933 | 0.950 |
| 7  | 0.983 | 0.955 |
| 10 | 0.978 | 0.961 |
| 15 | 0.975 | 0.964 |
| 20 | 0.975 | 0.964 |

| | final val loss | final val accuracy |
|---|---|---|
| AdamW(lr003, 기준) | 0.0984 | 0.975 |
| Lion(lr=0.003)     | 0.2967 | 0.964 |

AdamW는 7 epoch 만에 0.983에 도달하고 이후 그 수준을 안정적으로 유지하지만, Lion은 20 epoch
내내 서서히 좋아지기만 할 뿐 AdamW의 최고 수준을 끝내 따라잡지 못했다(최종 0.964 < 0.975).
더 두드러진 차이는 검증 손실이다: 최종 정확도는 0.964로 나쁘지 않은데도 검증 손실은 0.30으로
AdamW(0.098)의 3배다. 이는 Lion의 부호 기반 갱신이 "맞았는지/틀렸는지"만 보고 크기 정보를
버리기 때문에, 정답 클래스를 맞히긴 해도 확률 분포가 AdamW만큼 잘 보정(calibrated)되지
않는다는 뜻으로 해석된다. 즉 같은 조건에서 **AdamW가 수렴 속도와 보정 모두에서 Lion보다
우세**했다.

### 4.5 warmup 단계 수 · 가중치 감쇠 민감도 비교 (설정표 bonus 행)

"선택된" 설정(peak_lr=0.03, He, AdamW, clip=1.0, seed=11)에서 `warmup_steps`와 `weight_decay`만
각각 2개 값으로 더 바꿔 실행하고 `training_config.csv`에 `bonus` 행으로 추가했다.

| run_id | 바뀐 값 | val_loss | val_accuracy |
|---|---|---|---|
| lr003 (selected 기준) | warmup=90, wd=0.01 | 0.0984 | 0.975 |
| bonus_warmup0   | warmup=0   | 0.1001 | 0.972 |
| bonus_warmup200 | warmup=200 | 0.1021 | 0.975 |
| bonus_wd0.0     | wd=0.0     | 0.1133 | 0.978 |
| bonus_wd0.1     | wd=0.1     | 0.0909 | 0.972 |

네 가지 변형 모두 검증 정확도가 0.972~0.978 사이에서만 움직였다(selected의 0.975와 차이
0.003~0.006). 즉 peak_lr(요구사항 7에서 1000배 범위로 바꿨을 때 정확도가 0.067~0.975까지
요동쳤던 것과 비교하면) **학습률을 일단 좋은 값으로 정하고 나면, warmup 길이나 가중치 감쇠
값은 이 과제 규모에서 결과를 몇 천분의 일 수준으로만 바꾸는 미세 조정 변수**라는 것을 숫자로
확인할 수 있었다.
