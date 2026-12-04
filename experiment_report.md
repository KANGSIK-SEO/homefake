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
