# 04. 논문 대 공식 코드, 그리고 주장 검증

공식 코드 `facebookresearch/co-tracker` 기본 브랜치 `main`의 커밋 `82e02e8`(2025-01-21 "release kubric dataset used for cotracker3 training")을 `repo/`에 얕게 clone해 **정적으로만** 읽었습니다(약 67 MB). 실행, 설치, 체크포인트·데이터셋 다운로드는 하지 않았습니다. 읽은 파일은 `train_on_real_data.py`, `train_on_kubric.py`, `launch_training_scaling_*.sh`, `cotracker/models/core/cotracker/{cotracker3_online,cotracker3_offline,cotracker,blocks,losses}.py`, `model_utils.py`, `evaluation_predictor.py`, `evaluation/evaluate.py`, `datasets/real_dataset.py`, `hubconf.py`, `README.md`입니다.

## 1. 일치한 것(K)

| # | 항목 | 논문 | 코드 |
|---|---|---|---|
| K1 | 구조 | 4단계 피라미드, 4D 상관, 트랜스포머 | `corr_levels=4`, `corr_radius=3`, `hidden_size=384`, 시간 3 + 그룹 3, 가상 토큰 64 |
| K2 | 입력 토큰 | 변위 푸리에, 신뢰도, 가시성, 상관 | `input_dim = 1110 = 1 + 1 + 4x256 + 84` |
| K3 | 손실 | 감마 0.8, Huber 6 | `gamma=0.8`, `huber_loss(delta=6.0)` |
| K4 | 신뢰도 정답 | 12 픽셀 | `sequence_prob_loss(expected_dist_thresh=12.0)` |
| K5 | 의사 라벨 학습 | 교사를 배치마다 임의로 하나, SIFT 384점, 동결 head | `random.choice(teacher_models)`, `get_sift_sampled_pts`, `vis_conf_head` `requires_grad=False` |
| K6 | 학습률 | 5e-5, 코사인, 워밍업 없음 | `OneCycleLR(pct_start=0.0, anneal_strategy="cos")`, `--lr 5e-5` |
| K7 | 반복·배치 | 15,000 반복, 영상 15k, 32회 반복 | 15,000 단계 × (GPU 32 × 배치 1) = 48만 = 15k × 32 |
| K8 | 평가 가시성 | 가시성 × 신뢰도 | `vis_e = vis_e * conf_e`(`evaluation_predictor.py`) |
| K9 | 평가 지원 점 | 전역 5x5 + 국소 8x8 | `grid_size=5`, `local_grid_size=8` |
| K10 | 구조 크기 | 25M | 코드에서 세면 25.39M, 체크포인트 크기와 0.08% 안(`03` §1.1) |

## 2. 논문과 다른 것(D)

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 식 2: 가려진 점도 Huber, 가중치 1/5 | 가려진 점 항은 **L1**(`add_huber_loss=False`), 가시 점 항 Huber, 곱하는 상수 0.05와 0.01(`train_on_real_data.py` 약 196–226행, `train_on_kubric.py` 206–219행) | 오차 6 픽셀 이상에서 Huber의 기울기는 6, L1은 1이므로 먼 오차에서 실제 가중비는 1/5보다 작음(약 1/30) |
| D2 | 식 2는 하나의 합 | 가시 항과 가려진 항을 **각자의 마스크로 따로 평균**(`reduce_masked_mean`) | 점 하나의 상대 가중치가 가려진 비율에 따라 달라져 "1/5"가 일정하지 않음 |
| D3 | 교사의 궤적·가시성을 그대로 라벨로 | 교사 가시성을 **0.9 초과로 이진화**, 교사의 신뢰도는 계산만 하고 쓰지 않음 | 문턱값이 논문에 없음 |
| D4 | 모든 교사가 식 2로 감독 | **TAPIR 교사는 가려진 점 항을 건너뜀**(`teacher_model_type == "tapir"`) | TAPIR의 가시성 예측을 신뢰하지 않는다는 처리인데 논문에 없음 |
| D5 | 교사: CoTracker, TAPIR, CoTracker3 online·offline | CoTracker 교사는 `build_cotracker(..., checkpoint="./checkpoints/cotracker2v1.pth", v2=True)`(CoTracker2 구조, 2.1 체크포인트로 보임), TAPIR는 별도 `TAPIRPredictor`, CoTracker3 교사는 `restore_ckpt`(학생) 또는 `baseline_*.pth` | 학생이 교사 하나인 점은 논문과 일치. "CoTracker"가 어느 판인지 논문에 없음 |
| D6 | 교사에는 질의 점만 넣는다고 읽힘 | online 교사에 5x5 격자 지원 점(`train_grid_size` 기본 5), offline 교사에 균일 지원 점 100개(코드에 고정)를 넣고 출력에서 버림 | 의사 라벨 질에 영향을 주는 비서술 요소(평가 때의 지원 점과 같은 발상) |
| D7 | SIFT 프레임을 "영상 전체에서 임의로"(§3.1) 뽑고 부록은 "처음 쪽으로 치우침" | `num_sampled_frames=8`, 프레임을 `randint(0, 0.25·T)`에서 뽑음. SIFT가 부족하면 균일 질의로 대체하고 **손실을 0으로 마스크**(영상을 건너뛰는 것과 같은 그래디언트, 교사 연산은 수행) | 논문 두 서술이 서로 다르고 코드는 앞 25%만 사용 |
| D8 | "증강이 필요 없다" | 색 증강은 안 씀(`ColorJitter`는 import만). 그러나 로더가 **임의 자르기, 임의 프레임 간격(1–3), 짧은 영상의 핑퐁 연장**(`rgbs.flip(0)`)을 함 | 핑퐁은 시간 반전 운동을 학습에 넣음. "증강 없음"은 광도 증강에 한정해야 함 |
| D9 | 상관을 "MLP로 투영"(단계별인지 없음) | `self.corr_mlp` 하나를 4단계가 **공유** | 파라미터 1.0M, 단계별 MLP면 약 4M |
| D10 | 사전학습: 선형 워밍업 1,000단계, 가중치 감쇠 1e-5 | `OneCycleLR(pct_start=0.05, anneal_strategy="cos")` = 2,500단계 코사인 워밍업, 기본 `wdecay` 1e-5이지만 **README의 Kubric 명령은 `--wdecay 0.0005`** | README대로 학습하면 논문과 다른 감쇠 |
| D11 | 식 2–4를 합치는 가중치 서술 없음 | 궤적 손실에 0.05(가려진 항 0.01)를 곱하고 가시성·신뢰도 BCE는 1 | 상대 가중이 논문에 없음 |
| D12 | 평가: 질의 하나씩 + 지원 점 | `evaluate.py`의 `single_point` 기본값이 **False**(모든 정답 점을 한 번에). README: "논문 수치는 `single_point=True`" | 기본 설정으로 돌리면 논문과 다른 프로토콜 |
| D13 | (공개 범위) 실영상 약 10만 개로 학습 | `RealDataset.__init__`이 `raise ValueError("This dataset wasn't released...")`로 시작하고 목록 경로가 `'YOUR FILELIST'`. 키워드 필터(man, woman, animal, child 포함, 금지어 목록)는 코드에 있음 | **의사 라벨 학습은 데이터가 없어 그대로 재현할 수 없음**, 그림 1의 곡선도 마찬가지 |
| D14 | 15k 영상 | 실행 스크립트의 `--limit_samples 10000`(README는 15000) | 스크립트 기본값이 논문 설정과 다름 |
| D15 | offline 창 60 | `hubconf.py` 독스트링 "window length 16"인데 실제 `window_len=60`. 파일 크기로 창 60 확인(`03` §1.1) | 문서 불일치만 |

## 3. 주장 검증(C)

| # | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | 의사 라벨 15k개로 BootsTAPIR(15M)를 넘는다 | **조건부 지지** | 표 1(3개 평균)은 +1.1/+1.6, 4개 평균은 +0.5/+0.7(σ_d 5의 최소 검출 차이 0.84 안), RoboTAP δ는 BootsTAPIR가 높음(`03` §3.2) |
| C2 | 실영상 규모를 키우면 좋아지고 약 30k 후 포화 | **부분** | 100k 안에서 로그 선형으로 맞음(홀드아웃 오차 ≤ 0.2). 포화는 6점으로 가려지지 않음. 반복 수와 영상 수가 같이 변함(`03` §4) |
| C3 | 학생이 모든 교사를 넘는다 | **지지됨** | 학생 +15k(76.8) 대 offline 교사(Kubric 75.25), 단 자기 학습만으로 +1.2이고 교사 다양성의 추가 기여는 +1.1(표 5) |
| C4 | 교사가 많을수록 낫다(모든 교사가 중요) | **약함** | δ는 단조지만 차이 0.2–0.4가 표본 오차 안, AJ는 단조 아님(`03` §5.2) |
| C5 | 구조를 단순화해도 성능이 같거나 높다 | **직접 근거 없음** | 제거한 요소별 절제 없음(`03` §2) |
| C6 | 가려진 점을 가장 잘 추적한다 | **지지됨** | Dynamic Replica occ 41.0/42.3 대 외부 최고 37.6, 표 3은 occ +5.1(20시퀀스, σ_d 8에서도 z 2.9) |
| C7 | 구조가 2배 작고 27% 빠르다 | **부분** | 크기 1.79배, 속도는 offline만(online은 40% 느림), 측정 환경 없음(`03` §6) |
| C8 | 합성 정답 없이 의사 라벨만으로 미세조정 | **코드와 일치** | `train_on_real_data.py`가 Kubric 데이터를 읽지 않음(손실은 교사 라벨만). 단 D3, D4 같은 비서술 규칙이 있음 |
| C9 | 공개 재현성 | **부분** | 체크포인트와 Kubric 데이터(Apache-2.0, 약 1.9 TB)는 공개, 의사 라벨용 실영상과 목록은 비공개(D13). README 재현값은 논문과 0.2점 안(대부분) |

## 4. 코드에서 얻은 재현 힌트

- 의사 라벨 학습을 직접 돌리려면 (1) 실영상 수집과 키워드 필터, (2) `baseline_{online,offline}.pth`와 `cotracker2v1.pth` 체크포인트, (3) TAPIR(`TAPIRPredictor`) 의존성, (4) GPU 32장 규모의 설정(README는 4노드 × 8 GPU)이 필요합니다. 모두 모델 추론이나 학습이 필요하고 GPU와 대용량 자료가 들어 이 분석에서는 하지 않았습니다.
- `evaluate.py`의 `single_point=True`와 `False`를 같은 체크포인트에서 비교하면 논문 프로토콜과 기본 프로토콜의 차이를 잴 수 있으나 추론이 필요합니다.
