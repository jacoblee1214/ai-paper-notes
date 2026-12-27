# 04. 논문 ↔ 공식 코드 대조 (정적)

코드는 **읽기만** 했습니다(실행 없음, 학습 없음). 두 곳을 봤습니다.

- `marin-community/marin`(Apache-2.0)의 PR #1293 병합 커밋 `f464fee2b6b88c04f47c32d5d2b386759fe993f3`: `experiments/optimizer_sweep/`(sweep 격자, 기준 설정, 분석 스크립트, `Analysis/Results/**/result.json` 150개). 저장소가 1 GB급이라 sparse checkout(3.4 MB)으로 이 폴더만 `repo/marin/`에 받았습니다.
- `stanford-crfm/levanter`(Apache-2.0)의 PR #955 병합 커밋 `f755246a271426cb51e815634afa6c4e7f346cab`의 `src/levanter/optim/{muon,scion,soap,mars,cautious}.py`와, 비교용으로 2026-12-03 `main`(`982cef7f1d8d`)의 `muon.py`, marin의 `marin/optimizer_sweep/{Muon,Adam}/*.py`와 `template.py`(`repo/levanter_src/`, `repo/marin_src/`).

## 대조 결과

| # | 항목 | 논문 | 코드 | 판단 |
|---|---|---|---|---|
| D1 | 코드 위치 | §3, 맨 앞: `github.com/marin-community/marin/tree/kaiyue/optimizers` | 그 브랜치는 삭제됨(GitHub API 404). PR #1293(병합됨, 변경 파일 1471개로 저장소 전체가 섞임)의 병합 커밋에서 `experiments/optimizer_sweep/`를 복구. README가 이 폴더 구조를 설명하고 이슈 #1290을 가리킴. 옵티마이저 구현은 levanter PR #955 | 논문의 링크는 죽었지만 재현 가능한 위치는 있음. `main`에는 이 폴더가 남아 있지 않음(트리 검색에서 `optimizer_sweep` 실험 폴더 없음) |
| D2 | 표 28 (Soap 300M 1x) | 5.437 | 표 80 첫 행 3.231, `Results/soape/300m/1` baseline 3.2309 | 표 28 오기(`03` V2) |
| D3 | 표 29 (Soap 520M 4x) | 2.957 | 표 158 첫 행 2.944, `Results/soape/520m/4` baseline = min_loss = 2.9443 | 표 29만 0.013 어긋남. 코드와 부록 표는 일치 |
| D4 | 표 3 캡션 | "130M 1x", 본문 "300M 1x" | `Results/adamw/300m/1` baseline 3.2635, 최적 설정(LR 0.008, WD 0.1, warmup 2000, 배치 128)이 표 3과 같음 | 캡션 오기. 표 3은 300M 1x |
| D5 | Muon 구현 | 알고리즘 8: Nesterov(u = βm + ĝ), NS 5단계(3.4445, −4.7750, 2.0315), 배율 s = max(1, √(rows/cols)), 임베딩·헤드·LayerNorm은 AdamW. 본문 §3.1 식은 β₂m̃ + (1−β₂)g로 알고리즘 8과 다르게 씀 | `scale_with_muon`: 모멘텀 `m·buf + g` 후 Nesterov, NS 계수 같음, 배율 `√max(1, shape[0]/shape[1])`(`use_kimi_scaling=False` 기본, 0.2·√max(A,B)가 아님), 임베딩·`lm_head`·비선형층은 AdamW. 단 PR #955 시점의 `backend_steps` 기본값은 10, 2026-12-03 `main`은 5. marin 래퍼(`Muon/muon.py`)는 `adam_lr=`를 넘기는데 이 인자는 PR #955 판 `MuonConfig`에 없고 `main`에만 있음 | 알고리즘 8과 구현은 일치, 본문 식 한 곳(β₂ 형태)만 알고리즘 8과 다름. **논문 런이 어느 levanter 판을 썼는지 불확실**: `main`이면 NS 5단계로 논문과 같고, PR #955 판이면 10단계. 이 분석은 결정하지 못함 |
| D6 | 학습률 일정 | 표 4: Scion만 "decay steps in WSD"를 규모 민감 하이퍼파라미터로 언급. 표 82·88: Muon·Scion 헤더에 `Schedule linear`, `Decay(WSD)`. 다른 옵티마이저 표에는 일정 열이 없음 | `baseline_config`: Muon·Scion만 `lr_schedule: linear`와 `decay`(Muon 0.6–1.0, Scion 0.4–1.0)를 가짐. 나머지(AdamW 등)는 키가 없어 `levanter.optim.OptimizerConfig` 기본값 `lr_schedule="cosine"`, `decay=None`(전 구간 감쇠) | 두 옵티마이저 묶음이 서로 다른 일정 계열이고 Muon·Scion만 감쇠 비율을 추가로 조정함. 130M 1x Muon에서 감쇠 비율 ablation 효과는 0.003 정도(`03` V12)이고, 선형 대 코사인 자체의 효과는 이 분석으로 분리 못 함. 논문 본문은 일정 차이를 언급하지 않음 |
| D7 | 속도 향상 적합 범위 | §3.3: 크기별로 AdamW 손실을 데이터 예산 D에 대해 적합(1–8x). 그림 1은 1–8x와 일치 | `speedup_estimation.py`: 해당 크기의 `Results/adamw/<크기>/*`를 **전부** 적합(130M·300M은 16x 포함 5점), `optimizers` 목록은 mini, nadamw, cautious, mars, lion, muon, soape, kron(Scion·Sophia 제외) | 코드를 돌리면 130M 8x Muon이 1.41이 아니라 1.30(`03` V6). 그림 3 범례에는 Scion이 없고(코드 목록과 같음) §4.1 본문은 Scion을 행렬 기반의 한 예로 들며 그림 2에는 Scion이 있음 |
| D8 | 1.2B의 하이퍼파라미터 조정 | §3.4: 하이퍼파라미터 법칙으로 외삽, 1.2B 1x AdamW는 전체 스윕으로 외삽이 최적 대비 3e-3 이내임을 확인 | `Results/*/1.2b`: AdamW 1x만 1차원 ablation 19건(최선은 배치 128의 2.904, 기준 2.905). AdamW 2x·4x·8x, NAdamW, Soap, Muon 1.2B는 ablation 0건(단일 외삽 설정). Muon 1.2B 1x는 학습률 0.004·0.008 두 개(2.891 대 2.886), `sweep_grids/muon/1.2B/*` 격자는 비어 있음(`{}`) | 1.2B 결과의 "AdamW와 Muon의 1.1배"는 사실상 AdamW 1x 하나만 검증된 외삽 설정끼리의 비교. 외삽이 AdamW에 더 낫게 맞았을 수도, Muon에 덜 맞았을 수도 있으나 이 분석은 방향을 모름(`03` V9, V11) |
| D9 | Muon의 기울기 클리핑 | 알고리즘 8: ĝ = g·max{1, gnorm/‖g‖₂}를 Muon 행렬에도 적용, 표 82에 gnorm(0, 1, 2) 하이퍼파라미터 | `muon.py`(PR #955, `main` 모두): `max_grad_norm` 클리핑(`clip_by_global_norm`)이 AdamW로 갱신되는 부분(임베딩·헤드·LayerNorm)에만 들어가고 `muon_transform`에는 클리핑이 없음 | 알고리즘 8의 클리핑은 행렬에는 구현되지 않음. 표 82의 gnorm 0·2.0 ablation이 기준(1)과 같은 3.464인 것과 일치(Muon 행렬 갱신은 NS 정규화로 크기에 무관). 영향은 모멘텀에 섞이는 크기 정도로 작을 것으로 추정(미측정) |
| D10 | 논문 표 ↔ 코드 `min_loss` | 표 6–35, 부록 C–F의 첫 행 | 143칸 중 113칸이 0.002 이내, 93칸이 0.001 이내. 논문이 평균 0.0013 높음(코드는 근최적 런 중 최소). 최대 차이 Soap 1.2B 1x 0.042(논문 2.940 = baseline, 코드 min 2.8978) | 논문 수치는 코드 결과 파일과 대체로 같지만 Soap 1.2B 1x는 코드에 더 좋은 런이 있음. 논문 보고값은 보수적 쪽(최적 설정이 아닌 기준 설정) |
| D11 | 공개된 것과 아닌 것 | W&B 런 공개(`wandb.ai/marin-community/optimizer-scaling`) | `Results/**/result.json`에 W&B 런 이름이 있고 손실이 들어 있음. 학습 곡선은 W&B에만 있음 | 그림 5(순위 역전)와 그림 1 좌상(2배)은 W&B 접근이 없어 재확인 못 함 |

## 확인된 것(일치)

- 알고리즘 8의 NS 계수, Nesterov 형태, 모양 배율, AdamW 부분 분리(D5).
- 표 3의 AdamW 300M 1x 최적 설정과 기준 손실 3.263 ↔ 3.2635(D4).
- 1.2B 표 160–175와 `Results/*/1.2b` 손실: AdamW 2.905/2.836/2.787/2.752, NAdamW 2.902/2.833/2.785/2.749, Muon 2.891/2.827/2.780/2.748 일치(Muon 1x·2x·4x는 min이 0.0–0.006 낮음).
- 부록 B.1 스케일링 법칙의 AdamW 1.2B 1x 예측 2.90(논문 계수로 계산, 관측 2.905)과 일치.

## 확인하지 못한 것

- 코드로 논문 표를 다시 생성하는 것(학습이 필요해 하지 않음).
- levanter의 Soap·Kron(`kron.py` 1552줄, `soap.py` 1107줄) 세부 대조: 이 분석은 설정 키와 결과만 대조했고 두 구현의 갱신식은 읽지 않았습니다.
- 학습 설정의 토큰 수·배치·시퀀스 길이: `template.py`에서 Chinchilla 배수만큼 토큰 수를 계산하는 것까지만 확인(`calculate_chinchilla`는 `models.py`에 있고 읽지 않음).

## SOAP 원 논문의 속도 향상과 이 논문 결과의 차이: 원인 가설 (추측, 2026-12-27 추가)

SOAP 원 논문(arXiv:2409.11321)은 조정된 AdamW 대비 반복 수 기준 1.7–2.0배(660m 1.77배, 360m 2.0배)를 보고하고, 이 폴더의 재계산(`03`)은 Soap의 속도 향상을 1.2–1.4배(1.2B에서 약 1.1배, 130M·300M·520M의 1x에서 1.27·1.22·1.22배)로 얻었습니다(`soap/analysis/04_code_verification.md` C13, `soap/analysis/03_analysis.md` §8 마지막 항목). 두 연구를 분해한 실험은 없어 원인은 모릅니다. 가설만 적습니다.

- **기준선 조정 폭.** 이 논문의 AdamW는 학습률·weight decay·warmup·β·ε·클리핑·배치를 좌표 하강으로 조정했고(`01` Phase I) 학습률 최적이 2e-3–8e-3이었습니다. SOAP 원 논문의 360m 2M 설정은 AdamW에 학습률 7회와 β₁·β₂ 추가 스윕(총 25회)을 썼고 시드가 없습니다(soap `03` §8). 이 논문의 그림 1 좌상은 기준선 학습률만 바꿔도 130M에서 2배의 속도 향상 차이가 생김을 보이므로(`02` 79번 비교 절의 1항), 기준선 조정 폭이 크기 차이를 만들 수 있다는 가설이 가장 값싸게 검증됩니다.
- **지표 정의.** SOAP는 같은 손실에 이르는 반복 수의 비이고 이 논문은 Chinchilla 배수와 데이터 예산 D에 대한 적합으로 읽은 토큰 비입니다. 스텝당 오버헤드(soap `03` §7.3)를 넣으면 반복 비가 벽시계 비보다 큽니다.
- **배치와 규모.** SOAP 원 논문은 2M 토큰 배치의 360m·660m이고 이 논문은 128–256 시퀀스(4K 길이)의 130M–1.2B입니다. 이 논문의 속도 향상은 크기가 커질수록 줄었습니다.

검증하려면 같은 설정에서 기준선 조정 폭만 달리한 비교가 필요하며 이 맥에서는 하지 않습니다(학습 필요).

## 행렬 기반 이득 차이의 원인 후보: 배치 토큰 수 (추측, 2026-12-28 추가)

이 논문의 행렬 기반 속도 향상(130M 8x에서 Muon 1.41배, Soap 1.41배)은 Semenov 외(2509.01440, `optimizer_benchmark/`)가 124M에서 얻은 D-Muon 1.07배, SOAP 1.11배(16.8B, 131k 토큰 배치)보다 3–6배 큽니다(`optimizer_benchmark/analysis/03_analysis.md` §6 표, 두 논문의 조건은 같지 않습니다). 같은 문서 §5.1은 124M 16.8B 토큰에서 SOAP의 AdamW 대비 격차가 배치 16k −0.0066, 131k +0.0083, 262k +0.0040(D-Muon은 −0.0027, +0.0058, +0.0019)으로 배치 토큰 수에 따라 바뀌고 131k에서 가장 큼을 보입니다(그림에서 읽은 값, 단일 실행, 잡음 대리값 0.002 기준). 이 논문의 배치(128–256 시퀀스 × 4K ≈ 0.5–1M 토큰)는 그 논문의 131k보다 큽니다. 따라서 "행렬 기반 이득의 차이는 배치 토큰 수가 한 원인일 수 있다"는 후보는 방향이 맞지만, 길이(512 대 4096), 데이터, 평가 집합, 기준선 조정 폭이 함께 달라 분해되지 않았습니다. 이 후보는 이 논문 결론의 판정을 바꾸지 않습니다.
