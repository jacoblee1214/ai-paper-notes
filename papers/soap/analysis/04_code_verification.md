# 04. 코드 대조와 주장 검증: SOAP

## 코드 대조

- 코드: `nikhilvyas/SOAP`(MIT), 커밋 `a1e553530fde97d0e6b307d7c82ac6d38b072340`(2024-12-02), 파일은 `soap.py`(431줄) 하나. README는 "official (preliminary) implementation"이고 "저정밀·분산을 지원하는 개선판을 낼 것"이라고 적습니다. **실행하지 않고 정적으로만 읽었습니다.**
- 확인 방법: 코드를 읽고 `step`·`update_preconditioner`·`get_orthogonal_matrix_QR`의 로직을 numpy로 옮긴 판(`soap_checks.py`의 `soap_code_like`)을 알고리즘 3 문자 그대로의 판(`soap_literal`)과 같은 입력에 넣어 비교했습니다(V4). **공식 파일 자체를 import하거나 실행한 것이 아닙니다.** 옮김이 정확한지는 코드 실행(승인 필요)으로 확인해야 합니다.

| ID | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 알고리즘 3: M은 원래 공간에서 누적하고 매 스텝 M' = Q_LᵀMQ_R | `exp_avg`를 **회전된 공간에 저장**하고, 기저가 바뀔 때만 옛 Q로 되돌린 뒤 새 Q로 다시 투영(`update_preconditioner`). 주석 처리된 `exp_avg_projected = self.project(exp_avg)` | 수학적으로 같음. 우리 옮김에서 10스텝 최대 차이 3e-15 |
| D2 | "첫 반복은 eigh로 초기화"(§4.1) | 첫 호출은 **파라미터를 갱신하지 않고** L, R을 (1−β)GGᵀ로 채우고 Q를 eigh로 구한 뒤 `continue` (주석: 현재 기울기를 투영에 쓰지 않으려고) | 첫 스텝이 건너뛰어짐. 알고리즘 3은 "초기화와 경계 효과 무시"라고만 적음 |
| D3 | 알고리즘 3: 기저 갱신 때 V를 어떻게 하는지 서술 없음 | V(`exp_avg_sq`)는 **새 기저로 회전하지 않고**, 추정 고윳값 내림차순으로 열을 **재배열**만 함(`index_select`) | 기저가 바뀌면 V의 좌표가 새 기저와 어긋남. 영향의 크기는 측정하지 않음 |
| D4 | "편향 보정·weight decay는 AdamW와 동일"(§4.1) | 편향 보정을 step_size에 곱함(√(1−β₂ᵗ)/(1−β₁ᵗ)), ε는 √V 뒤에 그대로 더함 | 표준 Adam(m̂/(√v̂+ε))과 달리 ε이 √(1−β₂ᵗ)배만큼 상대적으로 큼. 우리 옮김에서 갱신의 상대 차이: \|g\|~1이면 1e-7, 1e-6이면 0.11, 1e-8이면 0.63 (V4). 기울기가 1e-6 근처일 때만 의미 |
| D5 | β = (0.95, 0.95) 기본, 256k는 β₂ = 0.99 | `betas` 기본 (0.95, 0.95), `shampoo_beta` 기본 −1이면 β₂ 사용 | 일치. L, R 전용 β를 따로 둘 수 있는 옵션이 있음 |
| D6 | 1차원 층은 AdamW(§4.1.1), 아주 큰 차원은 Q = I | `precondition_1d` 기본 False, `max_precond_dim` 기본 10,000(T5 어휘 32,100은 초과하므로 임베딩·출력층은 한쪽 회전) | 일치 |
| D7 | decoupled weight decay 1e-4(부록 A, Wortsman 외 2024 방식) | `p.add_(p, alpha=-lr*weight_decay)`, 기본 weight_decay = 0.01 | 정의가 `adamw/` 분석의 λ = lr·weight_decay이고 기본값이 다름. 논문 실험에서 어느 정의였는지 알 수 없음. 같은 숫자를 옮기면 감쇠 세기가 lr배 달라짐 |
| D8 | "Adam보다 하이퍼파라미터 하나(f)만 많다"(초록, §1) | `shampoo_beta`, `max_precond_dim`, `merge_dims`, `precondition_1d`, `normalize_grads`, `correct_bias` 옵션이 더 있음. README: normalize_grads는 f ≈ 100에서 도움, f ≈ 10에서 해 | 논문 설정(기본값)에서는 참. 코드 사용자는 더 많은 선택을 만남 |
| D9 | 알고리즘 4: Q ← QR(PQ) | 먼저 추정 고윳값 diag(QᵀPQ)로 열을 정렬하고(V도 같은 순서로 재배열) PQ를 QR | 정렬 단계는 논문에 없음 |
| D10 | §7: Adafactor 판(factorized), 한쪽 회전(one-sided)과 조합. 그림 6 | **공개 코드에 해당 옵션이 없음**(`grep factor\|one_sided\|adafactor` 0건). 차원이 `max_precond_dim`을 넘을 때만 한쪽 | 그림 6의 변형과 §7.2·7.3의 메모리·시간 절약은 공개 코드로 재현 불가 |
| D11 | 비교한 Shampoo = DistributedShampoo(지수 −1/2.5, ε = 1e-12, β = 0.95, Adam 접목) | 이 저장소에 없음(비교 기준선) | 주장 1의 Shampoo와 다름(`03` §1) |
| D12 | 부록 A의 "비임베딩 파라미터 수" | 해당 없음(모델 코드는 공개되지 않음) | `03` §7.1: 302M·571M(비임베딩)은 "360m"·"660m"과 다름 |

주의: 이 대조는 공식 코드를 **실행하지 않은** 상태입니다. 논문의 학습 설정(OLMo 코드, 실행 스크립트, 학습률 스윕 결과)은 저장소에 없어 논문의 손실 수치는 코드로 대조할 수 없습니다.

## 주장 검증

| ID | 주장 | 결과 | 근거 |
|---|---|---|---|
| C1 | Shampoo(지수 1/2) = 고유기저의 Adafactor | **식은 맞음.** 정확한 기댓값(유한 데이터셋)에서 4e-15, 겹친 고윳값에서도 성립. 단 이동평균·ε > 0·고유분해 주기가 있는 실제 알고리즘이나 지수 −0.4의 실험 Shampoo에는 적용되지 않음 | `03` §1 |
| C2 | SOAP = 회전 공간의 Adam, 하이퍼파라미터 하나 추가 | 회전 공간의 Adam은 정확하고 회전 등변성이 Adam과의 본질적 차이. 코드에는 옵션이 더 있음 | `03` §3, D8 |
| C3 | AdamW 대비 반복 40%+, 벽시계 35%+ 감소 | **2M 배치에서만.** 360m 50.0%·48.0%, 660m 43.5%·38.0%(그림 데이터 재현, 적합 교차와 차이 0.005 이하). 256k 배치는 28.0%·17.0%. 시드 1개 | `03` §5 |
| C4 | Shampoo 대비 약 20% | 2M에서 단계 20–25%, 벽시계 22–27%. 256k에서 12.5%·9.9% | `03` §5 |
| C5 | Shampoo보다 f에 둔감, f = 1–100 모두 AdamW보다 낫다 | 성립. Shampoo−SOAP 격차 0.004(f=1) → 0.063(f=100). f = 100의 Shampoo는 AdamW보다 0.011만 낫다 | `03` §6 |
| C6 | 임계 배치 크기가 더 크다 | 토큰 비용 증가 1.25배(SOAP) 대 1.81배(AdamW)로 확인. AdamW 점의 추정 방법 서술 없음, f를 배치에 반비례로 고정, 한 모델 | `03` §5 |
| C7 | 100배 토큰에서 이득 유지 | 단계 비율은 약 45% 감소로 유지, 손실 격차는 0.119 → 0.056. Shampoo 없음, SOAP 점 3개 | `03` §5 |
| C8 | 오버헤드 3.8%(f = 10) | 그림 7 왼쪽 읽기와 일치(3.79%). 360m·단일 H100·gradient accumulation 측정. 660m 9.5%, 256k 15.7%. FLOP 비로는 설명되지 않음 | `03` §6, §7.3 |
| C9 | 메모리 2m² + 2n² + 3mn, factorized + 한쪽은 AdamW보다 작다 | 식대로 합산하면 SOAP는 AdamW의 3.1배, factorized + 한쪽은 0.85배(fused qkv) 또는 0.94배(분리). 공개 코드에 변형 없음 | `03` §7.2, D10 |
| C10 | 단계당 오버헤드 m³ + n³ + 2m²n + 2mn² | 정사각에서만 맞음. MLP 1.75배, fused qkv 1.44배 과대 | `03` §7.3 |
| C11 | 모델 크기 표기 = 비임베딩 파라미터 수 | **틀림(표기 오류).** 302M, 571M. "360m", "660m"은 임베딩을 센 총 파라미터에 가까움 | `03` §7.1 |
| C12 | 조정된 기준선과의 공정 비교 | 2M 360m에서 SOAP 7회 대 기준선 25–37회로 SOAP에 불리하지 않음. 시드 없음, 격자 반 십진단위, SOAP에만 학습 길이별 재탐색 | `03` §8 |
| C13 | (독립 검증) 조정된 AdamW 대비 속도 향상 크기 | `fantastic_optimizers`(arXiv:2509.02046) 분석의 재계산: Soap 1.2–1.4배(1.2B 약 1.1배), 130M·300M·520M의 1x에서 1.27, 1.22, 1.22배. 이 논문의 1.7–2.0배(반복)보다 작음. 원인 미규명 | 저장소 `fantastic_optimizers/analysis/03_analysis.md` V3 |

## 이후 문헌 (초록 수준 확인, 본문은 읽지 않음, 2026-12-27 arXiv API. 학회 표기는 Semantic Scholar의 venue 필드이고 공식 목록으로 확인하지 않음)

| ID | 문헌 | SOAP와 관련된 서술(초록) |
|---|---|---|
| C14 | Wen 외, Fantastic Pretraining Optimizers(arXiv:2509.02046, ICLR 2026) | 행렬 기반 옵티마이저(Muon, Soap)의 속도 향상이 모델이 커지면 1.4배에서 1.1배로 줄어듦. 이 저장소 분석이 표 재계산으로 확인(`fantastic_optimizers/`). 기준선 조정이 불균등한 이전 주장에 대한 반론 |
| C15 | Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales(arXiv:2512.05620) | μP로 학습률, weight decay(1/width)를 올바르게 전이하면 Muon, SOAP, Shampoo가 190M–1.4B에서 AdamW 대비 약 1.4배 속도 향상을 유지, 잘못 전이하면 이득이 규모에서 급속히 사라짐 |
| C16 | What Really Matters in Matrix-Whitening Optimizers?(arXiv:2510.25000) | 모든 행렬 백색화가 Adam보다 낫고, **SOAP가 단계당 이득이 가장 크다**. 스펙트럼 정규화만으로 설명되지 않고 분산 적응(variance adaptation)이 빠진 요소 |
| C17 | Purifying Shampoo(arXiv:2506.03595, NeurIPS 2025) | Shampoo의 학습률 접목과 낡은 전처리 같은 경험칙을 고유값·고유기저 갱신으로 분해. Adam 접목이 고유값의 낡음과 척도 오류를 완화. 기저 계산 주기를 QR 종료 기준으로 적응 결정 (SOAP의 "고유값은 매 스텝 갱신" 설계와 같은 문제의 다른 해법) |
| C18 | SPlus(arXiv:2506.07254, NeurIPS 2025) | Shampoo는 역행렬을 오래 캐시하면 발산하기 쉽다. 과거 고유기저 + 순간 정규화로 유계 갱신. Adam 대비 단계 44–58%, 벽시계 62–83% |
| C19 | The Potential of Second-Order Optimization for LLMs(arXiv:2510.09378, ICLR 2026) | 완전 가우스–뉴턴이 SOAP·Muon 대비 반복 5.4배 감소(150M까지). 근사 방법과 이상적 층별 오라클 사이에 큰 격차 |

- 위 문헌은 SOAP의 방향(행렬 전처리 + 분산 적응이 효과적)은 지지하고, **크기**(1.4배 대 40% 감소 이상)는 규모와 조정에 따라 달라진다고 합니다. 본문 수치는 직접 확인하지 않았으므로 인용 전에 원문을 읽어야 합니다.
