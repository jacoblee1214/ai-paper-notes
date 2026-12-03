# 02. 계보와 관계 - Adam (arXiv:1412.6980)

읽은 범위: 논문 본문과 부록(v9 15쪽). 이후 문헌은 대부분 arXiv 초록까지만 읽었고(각 줄에 표시), 본문을 읽은 것은 Reddi 외(arXiv:1904.09237)의 3절·부록 A·D의 해당 부분, GPT-3(arXiv:2005.14165)와 LLaMA(arXiv:2302.13971)의 학습 설정 문장입니다. 웹 검색은 쓰지 않았고 arXiv API, iclr.cc 2015 아카이브 페이지, 설치된 PyTorch 소스만 읽었습니다.

## 1. 구성 요소별 출처 (논문 본문이 밝힌 것)

| 요소 | 출처 (논문 §) | Adam에서의 형태 |
|---|---|---|
| 지수 이동 평균으로 제곱 기울기 추정 | RMSProp (Tieleman & Hinton 2012; Graves 2013), §1, §5 | v_t. RMSProp에는 편향 보정이 없다고 논문이 지적(§5) |
| 희소 기울기에 큰 스텝 | AdaGrad (Duchi 외 2011), §1, §5 | β1 = 0, β2 → 1, α_t = α t^{−1/2}에서 AdaGrad와 대응(§5, 편향 보정 필요, 우리 `03` §4에서 극한 확인) |
| 기울기의 지수 평균(모멘텀) | Sutskever 외 2013(β1 감소 제안 인용, §4), Polyak 모멘텀 계열 | m_t. RMSProp+모멘텀은 변환된 기울기에 모멘텀을 걸고 Adam은 기울기 모멘트로 직접 추정(§5) |
| 온라인 볼록 최적화의 regret 틀 | Zinkevich 2003, §4 | 정리 4.1 |
| v̂_t를 Fisher 대각의 근사로 해석 | Pascanu & Bengio 2013, §5 | √를 취해 자연 기울기보다 보수적 |
| 시간 평균 | Polyak-Ruppert 평균 (Moulines & Bach 2011), §7.2 | 매개변수 EMA와 편향 보정 |
| 비교 대상 | AdaDelta, vSGD, SFO, 자연 뉴턴 방법 (§5, §6) | 곡률 추정 계열 |

## 2. 이후 계보: 무엇이 바뀌었나

| 갈래 | 대표 | 바뀐 것 | 읽은 범위 | 우리 `04` |
|---|---|---|---|---|
| 수렴 보장 수정 | AMSGrad (Reddi 외, ICLR 2018, arXiv:1904.09237) | v̂_t = max(v̂_{t−1}, v_t)로 "장기 기억"을 넣어 Γ_t ⪰ 0을 보장. 정리 4.1의 증명 오류와 1차원 반례 | 3절, 부록 A·D 본문, 초록 | C1, C2 |
| 가정을 바꿔 수정 없이 수렴 | Zhang 외 (arXiv:2208.09632) | 문제를 정한 뒤 β2를 고르는 순서를 뒤집어, β2가 크고 β1 < √β2이면 임계점 근방으로 수렴 | 초록 | C2 |
| 단순 증명 | Défossez 외 (arXiv:2003.02395, TMLR) | 비볼록·유계 기울기에서 Adam, AdaGrad의 단순 증명. 기본 매개변수에서는 수렴하지 않는다고 초록에 명시 | 초록 | C2 |
| L2와 weight decay 분리 | AdamW (Loshchilov & Hutter, ICLR 2019, arXiv:1711.05101, 83번) | 적응형 방법에서 L2와 weight decay가 동치가 아님. 분리 | 초록 | C8 |
| 메모리 절약 | Adafactor (Shazeer & Stern, arXiv:1804.04235) | m 제거, v를 행·열 합으로 인수분해해 보조 메모리를 부선형으로. 느린 β2에서 업데이트가 너무 커진다는 관찰과 클리핑, β2 증가 스케줄 | 초록 | C7 |
| 대규모 학습 설정 | GPT-3 (arXiv:2005.14165), LLaMA (arXiv:2302.13971) | β2 = 0.95 (GPT-3는 β1 = 0.9, ε = 1e-8, 전역 노름 클리핑) | 본문 해당 문장 | C3 |
| LLM 학습 불안정 | Molybog 외 (arXiv:2304.09871) | Adam의 갱신 벡터가 크고 하강 방향과 무관해지는 상태가 발산을 부른다는 주장 | 초록 | C3 |
| Adam의 요소 분해 | Orvieto & Gower (arXiv:2505.21829, NeurIPS 2025) | 부호 모멘텀 변형은 Adam보다 일관되게 나쁘고, β1 = β2로 묶어도 성능이 거의 유지됨 | 초록 | C10 |
| 옵티마이저 비교의 공정성 | 이 저장소 `fantastic_optimizers`(80번, arXiv:2509.02046), `muon_scalable`(79번, arXiv:2502.16982) | AdamW를 기준선으로 β, ε까지 좌표 하강으로 조정하면 Muon 등의 이득이 1.4배에서 1.1배로 줄어듦. 79번은 Moonlight의 AdamW 학습률을 재사용 | 두 폴더의 분석 | C9 |

reading_list의 다른 항목 중 Adam과 직접 닿는 것(읽지 않음, 제목과 목록 설명 수준): 209번 Why Transformers Need Adam(arXiv:2402.16788, Hessian 스펙트럼), 266번 Do We Need Adam?(arXiv:2602.07729, RLVR에서 SGD), 83번 AdamW(`../adamw/`, 분석 완료).

## 3. 가까운 대안과의 차이

| 대안 | Adam과의 관계 | 근거 |
|---|---|---|
| RMSProp + 모멘텀 | Adam에서 편향 보정 둘을 뺀 것(논문 §6.4). β2 ≈ 1에서 첫 스텝이 (1−β1)/√(1−β2)배(0.999에서 3.16배)로 커짐 | 논문 §5, 우리 `03` §1.3 |
| AdaGrad | β1 = 0, β2 → 1, α_t = α/√t 극한 | 논문 §5, 우리 `03` §4 |
| AdaMax | L_p 일반화의 p → ∞ | 논문 §7.1, 우리 `03` §7 |
| AMSGrad | v̂의 단조 최댓값. Reddi 외는 편향 보정을 뺀 판을 정의함. PyTorch의 `amsgrad=True`는 비보정 v의 최댓값을 취한 뒤 보정 | Reddi 외 알고리즘 2, 우리 `04` D2 |
| AdamW | L2 대신 θ에 직접 감쇠 | `03` §6 |


- 이 저장소: `muon_scalable`, `fantastic_optimizers`가 AdamW를 기준선으로 씁니다. 두 폴더의 "AdamW 학습률·β·ε" 서술이 이 논문의 기본값(α = 1e-3, β = (0.9, 0.999), ε = 1e-8)과 어떻게 다른지 읽을 때 `04` C3, C9를 봅니다. `small_scale_proxies`(81번)는 같은 묶음에서 진행 중이라 읽지 않았습니다.

## 5. 자료 표

| 자료 | 종류 | 라이선스 | 비고 |
|---|---|---|---|
| arXiv 1412.6980 | 논문 | arXiv 비독점 배포 라이선스(CC 아님) | v9, 2017-01-30. 분석 판 |
| ICLR 2015 | 학회 | - | 공식 아카이브 `iclr.cc/archive/www/doku.php?id=iclr2015:accepted-main`의 "Poster Presentations" 절에 등재(Jimmy Ba, Diederik Kingma). Oral 절에는 없음 |
| 공식 코드 | - | - | 논문은 코드 저장소를 가리키지 않음. 읽을 코드 없음 |
| `torch/optim/adam.py`, `adamax.py` | 구현 | PyTorch 라이선스(BSD 계열, 이 분석에서 확인하지 않음) | 설치본 torch 2.15.0을 정적으로 읽음. 실행은 `03`의 비교 시험에서 torch.optim.Adam, Adamax를 최대 10스텝 호출 |
