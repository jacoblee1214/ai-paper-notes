# 02. 계보와 관련 연구: Pre-LN (arXiv:2002.04745)

이후 문헌과 일부 이전 문헌은 **arXiv 초록까지만** 읽었습니다(arXiv API). 본문은 읽지 않았고 "초록만"으로 표시했습니다. 웹 검색은 쓰지 않았습니다(arXiv API, PMLR 페이지).

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| Post-LN Transformer | Vaswani 외 2017 | 원 구조. 4000 step warm-up 권장 |
| Layer Normalization | Lei Ba 외 2016 (arXiv:1607.06450) | |
| Pre-LN 구조 | Baevski & Auli 2018, Child 외 2019 (Sparse Transformer), Wang 외 2019 (arXiv:1906.01787), tensor2tensor 구현(논문 §3.3, 참고문헌) | 이 논문은 구조의 발명이 아니라 "초기화 기울기 분석과 warm-up 제거"가 기여. 논문 스스로 "Pre-LN을 제안했다"고 쓰지 않고 "recently proposed"라고 씀 |
| warm-up 필요성의 관찰 | Popel & Bojar 2018, Vaswani 외 2017 | 논문 §2 |
| warm-up = Adam 분산 문제 | Liu 외 2019a, RAdam (arXiv:1908.03265) | 논문 §2·§4.2가 반박(SGD에서도 필요, 위치가 옵티마이저를 지배) |
| 동시기·독립 연구 | Nguyen & Salazar 2019, Transformers without Tears (arXiv:1910.05895) | 초록: pre-norm 잔차 연결과 작은 초기화가 warm-up 없는 학습을 가능하게 함. 이 논문은 "독립적으로 동시에" 관찰했다고 인정(§2) |
| 평균장 이론 | Lee 외 2017, Xiao 외 2018, Yang 외 2019 | 초기화 시점 분석 도구 |
| 정리 1의 확률 도구 | Wainwright 2019, sub-exponential 꼬리 | 부록 G |

## 2. 이후 문헌 (계보)

| 논문 | arXiv | 이 논문에 대한 관계 | 읽은 범위 |
|---|---|---|---|
| Understanding the Difficulty of Training Transformers (Admin) | 2004.08249 | 기울기 불균형이 불안정의 근본 원인이 아니라고 하고, 잔차 분기에 대한 의존이 클수록 파라미터 교란이 출력을 증폭한다는 "증폭 효과"를 원인으로 제시. Admin 초기화 제안. 이 논문의 P3을 직접 겨냥 | 초록만 |
| Learning Deep Transformer Models for MT | 1906.01787 | Pre-LN이 깊은 모델에 낫다는 근거(이 논문이 인용). 층 정규화 위치와 층 간 직접 연결 | 초록만 |
| DeepNet (DeepNorm) | 2203.00555 | Post-LN과 Pre-LN의 좋은 점을 합친다고 주장. 잔차에 상수를 곱하는 DeepNorm과 이론 초기화로 1000층까지 | 초록만 |
| CogView (Sandwich-LN 포함) | 2105.13290 | Sandwich-LN은 이 논문 계보의 "정규화 위치" 변형(큰 모델의 NaN 안정화 방법으로 사용). 초록에서는 방법 이름만 확인(초록에 상세 없음) | 초록만(Sandwich-LN 서술은 초록에 없음) |
| RMSNorm | 1910.07467 | 층 정규화에서 재중심화를 빼도 된다는 가설. 오늘날 LLM 표준. `reading_list.md` 217번(미분석) | 초록만 |
| ResiDual | 2304.14802 | Post-LN은 기울기 소실, Pre-LN은 표현 붕괴(representation collapse)를 겪는다고 주장하고 둘을 잇는 Pre-Post-LN 제안 | 초록만 |
| Mix-LN | 2412.13795 | Pre-LN은 깊은 층의 기울기 노름이 작아져 깊은 층의 기여가 작다, Post-LN은 초기 층에서 기울기 소실이라며 앞 층 Post-LN과 뒷 층 Pre-LN을 섞음 | 초록만 |
| The Curse of Depth in LLMs | 2502.05795 | Pre-LN에서 출력 분산이 깊이에 따라 커져 깊은 블록의 야코비안이 항등에 가까워지고 거의 기여하지 못한다고 주장. LayerNorm Scaling(출력을 깊이의 제곱근으로 나눔)을 제안 | 초록만 |
| Peri-LN | 2502.02732 | 서브층 앞뒤(주변)에 LN을 두는 방식. 분산 증가와 기울기 흐름이 더 균형적이라 주장. 3.2B까지 | 초록만 |
| Transformers without Normalization (DyT) | 2503.10622 | 정규화 층을 element-wise tanh(αx)로 대체해 같은 성능을 낸다고 주장 | 초록만 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| [`small_scale_proxies/`](../../small_scale_proxies/) (81번) | 그쪽 부록 C의 "pre-norm에서 마지막 layernorm의 기울기는 입력 RMS의 역수로 줄고, 블록 출력 RMS가 커지면 기울기 RMS가 줄어든다"는 서술이 이 논문의 보조정리 3과 정리 1의 메커니즘과 같은 구조적 사실이다. 이 폴더 `03` §3이 그 역수 관계를 닫힌 식으로 확인함. 또 qk-layernorm은 attention logit 폭주를 막는 **다른 위치의 LN**이고 이 논문의 설정(W^Q = W^K = 0)에서는 다루지 않는 부분이다 |
| [`spike_sparse_sink/`](../../spike_sparse_sink/) (2603.05498) | pre-norm 디코더에서 소수 토큰·채널의 massive activation이 잔차 스트림 노름을 지배한다. 이 논문의 보조정리 2는 잔차 스트림 노름² ∝ 층 수(평균적 성장)를 말하지만 토큰별 극단값은 다루지 않는다. 두 서술의 연결: Pre-LN의 마지막 LN 입력 노름이 어느 토큰의 극단값에 지배되면 그 토큰의 기울기 스케일이 달라진다(추측, 토큰별 측정은 안 함) |
| [`attention_sink_emerges/`](../../attention_sink_emerges/) (2410.10781) | pre-norm, RMSNorm, d = 768, L = 10 소형 모델에서 sink 출현을 보고, 표 3·11·12·절 7.2에서 post-norm도 sink를 막지 못한다고 보고. 이 논문의 정규화 위치 효과가 sink에는 영향이 크지 않다는 방향의 서술(그쪽 `01`) |
| [`adam/`](../../adam/) (82번) | Adam의 첫 스텝은 α·sign(g)로 기울기 크기에 불변이다. 이 논문의 "기울기가 크니 큰 학습률이 위험"이 Adam에 그대로 적용되지 않는 이유(`01` §5) |
| [`adamw/`](../../adamw/) (83번) | AdamW의 감쇠·학습률 해석은 정규화 위치와는 별개의 축이다. 둘이 만나는 곳은 "학습률 warm-up과 weight decay가 모두 초기 갱신 크기를 조절한다"는 점이며 이번에는 다루지 않았다 |
| `../mup/` (84번) | μP는 폭에 따른 초기화·학습률 스케일 규칙이다. 이 논문의 정리 1은 폭 d를 O(d√ln d)로 두지만 폭 의존이 상한일 뿐임을 `03` §3이 보인다(측정 기울기 약 0.55 대 상한의 국소 기울기 1.1). 84번 결과: μP는 초기 출력이 아니라 갱신 한 스텝 뒤의 폭 의존을 바로잡는다(Adam, 폭 64→1024에서 출력 변화 SP 42.5배 대 μP 0.85배). 이 논문의 초기화 시점 기울기 분석과는 보는 시점이 다르다 |
| [`muon_scalable/`](../../muon_scalable/), [`fantastic_optimizers/`](../../fantastic_optimizers/) | 옵티마이저 비교 실험의 모델이 Pre-LN 계열이면 이 논문의 "Pre-LN은 warm-up이 덜 중요하다"가 전제가 된다(각 폴더의 모델 구조는 이번에 다시 확인하지 않았다) |

## 4. 자료 표 (확인 2026-12-03)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 (arXiv v2) | https://arxiv.org/abs/2002.04745 | arXiv 비독점 배포 라이선스 | 제출 2020-02-12, v2 2020-06-29 |
| 학회판 | https://proceedings.mlr.press/v119/xiong20b.html | PMLR | ICML 2020, 10524–10533쪽 |
| 공식 코드 | 없음(본문·부록에 링크 없음) | | 논문이 tensor2tensor의 Pre-LN을 언급할 뿐 |
