# 02. 선행 연구와 이 저장소의 다른 분석과의 관계

## 1. 계보

| 흐름 | 대표 | 이 논문이 이어받은 것 |
|---|---|---|
| 정적 환경의 암기·과적합 | Zhang 외 2018(딥 RL 과적합), Cobbe 외 2020(Procgen의 절차적 생성), Tobin 외 2017(도메인 랜덤화) | 같은 초기 상태가 반복되면 정책이 외운다는 RL의 오래된 관찰. §7이 이 계열을 인용하고 "다요인 변동(M)"으로 CUA에 옮깁니다 |
| 벤치마크 신뢰성 감사 | 우리 `agentic_benchmark_checklist/`(ABC, OSWorld와 WebArena 포함), Wang 외 2026(Berkeley 블로그 "How we broke top AI agent benchmarks"), Stein 외 2026 | 채점기를 속이거나 아무것도 안 해도 통과하는 환경. 이 논문은 같은 부류에 "성공 궤적만 재생하는 정책"을 더합니다 |
| 평가 통계 | `statistical_precipice/`(Agarwal 외 2021: 층화 부트스트랩, 성능 프로필, IQM), `eval_error_bars/`(군집 SE, 짝지은 차이), Brown 외 2001(이항 구간), Capuano 2026(성공률 불확실성 블로그) | 계층 부트스트랩과 성능 프로필은 Agarwal의 직접 확장이고 Wilson은 이항 구간의 표준 선택입니다 |
| pass@k 계열 | Chen 외 2021(코드 생성), `agentic_eval_randomness/`(pass@k·pass^k 병기 권고), `tau_bench/`(124, pass^k) | 이 논문은 정적 CUA에서 pass@k를 오용이라 하고, 근거로 리플레이 동치를 듭니다 |
| 변동 환경 벤치마크 | AndroidWorld(과제 매개변수), OpenApps(외관·내용 변동), REAL-bench, WorkArena | DigiWorld가 이 중 "독립 축 둘 이상을 체계적으로 변동"하는 것은 OpenApps뿐이라고 표 2에서 평가합니다 |

## 2. 새로운 것과 새롭지 않은 것

| 구성 요소 | 판정 | 근거 |
|---|---|---|
| "정적 환경은 암기로 풀린다" | **새롭지 않음.** RL에서 확립된 관찰 | §7의 Zhang 2018, Cobbe 2020. 이 저장소의 `agentic_benchmark_checklist/`도 정적 환경의 문제를 점검표로 다룸 |
| 리플레이 에이전트로 보이기 | **새로움(구성과 시연)** | 성공 궤적만 저장해 화면 없이 재생하는 정책이 OSWorld에서 원 에이전트와 같은 점수라는 시연. 단 표 1 수치의 표본 크기와 k가 불명확(`03` §3–4) |
| 리플레이 동치 E[SR(πR)] = pass@k | **새로운 진술, 증명은 자명** | 1 − (1 − p)ᵏ의 평균이라는 한 줄 대수입니다. 가치는 정의 쪽(결정적 환경에서 pass@k가 무엇을 재는가)에 있고 우리가 정확 열거로 확인(`03` §1). 가정이 강합니다(`03` §2) |
| "CUA에서 pass@k는 오용" | **논증은 새롭지만 근거가 약함** | 샌드박스 리셋이 있는 환경에서는 롤아웃이 서로 영향을 주지 않으므로 코드 생성과 구조가 같습니다. 진짜 차이는 배포에서 한 번의 비가역 시도라는 점이고 이는 평가 프로토콜이 아니라 지표의 의미 문제입니다(`03` §5) |
| PRISM 다섯 원칙 | **부분적으로 새로움** | 개별 원칙(샌드박스, 특권 검증, 매개변수화)은 선행 벤치마크에 이미 있음. 무결성(I: 오프라인 실현 가능성·자명성 필터)의 명시가 두드러지고 판정은 저자의 3단계 평가입니다 |
| DigiWorld | **새 벤치마크** | 15개 직접 제작 앱. 공개 주소 없음 |
| Wilson 구간 | **새롭지 않음** | 1927년. LLM 평가에서의 권고는 Capuano 블로그, `eval_error_bars/` 계통 |
| 계층 부트스트랩 | **Agarwal 확장** | 환경 축별 재표집 단계를 더한 것. 공개 코드 없음 |
| 겹침으로 비교 결론을 내는 서술 | 이 논문이 비판하는 관행을 따름 | `03` §8 |

## 3. 이 저장소의 다른 분석과의 관계

폴더가 모두 있음을 `ls`로 확인했습니다: `statistical_precipice/`, `agentic_eval_randomness/`, `agents_that_matter/`, `agentic_benchmark_checklist/`, `eval_error_bars/`, `little_power/`, `tau_bench/`, `tau2_bench/`, `impossiblebench/`, `swebench_solved_issues/`.

| 폴더 | 이 논문과의 관계 |
|---|---|
| `statistical_precipice/` | 직접 선행. 층화 부트스트랩, 성능 프로필, IQM을 처방했습니다. 이 논문은 앞 둘을 CUA의 4단 계층으로 확장하고 IQM은 "대체 가능"으로 남겼습니다(plain mean 사용). 우리 분석은 이 처방들이 이진 점수에서는 IQM이 퇴화하고 구간이 √((N−1)/N)만큼 좁게 나옴을 보였는데, 이 논문의 이진 성공 자료에도 해당합니다 |
| `agentic_eval_randomness/` | 같은 설정 10회 반복의 흔들림(표준편차 0.7–1.8%p)과 pass@k·pass^k 병기를 권고. 이 논문은 반대로 **"pass@k를 쓰지 말고 단일 시도 성공률"**을 권고하고 pass^k는 언급하지 않습니다. 두 논문의 권고가 충돌하는 지점은 `03` §5 |
| `agents_that_matter/` | 정확도 단일 지표의 위험, 단순 기준선의 필요. 리플레이 에이전트는 "복잡한 에이전트를 이기는 단순 기준선"의 극단 사례입니다 |
| `agentic_benchmark_checklist/` | 벤치마크 타당성 점검표. 이 논문의 PRISM은 같은 문제 의식의 CUA 판이고, ABC가 지적한 OSWorld chrome 과제 13/46의 사이트 변화는 "결정적 환경" 가정(`03` §2)이 OSWorld에서 깨지는 증거입니다 |
| `eval_error_bars/` | 군집 SE와 짝지은 차이. 이 논문의 계층 부트스트랩이 군집 구조를 반영하는 방식과 같은 방향이지만, **모델 간 비교에 짝지은 차이를 쓰지 않아** 그림 2a에서 겹침 서술이 나옵니다(`03` §8) |
| `little_power/` | 검정력. 이 논문에는 검정력·최소 검출 효과 계산이 없습니다. 표 1의 0.5%p 차이를 가르려면 비짝 비교로 과제 약 13만 개가 필요합니다(`03` §4) |
| `tau_bench/`(124) | pass^k 정확식 C(c,k)/C(n,k)와 아무것도 안 하는 에이전트가 통과하는 과제(항공 38%). 같은 부류의 "점수를 올리는 값싼 정책"이고, 리플레이 정책은 pass^k에도 강합니다(`03` §5) |
| `tau2_bench/`(125) | 이중 제어 도메인. 환경이 사용자와 에이전트의 상호작용으로 상태가 바뀌어 리플레이가 성립하지 않는 쪽의 예 |
| `impossiblebench/` | 명세와 모순된 과제를 통과하는 것으로 부정행위를 재는 설계. 리플레이와 달리 "통과 자체가 위반"이라는 진단을 따로 만듭니다 |
| `swebench_solved_issues/` | 통과한 패치가 실제로 맞는지의 재검사. 채점기 신뢰성의 다른 축(정답 판정의 거짓 양성) |

## 4. 새로운 것(요약)

- 리플레이 정책이라는 구체적 반례와 pass@k 동치(가정 아래서)를 한 문장으로 묶은 점.
- 정적 벤치마크 대 변동 벤치마크에서 같은 정책의 성공률이 71.1 → 6.90%(DigiWorld는 다른 벤치마크이므로 비교는 간접)로 갈리는 시연.
- 환경 축별 쌍비교(MAD)로 변동 원인을 분해하는 진단 형식.

새롭지 않은 것: 암기 위험의 인식, Wilson, 층화 부트스트랩의 골격, 성능 프로필.

## 5. 자료 표

| 항목 | 값 | 확인일 |
|---|---|---|
| arXiv | 2605.08261v1, 2026-05-07, cs.SE(교차 cs.AI), 라이선스 CC BY 4.0 | 2026-12-05 (arXiv abs, API) |
| NeurIPS 2026 | 구두 151947(Orals 3C Evaluation & Benchmarking, 2026-12-09), 포스터 151946, decision "Accept (oral)", OpenReview forum We2oXEmu4W | 2026-12-05 (`neurips-2026-orals-posters.json`) |
| 공식 코드, DigiWorld, 결과 | 공개 주소 없음. `gh search repos` 세 가지 질의(DigiWorld, statistical precipice, replay agent)에서 관련 저장소 0건 | 2026-12-05 |
| 소속(PDF) | Meta Superintelligence Labs, 연락처 meta.com 두 개 | 2026-12-05 |
