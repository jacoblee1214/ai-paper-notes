# 01. A Theoretical Analysis of Test-Driven Code Generation (arXiv:2602.06098) 논문 분석

분석 판: arXiv v4 (2026-10-16, 41쪽, NeurIPS 2026 스포트라이트 표기). 분석일 2026-12-07. 구현 모드(식 유도 검산과 최소 구현). 모델 호출, 학습, 공식 코드 실행은 하지 않았습니다.

## 0. 판과 출처

| 항목 | 내용 |
|---|---|
| 제목·저자 | A Theoretical Analysis of Test-Driven Code Generation. Nicolas Menet(IBM Research Zurich, ETH Zurich), Michael Hersche, Andreas Krause, Abbas Rahimi |
| 학회 | NeurIPS 2026 스포트라이트. 공식 목록 `neurips.cc/static/virtual/data/neurips-2026-orals-posters.json`에서 id 149483, eventtype "Poster", decision "Accept (spotlight)", 저자 4명 일치, `neurips.cc/virtual/2026/poster/149483` (2026-12-07 확인) |
| OpenReview | 포럼 id pnb7TQTzC2(검색 API로 제목·venue "NeurIPS 2026 spotlight"과 Camera_Ready_Revision 초대장 확인, 수정 시각 2026-11-18). PDF는 접속 확인 절차(HTML)에 막혀 받지 못했습니다 |
| 분석한 판 | OpenReview 카메라 레디는 받을 수 없어 arXiv 최신판 v4(2026-10-16, 코멘트 "Accepted at NeurIPS 2026 as a spotlight paper")를 분석했습니다. OpenReview 수정 시각이 v4보다 늦어 문구 차이가 있을 수 있습니다 |
| 공식 코드 | `github.com/IBM/theory-of-coding-agents` (Apache-2.0, 별 0, 마지막 push 2026-10-26, 커밋 4368a76, 2.4 MB). 정적으로만 읽음. 결과 파일 없음(`results/`는 `.gitkeep`) |

### v1과 v4의 차이 (이전 판은 `.scratch/`에 두고 커밋하지 않음)

v1(2026-02-05)의 제목은 "Coding Agents with Environment Interaction: A Theoretical Perspective"로 **다른 제목**입니다. 확인한 차이:

| 항목 | v1 | v4 |
|---|---|---|
| 후회 정리 | Thm 5.1: r_obs ~ N(μ, Σ) 가우시안, 최대 정보량 γ_T로 상계 | Thm 4.1: r_obs가 부분가우시안, 누적 불확실성 Γ_T로 상계. Gaussian은 Lemma E.3으로 최대 정보량에 연결 |
| 모델 | Qwen3-235B, GPT-OSS-120B, MiniMax-M2.1 | 위에 Qwen3-Next, Qwen3-Coder-Next, Qwen3.5-397B, MiniMax-M2.7 추가 |
| SWE-bench Verified | 없음 | 5.6절, 그림 5 추가 |
| Δ 온라인 추정량 | 없음 | 4.3절, 표 3, 표 S5(충돌 확률) |
| 순위 상관·SNR 실측 | 없음 | 표 S6 |
| B4 기준선 | 있음(1회 언급) | 표 S7 |
| 표 2 수치 | | v1과 같은 수치(서술만 "consistently outperform"에서 "generally outperform"으로 완화) |
| 정리 번호 | Thm 4.10, 4.11, Prop 4.13 | Thm 3.8, 3.10, Prop 3.12 |

v2, v3는 받지 않았습니다(코멘트만 확인).

## 1. 문제와 형식화 (2절)

코드 어시스턴트가 실행 환경을 쓰는 두 방식을 확률 모형으로 비교합니다.

- **모형(그림 2, 2절).** 추상 알고리즘 a와 환경 e의 사전분포에서 설명 d(명세의 손실 압축)가 나오고, 테스트 묶음 t(실행 가능한 명세)와 구현 c가 a, e에서 인과적으로 생깁니다. LLM이 p(c, t | H, d)를 모델링합니다. a는 d 너머로는 **관측 불가능**하고 e는 부분 관측 가능합니다.
- **테스트 출력.** O(c, t | e) ∈ O^|t|, 이진이면 R(c, t | e) = (1/|t|) Σ O_i ∈ [0,1]. 텍스트 피드백 U(c, t | e)도 있습니다.
- **정답의 정의.** 정답 코드는 R(c, t_true | e) = 1. 즉 "테스트가 정답의 필요충분조건"이 **참 테스트 t_true에 대해서만** 정의입니다. LLM이 만든 테스트(자기 테스트)와 정답의 관계(거짓 통과·거짓 실패 확률)는 **모형에 파라미터로 들어 있지 않습니다**. 대신 r_obs(관측 가능한 일관성 점수)와 r_hid(관측 불가능한 보정항)로 나뉩니다(4.2절).
- **독립성.** 후보 c_i ~ p(c)와 테스트 t_j ~ p(t)는 i.i.d.(정의 3.7). 후보 간 오류 상관, 테스트 간 상관은 정리의 가정이 아니라 **추정량이 p의 표집으로 정의되는 방식**에 들어 있습니다(주변분포가 같은 p이므로 후보 사이 상관이 자연히 p에 포함).

## 2. 방법과 정리 (식·정리 번호는 v4)

### 2.1 선택(3절): 사후 생성 선택은 정답 확률의 추정량

| 번호 | 내용 |
|---|---|
| 정의 3.1 | s-유사도 sim^s(c1,c2) = E_t[(1/|t|) Σ_k 1{O_k(c1,t)=O_k(c2,t)}]^s |
| 정의 3.2 | 기능 동치 sim^∞ = 모든 t(p(t)>0)에서 출력이 같으면 1 |
| Prop 3.3 | sim^s는 PSD 커널, ≥0, 대각 1, s→∞에서 sim^∞ |
| 정의 3.4–3.6, Prop 3.5 | 퍼지 이웃 N_c^s, 동치류 분할, 평활 분포 p(N_c^s) = E_{c'~p}[sim^s(c,c')] |
| 정의 3.7 | 몬테카를로 추정량 sim_m^s = (Z̄_m)^s, p̂_{n,m}(N_c^s) = n개 후보에 대한 평균 |
| **Thm 3.8** | sim^s ≥ 1−ε이면 \|p(N_c^s) − p(N_c'^s)\| ≤ √(2ε) (귀납 편향: 유사한 코드는 비슷한 질량) |
| **Thm 3.9** | sim_m^s는 강일치 추정량이나 s>1이면 편향(젠센, 위로) |
| **Thm 3.10** | SNR(soft)/SNR(hard) ≥ m(1/μ)^{m−1}(1−μ^m)/(1−μ) ≥ m² (SNR = E²/Var) |
| 정의 3.11 | 코드-테스트 보정: p(N_c^∞) = P_{t~p}[R(c,t|e)=1] |
| Prop 3.12 | 정답 동치류가 유일하면 pass@k는 pass@1 상위 k개 클래스를 탐욕으로 고르면 최대 |
| 표 1 | MBR-Exec, AlphaCode, FunCoder, MaxPass, CodeT의 hard·soft 분류 |

soft = s=1, hard = s→∞. MaxPass는 p(N_c)의 쌍대식 E_t[R]로 추정(코드 쪽 MBR-Exec와 "쌍대"). 보정이 되면 둘이 같은 기댓값이고 실제는 아니라고 5.2절이 해석합니다.

### 2.2 피드백 재생성(4절): 역프롬프트 = 문맥 속 Thompson 표집

- 행동 x = (c, t), 정책 π(x | H_n, d) = P[x = x* | H_n, d]. 사전학습의 교차 엔트로피가 이를 근사한다고 가정(Sutter 외 2025를 인용, 4.1절).
- 보상 r = r_obs + r_hid. r_obs = R(c,t|e) 관측 가능, r_hid = r − r_obs "관측 불가능한 보정항".
- **Thm 4.1.** r_obs와 r_hid가 독립이고 r_obs가 σ_n(x)-부분가우시안이면 E[Σ r(x*_obs) − r(x_n)] ≤ β√(T·Γ_T), β = √(2 log|dom(r)| + 3), Γ_T = E[Σ σ_n²(x_n)].
- **Cor 4.2.** E[Σ r(x*) − r(x_n)] ≤ β√(TΓ_T) + T·Δ. Δ = E[r(x*) − r(x*_obs)] **기약 후회**(명세 모호성). 앞 항은 √T 학습 가능한 부분, 뒤 항은 선형.
- **식 (1).** Γ_T ≈ Γ로 포화하고 √T − √(T−1) ≈ T^{−1/2}/2를 쓰면 E[r(x_T)] ≈ E[r(x*)] − Δ − T^{−1/2}·β√Γ/2. 논문 스스로 "강한 가정이 필요한 비형식 서술"로 부릅니다(E.1절).
- **4.3절.** r(c) ∈ {0,1}이면 1 − Δ = E[sim^∞(c*_obs,1, c*_obs,2)] (동치류의 충돌 확률). 이동 창 w의 코드로 추정하고 임계값을 넘으면 사용자에게 되묻기.

### 2.3 두 전략의 "비교"

논문에는 **선택 대 재생성의 성공 확률이나 비용을 비교하는 정리가 없습니다.** 선택은 추정량의 정확도(SNR, 편향) 정리이고 재생성은 후회 상계입니다. 둘의 직접 비교는 표 S3(10회 선택 대 10라운드 재생성 대 둘의 결합)과 C.6절(비용)의 실험뿐입니다. 그래서 "교차점" 결론은 논문의 정리가 아니며, 03절에서 이 모형 위에 우리가 얹은 유도(합의 선택의 천장 max π 대 Thompson 천장 Σπ²)로만 다룹니다.

## 3. 실험 (5절, 부록 C·D)

| 항목 | 내용 |
|---|---|
| 데이터 | BigCodeBenchHard 148(BigCodeBench 1,140 중 가장 어려운 것), QiskitHumanEvalSim 143(151 중), LeetCodeDataset 228(2024-07-01 이후), SWE-bench Verified(5.6절) |
| 모델 | Qwen3-235B-A22B-Instruct-2507, Qwen3-Next, Qwen3-Coder-Next, Qwen3.5-397B, GPT-OSS-120B, MiniMax-M2.1, M2.7 (7개) |
| 선택(표 2) | 코드 10개와 테스트 묶음 10개를 독립 생성(m=n=10), 5 시드, 평균 ± SE. 3개 모델 x 3개 데이터 |
| 재생성(그림 3, 표 S2) | 10라운드, 세 조건: 오라클 테스트 피드백(r_hid 알려짐), 자기 테스트 피드백, 자기 테스트 추정 pass@1(r_obs). 피드백은 LLM으로 압축 |
| Δ 추정(5.3, 5.5, 5.6절) | 오라클 격차: BigCode 30.68, Qiskit 16.08, LeetCode ≈0, SWE-bench 5.26(%p). 온라인(충돌 확률): 표 3 |
| QiskitHumanEvalSimX | 오라클 테스트 설명(입출력 예시)을 Gemini 3 Pro로 명세에 추가(5.4절, 그림 4): 첫 라운드 대비 이득 3.21 → 7.13%p |

핵심 수치: 표 2의 Qwen3 BigCode 무작위 27.43, MaxPass soft 35.41, CodeT soft 35.00, MBR-Exec hard 29.32. 그림 3(우리가 그림에서 읽음): 자기 테스트 pass@1 최종 33.11 / 56.22 / 72.11, 오라클 63.78 / 72.31 / 70.96(그림 라벨. 5.3절 본문은 LeetCode 오라클을 72.11로 적어 그림과 맞지 않음), 자기 테스트 추정 24.32 / 39.3 / 57.28 (BigCode / Qiskit / LeetCode). 표 S3: BigCode에서 선택 35.41, 재생성 33.11, 결합 36.22 / Qiskit 63.22, 56.22, 60.84 / LeetCode 25.09, 72.11, 73.42.

공식 코드 정적 확인: `scripts/process_results.py`가 hard/soft 점수를 정의합니다. 상태 벡터 전체(모든 묶음의 칸을 이어 붙인 것)에서 "soft"는 칸 일치 비율, "hard"는 전부 일치입니다(식 3.1의 묶음별 1/|t| 정규화가 아니라 칸 풀링). 오라클 설정은 `provide_tests: true`와 `line_coverage_and_tests` 피드백(정답 테스트의 줄 커버리지와 실패 메시지를 줌)입니다. SNR은 `calculate_correlation_snr.py`에서 격자 부트스트랩 50회의 최종 점수 분산(쌍 유사도 추정량이 아니라 최종 선택 점수의 SNR, 분산 0인 코드 제외, 기하평균)입니다. 04에서 자세히 다룹니다.

## 4. 한계 (저자가 인정한 것과 우리가 본 것)

저자(E.1절, 5.3절): 사후학습이 이론 가정(Thompson 근사)을 깰 수 있음, Eq (1)은 강한 가정, Prop 3.12는 LLM 생성 테스트에서 성립하지 않을 수 있음, 두 모델(GPT-OSS, MiniMax)은 자기 테스트 피드백에 이득이 없음.

우리가 본 것(근거는 03·04):
1. 후보·칸·묶음의 독립성이 필요한 곳과 필요하지 않은 곳이 구분되지 않음. 실제 이득은 독립 모형 예측보다 훨씬 작음.
2. Thm 4.1의 독립 가정이 r ∈ {0,1}, r_hid = r − r_obs의 적용과 양립하지 않음(03 §3.2).
3. Thm 4.1의 β가 실제 크기에서 공허함(β ≈ 218–1,250, 자명 상한 T 대비 수백 배).
4. 기약 후회의 "오라클 격차" 추정은 명세 모호성과 다른 정보(정답 테스트가 기대값을 알려 줌)를 섞음. SWE-bench 5.26%p는 단일 실행이고 500문항 비짝 95% 구간이 [0.03, 10.5].
5. 표 2는 시드 5개의 SE이고 과제 표집 오차를 담지 않음.
6. 선택과 재생성의 비교는 호출·토큰 비용이 다름(재생성 119M 토큰 중 새 생성 17M, C.6절).

## 5. 주장 목록 (04에서 검증)

| 번호 | 주장 | 근거 위치 |
|---|---|---|
| A1 | 선택 휴리스틱은 정답 확률 추정량이고 hard/soft로 통일됨 | 3.4절, 표 1 |
| A2 | soft는 귀납 편향(Thm 3.8)과 SNR 우위(Thm 3.10)로 hard보다 강건 | 3.1–3.2절 |
| A3 | soft가 hard보다 대체로 정확 | 표 2, 표 S6 |
| A4 | MaxPass가 MBR-Exec보다 일관되게 낫다 = 모델이 코드-테스트 보정이 안 됨 | 5.2절, B.1 |
| A5 | 역프롬프트는 문맥 속 Thompson 표집 | 4.1절, C.8 |
| A6 | 기약 후회 Δ가 재생성 성능의 천장 | Cor 4.2, 그림 3 |
| A7 | Δ는 온라인으로 추정 가능, 되묻기 트리거로 쓸 수 있음 | 4.3절, 표 3 |
| A8 | 명세에 입출력 예시를 넣으면 Δ가 줄어 재생성이 잘 됨 | 5.4절, 그림 4 |
| A9 | 이론이 SWE-bench Verified 에이전트까지 확장 | 5.6절, 그림 5 |
| A10 | 쓰는 테스트가 코드만큼 중요함 | 5.3절, C.2 |
