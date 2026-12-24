# 01. 논문 분석: OVGGT

*OVGGT: O(1) Constant-Cost Streaming Visual Geometry Transformer* (Si-Yu Lu, Po-Ting Chen, Hui-Che Hsu, Sin-Ye Jhong, Wen-Huang Cheng, Yung-Yao Chen; 국립대만대, 국립대만과학기술대). arXiv:2603.05959, cs.CV. 분석일 2026-12-24.

## 0. 판본, 학회, 라이선스

- **분석 판은 v3**(2026-04-29, 15쪽 본문 + 부록)입니다. v1(2026-03-06)과 v2(2026-03-09)도 받아 텍스트를 비교했습니다. **모든 표·수치·식·문장이 같고** 참고문헌만 다릅니다. v2는 v1과 arXiv 도장 날짜 한 줄만 다릅니다. v3는 Evict3R 인용을 바꿨습니다(v1·v2 [9]는 arXiv:2507.14890인데 이 번호는 NiPS3 반강자성체 논문이고, v3 [17]은 Mahdi 외, arXiv:2509.17650 "Evict3R: Training-Free Token Eviction for Memory-Bounded Streaming Visual Geometry Transformers"로 맞습니다). 인용 번호가 줄줄이 밀렸을 뿐 본문 주장은 그대로입니다.
- **v3에도 남은 인용 오류:** 베이스라인 StreamVGGT [45]를 "Chuanxia Zheng and Andrea Vedaldi, arXiv:2507.11116"로 적었는데 이 번호는 해파리 종 식별 논문입니다. 실제 StreamVGGT는 Zhuo, Zheng, Guo, Wu, Zhou, Lu의 "Streaming 4D Visual Geometry Transformer", arXiv:2507.11539입니다(arXiv API로 확인, 2026-12-24). 이 논문을 인용할 때 StreamVGGT를 같이 인용한다면 번호를 바로잡아야 합니다.
- **학회: ECCV 2026 스포트라이트.** 공식 가상 사이트 `https://eccv.ecva.net/virtual/2026/poster/3719`를 2026-12-24에 열어 확인했습니다. 제목이 같고 저자 6명이 arXiv와 같으며 "Spotlight presentation: Spotlight Session: Geometry, Localization, Matching & Motion", 포스터 2026-09-11 ExHall #183, 초록 끝에 `github.com/VAISR/OVGGT`가 적혀 있습니다. 프로시딩(Springer) 판은 아직 없어 arXiv 판으로 인용합니다.
- **라이선스:** arXiv abs의 라이선스는 `nonexclusive-distrib/1.0`입니다(CC BY 아님). 그래서 **논문 그림은 게시하지 않습니다**. 원문 PDF는 34 MB라 gitignore합니다. 분석 판 PDF에 출판사·회사 저작권 고지는 없습니다.
- 코드: `github.com/VAISR/OVGGT`(별 60, 마지막 push 2026-09-02, GitHub 라이선스 NOASSERTION, `LICENSE.txt`는 "StreamVGGT is licensed under CC BY-NC-SA 4.0"이라고 적음). 가중치는 StreamVGGT 체크포인트를 그대로 씁니다(학습 없음).

## 1. 문제

VGGT류는 모든 프레임 사이에 전역 어텐션을 하므로 길이에 제곱으로 비용이 늘고 오프라인입니다(논문 §1: VGGT가 80 GB에서 약 300프레임). StreamVGGT는 전역 어텐션을 시간 인과로 바꾸고 이전 프레임의 K, V를 모두 보관해 프레임당 한 번만 처리하지만 **KV 캐시가 선형으로 커집니다**(식 2). 논문은 518x392(프레임당 M = 1,041 토큰)에서 100프레임이 약 10 GB, 프레임당 어텐션 비용이 O(M·|C_t|)로 늘어난다고 적습니다(§3.1). OVGGT의 목표는 캐시를 고정 예산 B로 묶어 프레임당 저장·계산을 길이와 무관하게 만드는 것입니다.

## 2. 방법 (학습 없이 StreamVGGT 추론에 끼워 넣음)

1. **Self-Selective Caching (SSC, §3.2).** 각 전역 층에서 현재 프레임 토큰의 중요도를 **FFN 잔차의 크기** s_i^(l) = ||λ2 · FFN(LN(h_i))||2로 정합니다(식 3–5). FlashAttention은 어텐션 가중치를 내놓지 않기 때문에 이미 계산한 FFN 출력을 쓴다는 것이 핵심입니다("추가 비용 0").
   - **활성 평활화(식 6):** 2D 점수 지도를 가우시안으로 평활(S̃ = α·(G∗S) + (1−α)·S, α = 0.5). 정성 근거 그림 4.
   - **하이브리드 점수(식 7):** 과거 토큰은 키의 코사인 다양성 d_i = 1 − cos(k_i, k̄)([43] InfiniteVGGT를 따름), 현재 토큰은 FFN 점수를 각각 min-max 정규화하고 β = 0.5로 섞습니다.
   - **층별 예산:** B = Σ_l B^(l)이고 층 예산은 키 다양성에 비례해 나눕니다([43]).
   - 보호 집합 P를 뺀 나머지에서 상위 B^(l) − |P|개를 남깁니다(식 8).
2. **Dynamic Anchor Protection (DAP, §3.3).** (a) 첫 프레임의 모든 토큰 M개를 영구 보호(전역 초기 앵커, 좌표계 원점), (b) 이전 앵커의 3D 점을 현재 시점에 투영해 이미지 안에 들어오는 비율 ρ_t가 τ = 0.2 아래로 떨어지고 마지막 등록 뒤 100프레임 이상이면 새 앵커를 등록하고 점 신뢰도 상위 η = 5% 토큰만 보호, 최대 K_max = 3개를 FIFO로 유지. 보호 토큰 수는 |P| ≤ M + K_max·⌈η·N_p⌉(식 9).
3. **기본 설정(§3 끝, §4):** B = 200K 토큰, α = β = 0.5, τ = 0.2, η = 0.05, K_max = 3, 해상도 518x392, 단일 RTX 5090 32 GB. 카메라 헤드의 캐시도 같은 방식으로 묶습니다(부록 C).
4. **"O(1)"의 정의(§3.1 끝, §4.3):** "프레임당 어텐션 비용 O(M·|C_t|)를 O(M·B)로 묶어 **시퀀스 길이에 대해 상수**". 결론은 "constant memory and compute regardless of sequence length"입니다. 이 문구의 범위는 `03` §2에서 다시 계산했습니다.

## 3. 실험과 결과 (표 번호는 v3)

| 표·그림 | 내용 | 핵심 수치(논문) |
|---|---|---|
| 표 1 | 7-Scenes(200/500/1000프레임), NRGBD(100/300/500프레임) 재구성, Acc·Comp·NC 평균·중앙값 | OVGGT가 대부분 칸에서 최고, StreamVGGT는 200프레임 넘으면 OOM |
| 표 2 | ETH3D(야외), Long3D(최대 10,000프레임) 전체 시퀀스 | Ours200과 Ours400(예산 400K) 둘 다 보고 |
| 표 3 | Bonn, KITTI 영상 깊이(100/300/500프레임) Abs Rel, δ<1.25 | KITTI에서 큰 차이 |
| 표 4–7 | 예산 B, 평활 α, 하이브리드 β, 앵커 ablation | B = 200K, α = β = 0.5 선택 |
| 그림 1, 6 | 200프레임 FPS·VRAM, 길이별 FPS·VRAM | OVGGT 14.20 FPS, 예약 10.1 GB(StreamVGGT 3.65 FPS, 30.7 GB) |
| 표 S1 | TUM-Dynamic, ScanNet ATE(100–1,000프레임) | OVGGT가 대부분 최고 |
| 표 S2, 그림 S1 | 퇴출 기준 비교(어텐션 가중치, q·k, FFN 잔차), 랜덤 퇴출 | FFN 잔차가 q·k보다 좋고 어텐션 가중치와 비슷 |
| 표 S3 | K_max | 3 선택 |

## 4. 논문의 한계 서술

결론과 부록 E: 단일 패스 인과 파이프라인의 한계로 **기하 오차가 단조 누적하고 되돌릴 수 없다**. 그림 S2가 t = 100에서 500으로 갈 때 구조 경계의 어긋남이 늘어나는 실패 사례입니다. 해법으로 "미니 배치 전역 추정 + 주기적 가벼운 전역 정제"를 제안합니다.

## 5. 주장과 근거 위치

| # | 주장 | 위치 | 검증은 |
|---|---|---|---|
| C1 | 학습 없이 메모리·계산을 고정 예산으로 묶는다("O(1)") | §3.1, §4.3, 그림 6 | `03` §2, `04` C1 |
| C2 | 전체 캐시(StreamVGGT)가 정확도의 상한이 아니다 | §4.1, 부록 A, 그림 S1 | `03` §3, `04` C2 |
| C3 | 7-Scenes, NRGBD, ETH3D, Long3D에서 SOTA, 이득은 길이가 길수록 커진다 | §4.1, 표 1, 2 | `03` §1, §3 |
| C4 | 영상 깊이에서 가장 낫다 | §4.2, 표 3 | `03` §4 |
| C5 | FFN 잔차가 기하 중요도의 좋은 대용이다 | §3.2, 부록 D, 표 S2 | `03` §5, `04` C4 |
| C6 | 평활화, 하이브리드, B = 200K가 최적이다 | §5, 표 4–6 | `03` §5 |
| C7 | DAP가 장거리 드리프트를 억제한다 | §5, 표 7, S1, S3 | `03` §6, `04` C5 |
| C8 | 자세 추정도 길이가 길수록 안정적이다 | 부록 B, 표 S1 | `03` §6 |
