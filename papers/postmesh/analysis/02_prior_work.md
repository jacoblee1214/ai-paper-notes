# 02. 선행 연구와 관계: PostMesh (arXiv:2611.34319)

## 1. 계보

PostMesh는 새 생성 구조가 아니라 **기존 flow 기반 아티스트 메시 생성기(MeshFlow)를 규칙 보상으로 후학습하는 레시피**입니다. 세 갈래를 합칩니다.

1. **아티스트 메시 생성의 흐름.** 자기회귀(AR): PolyGen(ICML 2020), MeshGPT(CVPR 2024), MeshXL, MeshAnything(ICLR 2025), MeshAnything V2(ICCV 2025), BPT, EdgeRunner, Meshtron, FastMesh(3DV 2026), Mesh Silksong(ICLR 2026), QuadGPT(ICLR 2026). Diffusion·flow: PolyDiff(arXiv:2312.11417, 이산 확산), MeshCraft(arXiv:2503.23022), TriFlow(arXiv:2606.20131, 최근접 꼭짓점 벡터장 + 잠재 flow matching), MeshFlow(arXiv:2606.04621, MeshVAE + rectified flow, CVPR 2026 하이라이트), PolyFlow(arXiv:2606.30673), LATO(arXiv:2603.06357), LATO.2(arXiv:2607.10623). 속도는 MeshFlow 이전 흐름의 쟁점이었고(MeshFlow 초록: AR은 추론 비용이 메시 크기에 제곱), 질은 AR이 앞섰습니다.
2. **생성 모델 후학습.** DPO(Rafailov 외, NeurIPS 2023), Diffusion-DPO(Wallace 외, CVPR 2024: 재잡음한 잠재의 노이즈 예측 오차를 로그 우도 대리로 쓰는 쌍별 선호 최적화), RPO(Pang 외, NeurIPS 2024; Liu 외, NeurIPS 2024: 선호 샘플의 우도 항 추가), RAFT(보상 순위로 거른 샘플 SFT), Flow-GRPO(NeurIPS 2025: flow의 ODE를 SDE로 바꿔 GRPO 적용). 3D 쪽: DreamReward(ECCV 2024), DSO(ICCV 2025, 물리 시뮬레이터 피드백), AR 아티스트 메시의 DeepMesh(ICCV 2025, DPO), Mesh-RFT(NeurIPS 2025 스포트라이트, 면 마스크 DPO + 위상 점수, arXiv:2505.16761), QuadGPT(tDPO), Mesh-Pro(CVPR 2026, 온라인 RL).
3. **동시기 flow 3D 후학습.** DHO(arXiv:2610.01233, 2026-10-01: flow matching 3D 메시 생성의 강화학습 "Dynamic Homing Optimization", 음성 궤적마다 양성 목표를 짝지어 속도장을 당김), Flow3D-OPD(arXiv:2609.07137, 다중 교사 온폴리시 증류). PostMesh는 이들을 "밀집 기하(등치면) 생성기"의 후학습으로 구분하고(§2) 자신을 "아티스트 메시 flow 생성기의 첫 후학습"으로 한정합니다.

## 2. 구성 요소별 출처

| 요소 | 출처 | PostMesh의 변형 |
|---|---|---|
| 기반 모델, 28단계 ODE, MeshVAE | MeshFlow(Li 외, 2606.04621) | geometry mode, 어댑터만 학습 |
| 시간 이동 σ = 3u/(1+2u) | 시간 이동 함수 s·u/(1+(s−1)u)와 같은 형태(s = 3). 이 저장소의 SD3 분석(`sd3_rectified_flow/`)이 공식 코드의 shift 3.0을 확인 | 후학습 잡음 수준 표본기로 사용 |
| 재잡음 후 예측 오차를 우도 대리로 | Diffusion-DPO(2024) | 입력당 (ε, σ) 하나를 승자·패자가 공유, 항목 평균 MSE, T·ω(λ_t) 가중 없음 |
| 기준 모델 대비 마진 d_j | DPO, Diffusion-DPO의 ℓ_θ − ℓ_ref | 같음 |
| 승자 우도 항(γ ℓ_θ(w)) | RPO(Pang 외; Liu 외 2024) | γ = 1.0, 효과는 "확립되지 않음"(§3.4.5) |
| 위상 점수 TS | Mesh-RFT(2505.16761)의 위상 점수 | 보상 항 + 평가 지표 |
| 사각형 고리·띠 QS | QuadGPT, Mesh-Pro의 quad ring, line 아이디어 | 식 (3)으로 새로 정의 |
| 여러 패자와 가중 ω | 쌍별 DPO를 여러 패자로 확장(저자) | 보상 격차 비례 가중, 게이트 실패는 1 |
| 그룹 안에서 상대 게이트 | 논문은 출처를 적지 않음(그룹 상대 기준은 GRPO 계열과 같은 발상이라는 것은 우리 추정) | 표 4의 규칙 기반 게이트 |
| LoRA | Hu 외(ICLR 2022) | rank 32, α 64, 96개 모듈 |
| 실루엣·깊이 일치 | 렌더 기반 일치 손실의 보상화 | 8시점 고정 카메라 |
| VLM 판정 | 논문은 출처를 적지 않음(VLM을 판정자로 쓰는 일반 관례) | Claude Opus 5.5, 두 순서 판정 |

## 3. 가까운 대안과 차이

- **Mesh-RFT(M-DPO, 면 마스크):** 정책이 AR이라 토큰 우도가 있고 면 단위 마스크로 신용 할당을 합니다. PostMesh의 정책은 flow라 우도가 없어 Diffusion-DPO의 오차 대리를 쓰고, 신용 할당은 객체 단위입니다.
- **Flow-GRPO:** 온라인 롤아웃 + SDE 변환으로 그룹 상대 이점을 씁니다. PostMesh는 ODE 샘플러를 그대로 두고 오프라인에 가까운 라운드(라운드당 16샘플 수집 후 갱신)로 돌립니다. 두 방법의 직접 비교는 표 2의 한 행이지만 설정이 적혀 있지 않습니다(03 §8).
- **DHO(arXiv:2610.01233):** 음성 샘플마다 양성 목표 속도장을 지정하는 순방향 RL. 3D 메시 생성의 flow RL이라는 점에서 가장 가깝고, 이 논문은 DHO를 밀집 기하 대상으로 구분합니다. 같은 기반 모델·평가로 비교한 것은 아니어서 "첫 후학습" 주장은 "아티스트 메시 flow 생성기"로 제한해야 안전합니다(04 C1). 우리는 DHO 본문을 읽지 않았고 초록만 확인했습니다.
- **TriFlow, PolyFlow, LATO 계열:** 후학습이 아니라 표현과 생성 구조의 개선입니다. PostMesh는 이들 위에도 얹을 수 있는 직교 방법입니다(저자가 시험하지는 않음).

## 4. 이 저장소의 다른 분석과의 관계

- `sd3_rectified_flow/`: rectified flow의 시간 분포, 이동(shift). PostMesh의 σ = 3u/(1+2u)는 같은 이동 함수의 s = 3이고, 후학습 잡음 수준의 선택은 이 분석의 "시간 분포가 손실 값 비교를 막는다"는 논점과 이어집니다(03 §4).
- `classifier_free_guidance/`: PostMesh는 "guidance 1.0"(표 3)이라 CFG가 꺼져 있습니다. 공개된 MeshFlow 코드는 guidance가 1이 아니면 배치를 둘로 늘려 조건·무조건을 모두 계산하며, geometry mode에서는 두 조건이 둘 다 영 벡터라 같은 계산이 반복됩니다(04 D2).
- `trace_reward_hacking/`, `reward_hacking_bench/`, `hack_verifiable_envs/`: 보상 해킹 일반론. PostMesh에는 "보상이 계산하는 지표"와 "정답 메시 대비 지표"를 분리한 평가가 있어(부록 F) 이 저장소의 보상 해킹 점검과 같은 질문을 하지만, 정답 아티스트 메시 자체의 지표가 없고 항별 해킹 시험이 없습니다(03 §5).
- `meanflow/`: flow 계열 생성기의 다른 가속(한 스텝)입니다. PostMesh의 속도 이득은 AR 대 flow의 이득이지 단계 수 감소가 아닙니다(28단계 유지).
- DPO 자체의 분석은 아직 이 저장소에 없습니다(읽을 논문 목록 67번, 구현 모드 대기). 03 §3의 유도는 그 분석을 대신하지 않고 PostMesh의 식에 한정합니다.
- 이 저장소 밖(읽기만): 이웃 저장소의 로봇 flow 정책 강화학습 분석(`flow_policy_gradients`, `flowdpg`)이 flow 정책 후학습의 같은 쟁점(우도 없는 정책에서의 정책 경사 대 선호 대리)을 다룹니다.

## 5. 자료 표

| 항목 | 값 | 확인 |
|---|---|---|
| PostMesh 코드·프로젝트 페이지·체크포인트 | 찾지 못함(논문에 링크 없음, arXiv abs 페이지에 링크 없음, `gh api` 저장소 검색에서 해당 없음) | 2026-12-10 |
| MeshFlow 공식 코드 | github.com/facebookresearch/meshflow, 별 549, 마지막 push 2026-09-02, 크기 약 0.5 MB(clone 1.3 MB), 커밋 `55f56f60e1bbf98d1c1991670ac998094d5f59ae`(2026-06-05) | `gh api`, 얕은 clone, 정적 읽기만 |
| MeshFlow 라이선스 | FAIR Noncommercial Research License v1(LICENSE 첫 줄 확인, GitHub는 NOASSERTION으로 표시) | 비상업 연구용 |
| MeshFlow 체크포인트 | README가 `ckpt/meshflow/{config.yaml, model.pth}`를 받으라고 함(크기 미확인, 받지 않음) | |
| MeshFlow 프로젝트·데모 | mesh-flow.github.io, Hugging Face Space facebook/meshflow(README 기준) | |
| MeshFlow 논문 | arXiv:2606.04621(v2, 2026-06-15), CVPR 2026 하이라이트(arXiv comment), CC BY 4.0 | arXiv abs |
| Objaverse | 학습·평가 객체의 출처. 이 분석은 받지 않음 | |
