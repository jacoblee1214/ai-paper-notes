# 02. 선행 연구와 관계 (LearnPruner)

## 1. 계보 (논문 §2.2 기준, 인용 판은 논문의 참고문헌)

| 갈래 | 방법 | 중요도 기준 | 가지치기 위치 | 학습 |
|---|---|---|---|---|
| LLM 어텐션 | FastV(ECCV 2024) | 다른 모든 토큰이 받은 평균 어텐션 | LLM 2번째 층 | 없음 |
| | PyramidDrop | 층이 깊을수록 중복이 늘어남을 이용한 계층적 가지치기 | 여러 층 | 없음 |
| | SparseVLM(ICML 2025) | 텍스트→비전 어텐션, 행렬 랭크로 비율 조정 | LLM 안 | 없음 |
| 인코더 뒤 | VisPruner(ICCV 2025) | [CLS] 어텐션(attention shift·dispersion을 이유로 LLM 어텐션을 피함) | 인코더 뒤 | 없음 |
| | VisionZip(CVPR 2025) | [CLS] 어텐션 + 토큰 병합 | 인코더 뒤 | 없음(‡ 변형은 연결기 미세 조정 20.9M) |
| 다양성 | DivPrune(CVPR 2025), DART | 특징 유사도로 중복 최소화 | 인코더 뒤, 초기 층 | 없음 |
| 학습형 | ATP-LLaVA(CVPR 2025) | 인스턴스별 임계값 예측 | LLM 층 | 있음 |
| | TwigVLM | LLM 얕은 층에 디코더 블록을 덧붙임, 자기 추측 디코딩 | 얕은 층 | 있음(610M) |
| | Dynamic-LLaVA | 학습된 중요도 예측기 | 여러 곳 | 있음 |
| | **LearnPruner** | 1단계 LPM 점수 + 다양성, 2단계 12층 텍스트 어텐션 | 인코더 뒤 + 12층 | LPM 0.53M |

- 구성 요소별 출처: LPM과 STE 마스킹은 DynamicViT(Rao et al., 2021)와 Dynamic-LLaVA(식 6의 어텐션 마스킹은 Rao의 방식을 따름, 부록 A.1), 다양성 토큰은 DivPrune, 실험 설계의 "층별 어텐션 맵을 미리 구해 두 번째 층에서 가지치기"는 TwigVLM(§3.2), 두 단계는 VisionZip의 인코더 뒤 가지치기와 FastV·SparseVLM의 LLM 안 가지치기를 합친 것입니다. 새로움은 구성 요소가 아니라 **조합**과 "텍스트 어텐션은 shift에 강하다"는 관찰입니다.
- 후속: `LearnPrunerV2`(arXiv:2610.36986, ACM MM 2026, 같은 저자)가 모든 층에 학습 모듈을 넣고 "계단형 중복 패턴"과 층별 고정 예산(BDP)을 제안하며 LLaVA-v1.5에서 77.8% 제거 시 99.8%를 주장합니다(초록만 확인, 분석하지 않음). LearnPruner의 두 단계 "휴리스틱"을 완전 학습형으로 바꾼 것으로 읽힙니다.

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `matryoshka_mm/`(159) | 같은 질문("시각 토큰 수를 어디서 정하나")의 다른 답. M3는 학습 때 겹쳐 두고 추론 때 입도를 고르며, LearnPruner는 이미지·질의에 따라 토큰을 고릅니다. 둘 다 단일 실행 표이고 시드가 없습니다. 효율 주장의 점검법(산술 일치, 고정 오버헤드, 무릎)이 같은 틀로 적용됩니다(03 §6). |
| `honeybee/`(156) | 연결기에서 토큰 수를 줄이는 학습 설계(C-Abstractor). LearnPruner는 연결기 앞에서 선택(제거)하고 Honeybee는 연결기가 압축(요약)합니다. |
| `lvlm_attention_sinks/` | V-sink(ViT에서 온 sink)가 [CLS] 어텐션을 오염시킨다는 LearnPruner의 관찰 1과 같은 현상을 개입 실험으로 다룹니다. 그 분석은 sink 토큰이 장면 속성을 담는다고 보므로, 어텐션이 높은 토큰을 "저정보 아티팩트"로만 보는 LearnPruner의 해석과 긴장 관계가 있습니다(05 §1). |
| `streamingllm/`, `attention_sink_emerges/`, `massive_activations/`, `vit_registers/` | sink와 고노름 토큰의 기원. LearnPruner는 register 논문(Darcet 외)을 현상의 근거로만 인용하고 sink 토큰 자체를 측정하지 않습니다(고노름 여부를 확인한 그림 없음). |
| `llava/`, `cambrian1/`, `qwen2_vl/`, `qwen25_vl/` | 대상 VLM. 표 4의 Qwen2.5-VL은 동적 해상도라 "1,280토큰"은 명목 평균입니다(03 §6). |


## 3. 자료 표

| 자료 | 주소 | 라이선스 | 상태 |
|---|---|---|---|
| 논문 | arXiv:2604.23950v2 | arXiv 비독점 배포(`nonexclusive-distrib/1.0`, 2026-12-26 확인) | 그림 게시 불가 |
| 공식 코드·체크포인트 | 없음(논문은 공개 예정이라고만 서술) | - | `gh search repos/code LearnPruner`로 공식 저장소를 찾지 못함(2026-12-26) |
| 제3자 구현 | `OnePunchMonk/vlm-evaluation-harness`의 `learnpruner.py` | Apache-2.0, 별 1, 마지막 push 2026-09-05 | 공식 아님, 읽지 않음 |
| 학회 | ICLR 2026 id 10010731, OpenReview `Dxb6gBJHby` | - | 확인 |
