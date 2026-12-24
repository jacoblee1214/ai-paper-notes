# 02. 계보와 관련 연구, 자료 표

## 1. 계보

"이미지로 생각하기"(영역을 골라 확대하고 그 위에서 추론)는 영역을 **어떻게 지정하느냐**로 갈립니다. NV-CoT는 그 축에서 세 번째 칸을 채웁니다.

| 영역 지정 방식 | 대표 | 학습 | NV-CoT와의 관계 |
|---|---|---|---|
| 텍스트 좌표 토큰 + crop 도구 | Visual CoT(Vis-CoT, NeurIPS 2024), RAP, DeepEyes(ICLR 2026), UV-CoT(ICCV 2025) | SFT 또는 RL | NV-CoT의 직접 기준선이자 백본. SFT는 Vis-CoT, RL은 DeepEyes 위에 헤드를 얹음 |
| 패치·잠재 인덱스 | LVR(ICLR 2026, 시각 임베딩 공간 추론), PaDT(ICLR 2026, 패치 인덱스 생성) | RL 계열 | 고정 격자에 묶인다는 것이 NV-CoT의 반대 논거 |
| 탐색 기반 | DyFo(훈련 없음), ZoomEye(참고문헌 제목은 트리 기반 이미지 탐색, 논문 표는 SFT 계열로 분류) | 없음 또는 SFT | ZoomEye가 V* 전체와 속성 열에서 NV-CoT(RL)보다 높음(`03` §1) |
| **연속 수치 좌표** | **NV-CoT** | SFT(ℓ22, ℓ1), RL(가우시안·라플라스 정책) | 텍스트 토큰을 연속 헤드로 대체 |

구성 요소별 출처:

- **GRPO와 결과 보상:** DeepSeekMath(Shao 외, 2025, ICLR)의 GRPO, DeepSeek-R1(`../deepseek_r1/`)의 규칙 보상 계열. 보상 구조(정답 + 형식 + zoom 보너스)는 DeepEyes에서 가져왔다고 §3.3이 적습니다.
- **연속 행동 정책 + 닫힌 식 비율:** 연속 제어 RL의 가우시안 정책(표준). 라플라스는 ℓ1 회귀가 ℓ2보다 견고하다는 키포인트·박스 회귀 문헌(논문 참고문헌 36, 37)에서 동기를 얻었다고 서술합니다.
- **회귀 대 분류로 좌표 맞히기:** 박스 회귀의 ℓ1 대 ℓ2, 좌표를 토큰으로 두는 PaliGemma류 `<loc>` 토큰(`../paligemma/`)이 반대 극입니다. NV-CoT는 PaliGemma식 "위치 토큰" 설계의 대안으로 읽을 수 있습니다.

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../qwen2_vl/` | NV-CoT RL 백본(Qwen2.5-VL)의 선조. 가변 해상도와 절대 좌표 계열 출력이 V*·HR-Bench류 고해상도 평가가 중요해진 배경입니다. 공개 코드는 Qwen3-VL을 씁니다(`04` D1) |
| `../paligemma/` | 좌표를 이산 위치 토큰으로 두는 설계. NV-CoT가 비판하는 쪽의 대표 사례 |
| `../cambrian1/` | 비전 중심 벤치마크와 인코더 비교. "시각 능력을 따로 재는" 평가 관점의 대조. V*·HR-Bench는 CV-Bench 같은 비전 중심 평가와 같은 성격이지만 문항이 수백 개 규모입니다 |
| `../eyes_wide_shut/` | MLLM의 시각 실패 패턴(MMVP 150쌍). zoom-in이 해결하는 실패의 종류가 무엇인지 분류할 때 대조 |
| `../llava/`, `../prismatic_vlms/` | SFT 백본(LLaVA 계열)과 VLM 설계 공간 비교 방법 |
| `../lvlm_attention_sinks/`, `../vit_registers/` | 시각 토큰의 고노름·sink 현상. 영역 선택이 토큰 선택과 어떻게 다른지(crop 재인코딩 대 토큰 가중) 논의할 때의 대조 |
| `../dead_salmons/` | 통제(영점·무작위 헤드, 무작위 영역) 없이 개입 효과를 주장하는 문제의 관점. 이 논문에서 무엇이 빠졌는지 `04` C5에 적음 |
| `../eval_error_bars/`, `../little_power/`, `../statistical_precipice/`, `../quantifying_variance/` | 문항 수 191·400·800 위에서의 비교를 어떻게 검정할지의 방법 근거(`03` §2–§3) |


## 3. 가까운 대안과 아직 비교되지 않은 것

- 텍스트 좌표를 유지하되 **숫자 토큰 설계**만 바꾸는 방법(자릿수별 토큰, 보조 회귀 손실). NV-CoT의 "연속 헤드가 필요하다"는 주장의 직접 대조인데 논문에 없습니다.
- 텍스트 박스를 **기하 보상**(IoU 기반 보상)으로 RL하는 방법. 결과 보상만 쓰는 DeepEyes와 달리 박스 보상이 있으면 연속 헤드의 이득이 줄 수 있습니다. 논문에 없고, 공개 코드의 박스 정밀도 진단(`iou_metrics.py`)은 보상에 쓰이지 않습니다(`04` D11).
- 오라클 박스(V* 주석 상자)로 crop하는 **상한**, 무작위·중앙 crop **하한**. 영역 선택이 최종 정확도에 기여할 수 있는 폭을 알려 줍니다.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| arXiv | `https://arxiv.org/abs/2602.23959` | **CC BY 4.0** | | v2 2026-10-15 | 분석 판 v2(23쪽, 10.4 MB) |
| 프로젝트 페이지 | `https://kesenzhao.github.io/NV-CoT/` | | | | 코드 링크 확인용으로만 읽음 |
| 공식 코드 | `https://github.com/kesenzhao/NV-CoT` | **Apache-2.0** | 18 | 2026-10-15 | 크기 1,082 KB. 커밋 7개. 분석 시점 해시 `20c45eb34af5af83b0b005003d138d54662b39ec` |
| HF 체크포인트 8B | `kesenZhaoNTU/NVCoT-Qwen3-VL-8B-Joint-GRPO-Step32` | Apache-2.0 | | 2026-10-08 | 17.6 GB(받지 않음). 이름의 Step32는 GRPO 32 step 체크포인트를 뜻함 |
| HF 체크포인트 2B | `kesenZhaoNTU/NVCoT-Qwen3-VL-2B-Joint-GRPO-Step32` | Apache-2.0 | | 2026-10-07 | 8.5 GB(받지 않음) |
| 학회 | NeurIPS 2026 구두, 포스터 150085, OpenReview `kqCpiR360C` | | | | 공식 목록 2026-12-24 확인 |

- 코드는 `repo/`(gitignore)에 `--depth 1`로 받아 정적으로만 읽었고 실행하지 않았습니다.
- 코드에 **훈련 데이터, 결과 파일, 문항별 예측, SFT 코드, HR-Bench·MMMU-Pro 평가 코드는 없습니다**(`04` D7, D9). 그래서 쌍 검정과 표 재현은 못 했습니다.
- README가 가리키는 `THIRD_PARTY_NOTICES.md`와 `baseline_utils.py`가 읽는 `metadata/vstar_fingerprints.json`이 저장소 트리에 없습니다(`04` D9).
