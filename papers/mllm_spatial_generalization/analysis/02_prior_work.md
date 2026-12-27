# 02. 계보와 자료: CA-MLLM (arXiv:2603.06704)

## 1. 계보

| 흐름 | 대표 작업 | 이 논문과의 관계 |
|---|---|---|
| 점 구름 입력 3D MLLM | 3D-LLM, Chat-Scene, LL3DA, LLaVA-3D | 3D 데이터가 적다는 이유로 이 논문이 떠나는 쪽(2절) |
| RGB 전용 공간 MLLM | SpatialVLM, SPAR, VG-LLM, Qwen2.5-VL 미세조정 | 이 논문이 비판하는 대상이자 기준선(VG-LLM-4B) |
| 기하 인코더를 MLLM에 붙임 | VG-LLM(VGGT 특징), Spatial-MLLM | 이 논문의 기반 구조. 기하 특징은 이미 들어 있음 |
| 카메라 조건 단안 미터법 깊이 | Metric3D(입력을 가상 카메라로 정규화), UniDepth(내재 행렬 조건·추정) | 핵심 영감(2절). 이 논문은 UniDepth v2를 사전 모듈과 내재 행렬 추정기로 씀 |
| 카메라 광선 표현 | 광선 임베딩(광선 조건 확산, 광선 기반 자세 추정), Plücker 좌표 | 4.2절의 광선 임베딩과 같은 계열이나 논문은 이 계보를 인용하지 않음 |

핵심 아이디어(카메라 내재 행렬을 토큰 조건으로 주고 내재 행렬을 증강으로 흔든다)는 단안 깊이의 UniDepth·Metric3D에서 가져온 것이고, 새로운 점은 그것을 **MLLM의 공간 접지 과제로 옮기고 리사이즈 실패를 진단 실험으로 보인 것**입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 기준 모델 | VG-LLM-4B(arXiv:2505.24625) = Qwen2.5-VL-3B + VGGT-1B | 공개 코드는 VG-LLM 코드에서 파생(README 감사 문구) |
| 기하 사전 | UniDepthV2(arXiv:2502.20110), 사전학습 RGB-D 1천만 쌍 이상(논문 서술) | 공개 코드는 ViT-B 14 판을 동결해 추론 때마다 실행 |
| 광선 임베딩 | Vaswani 외의 사인 임베딩에 학습 MLP를 더한 모듈 | 코드는 광선이 아닌 (u−c_x)/100 같은 입력을 씀(`04` D1) |
| 증강 | 리사이즈, 이동, 패딩·자르기 | 배율 U(0.5, 1.5), 증강 확률 0.75는 코드에만 있음(`04` D5) |
| 평가 | 3D 검출 F1@0.25(ScanNet), ScanRefer 접지, SPAR-Bench, VSI-Bench, CV-Bench-3D, BLINK | 3D 검출 평가는 클래스 평균 F1(코드, `04` D7) |

## 3. 가까운 대안과의 차이

- **Metric3D식 정규화:** 모든 영상을 공통 가상 카메라로 리사이즈하면 카메라 비인식 모델도 리사이즈 실험에서 원리상 크게 회복될 것으로 예상됩니다(측정되지 않았습니다). 저자는 MLLM에서는 유효하지 않은 토큰이 많아지고 정확한 내재 행렬이 필요해 비현실적이라고 기각하지만(4절 서두) 그 비용도 효과도 측정하지 않았습니다.
- **증강만(카메라 비인식):** 표 5의 "증강만"(+2.9)이 이 대조군에 가장 가깝지만 ×1.2 한 배율의 단일 학습입니다. 증강만으로는 카메라 정보가 입력에 없어 모델이 배율을 영상 단서(패딩 테두리, 장면 구조)에서만 추정해야 합니다.
- **같은 문제의 다른 해법:** 3D 기초 모델의 기하 토큰을 VLM에 어떻게 융합하는지는 `geometry_matter/`가 다룹니다. 단안 기초 모델의 기하 모호성을 층별로 탐침한 `one_scene_two_depths/`는 "하나의 장면에 두 깊이"라는 같은 문제의식을 모델 쪽에서 봅니다.

## 4. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `vggt/` | 기하 인코더(VGGT-1B)의 구조·비용·라이선스(원 체크포인트 CC BY-NC 4.0). CA-MLLM 추론은 VGGT와 UniDepth를 모두 실행함 |
| `geometry_matter/` | 같은 VG-LLM 기반 위에 기하 토큰 융합을 개선한 논문. VSI-Bench 과제별 문항 수(총 5130)를 이 폴더 `03`의 표본 오차에 가져다 씀 |
| `one_scene_two_depths/` | 단안 깊이 모델의 기하 모호성 탐침. 이 논문의 "모호성" 서술과 같은 질문을 모델 내부에서 확인 |
| `spatiolm/` | 일반 물리 공간 지능 VLM. 같은 벤치마크 군(VSI-Bench 등) 비교 |
| `qwen25_vl/` | 기준 MLLM. 학습된 Qwen2.5-VL의 절대 좌표 접지 설계 |
| `depth_anything_v2/`, `depth_anything_3/`, `dust3r/` | 단안 깊이·기하 기초 모델의 대안. 이 논문은 이들 대신 UniDepth v2를 씀 |
| `cambrian1/` | CV-Bench의 출처 |

## 5. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| CA-MLLM 공식 코드 | github.com/Vegetebird/CA-MLLM | MIT(GitHub 판정). 단 `LICENCE` 문구가 다른 프로젝트(Martinez 외 2016)의 MIT 저작권 줄임 | 31 | 2026-03-17 | 커밋 `b59a219add30b268f9e9850580330233315363b1`, clone 6.4 MB. 정적으로만 읽음. 공개 본문에 코드를 넣지 않음 |
| 공식 코드가 번들한 UniDepth | github.com/lpiccinelli-eth/UniDepth | GitHub 판정 NOASSERTION | 1,303 | 2025-05-18 | 라이선스 확인 필요(이 폴더에서 확인하지 않음) |
| VGGT | github.com/facebookresearch/vggt | NOASSERTION(원 체크포인트 CC BY-NC 4.0) | 14,845 | 2026-05-19 | `vggt/` 분석 참조 |
| 주석·체크포인트 | huggingface.co/Vegetebird/CA-MLLM | 확인하지 않음 | | | 학습·평가 주석 파일과 모델. 3D 검출 평가 주석 8개(61 MB)만 받아 집계함(`04` §5), 나머지 받지 않음 |
| 논문 | arxiv.org/abs/2603.06704 | CC BY-SA 4.0 | | | v1 |

공식 코드는 평가 코드(`src/lmms_eval/tasks/scannet_resize/utils.py`), 증강(`src/qwen_vl/data/utils.py`), 카메라 임베딩(`src/qwen_vl/model/camera_utils.py`, `modeling_qwen2_5_vl.py`)을 포함합니다. 학습 데이터 주석과 체크포인트는 HF에 있고 저장소에는 없습니다. `04`에 논문과 코드의 대조 D1–D12를 적었습니다.
