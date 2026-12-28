# 02. 계보와 관련 연구: Grounding DINO

## 1. 이름이 비슷한 다른 계열과 구분

"DINO"가 들어간 논문이 이 저장소에 셋 있고 서로 다른 계열입니다.

| 폴더 | 논문 | 계열 | Grounding DINO와의 관계 |
|---|---|---|---|
| (이 폴더) | Grounding DINO (2303.05499) | **검출기 DINO**(DETR 계열) + 접지 | DINO(2203.03605, "DETR with Improved deNoising anchOr boxes")의 이름을 가져왔고 구조를 확장합니다 |
| `dino/` | Emerging Properties in Self-Supervised ViT (2104.14294) | **자기 증류** 자기지도 학습 | 이름만 같습니다. 센터링·샤프닝, 교사 EMA는 Grounding DINO에 없습니다 |
| `dinov2/` | DINOv2 (2304.07193) | 자기지도 시각 특징 | 이름만 같습니다. Grounding DINO의 영상 백본은 Swin이고 DINOv2를 쓰지 않습니다 |

검출기 DINO(Zhang 외 2022)는 DAB-DETR의 동적 앵커 박스, DN-DETR의 질의 노이즈 제거, 대조 노이즈 제거, 혼합 질의 선택, 두 단계 상자 정제를 합친 DETR 계열입니다. 자기 증류 DINO와 달리 **지도 학습 검출기**입니다. 인용할 때 "DINO"만 쓰면 둘이 섞이므로 `DETR-DINO`나 `DINO (Zhang et al.)`로 구분해야 합니다.

## 2. 계보

```
DETR (2020) → Deformable DETR → DAB-DETR → DN-DETR → DINO (2022)  ──┐
                                                                   ├→ Grounding DINO (2023)
CLIP류 영상-텍스트 정렬 → ViLD, RegionCLIP, OV-DETR  (CLIP 의존)       │
MDETR → GLIP (구절 접지로 검출 재정의) → GLIPv2  ─────────────────────┘
```

### 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문이 한 일 |
|---|---|---|
| 검출 몸통, 변형 어텐션, 동적 앵커, 혼합 질의 선택, 두 단계 | DINO, Deformable DETR, DAB-DETR | 그대로 가져옴(그림 5가 새 모듈을 파랗게 표시) |
| 검출을 구절 접지로 바꿈, 범주 이름 이어 붙이기, 영역-낱말 대조 손실 | GLIP(2112.03857) | 같은 방식. 분류는 질의와 텍스트 토큰의 점곱 + 초점 손실 |
| 영상-텍스트 양방향 교차어텐션 | GLIP 저장소 `maskrcnn_benchmark/utils/fuse_helper.py`에 같은 이름의 `BiMultiHeadAttention`과 `BiAttentionBlock`이 있고 같은 점수 행렬을 두 방향에 쓰는 구조도 같음(2026-12-28 `gh api`로 확인) | DETR 계열 목(neck)에 층마다 넣음 |
| 언어 유도 질의 선택(식 1) | 새로움. 질의 초기화 단계에 텍스트를 넣는 시도는 OV-DETR가 CLIP 임베딩 질의로 했음 | 상위 N_q개 위치만 정하고 내용 질의는 학습 임베딩 |
| 디코더의 텍스트 교차어텐션 | MDETR, DQ-DETR의 디코더 결합과 가까움 | 층마다 하나 더함 |
| 부분 문장 마스크 | 새로움(문장 수준 [OWL-ViT, DetCLIP]과 낱말 수준 [GLIP, MDETR]의 절충) | 범주 사이 어텐션을 막음 |
| 데이터 | GLIP의 O365, GoldG, Cap4M 유사 라벨 | 같은 데이터를 재사용(Cap4M은 GLIP이 달아 준 라벨) |

**독창성의 크기.** 이 논문의 기여는 "세 단계 결합"이라는 설계 틀과 그 구현입니다. 데이터와 손실은 GLIP과 거의 같아서, 성능 차이가 구조 때문인지 학습 설정 때문인지는 표 7의 절제(O365 단독, Swin-T)에서만 분리됩니다. 그 절제의 차이는 0.3–0.9 AP(COCO)와 0.5–3.0 AP(LVIS)입니다(`03` §2).

## 3. 가까운 대안과 후속

arXiv API로 번호와 날짜를 확인한 논문만 적었습니다(2026-12-28).

| 논문 | arXiv | 관계 |
|---|---|---|
| GLIP, GLIPv2 | 2112.03857, 2206.05836 | 직접 기준선. DyHead 기반, 단계 A만 결합 |
| OWL-ViT, OWLv2 | 2205.06230, 2306.09683 | CLIP 기반, 자기 학습으로 확장. 검출기 몸통이 ViT |
| DetCLIPv2 | 2304.04514 | LVIS 제로샷에서 이 논문(27.4)보다 훨씬 높은 40.4(표 3, v5에 추가) |
| OmDet | 2209.05946 | 표 4의 ODinW 기준선 |
| Grounded SAM | 2401.14159 | Grounding DINO 상자로 SAM을 프롬프트해 마스크를 얻는 조합(로봇 파이프라인의 표준 부품) |
| MM-Grounding-DINO | 2401.02361 | 공개되지 않은 학습 코드를 대신하는 오픈 재구현과 학습 파이프라인(MMDetection). 학습 데이터와 평가 규약을 공개 |
| YOLO-World | 2401.17270 | 실시간 열린 어휘 검출. 텍스트-영상 결합을 가볍게 함 |
| Grounding DINO 1.5 | 2405.10300 | 같은 팀의 후속(API 제공 중심). 논문은 아키텍처 세부가 적음 |
| LLMDet | 2501.18954 | LLM 감독으로 열린 어휘 검출기 학습. SAM 3 분석의 기준선 |
| DINO-X | 2411.14347 | 같은 팀의 통합 비전 모델 |
| SAM 3 | 2511.16719 | 개념 프롬프트 분할. Grounding DINO를 기준선으로 씀(아래 §4) |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `sam2/` | SAM 2는 클릭·상자·마스크 프롬프트를 받는 분할·추적이고 텍스트를 받지 않습니다. 텍스트로 찾으려면 Grounding DINO가 상자를 주고 SAM 계열이 마스크를 만드는 조합이 필요합니다. 역할이 다르고 겹치지 않습니다 |
| `sam3/` | SAM 3는 이 논문이 푸는 문제(텍스트로 지정한 개념의 위치 찾기)를 종단으로 푸는 후속입니다. 기준선으로 gDino-T(LVIS 상자 AP 20.5), gDino-B(25.7)를 **저자가 직접 재측정**했고(SAM 3 분석 03 §1), 이 논문 표 3의 T 27.4(minival, Cap4M)와 측정 조건이 달라 수치를 직접 비교할 수 없습니다. 같은 분석이 "Gold NP의 93%는 학습에서 본 개념"이라고 확인해 SAM 3의 우위를 읽을 때의 조건을 보였고, 이 논문의 "제로샷"(학습 분할만 안 씀)과 비슷한 정의 문제를 가집니다 |
| `clip/` | CLIP류 영상 수준 대조 사전학습에 의존하지 않고(§1) 영역-텍스트 접지 데이터로 학습하는 점이 대비됩니다. 이 논문이 인용하는 RegionCLIP의 관찰("CLIP은 영역-텍스트 쌍에 약하다")이 동기입니다. 분류 점수는 CLIP처럼 정규화된 코사인이 아니라 정규화 없는 점곱이고 온도가 없습니다(`04` D5) |
| `dinov2/`, `dino/` | 이름만 비슷한 다른 계열(§1) |
| `qwen25_vl/`, `relation_vggt/`, `self_correction_amplify/` | 이 논문을 외부 도구로 씁니다(위치 지정 데이터 합성, 주체 마스크 생성, 결정적 추출기). 방법은 다룹니다 |

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 논문 | arxiv.org/abs/2303.05499 | arXiv 비독점 배포 라이선스 | | v5 2024-07-19 | |
| 공식 코드 | github.com/IDEA-Research/GroundingDINO | Apache-2.0 | 10,812 | 2024-08-12 | **추론 코드만**. README의 "학습 코드 공개" 항목이 미완료 |
| Grounded-Segment-Anything | github.com/IDEA-Research/Grounded-Segment-Anything | Apache-2.0 | 17,809 | 2024-09-05 | SAM과 결합 |
| Grounded-SAM-2 | github.com/IDEA-Research/Grounded-SAM-2 | Apache-2.0 | 3,838 | 2025-11-11 | SAM 2와 결합 |
| Grounding-DINO-1.5-API | github.com/IDEA-Research/Grounding-DINO-1.5-API | Apache-2.0 | 1,151 | 2025-01-21 | API 클라이언트 |
| MMDetection | github.com/open-mmlab/mmdetection | Apache-2.0 | 33,072 | 2024-08-21 | 오픈 재구현. 학습과 LVIS·ODinW·RefCOCO 평가 설정이 있음 |
| GLIP | github.com/microsoft/GLIP | MIT | 2,611 | 2024-01-24 | 직접 기준선 |
| detrex | github.com/IDEA-Research/detrex | Apache-2.0 | 2,316 | 2025-09-11 | DETR 계열 모음 |
| ECCV 2024 공식 프로그램 | eccv.ecva.net/static/virtual/data/eccv-2024-orals-posters.json | | | | 포스터 세션 1(2024-10-01) |

별과 push 날짜는 `gh api`로 2026-12-28에 확인했습니다. 가중치는 저장소 릴리스와 Hugging Face에 있으나 이 분석에서 받지 않았습니다.

## 6. 공개 구현 생태계가 보여 주는 것 (MMDetection README 기준)

공식 README의 COCO 제로샷 평가 안내는 "결과는 48.5"이고 같은 README의 체크포인트 표와 논문 표 2는 48.4입니다(0.1 차이). MMDetection은 공식 가중치를 변환해 제로샷 48.5를 얻었다고 적고(독립 평가로 읽을 수 있음), 그 README는 LVIS를 FixAP로 평가한다고 밝힙니다. 이 논문은 LVIS 지표 정의를 쓰지 않았습니다(`03` §2.5). 공식 B 체크포인트(COCO, O365, GoldG, Cap4M, OpenImage, ODinW-35, RefCOCO로 학습)는 두 README 모두 "제로샷" 표에 넣지만 ODinW-35와 COCO를 학습에 썼으므로 ODinW와 COCO에서 제로샷이 아닙니다.
