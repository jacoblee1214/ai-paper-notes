# 04. 코드 대조와 주장 검증

공식 코드 `facebookresearch/perception_models`(Apache-2.0, 커밋 `3e352cc`, 2025-12-18, clone 48 MB)를 `repo/`에 얕게 받아 **정적으로만** 읽었습니다(실행, import, 설치, 체크포인트 다운로드 안 함). 파일 위치는 모두 저장소 기준 경로입니다.

## 1. 공개된 것과 없는 것

| 논문 요소 | 코드 위치 | 상태 |
|---|---|---|
| PEcore/Lang/Spatial 모델 정의와 설정 | `core/vision_encoder/pe.py`, `config.py` | 있음 |
| 제로샷 분류·검색 평가(CLIP Benchmark 확장) | `apps/pe/clip_benchmark/`, `apps/pe/docs/evaluation.md` | 있음 |
| PLM 학습(투영기 warmup + 전체 미세조정) | `apps/plm/` (`train.py`, `configs/stage_1–3/`) | 있음(데이터 혼합은 "논문 표 A1 참고"로만 안내) |
| 검출·분할 끝단 미세조정(ViTDet, DETA) | `apps/detection/` | 있음(표 14, 15 설정) |
| **층별 프로빙 스윕**(그림 8–13, 표 13) | | **없음** (`forward_features(layer_idx=)`로 한 층을 꺼내는 인터페이스만 있음) |
| **공간 정렬 학습**(식 2, 식 3, SAM 2.1 마스크 로짓, MaskFeat) | | **없음**(`mask_logit`, MaskFeat 해당 구현을 찾지 못함. 학습 루프도 없음) |
| **언어 정렬의 표 9·표 10 하네스**(20M 절제, 2.6M SFT 12.5K 스텝) | | **없음**(PLM 학습 구성은 표 10 하네스와 다름) |
| 층별 탐침 헤드(어텐션 탐침, DPT, Mask R-CNN FPN, DAVIS 라벨 전파) | `apps/detection`에 Mask R-CNN 구성만 | 대부분 없음 |

## 2. 논문 ↔ 코드 차이 (D1–D8)

**D1. 층 스윕 코드 없음.** 그림 8·9·11–13, 표 13의 결과를 재현할 스크립트가 없습니다. `README.md`와 `apps/pe/README.md`는 `model.forward_features(image, strip_cls_token=True)  # pass layer_idx=<idx> to get a specific layer's output`만 안내합니다. 이 분석의 핵심 주장(층 선택)은 **논문 표와 그림만이 출처**입니다.

**D2. 공간 정렬 학습 코드 없음.** 식 2(`L_core`), 식 3(`L_loc`), 온도 20, 24K 스텝(표 21–23)은 논문에만 있고 코드에는 없습니다. 공개된 것은 체크포인트(`PE-Spatial-G14-448`)와 검출 구성뿐입니다. README는 증류한 작은 PE-Spatial(T/S/B/L)을 "쌍 코사인 유사도와 직접 증류의 혼합"으로 학습했고 "자세한 내용은 곧 공개"라고 적는데, 이 작은 모델들은 **논문에 없습니다**(ADE 27.6–48.1, DAVIS 55.0–60.6 값은 README에만 있음).

**D3. 층 번호 규약.** 논문은 1부터 세고("layer 47", "layer 41 (it is layer 40 when written with indexing from 0)", B.3.1), 코드의 `layer_idx`는 0부터 세며 음수를 허용합니다(`stop_idx = (layers + layer_idx) % layers`, `core/vision_encoder/pe.py`). `truncate(layer_idx)`는 `layers = ((layers + layer_idx) % layers) + 1`로 그 층까지 남깁니다. 논문의 "층 47"을 `forward_features(layer_idx=47)`로 부르면 **48번째 층**을 꺼냅니다(0-기반이므로 46이 47번째). B.2의 "마지막부터 −1, −2, −4, ..."는 파이썬 음수 인덱스와 같은 방식이라 −4가 47번째 층(50층 모델에서)입니다.

**D4. 층 특징에 정규화를 거치는가.** 코드의 `forward_features`는 `norm: bool = False`가 기본이라 `ln_post` 없이 **잔차 흐름 원본**을 줍니다. 반면 `forward`는 `norm=True`로 호출해 마지막 층에 `ln_post`를 붙입니다. PE-Lang·PE-Spatial 구성은 `pool_type="none"`, `use_ln_post=False`, `output_dim=None`이고(`config.py`), PLM 구성도 `use_ln_post: false`입니다. 논문은 탐침한 중간 층 특징에 LN을 적용했는지, PElang이 `ln_post`를 버렸는지 적지 않습니다. 층 특징을 다른 용도(로봇 정책 입력 등)로 쓸 때 정규화 여부가 달라지면 결과가 달라질 수 있어 **인용·재현 시 명시가 필요**합니다.

**D5. 언어 정렬의 정규화 값.** 논문 §4.1은 LayerScale과 DropPath를 썼다고만 적고 값을 쓰지 않습니다. PLM 구성은 `ls_init_value: 0.1`, `drop_path: 0.1`(stage 2·3, 인코더·LLM 모두 unfrozen)이고 stage 1(투영기 warmup)은 인코더 고정이라 둘 다 없습니다. 반면 공간 정렬은 DropPath 0.4, LayerScale 0.1입니다(표 21). 값 자체는 코드에서 확인되지만 이 구성이 표 9의 20M 절제에 쓰인 것인지는 알 수 없습니다.

**D6. PE-Lang의 층 수.** G: 47층(코드 `PE-Lang-G14-448`, `layers=47`)으로 논문 "마지막 3층 버림"과 **일치**합니다. L: `layers=23`(24층에서 1층 버림)이며 논문 본문은 G만 설명하고 L은 "[21]을 보라"고 합니다. PLM stage 1은 `PE-Core-G14-448`(또는 L의 336→448 보간) 체크포인트를 `layers: 47`로 잘라 쓰고 stage 2·3에서 인코더를 푸는 구조라 논문 서술과 맞습니다. PLM 8B는 stage 2 35,000 스텝(최대 16 타일), stage 3 21,000 스텝(36 타일)입니다.

**D7. 모델 설정 일치.** `PE-Core-G14-448`은 폭 1536, 50층, 16헤드, `mlp_ratio = 8960/1536`, 출력 1280이고 텍스트 24층 폭 1280, 20헤드로 표 4·17과 **일치**합니다(`use_cls_token`은 G에서 꺼짐, 표 17의 Class Token ✗). 파라미터 산술(`03` §1)도 맞습니다. PE-Spatial-L/B/S/T는 "LayerScale 없음"이라고 주석이 있어 G(LayerScale 0.1)와 다릅니다.

**D8. README의 수치는 논문 표와 같습니다.** PE-Lang G: DocVQA 84.4, InfoVQA 48.3, TextVQA 75.2, MVBench 52.4, PerceptionTest 56.0, EgoSchema 62.0, PE-Lang L: 81.9, 46.4, 73.0, 52.3, 54.7, 59.8은 표 10(1,024 토큰, Llama 3.1 8B)의 해당 열과 일치합니다. PE-Spatial G: ADE20k 49.3, DAVIS 61.5, LVIS 54.2/49.3, COCO 66.0은 표 13–15와 일치합니다. 다만 이 값은 **저자 자체 보고를 다시 옮긴 것**이라 독립 재현이 아닙니다.

**라이선스(코드와 가중치).** 코드는 Apache-2.0(`LICENSE.PE`), PE 체크포인트(HF)는 Apache-2.0 태그입니다. `apps/plm`의 PLM 가중치와 코드는 FAIR Noncommercial Research License(`LICENSE.PLM`)이고 PE Video Dataset은 CC BY-NC 4.0(HF 태그)입니다.

## 3. 주장 검증 (C1–C11)

판정 기호: **지지**(우리 재계산·대조가 일치하고 근거가 충분), **조건부**(범위를 좁혀야 성립), **약함**(이 자료로는 판단 불가), **반대**(자료가 반대).

| # | 주장(위치) | 판정 | 근거와 단서 |
|---|---|---|---|
| C1 | 대조 학습 인코더의 최적 층이 마지막이 아니고 마지막 층 성능이 크게 떨어진다(§3, 그림 8, 표 13) | **지지** | PEcore G: DAVIS −14.0, ADE −2.9, NYU RMSE +0.060(마지막 − 최적). SE의 수 배라 선택 편향(`03` §3)으로 설명되지 않음. 단 현상 크기는 모델마다 다름(CLIP-L: 2.3/1.1, DINOv2-g: 0.0/0.3) |
| C2 | PEcore 중간 층이 AIMv2(언어), DINOv2(공간)에 필적(§3, 초록·결론) | **조건부** | 시각 Q&A는 AIMv2에 −2.2, grounding·추적은 DINOv2에 −1.9, −1.7, 검출은 +0.3 AP(동률). **ADE20k는 DINOv2-g보다 −7.2**(41.5 대 48.7, 표 13). "과제에 따라 같거나 낮다"로 인용 |
| C3 | 사전학습 레시피가 최적 층 성능을 약 10 mAP 올리고 마지막 층은 정체(§3, 그림 9) | **지지(단일 실행)** | +9.6, +0.4로 재계산 일치. 단계별 한 번 실행·구간 없음. 3·4단계 하락과 7단계 이후 증분은 판단 불가 |
| C4 | 순수 CLIP이 하류 과제에서 **확장된다**(그림 11–12, "[31]의 반대") | **약함** | 점 4개(S/B/L/G)이고 G는 일정이 달라 "estimate"라고 저자가 적음. 마지막 층은 정체(저자도 인정). 인용 시 "최적 층 기준, 4점, G는 다른 일정" |
| C5 | 33층부터 전역 토큰이 나타나 추적 최적 층(32)을 설명(§5.1, 그림 14) | **약함** | 어텐션 지도의 시각 관찰이고 정량 정의가 없음. vit_registers 분석에서 같은 현상의 정의가 노름 임계값에 의존함을 확인. 한 모델·한 이미지 예시 |
| C6 | 정렬 튜닝 뒤 마지막 층이 최적이 된다(그림 13, 16, 표 13) | **지지(단일 실행)** | PEspatial G 마지막 − 최적: DAVIS 0.0, ADE 0.4. 단 깊이는 최적도 PEcore 최적보다 나쁨(0.262 대 0.249) |
| C7 | 정렬은 PEcore 최적 층의 특징을 끌어올리는 것이다(§4, §5) | **조건부** | grounding(정렬 데이터에 없음)이 오른 것은 지지. 그러나 OCR은 PEcore 최적(62.1)을 넘어 72.4(정렬 데이터에 문서 포함), ADE20k는 41.5 → 49.3(SAM 교사). "끌어올림 + 새 정렬 데이터·교사의 정보"로 인용 |
| C8 | PElang이 모든 인코더를 큰 폭으로 넘는다(표 10, 11) | **조건부** | OCR·차트·문서에서는 SigLIP2 대비 ChartQA +8.4, DocVQA +15.1, InfoVQA +9.3(구분됨). 일반 VQA(TextVQA, OK-VQA, VQAv2)와 VideoMME는 구분되지 않음(`03` §6). 인코더 사전·정렬 데이터 비통제 |
| C9 | PEspatial G가 COCO box AP 66.0으로 SOTA(표 15) | **약함** | EVA02-L(CoDETR) 65.9에 +0.1, TTA 포함(TTA 없이 65.2), v1은 65.5였음. 단일 실행 |
| C10 | 정렬은 사전학습보다 한 자릿수 적은 샘플/FLOPs로 된다(§4.1) | **지지** | 샘플 0.08%(70M/86B), FLOPs 0.2–3.9%(가정 하, `03` §7) |
| C11 | 층은 평가 집합과 분리된 자료에서 선택되었다(암묵) | **반대** | 그림 8, 표 13, 표 9, 표 10, NYU 에폭 모두 평가 집합에서 최대값을 고름(`03` §3). 별도 검증 분할이나 보류 자료 없음 |

코어 인코더(§2)의 나머지 표(표 6–8 영상·강화 학습 결과, 표 27의 영상 데이터 스케일링)는 이 분석의 범위 밖이라 점검하지 않았습니다. 표 5의 평균 열은 재계산이 일치합니다(`03` §2.4).

## 4. 인용할 때의 단서 요약

1. "중간 층이 더 좋다"는 큰 효과(수 점)는 믿어도 되지만, "AIMv2·DINOv2에 필적한다"는 과제 선택에 의존합니다(분할 제외, 시각 Q&A·grounding·추적은 약간 낮음).
2. 모든 층 선택(그림 8, 표 9, 표 10의 기준선, 표 13)이 평가 집합에서 이뤄졌고 시드·구간이 없습니다. 1점 안팎의 차이는 인용하지 마세요.
3. 정렬 튜닝 효과에는 새 데이터·새 교사의 기여가 섞여 있습니다.
4. 층별 스윕 코드와 공간 정렬 코드가 없어 독립 재현이 불가능합니다. 체크포인트로 `forward_features(layer_idx=)`를 부를 수 있으나 층 번호 규약(D3)과 정규화(D4)를 확인해야 합니다.
