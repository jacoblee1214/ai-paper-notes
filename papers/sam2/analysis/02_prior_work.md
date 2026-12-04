# 02. 계보, 후속 문헌, 이 저장소와의 관계

작성일 2026-12-04. 계보의 논문 번호와 날짜는 arXiv API로 확인했고(웹 검색 0회), 후속 문헌은 arXiv 초록까지 읽었습니다(본문은 읽지 않음). GitHub 정보는 `gh api`(2026-12-04)입니다.

## 1. 계보 (이전)

| 구성 요소 | 출처 | 이 논문과의 관계 |
|---|---|---|
| 프롬프트 분할 과제와 모델 | Segment Anything (arXiv:2304.02643, Kirillov 외, 2023) | 이미지 SAM. SAM 2는 이를 "프레임 1장짜리 영상"으로 일반화. 프롬프트 인코더·마스크 디코더·데이터 엔진 방식을 이어받음 |
| 계층형 ViT 인코더 | Hiera (arXiv:2306.00989, Ryali 외, 2023) | 이미지 인코더. 저자 Ryali가 SAM 2 공저자. MAE 사전학습 가중치로 초기화(§D.2.1). 이 저장소 `mae/` 참조 |
| 마스크 이미지 모델링 사전학습 | MAE (arXiv:2111.06377) | Hiera 사전학습 방식. `mae/` |
| 메모리 기반 반자동 VOS | XMem (arXiv:2207.07115), XMem++ (arXiv:2307.15958), Cutie (arXiv:2310.12982), DEVA (arXiv:2309.03903) | 기준선. 메모리 뱅크에 과거 프레임 특징을 쌓고 현재 프레임이 읽는 틀은 같음. SAM 2는 SAM의 프롬프트 디코더와 합치고 객체 포인터를 더함 |
| 대화형 VOS | MiVOS, CiVOS, 표 14 | DAVIS 대화형 평가(§F.2) |
| 구성 요소 선택 | RoPE(2D), FlashAttention, 일반 ViT 대신 Hiera (§A.2.2) | 표 10: 인코더 RPB 제거 + 메모리 어텐션 2D RoPE |
| 데이터 엔진 | SA-1B의 모델-루프 주석(SAM) | 영상에 확장. 3단계와 자동 masklet |
| 벤치마크 | DAVIS 2017 (arXiv:1704.00675), YouTube-VOS (arXiv:1809.03327), MOSE (arXiv:2302.01872), LVOS (arXiv:2211.10181), LVOSv2 (arXiv:2404.19326) | 평가 |

## 2. 가까운 대안 (논문 본문에서)

| 대안 | 논문의 비교 | 우리 메모 |
|---|---|---|
| SAM + XMem++ / SAM + Cutie | 그림 5, 표 4의 기준선. 클릭은 SAM이 마스크로 바꿔 줌 | 저자가 직접 구성한 기준선(XMem++, Cutie를 다중 프레임 마스크 입력으로 수정). 구성이 기준선에 불리할 가능성은 논문이 따로 다루지 않음 |
| 전용 VOS 모델 STCN, AOT, DeAOT, RDE, XMem, SimVOS, JointFormer, ISVOS, DEVA, Cutie | 표 6, 17 | 대부분 SA-V에서 학습하지 않고 평가. 저자가 공개 코드와 체크포인트로 평가(표 17(a) 설명) |

## 3. 후속 문헌 (초록까지 확인)

| 논문 | 무엇 | SAM 2의 어느 약점에 대응 | 확인 범위 |
|---|---|---|---|
| SAM2Long (arXiv:2410.16268) | 학습 없이 여러 분할 경로를 제한된 트리 탐색으로 유지 | 탐욕적 메모리 선택의 오류 누적(abstract가 "error accumulation"이라 서술) | arXiv abs |
| SAMURAI (arXiv:2411.11922) | 움직임 단서로 메모리 선택·마스크 선택, 재학습 없음, 실시간 | 고정 창 메모리가 메모리 품질을 보지 않음, 붐비는 장면 | arXiv abs |
| DAM4SAM, SAM2.1++ (arXiv:2411.17576) | 방해물을 고려한 메모리 모델과 내성(introspection) 기반 갱신, DiDi 데이터셋 | 비슷한 방해물 객체 | arXiv abs |
| EfficientTAM (arXiv:2411.18933) | 단순 비계층 ViT 인코더와 효율적 메모리 모듈로 지연·크기 감소 | 인코더와 메모리 모듈의 계산량(모바일) | arXiv abs |
| SAM 3 (arXiv:2511.16719, ICLR 2026) | 개념 프롬프트(명사구, 예시)로 모든 일치 인스턴스를 검출·분할·추적. 이미지 검출기와 메모리 기반 영상 추적기가 한 백본을 공유 | SAM 2는 객체 하나씩 지정해야 함. 개념으로 찾는 부분이 추가 | arXiv abs. 이 저장소 254번(`sam3/`, 아직 없음) |
| SAM2Act (arXiv:2501.18564) | 로봇 조작 정책에 SAM2 형 시각 기반과 메모리 구조를 접목 | 이름이 비슷하지만 분할 모델이 아니라 로봇 정책 | arXiv 제목만 |

공통 패턴: 후속 연구는 메모리 **선택·갱신 규칙**(품질, 움직임, 방해물)을 고치거나 비용을 줄이는 쪽입니다. 논문 자신은 최근 N 프레임 FIFO(§4)가 메모리 선택 규칙의 전부이고, 부록 C는 긴 가림·붐비는 장면·비슷한 이웃에서의 실패를 인정하며 "더 명시적인 움직임 모델링"을 해법 후보로 듭니다. 후속 논문들이 이 약점의 크기를 정량화했는지는 본문을 읽지 않아 이 문서가 평가하지 않습니다.


- `mae/`(88번): Hiera 인코더의 사전학습 방식. SAM 2의 인코더 가중치는 MAE 사전학습 Hiera에서 초기화합니다(§D.2.1). `mae/` 04의 "공개 코드와 논문 불일치" 방식(기본 인자, 정규화 목표)이 이 논문에서 Hiera 쪽 값 확인에 참고가 됩니다.
- `vit_registers/`(71번): 큰 ViT 출력의 고노름 토큰. SAM 2는 Hiera 계층형 인코더라 이 현상이 같은 형태로 나타나는지 이 논문은 다루지 않음(미확인).
- 아직 없는 이웃: 106 `depth_anything_v2/`, 107 `vggt/`, 108 `cotracker/`(점 추적, 메모리 없는 다른 접근), 109 `dust3r/`, 254 `sam3/`.

## 5. GitHub·자료 표

| 자료 | 용도 | 라이선스 | 별 | 마지막 push | 이 분석에서 |
|---|---|---|---|---|---|
| github.com/facebookresearch/sam2 | 공식 코드, 체크포인트 링크, 학습 코드(SAM 2.1부터), 데모 | Apache-2.0 (코드·체크포인트·데모) | 20,283 | 2026-05-30 | 커밋 `2b90b9f5ceec`(2024-12-15)을 얕게 clone, 정적 읽기 |
| SA-V 데이터셋 (ai.meta.com/datasets/segment-anything-video) | 학습·평가 영상과 masklet | CC BY 4.0 (논문 부록 H, 저장소 `sav_dataset/README.md`) | — | — | 받지 않음 (수백 GB) |
| yangchris11/samurai | SAMURAI | Apache-2.0 | 7,128 | 2025-03-18 | 접근 안 함 |
| Mark12Ding/SAM2Long | SAM2Long | 자동 판별 NOASSERTION | 576 | 2026-08-14 | 접근 안 함 |
| jovanavidenovic/DAM4SAM | DAM4SAM | Apache-2.0 | 508 | 2026-09-25 | 접근 안 함 |
| yformer/EfficientTAM | EfficientTAM | Apache-2.0 | 846 | 2025-01-06 | 접근 안 함 |
| facebookresearch/hiera | Hiera | Apache-2.0 | 1,078 | 2024-03-02 | 접근 안 함 |
| facebookresearch/segment-anything | SAM | Apache-2.0 | 55,219 | 2024-09-18 | 접근 안 함 |
