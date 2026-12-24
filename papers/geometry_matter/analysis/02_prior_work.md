# 02. 계보와 관련 연구

## 1. 계보: "3D 기초 모델 특징을 VLM에 주입"

| 단계 | 연구 | 무엇을 했나 | GeoSR와의 관계 |
|---|---|---|---|
| 명시적 3D 입력 | 3D-LLM, GPT4Scene, 깊이·점군 입력 계열 | 센서·다단계 재구성에 의존 | 서론에서 한계로 지적(노이즈, 확장성) |
| 암묵 기하 토큰 | Spatial-MLLM, VG-LLM, VLM-3R | 사전학습 시각 기하 모델(VGGT, CUT3R 등) 특징을 VLM 비전 토큰과 융합 | 정적 기준선. 식 1(가산)이 VG-LLM, VSI-Bench 비교 대상 |
| 동적(4D) 기하 | DSR Suite(GSM), LLaVA-4D | 영상의 동적 기하를 질문 관련 부분만 조회해 이어 붙임 | 동적 기준선. 식 2–4(QFormer)가 GSM, DSR-Bench·DSR-Train 사용 |
| 공간 지도 데이터 | SPAR-7M, SAT, SpatialVLM | 대규모 공간 QA로 미세조정 | 정적 학습 자료(VG-LLM 분할) |
| **GeoSR** | 이 논문 | 단순 융합이 기하를 안 쓰게 만든다고 진단, 마스킹+게이트 | 위 둘 위에 얹는 학습 장치 |

기하 인코더는 정적 VGGT(`../vggt/`), 동적 π³입니다. 3D 기하 모델의 쓰임을 묻는 같은 질문(기하 특징이 쓸모 있는가)을 다른 쪽에서 던진 분석이 `../agentic_geometric_perception/`(기하 인식에서 에이전트가 모델을 도구로 쓰는 쪽)이고, 기하 모델 자체의 비교·검증은 `../vggt/`, `../relation_vggt/`, `../vg3r/`, `../depth_anything_3/`, `../dust3r/`에 있습니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 무작위 토큰 마스킹 | MAE (`../mae/`), VideoMAE | 여기서는 *입력 가리기로 지름길 억제*라는 반대 용도. MAE의 재구성 목적이 아님 |
| 어텐션 기반 TopK 마스킹 | 어텐션 점수로 토큰을 고르는 계열(토큰 가지치기·가리기). 논문은 출처를 따로 인용하지 않음 | 동적 설계의 핵심이지만 대응 절제 없음 |
| 게이트 융합 | 시그모이드 게이트 `αV+(1−α)G`는 일반적 형태. 논문은 새 구조라 주장하지 않고 "fine-grained" 라우팅이라 부름 | 코드의 `FeatureFusionModule`에 add/concat/cross_attention/gated/weighted가 모두 있음(`04` D2) |
| QFormer 병목 | BLIP-2 (`../blip2/`), GSM | 병목 질의 32개 |
| 지름길 억제 일반 | 모달리티 드롭아웃·모달리티 불균형 문헌 | 논문이 인용하지 않음. 모달리티 지배(한 입력이 다른 입력을 압도) 문제의 VLM 판으로 읽는 것이 자연스럽다 |
| 백본·기하 모델 | Qwen2.5-VL-7B (`../qwen2_vl/` 세대의 후속), VGGT, π³ | |

## 3. 가까운 대안과 이 저장소의 분석과의 관계

- `../cambrian1/`: 비전 중심 벤치마크와 인코더 비교. 같은 "VLM이 시각 증거를 쓰는가" 문제를 인코더 선택 쪽에서 다룹니다. GeoSR는 인코더를 하나 더 붙이고 그 사용을 강제하는 쪽입니다. Cambrian-1의 CV-Bench 분석(문항 구조만으로 맞히는 규칙 존재)은 DSR·VSI-Bench의 선택지 편향 점검이 필요하다는 선례입니다.
- `../eyes_wide_shut/`: CLIP-blind 쌍으로 VLM의 시각 실패를 보임. "이미지를 안 보고도 맞히는" 지름길이라는 논점이 GeoSR의 "외관 지름길"과 같은 계열입니다. MMVP의 쌍 단위 채점과 달리 DSR·VSI는 문항 단위입니다.
- `../agentic_geometric_perception/`, `../vg3r/`, `../relation_vggt/`: 기하 모델을 도구·표현으로 쓰는 다른 방법들. 비교 대상이 아니라 같은 기하 모델 군의 사용처입니다.
- `../dead_salmons/`: "통제 없는 개입 해석"에 대한 경고. 기하 토큰 효과 주장에 섞기·0으로 바꾸기 통제가 필요하다는 이 문서의 논점(`03` §4)의 근거입니다.
- 읽기 목록의 짝: 264번 *Generalization of MLLMs for Spatial Intelligence*(아직 분석 전)와 짝으로 묶여 있습니다.

## 4. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 메모 |
|---|---|---|---|---|---|
| GeoSR 코드 | github.com/SuhZhang/GeoSR | Apache-2.0 | 70 | 2026-08-06 | master는 안내·그림뿐, 코드는 `static`·`dynamic` 브랜치 |
| GeoSR 체크포인트 | huggingface.co/SuhZhang/GeoSR-Model | Apache-2.0 | | 2026-06-20 | 37.0 GB(받지 않음). `GeoSR3D-Model`, `GeoSR4D-Model` |
| DSR Suite 자료·코드 | huggingface.co/datasets/TencentARC/DSR_Suite-Data, github.com/TencentARC/DSR_Suite | Apache-2.0 / MIT | 83 / 499 | 2026-01-08 / 2026-02-05 | 벤치마크 parquet 190 KB(받음) |
| VSI-Bench | huggingface.co/datasets/nyu-visionx/VSI-Bench | 카드에 apache-2.0 | | | test.jsonl 1.6 MB(문항 수 세기용으로 받음). 영상 zip 약 5.7 GB는 받지 않음 |
| VG-LLM | github.com/LaVi-Lab/VG-LLM | 라이선스 표시 없음(null) | 265 | 2025-11-28 | 정적 기준선·학습 분할 |

공식 코드 clone 커밋: master `cac5017`, static `d245535`, dynamic `122e869`(2026-12-24, 얕은 clone, `repo/`).
