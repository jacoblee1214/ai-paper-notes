# 02. 선행 연구와 계보

## 1. 이 논문이 서 있는 자리

LLaVA-OneVision은 새 구조가 아니라 2024년 1–6월 LLaVA-NeXT 블로그 시리즈([82, 169, 65, 64, 68])의 통합판입니다(§1, 부록 A, 그림 6). 구조는 LLaVA(`llava/`)의 "인코더 → MLP → LLM"을 그대로 두고, 해상도(AnyRes), 데이터(고품질 지식 + 지시 3.2M + OneVision 1.6M), 단계 학습을 키운 것이 기여입니다. 기여의 상당 부분이 블로그에 있어 논문 안에서는 단계별 절제를 찾을 수 없습니다.

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 인코더-연결기-LLM 틀, 2층 MLP | LLaVA(`llava/`), LLaVA-1.5 [81] | 선형에서 MLP로 바꾼 것은 1.5 |
| AnyRes | LLaVA-NeXT [82] (2024-01) | OneVision은 anyres_max_9와 6×6 격자까지 확장 |
| 영상 전이 | LLaVA-NeXT-Video [169] | 이미지만 학습해도 영상이 된다는 관찰 |
| 다중 이미지, 다중 시점 | LLaVA-NeXT-Interleave [68], M4-Instruct | 560K와 평가 벤치마크 |
| 인코더 | SigLIP (`siglip/`) | 마지막 층을 지우고 끝에서 두 번째 층 특징 사용(`04` D3) |
| LLM | Qwen2 0.5B, 7B, 72B | |
| 데이터 | Cauldron/Idefics2 [63], Cambrian-1(`cambrian1/`), Vision-FLAN, UReader, MAVIS, Magpie | 본문이 직접 적음(§4.2, 부록 E.1) |
| 정렬 후 고품질 지식 단계 | 블로그 [64] | 단계 1.5의 기여는 이 논문에 절제 없음 |

## 2. 가까운 대안

| 모델 | 방식 | 이 논문과의 관계 |
|---|---|---|
| Qwen2-VL(`qwen2_vl/`) | 동적 해상도, 2×2 병합, 영상은 시간 2프레임 묶음 | 같은 해상도(384²)에서 이미지 196토큰, 영상 프레임당 98토큰(`03` §1.4). LLaVA-OV는 프레임당 196. Qwen2-VL은 이 논문의 표 3 기준선에 없음 |
| Cambrian-1(`cambrian1/`) | 인코더 수집, 연결기 | 표 3 기준선. 데이터 수집 철학이 비슷(품질 우선) |
| Prismatic VLMs(`prismatic_vlms/`) | 설계 공간 탐색 | 같은 질문(단일 단계 학습의 충분성)에 대한 절제가 이쪽에 있음 |
| InternVL-2, IXC-2.5, VILA | 표 3·5 기준선 | 평가 설정이 같은지 알 수 없음 |
| Molmo and PixMo | 데이터까지 공개 | 오픈 데이터 방침이 비교 대상(이 저장소 분석은 별도 진행) |
| LLaVA-Video-178K 등 후속 | 영상 데이터 확대 | 공식 저장소 `scripts/video/train`이 OV 체크포인트에서 이어 학습 |

## 3. 이 저장소의 다른 분석과의 관계

- `llava/`(시각 지시 튜닝 원전): 연결기·두 단계 학습의 기원. 이 논문의 Stage-1은 LLaVA의 정렬 단계입니다.
- `qwen2_vl/`: 가변 해상도의 다른 해법. 토큰 수 비교는 `03` §1.4.
- `cambrian1/`, `prismatic_vlms/`: 정렬 단계 필요성, 인코더 선택의 절제.
- `siglip/`: 인코더 출처.
- `paligemma/`: 같은 시기의 SigLIP 기반 VLM.
- 종합 문서 `synthesis/`는 axis10_agents.md만 있어 이 논문과 직접 닿는 부분이 없습니다.

## 4. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 공식 코드 LLaVA-NeXT | github.com/LLaVA-VL/LLaVA-NeXT | Apache-2.0 | 4,734 | 2026-06-15 | 커밋 `bce12e4`. sparse checkout(llava, docs, scripts/train, scripts/video) 10 MB |
| 평가 도구 lmms-eval | github.com/EvolvingLMMs-Lab/lmms-eval | NOASSERTION(별도 고지) | 4,539 | 2026-12-16 | 커밋 `b328f2b`. 과제 설정 yaml만 읽음 |
| 공개 데이터 | hf.co/datasets/lmms-lab/LLaVA-OneVision-Data | 확인 안 함 | | | 구성 89개, 단일 이미지 3,938,627행 |
| 모델 | hf.co/lmms-lab/llava-onevision-qwen2-{0.5b,7b,72b}-ov | config.json만 | | | 가중치 미수령 |
| 프로젝트 | llava-vl.github.io/blog/llava-onevision | | | | |
