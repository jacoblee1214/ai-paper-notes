# 02. 계보와 관련 연구: Molmo and PixMo

## 1. 계보 (7축: 멀티모달 표현·결합의 "오픈 VLM 보고서" 무리)

| 단계 | 논문 | 이 논문과의 관계 |
|---|---|---|
| 연결기 | LLaVA (arXiv:2304.08485, `llava/`) | "고정 CLIP + 선형 투영 + GPT-4가 만든 데이터" 계열의 출발. Molmo는 같은 큰 틀(인코더 + 커넥터 + LLM)을 쓰되 **커넥터 단독 학습 단계를 없애고**, 데이터를 외부 VLM 없이 새로 모음. 논문 §1은 LLaVA를 "가중치·데이터 전부 공개지만 지금은 크게 뒤처짐"으로 분류 |
| 설계 공간 | Prismatic VLMs (`prismatic_vlms/`), Cambrian-1 (`cambrian1/`) | 인코더·커넥터·데이터 비교 연구. Cambrian-1은 표 1의 "가중치+데이터 공개(증류†)" 행. Molmo의 표 2a(인코더 비교: CLIP·SigLIP·MetaCLIP 비슷, DINOv2 약간 낮음)는 Cambrian-1의 "시각 중심 인코더" 결과와 비교할 만함 |
| 해상도 | Qwen2-VL (`qwen2_vl/`), LLaVA-OneVision (`llava_onevision/`) | Molmo는 가변 해상도가 아니라 **고정 크기 crop 격자 + 겹침**. 같은 문제(고해상도·OCR)를 다른 방식으로 품. 표 1에서 Qwen2-VL이 OCR 쪽에서 Molmo를 앞섬 |
| 데이터 공개 VLM 보고서 | LLaVA-OneVision, Cambrian-1, xGen-MM (표 1) | 데이터를 공개하되 **VLM으로 만든 합성 데이터에 의존**(논문 표기 †). Molmo의 차별점은 "의존 없음"이지만 닫힌 **언어 전용** LLM(Claude 3.5 Sonnet, GPT-4o-mini)은 합성에 씀(부록 F, H) |
| 후속 | MolmoMotion (`molmomotion/`, arXiv:2606.18558) | Molmo 계열(Molmo2-4B) 위에 3D 점 궤적 예측을 얹은 연구. 이 논문의 점 출력 형식(평문 좌표)과 PixMo-Points의 후손 |

## 2. 구성 요소별 출처 (논문 인용 번호 기준)

| 구성 | 출처 |
|---|---|
| ViT-L/14 336 CLIP, 대안으로 SigLIP, MetaCLIP, DINOv2 | CLIP [96], SigLIP [130], MetaCLIP [118], DINOv2 (`clip/`, `siglip/`, `dinov2/`) |
| 다중 crop | [19, 30, 70, 85, 124]를 따름(LLaVA-NeXT류 AnyRes 계열). **겹침 crop은 새로움**이라고 논문이 주장 |
| 두 층 특징 이어 붙이기 | LLaVA의 끝에서 두 번째 층(`llava/`)의 변형(여러 층). 표 15a에서 단일 층보다 +0.3–0.6 |
| 어텐션 풀링 | Perceiver·resampler 계열(`blip2/`, `honeybee/` 156번은 국소성 보존 풀링). Molmo는 2×2 창의 평균을 질의로 쓰는 단순한 형태 |
| 다중 주석 마스킹 | 시퀀스 패킹과 같은 생각(주석 간 어텐션 마스크가 핵심). 이미지 인코딩 2/3 절감 |
| 길이 조건 캡션 | 제어 토큰류. 사전학습 과제로서 효과는 표 2e에 한 번 |
| 점 출력, 사고 사슬 카운팅 | 포인팅 VLM [61, 92, 94, 97, 117, 127, 132], 점 그라운딩 데이터는 RefCOCO류 [126], gRefCOCO [66]와 비교(부록 F: PixMo-Points 1.98M 표현 대 gRefCOCO 278k, RefCOCO 86k) |
| 음성 캡션 | Localized Narratives [93]가 음성 설명(+마우스 궤적)을 이미 썼음(일반 지식, 이번 세션에서 원문 확인 안 함). 논문은 11/37단어와 비교(196단어)하지만 **Localized Narratives가 이미 음성 기반이라는 점은 새로움 주장에서 짚어야 함**(논문은 "modality switching trick"이라고만 서술) |
| 사람 선호 Elo | Chatbot Arena [21] 방식(Bradley-Terry). 이 저장소의 `leaderboard_illusion/`이 그 아레나의 선택 편향·변형 시험 문제를 검증함 |

## 3. 가까운 대안

| 대안 | 비교 |
|---|---|
| 증류형 오픈 VLM (ShareGPT4V 계열) | Molmo는 표 3b에서 ShareGPT4V+o 158k 이미지(36.3 / 74.9)보다 PixMo-Cap 178k(51.6 / 76.3)가 낫다고 보이지만 cap F1의 기준이 PixMo 전사라서 **자기 도메인 평가**(부록 E.1이 그림 9에서 이를 제외). 공정한 비교는 11-avg 74.9 대 76.3(차이 1.4)뿐 |
| 프록시 VLM이 캡션을 다는 방식 | 표 3b에서 GPT-4o 캡션이 11-avg 77.5로 PixMo-Cap 76.9보다 +0.6. 같은 이미지 집합이라 이미지 다양성 효과를 분리하지만, GPT-4o 캡션이 사람 캡션과 **동등 이상**이라는 점이 "사람 데이터가 필수"라는 논지를 약하게 함. 논문도 "GPT-4o captions perform well"이라고 인정 |
| 학술 데이터만 | 표 3c: 72.5 대 76.9. 차이의 대부분은 PixMo-Docs와 카운팅 |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `llava/` | 이 논문이 "초기 오픈 VLM"으로 인용·비교하는 출발점 |
| `cambrian1/` | 표 1의 오픈 데이터 기준선(8B, 34B). 같은 "오픈 VLM 설계 공간" 질문 |
| `qwen2_vl/`, `qwen25_vl/` | 표 1의 최강 가중치-공개 기준선(Qwen2-VL-72B). 학술 평균에서 Molmo-72B와 거의 같고 OCR·MMMU·MathVista에서 앞섬. 좌표 표현이 다름: Qwen2.5-VL은 입력 픽셀 기준 **절대 좌표**, Molmo는 **0–100 정규화** 좌표 평문 |
| `llava_onevision/` | 표 1의 오픈 데이터 기준선(7B, 72B), 같은 시기. Molmo가 평균 +4.6(72B 비교)이라고 보이지만 평가 설정이 다름 |
| `molmomotion/` | Molmo 후속 가족. 점을 시간 축으로 확장 |
| `leaderboard_illusion/` | Chatbot Arena 점수의 구조적 편향. 이 논문의 표 9 독립 평가 해석에 참고 |
| `eval_error_bars/`, `little_power/` | 사람 평가·벤치마크 비교에서 구간·MDE 계산의 방법 근거 |

## 5. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 규모 | 마지막 갱신 |
|---|---|---|---|---|
| 공식 코드 | github.com/allenai/molmo | Apache-2.0 | 별 951, 포크 98, 열린 이슈 36, 저장소 약 4 MB | 마지막 push 2024-12-12 (분석 커밋 `793fa38`) |
| 가중치 | HF `allenai/Molmo-72B-0924`, `Molmo-7B-D-0924`, `Molmo-7B-O-0924`, `MolmoE-1B-0924` | apache-2.0 | 7B-D 약 32 GB(받지 않음) | |
| PixMo-Cap / AskModelAnything / CapQA | HF `allenai/pixmo-cap` 등 | odc-by | 주석(이미지는 URL) | |
| PixMo-Points / Points-Eval / Count / Clocks / Docs | HF `allenai/pixmo-points` 등 | odc-by | points 198 MB, count 5.1 MB + 2x59 KB, points-eval 3.2 MB(받음) | |
| 프로젝트 | molmo.allenai.org | | | |

이번 분석에서 받은 것: PixMo-Count 훈련·검증·테스트 주석(5.2 MB)과 PixMo-Points-Eval 테스트 주석(3.2 MB)뿐입니다(`data/`, gitignore). ODC-BY는 출처 표시 조건입니다. 가중치(약 32 GB)와 PixMo-Points 전체(198 MB, 파일당 50 MB 초과), PixMo-Cap(1.1 GB), 이미지는 받지 않았습니다.
