# 04. 논문 대 공식 코드 대조

대상: `facebookresearch/sam3`, 커밋 `31cb7e6`(2026-11-17), `repo/`(gitignore)에 `--depth 1`로 clone(131 MB, 파일 525개). **정적으로만 읽었고 실행·import하지 않았습니다.** 체크포인트와 SA-Co 정답 파일은 받지 않았습니다(둘 다 Hugging Face 수동 승인제, gated: manual). 체크포인트 크기는 승인 없이 HEAD가 401이라 확인하지 못했습니다.

## 1. 라이선스와 접근 (로봇 적용에 중요)

| 항목 | 확인 | 근거 |
|---|---|---|
| 코드·가중치 라이선스 | **"SAM License"**(Meta 자체 라이선스, 2025-11-19). 코드(`SAM Materials`)와 가중치를 같은 조건으로 묶음. GitHub API는 NOASSERTION | `LICENSE`, `gh api` |
| 허용 | 사용·복제·배포·수정·파생 작업, 비독점, 무료 | LICENSE 1.a |
| 재배포 조건 | 재배포 시 같은 라이선스 + 사본 첨부. 연구 결과 발표 시 SAM Materials 사용 **명시 의무** | 1.b.i–ii |
| **제한** | 역공학·분해 금지, **군사·전쟁·핵·첩보·무기 관련 용도 금지**(ITAR 포함), 무역 통제 준수, 지적재산 소송 제기 시 라이선스 종료와 면책 의무 | 1.b.iv–v, 5.b |
| 보증 | 없음(AS IS) | 3, 4 |
| 가중치 접근 | HF `facebook/sam3`, `facebook/sam3.1` 모두 **gated: manual**(승인 후 토큰 인증). README가 접근 요청과 `hf auth login`을 요구 | README, HF API |
| 벤치마크 | HF `facebook/SACo-Gold/Silver/VEval` 모두 gated: manual, 별도 라이선스(LICENSE 파일 있음). Roboflow에도 호스팅 | HF API, README |
| 런타임 요구 | Python 3.12+, PyTorch 2.7+, **CUDA 12.6+ GPU**(README Prerequisites). 선택 FA3, Triton 커널 | README |

**D1.** `pyproject.toml`의 분류자는 `License :: OSI Approved :: MIT License`인데 `LICENSE`는 MIT가 아니라 위의 SAM License입니다(군사 용도 제한 등 OSI 오픈소스 정의와 맞지 않음). 메타데이터가 틀렸으므로 **패키지 메타데이터를 믿지 말고 LICENSE를 기준**으로 삼아야 합니다. 상용·군사 인접 응용(방산 로봇 등)은 법무 확인이 필요합니다.

## 2. 일치한 것

| # | 논문 | 코드 | 결과 |
|---|---|---|---|
| M1 | pmF1: 이분 매칭(IoU 합 최대), τ ∈ [0.5, 0.95] 10개, 양성 쌍만 micro 합산(식 1) | `sam3/eval/cgf1_eval.py` `evaluateImg`(`linear_sum_assignment(-ious)`), `accumulate`(`pmFPs`는 `gt>0 and dt>0`인 쌍만) | 일치 |
| M2 | IL_MCC = (TP·TN − FP·FN)/sqrt(...)(식 2), 신뢰도 ≥ 0.5 예측만 사용 | 같은 파일 `IL_MCC` 계산, `keep_dt = score >= threshold`(기본 0.5) | 일치 |
| M3 | cgF1 = pmF1 · IL_MCC(식 3, ×100) | `self.eval["cgF1"] = positive_micro_F1 * IL_MCC`(0~1 척도, 논문은 ×100). τ마다 곱한 뒤 평균해도 IL_MCC가 τ와 무관해 평균 pmF1 · IL_MCC와 같음 | 일치 |
| M4 | oracle: 3개 정답 각각과 비교해 최선 선택 | `_select_best_scoring` | 일치(단 D4) |
| M5 | 백본 PE 32층, 전역 어텐션 4층(7, 15, 23, 31), 창 24×24 토큰, 이미지 1008 | `model_builder.py`: `img_size=1008`, `depth=32`, `global_att_blocks=(7,15,23,31)`, `window_size=24` | 일치 |
| M6 | 검출기 질의 Q=200, 융합 인코더 6층, 디코더 6층 | `num_queries=200`, `num_layers=6` | 일치 |
| M7 | 최종 점수 = 질의 점수 × 존재 점수 | `sam3_image.py`: `outputs_class.sigmoid() * prob_dec_presence_out` | 일치 |
| M8 | 확인 지연 T=15, 중복 ⌈T/2⌉ = 8, assoc IoU 0.1, 재프롬프트 N=16, 고신뢰 0.8 | `build_sam3_video_model`: `hotstart_delay=15`, `hotstart_unmatch_thresh=8`, `hotstart_dup_thresh=8`, `assoc_iou_thresh=0.1`, `recondition_every_nth_frame=16`, `HIGH_CONF_THRESH=0.8` | 일치 |
| M9 | 신뢰도 임계 0.5 | `Sam3Processor(confidence_threshold=0.5)`, `score_threshold_detection=0.5` | 일치 |
| M10 | 영상 시간 규칙 끄기 소거(표 39 "w/o temporal disambiguation") | `apply_temporal_disambiguation=False` 분기(지연 0, 재조건 0) | 일치 |

## 3. 차이와 확인되지 않은 것

| # | 논문 | 코드·자료 | 의미 |
|---|---|---|---|
| D1 | (라이선스 서술 없음, 모델 카드는 "SAM license") | `pyproject.toml` 분류자 MIT | 메타데이터 오류(위 1절) |
| D2 | 모델 카드 "연구용으로 개발" | 접근은 gated: manual | 자동 배포 파이프라인에 넣기 어려움(승인 대기) |
| D3 | 서론 "SA-Co 207K 고유 개념"(표 28 합 211.9K + VEval 5.2K) | README "270K unique concepts" | 자릿수 뒤바뀜으로 보이는 README 오기. 인용은 논문 수치로 |
| D4 | oracle 동률 처리: 최선 쌍에서 F1 동률이면 FN+FP 합이 작은 쪽 | `_select_best_scoring`는 엄격한 `>`로 갱신해 **첫 정답 우선**, 모델이 침묵하고 어떤 주석자라도 "없음"이라면 TN을 우선(`best = current`) | 사소하지만, 모델이 침묵할 때 3명 중 한 명이라도 부정이면 이미지 수준 정답으로 인정됨. 모델에 유리한 oracle(`03` §2) |
| D5 | 최종 모델은 표 10의 (a) 설정(양성 개념에서만 객체 점수 지도)을 최선으로 선택 | 빌더가 `supervise_joint_box_scores=has_presence_token`(True)로 전달. 학습 설정이 저장소에 없어 최종 학습에서 어느 쪽인지 확인 불가 | 표 10 (c)는 (a)보다 +0.9 cgF1이라 어느 쪽이든 큰 차이는 아님 |
| D6 | v2 그림 30 "128객체에서 5.2배"(최적화 내부 구현끼리) | `RELEASE_SAM3p1.md`·README "~7x speedup at 128 objects ... compared to the SAM 3 November 2025 release" | 기준이 다름(공개 11월 릴리스 대비 대 최적화 SAM 3 대비). 둘 다 H100 128객체 |
| D7 | §C.3 시간 규칙의 임계값(IoU 0.1, 점수 0.8 등)만 서술 | 코드에는 논문에 없는 값이 있음: `new_det_thresh=0.7`(새 객체 추가 임계), `det_nms_thresh=0.1`, `max_trk_keep_alive=30`, `min_trk_keep_alive=-1`, `suppress_overlapping_based_on_recent_occlusion_threshold=0.7`, `fill_hole_area=16`. `masklet_confirmation_enable=False`(논문 §C.3 "unconfirmed masklet 제거"는 hotstart 규칙으로 구현) | 재현 시 논문만으로는 영상 후처리를 복원할 수 없음 |
| D8 | 학습 4단계(표 18), SA-Co/HQ·SYN·EXT·VIDEO, AI 검증자 | `sam3/train/configs`에는 Gold·Silver·VEval 평가, ODinW13, Roboflow-100VL 미세조정 설정만. **SA-Co 학습 데이터, AI 검증자(MV, EV) 가중치·코드, 데이터 엔진 코드는 저장소에 없음**(grep에서 `verifier`는 평가 보조 파일에만) | 데이터 엔진과 AI 검증자는 재현 불가. 이 논문의 핵심 기여 중 코드로 확인되는 것은 모델과 평가기뿐 |
| D9 | 표 18의 "Test" 행이 2–4단계 열에도 체크 | 학습 코드가 없어 어느 쪽인지 확인 불가(`03` §3) | 저자 확인 필요 |
| D10 | SAM 3 Multiplex는 v2 부록 H | `sam3_multiplex_*`, `multiplex_mask_decoder.py` 존재. 데모 빌더는 `score_threshold_detection=0.4`, `new_det_thresh=0.65`, IoM NMS, `suppress_det_close_to_boundary=True`, `masklet_confirmation_enable=True` | SAM 3(0.5 / 0.7)과 다른 하이퍼파라미터. 표 43의 "같은 검출기" 설명과 SAM 3.1 새 검출기(†)가 섞임 |
| D11 | "30 ms, H200, 객체 100개 이상"(서론) | `scripts/measure_speed.py`가 있고 `--compile`, `--num_objects` 지원. 실행하지 않음 | 지연 수치를 이 맥에서 확인할 수 없음(CUDA 전제) |
| D12 | 영상 객체 수 상한 없음 서술(§B) | `max_num_objects=-1`(무제한), 객체 수에 선형으로 느려짐 | 로봇에서 객체 수 상한을 직접 두어야 함 |
| D13 | §E.4: Gold의 3개 주석은 "from scratch, SAM 3 해석을 보지 않고" 만든 것 | 주석 카드(§I.1)는 Gold의 각 쌍이 "SAM-3 PL 마스크에 대한 마스크 품질 검증 → 완전성 검증 → 빠진 마스크 수동 추가" 3개 작업을 거쳤고 세 주석자 모두 수락한 마스크만 포함한다고 씀 | **논문 안에서 서술이 갈림.** 후자라면 평가 정답 후보가 SAM 3 계열 모델이 제안한 마스크라 앵커링·자기 선호가 정답에 스며들 수 있음(독립 오라클 관점). 코드로 확인 불가 |

## 4. 주장 검증 C1–C8 (코드가 닿지 않는 논문 주장)

| # | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | Gold cgF1이 사람의 74% | 산술 일치, 프로토콜 한정 | `03` §2 |
| C2 | 어려운 음성이 IL_MCC를 크게 올림 | 표 9b 일치(0.44 → 0.68), 음성 종류 분리 없음 | `03` §8 |
| C3 | 존재 헤드 +1.5 cgF1 | 표 9a 일치, 단일 실행 | `03` §8 |
| C4 | AI 검증자가 사람 수준 | MV는 지지(n 가정), EV는 구별 불가 | `03` §6 |
| C5 | 데이터 엔진 처리량 2배 | 산술 일치, 음성 비중 가정 의존, 영상은 40% 느림 | `03` §5 |
| C6 | 영상 PCS가 기존의 2배 | 제로샷 기준선 대비만, 같은 검출기 T-by-D 대비 1.18배 | `03` §7 |
| C7 | VOS 최고 성능(MOSEv2 +6.5) | 같은 조건 아님(VIDEO-EXT 학습 포함) | `03` §7 |
| C8 | 카운팅에서 MLLM을 앞섬 | 표본 오차 안(z 0.86 / -1.28) | `03` §4 |

## 5. 학회 확인

ICLR 2026 공식 목록 `https://iclr.cc/static/virtual/data/iclr-2026-orals-posters.json`(2026-12-05 내려받음, 15 MB)에서 제목 "SAM 3: Segment Anything with Concepts"를 찾았습니다: `decision: Accept (Poster)`, 세션 "Poster Session 5 Pavilion 4", 2026-04-25, 페이지 `/virtual/2026/poster/10007181`, OpenReview `https://openreview.net/forum?id=r35clVtGzw`, 코드 링크 `github.com/facebookresearch/sam3`. 웹 검색 0회.
