# 04. 논문 대 코드 대조: Molmo and PixMo

대상: 공식 저장소 `github.com/allenai/molmo`, 커밋 `793fa387edfd6fd0f5b21eb8e0a7620a1f3799e1`(2024-12-12), Apache-2.0, 약 4 MB, `repo/`에 얕게 clone(gitignore). **정적으로만 읽었고 실행하지 않았습니다.** 가중치·이미지·PixMo 전체 데이터는 받지 않았습니다. 비교 대상 논문은 arXiv v2입니다. 코드에는 사람 평가(Elo)·cap F1 평가 코드가 **없습니다**(`grep -ril "bradley\|arena\|atomic"` 결과 없음). 그래서 이 논문의 가장 큰 두 평가(사람 선호 Elo, cap F1)는 코드로 대조할 수 없고 `03`의 산술 점검만 가능합니다.

## 1. 대조표

| 번호 | 논문 | 코드 | 판정과 영향 |
|---|---|---|---|
| D1 | §4: 점은 "top-down, left-to-right" 순서로 정렬·번호 매김 | `olmo/data/data_formatter.py: points_to_text`가 `points.sort(key=lambda x: x[0]*10000 + x[1])`. **x가 먼저, y가 나중**(왼쪽에서 오른쪽, 같은 x에서 위에서 아래) | 글의 순서(위→아래가 먼저처럼 읽힘)와 코드가 다름. 코드는 열 단위 정렬. 표 4b의 "정렬 대 무정렬" 비교의 근거는 되지만 **"어떤 정렬이 좋은가"는 코드가 말하는 정렬로 재현해야 함**. 점 하나를 인용할 때 "x 오름차순, 동률은 y 오름차순"이라고 써야 정확 |
| D2 | 부록 B.2: 다중 점 형식 예 `<points x1= y1= x2= y1= ... alt=>` | 같은 함수가 `x1 y1 x2 y2 ...`로 생성 | 논문 예의 두 번째 `y1`은 `y2`의 오타. 좌표는 0–100, 소수 한 자리(`round(x, 1)`, `:0.1f`)로 논문과 일치 |
| D3 | 부록 B.2·§4: 점 개수는 마지막 점의 번호. "대상 없음"은 학습에 포함 | `format_points`: 점이 없으면 `"There are none."`, 개수 질문은 `"Counting the <points ...> shows a total of N."` | 일치. 평가 쪽은 D10 |
| D4 | 표 7: 표집률(주석 38.1 / 합성 31.6 / 학술 30.3). 본문은 "크기의 제곱근에 비례, 아주 큰 합성은 수동 감량, 포인팅 증량" | `launch_scripts/train_multitask_model.py`의 혼합 `3.2-synthetic`: 세 묶음(demo 0.15, aux 0.50, pointing 0.35), 묶음 안에서 `sqrt(len(dataset))`(`olmo/data/__init__.py:150-181`), 튜플 `(이름, N)`은 크기 대체(`("pixmo_cap", 50000)`, `dv_qa 10000`, `figure_qa 10000`, `plot_qa 20000`). **Clocks 줄이 주석 처리**(`# ("clocks", 250000)`) | 묶음 합은 표 7과 같은 세 묶음과 맞음(15.1 / 35.0 / 50.0). 그러나 aux의 Docs 네 종 표집률(5.2, 3.3, 4.0, 1.9)은 **Clocks를 뺀 코드 규칙에서만** 재현됨(5.21, 3.26, 4.00, 1.90). Clocks(250k)를 넣으면 4.53, 2.83, 3.48, 1.65. `03` §6.3. 공개 스크립트가 논문 모델의 혼합이 아닐 가능성. PixMo-Cap은 코드에서 크기 50,000으로 가중해 표집률이 약 3.3%(표 7: 3.2%) |
| D5 | PixMo-Points 한 데이터가 점 찍기와 세기 양쪽 | `pixmo_datasets.py: PixMoPoints.__init__`가 `mode = "pointing" if counting else "point_count"`(**인자 이름과 반대**). 데이터셋 이름 `pixmo_points`(counting=False)는 `point_count` 스타일, `pixmo_points_counting`(counting=True)은 `pointing` 스타일 | 이름이 뒤바뀐 것으로 보임. 학습 혼합이 네 이름(`pixmo_points`, `…_high_freq`, `…_counting`, `…_high_freq_counting`)을 모두 넣어 순효과는 없음. 한 이름만 쓰는 재현 코드는 스타일이 반대로 나옴 |
| D6 | 부록 D: 포인팅 평가 **493**개 | `PixMoPointsEval.download`가 내려받지 못한 이미지를 조용히 버림(`ds.filter(lambda x: x in url_to_filename ...)`). 공개 HF `pixmo-points-eval`은 **436행** | 논문 493과 공개 436이 다르고(−57), 직접 만든 평가도 이미지 소실만큼 더 줄어듦. 표 11 값은 공개 평가 세트로 재현되지 않을 수 있음. `03` §5.3 |
| D7 | 부록 D: 평가 세트는 PixMo-Points의 사람 검증 부분집합 | `PixMoPoints.download(hold_out_pointing_eval=True)`가 **URL이 같은 이미지만** 훈련에서 뺌 | 같은 이미지가 다른 URL로 들어 있으면 못 거름. PixMo-Count는 테스트 15장(2.8%)이 훈련과 바이트가 같고(sha256) `PixMoCount.download`에 해시 제외가 없음(`03` §5.2). PixMo-Points 전체(198 MB)는 받지 않아 같은 점검은 못 함(R 후보) |
| D8 | 표 15a, §2: 끝에서 3번째, 10번째 층 | `launch_scripts/train_captioner.py`: CLIP은 `[-2, -9]`(CLIP은 23층으로 마지막 층을 버려 24층 기준 3번째·10번째), **그 밖 인코더는 `[-3, -9]`**(SigLIP 27층, MetaCLIP·DINOv2 24층: 3번째와 9번째) | CLIP은 논문과 일치. 표 2a(인코더 비교)의 SigLIP·MetaCLIP·DINOv2는 층이 한 층 달라 인코더 효과와 층 선택이 섞임(작은 차이) |
| D9 | 부록 B.2: 카운트 40 초과 데이터는 학습 제외 | `olmo/data`에서 40 한계 필터를 **찾지 못함**(`grep` 0건). 시퀀스 길이 2,304 절단만 있음 | 필터가 데이터 구성 단계(공개 안 된 스크립트)에 있었을 수 있음. 공개 PixMo-Count 훈련 분할에는 개수 > 10이 1,026행, 최대 255가 있어 "개수 0–10"(§3)과도 다름(`03` §5.2) |
| D10 | 부록 D: 포인팅 정밀도·재현율(JV 할당 + 마스크), 대상 없음은 정답이면 1 | `olmo/eval/evaluators.py: PointingEval`: `linear_sum_assignment`(JV 계열), `is_point_in_region`, 정밀도 = 마스크 안 점 / 예측 수, 재현율 = 맞은 마스크 / 마스크 수. **F1은 문항별 F1의 평균**. 대상이 없을 때 예측 점이 파싱되지 않으면 1(문자열 내용은 보지 않음). 형식 불일치(`is_valid_format`)는 0 | 논문 서술과 일치. 표 11의 F1이 평균 P·R의 조화평균보다 0.4–0.7 낮은 이유(문항별 평균)가 코드로 설명됨. 대상 없음의 채점이 느슨함("This isn't in the image."가 아니어도 점만 없으면 정답) |
| D11 | 표 2c, §4: 사전학습에서 LLM 잔차 dropout을 캡션 텍스트 토큰에만 | `train_captioner.py`: `residual_dropout=0.0, response_residual_dropout=0.1`(응답 토큰 한정). 미세조정 스크립트 쪽 `utils.py`는 `residual_dropout=0.1` | 일치 |
| D12 | §4: 길이 힌트(전사·캡션 글자 수 + 잡음, 15로 나눔, 90%) | `data_formatter.py: get_system_prompt`(`style_and_length`): `n = len(messages[-1]) + int(rng.normal(scale=25))`, `n//15`, 10%는 힌트 없음 | 일치. 힌트 값은 0–100으로 잘리지 않음. 추론 기본값 65(`default_inference_len`)는 표 2e의 "ablation은 65로 평가"와 일치 |
| D13 | §2, A.1: 겹침 4 패치(56 px), 최대 12 crop, 어텐션 풀링 | `config.py`: `overlap_margins=(4,4)`, `max_crops=12`, `image_pooling_2d=attention`(`attention-meanq` 별칭 지원), 풀링 2×2 | 일치 |
| D14 | §4: 사전학습 4 에폭, 캡션 + 임의 전사 | `train_captioner.py`: 기본 데이터 `pixmo_cap_with_transcripts`(= `transcript_and_caption`, 전사는 `rng.randint`로 하나 선택), `duration = 4 * n / global_batch_size`, 시드 6198·95818 고정 | 일치. 시드는 하나뿐이라 시드 변동은 코드로도 측정되지 않음 |
| D15 | 표 1: MathVista 등 평가 방식 불명 | `olmo/eval/vqa.py`, `math_vista_utils.py`: MathVista 답 추출에 **OpenAI `gpt-4-0613` API**(실패 시 빠른 규칙 추출). `OPENAI_API_KEY` 필요 | 논문 §5는 이 판정자를 적지 않음. 같은 벤치마크의 다른 모델 값(저자 발표값, 리더보드)은 추출 방법이 다를 수 있음 |
| D16 | §5: 36 crop으로 평가(카운팅은 12) | `launch_scripts/eval_downstream.py`의 `--high_res` 플래그(36 crop, 시퀀스 길이 4,096, 54–57행)와 `config.py`의 `max_crops_override` | 옵션은 있음. 표 1의 36 crop은 평가 때 지정하는 값이며 학습 값(12)과 다름 |

## 2. 논문에 있고 코드에 없는 것

| 항목 | 상태 |
|---|---|
| 사람 선호 평가(Elo, Bradley-Terry), 평가 질문 15k, 5지선다 판정 | 코드·데이터 없음. 평가 질문과 응답 로그 비공개로 보임 |
| cap F1(GPT-4o가 원자 문장 열거·매칭) | 평가 코드 없음. 소거의 핵심 지표를 재현할 수 없음 |
| PixMo-Docs 생성 파이프라인(Claude 3.5 Sonnet 코드 생성, 페르소나) | 데이터만 공개(`pixmo-docs`), 생성 코드는 이 저장소에 없음 |
| PixMo-CapQA 생성 프롬프트 | 없음. 공개 행 수가 논문(214k)보다 1.27배 많음(271,714) |

## 3. 재현 상태 요약

- 구조·형식·사전학습 설정(D1–D3, D8, D11–D14)은 코드와 논문이 대체로 일치합니다.
- 어긋남 중 점수에 닿는 것은 D4(혼합 규칙)와 D6·D7(포인팅 평가 크기, 누출 점검)입니다.
- 코드에 없는 두 평가(Elo, cap F1) 때문에 논문의 사람 선호 주장과 소거 지표는 외부에서 재현할 수 없고, 이 분석의 판정은 산술과 구간뿐입니다.
