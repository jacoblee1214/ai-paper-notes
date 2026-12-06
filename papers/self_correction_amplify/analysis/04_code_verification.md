# 04. 논문 대 공식 코드 (정적 대조, 실행 없음)

대상: `kzhao5/tiger`(MIT, 커밋 `ab70765`, 2026-08-29, 별 2, 저장소 2.9 MB). 코드는 `repo/`에 `--depth 1`로 받아 읽기만 했다. 실행, 설치, 모델 호출은 하지 않았다. **저장소에는 `predictions.jsonl`이나 표 결과 파일이 없다.** `docs/REPRODUCE.md` §9는 "원시 출력은 저장소에 넣기엔 크고 이슈로 요청하면 따로 배포한다"고 적는다. 그래서 대조는 코드와 논문 서술 사이로 한정되고, 표 수치가 이 코드에서 나왔는지는 확인할 수 없다.

## 구성

| 경로 | 내용 | 줄 수 |
|---|---|---|
| `tiger/pipeline.py` | 반복 수리 루프, 방법(mode)별 분기 | 1,046 |
| `tiger/evidence.py` | 추출, 유사도, 지지·충돌·위험 | 672 |
| `scripts/eval/` | 점수 계산(`score_predictions.py`, `build_main_table.py`, `aggregate_multiseed.py` 등) | |
| `scripts/plots/` | 그림 그리기(`plot_ablation_paradigm.py` 등) | |
| `configs/experiment/` | 벤치마크·스윕·절제 설정 | |
| `data/` | COCO 1,000장 목록(`coco_val2014_1000.jsonl`), 100장 절제 목록, VideoHallucer 쌍 | |

## 논문과 일치하는 부분

- **위험 함수.** `assess_candidate`는 r(f) = (1 − s) + λ·c, `fact_conflict`는 ½(σ_s + σ_p)(1 − σ_o), `local_support`는 G_X 위 최댓값, 공참조 전파와 K, γ가 논문 식 6–8, 13–17과 같다. 총 위험 R = Σ r(f).
- **선택과 루프.** `tiger` 모드는 위험 상위 ⌈αN⌉ 사실을 고르고(식 9), 수리 결과가 매 라운드 Y_t를 **무조건 교체**하며(알고리즘 1 12행), 남은 사실의 최대 위험이 0.3 미만이면 종료한다(부록 E.3). 수리 프롬프트는 부록 B.1과 같다.
- **호출 수.** TIGER는 2 + 2T 호출(추출 1 + T, 생성 1, 수리 T).
- **그림 6(a)의 Wilson 구간.** `plot_sub_q1.py`에 구현되어 있다. 입력 JSON은 저장소에 없다.

## 차이 D1–D12

| # | 항목 | 논문 | 코드 | 영향 |
|---|---|---|---|---|
| D1 | CHAIR 열 이름 | CHAIRs는 문장(이미지) 단위 이진, CHAIRi는 인스턴스 단위 | `aggregate_multiseed.py`의 `chair_i`는 이미지당 이진 값, `chair_s`는 이미지당 (환각 수 / 언급 수)의 이미지 평균. `score_predictions.py`는 "AUTHOR-CONFIRMED mapping: paper CHAIRs == code chair_i, paper CHAIRi == code chair_s"라는 주석으로 이름을 바꿔 읽는다. 또 CHAIRi는 **이미지별 비율의 평균**이고 표준 CHAIRi(전체 언급 물체 중 환각 물체의 비)가 아니다 | 낮음. 표 헤더만 알면 해석은 가능. 비교 가능성(타 논문 CHAIRi)은 떨어진다 |
| D2 | 동의어 표 | 표 7·12: "COCO instances_val2014.json + synonym table" | 주 표를 만든다고 주석에 적힌 함수(`build_main_table.compute_coco_metrics`, `score_predictions.py` 주석 "no synonym table")는 COCO 80 범주명을 정규식(단어 경계)으로 찾을 뿐 동의어를 쓰지 않는다. 동의어 표가 있는 `compute_independent_metrics.compute_chair`는 `score_predictions.py`에서 가져오지만 쓰이지 않는다. 한편 `spurious_correlation_metrics.py`는 동의어 표를 쓴다 | 중간. "person"은 "man/woman"과 매칭되지 않고, "orange"(색), "mouse", "remote" 같은 다의어가 범주 언급으로 센다. 수리가 어휘를 바꾸므로 방법 간 비교에 편향이 생길 수 있다(크기 불명) |
| D3 | BERTScore | 표 12: `bert_score` 패키지, COCO·MMHal 참조와 비교 | `all-MiniLM-L6-v2` 문장 임베딩의 코사인. COCO는 5개 참조 캡션 중 **최댓값**, MMHal은 `pred[:200]`과 `gt[:200]` 코사인(`score_predictions.py` 주석: "per the paper protocol"). 같은 MiniLM이 TIGER의 내부 유사도(식 11)이기도 하다 | 중간. 명칭이 `BERTScore`여도 지표는 최대-코사인 유사도이고 재현율을 재지 않는다. 품질 보존의 근거로 쓰이는 이 열이 TIGER 내부와 같은 인코더라 "독립"이라고 하기 어렵다 |
| D4 | ± 의 정체 | E.5: 3시드 {42,43,44}의 표본 표준편차 | `build_main_table.py`는 **한 번의 실행**(`--seed 42` 기본, 시드 하나)에서 샘플별 값의 **부트스트랩 SD**(1,000 재표본)를 ±로 쓴다. 주석: "so the table can carry mean±std without rerunning the full pipeline for multiple seeds". `score_predictions.py`는 이 함수를 "논문 주 표 숫자 뒤의 정확한 함수"라고 적는다. `aggregate_multiseed.py`는 시드 간 SD(`statistics.stdev`)를 계산하지만 D1의 반대 이름과 D2의 동의어 없는 점수를 쓴다 | 높음. 표의 ±가 시드 변동인지 표본 변동인지 알 수 없다. `03` §6에서 ±가 n = 1,000 이항 SE와 거의 같음을 확인 |
| D5 | 기준선·절제의 최종 출력 선택 | B.2: 기준선은 "faithful reimplementation", 4.3절: L1, L2는 TIGER와 피드백만 다름 | `volcano`, `woodpecker`, `degf`, `tiger_feedback_raw`(L1), `tiger_feedback_text`(L2), `tiger_no_*` 절제 모두 **TIGER 위험 점수의 최선 기록**을 쓴다. 후보마다 TIGER의 그래프를 추출해 위험 R을 계산하고, 수정본의 R이 낮을 때만 현재 최선으로 삼아 다음 라운드의 입력으로 하며, 끝에서 `best_entry = min(history, key=risk)`로 이력 중 R 최소 후보를 돌려준다. `tiger` 모드는 이 선택이 없고 마지막 Y_T를 돌려준다 | **높음.** (a) 기준선과 L1·L2는 TIGER의 증거 그래프를 검증기로 얹은 변형이다. (b) L1 → L2 → L3의 차이에 "피드백 종류"뿐 아니라 "선택 규칙"이 섞여 있다. (c) L1은 TIGER 위험이 Y0보다 나쁘지 않은 후보만 낼 수 있는데도 CHAIRs가 올랐다는 것은, 그 위험이 이 비교에서 CHAIR와 맞지 않는다는 뜻이다. (d) 이 추출 호출이 기준선의 호출 수에 들어 있지 않다 |
| D6 | L1·L2·Volcano의 수리 프롬프트 | B.1: TIGER는 "text-feedback baselines와 같은 deletion-permissive editing policy" | L1·L2의 수리 프롬프트는 "Regenerate your response, fixing only the inaccurate claims... Maintain approximately the same length (roughly N words); do **NOT shorten** the response". Volcano의 수정 프롬프트도 "Keep approximately the same length... do NOT shorten". TIGER의 `_REFINE_PROMPT`는 근거 없는 사실의 **삭제를 허용**한다("A shorter response is acceptable only when unsupported flagged claims are removed") | **높음.** L1·L2는 길이를 유지하며 사실을 고쳐 쓰라고 지시받고 TIGER는 지울 수 있다. 증폭(L1)의 원인이 "결합 조건 피드백"이 아니라 "삭제 금지·길이 유지 지시 아래의 재작성"일 가능성을 이 비교로는 가를 수 없다. 논문 B.1의 "같은 정책"이라는 서술과 반대이다 |
| D7 | Volcano의 프롬프트와 라운드 수 | B.2: 비판·수정 프롬프트가 공식 저장소에서 "verbatim", 기본 T = 3, 호출 1 + 2T = 7 | 코드의 Volcano 비판 프롬프트는 "Analyze this response for factual errors, hallucinations, or inconsistencies with the image/audio. List specific issues." 로 논문 B.2에 인쇄된 문장과 다르고, 라운드 수는 `planner.max_steps`(COCO 설정 5, MMHal 설정 3)이다. 라운드마다 TIGER 그래프 추출 호출이 추가된다 | 중간. 그림 8의 Volcano 230 s가 12호출 TIGER(199 s)보다 긴 것과 맞는 서술은 T = 5 + 추출이다 |
| D8 | 절제의 표본 | 4.3절·표 23: "COCO", 표 7은 COCO 1,000장 | `configs/experiment/coco_ablation_100.yaml` 첫 줄 "100-image COCO subset used for the component ablations (Section 4.3, Appendix F.7)", `docs/REPRODUCE.md` §4도 같은 서술. 논문 본문에 100장 서술이 없다 | **높음.** 그림 4의 L0–L3은 100장 표본이면 CHAIRs .070/.080/.070/.050이 7/8/7/5장이고 L1 − L0 = 1장이다(`03` §2.2). 표 23의 Frozen 행(± 포함)은 표 2의 1,000장 행과 같고 그림 4의 L0 CHAIRi(.050)와 다르다 |
| D9 | 그림 4의 값 | 실행 결과 | `plot_ablation_paradigm.py`는 값이 상수로 적혀 있다(`CHAIR_S = [0.070, 0.080, 0.070, 0.050]`, `CHAIR_I = [0.050, 0.065, 0.050, 0.035]`, `BERT = [0.588, 0.528, 0.603, 0.643]`). 같은 스크립트의 AMBER 패널 상수는 L0 Disc.Acc 70.0, L1 72.3, L2 73.7, L3 82.0, CHAIRg 5.0/5.2/4.9/4.3이다. 주석은 "must match tab:ablation_paradigm"(카메라 레디 본문에 없는 표) | 중간. 그림 4는 결과 파일에서 계산되지 않고 옮긴 값이다. AMBER 절제의 L0 Disc.Acc(70.0)는 표 2의 Frozen(77.0)과 7점 다르다. 이 AMBER 패널은 논문에 없다 |
| D10 | 동기 프로브 SCS | 부록 E.1: SCS-1000, 쌍당 약 110장, 단서와 부재 모두 COCO 인스턴스 어노테이션으로 확인 | `build_scs_probe.py`와 `spurious_correlation_metrics.py`의 문서는 SCS-**100**(100장, 쌍당 12장, 이미지당 5개 확률적 샘플)이다. REPRODUCE는 `--target-n 1000`을 쓰라고 한다. 단서 중 road·beach·kitchen·snow·grass·water·sky는 COCO 범주가 아니라 **캡션 키워드**(`cue_keywords`)로 찾는다. `scs1000_i2t.yaml`이 가리키는 `data/coco/scs1000.jsonl`과 그림 6(a)의 입력 `results/feedback_mention_rate/sub_q1_fer.json`은 저장소에 없다. 피드백 언급은 대소문자 무시 단어 일치(논문 E.4와 같음) | 중간. 그림 2·6(a)는 코드로 확인되지 않는다. 쌍별 표본 수는 알 수 없다 |
| D11 | 결과 공개 | E.7: "raw per-sample outputs ... are released" | 저장소에 없음. REPRODUCE §9: 요청 시 별도 배포. CrisisFACTS는 데이터 사용 약정으로 재배포 불가(REPRODUCE §8). 사례 연구 전용 코드 경로도 없음("same `tiger` mode") | 높음. 표 5와 모든 표는 외부에서 확인할 수 없다 |
| D12 | 미포함 기준선 | 표 2–4의 VCD·AAD·TCD | "modality-specific contrastive decoders live in `scripts/baselines/` of the research code and are not part of the package"(REPRODUCE §2). `scripts/baselines/`는 저장소에 없다 | 중간. 대비 디코딩 3종 행은 코드로 확인되지 않는다 |

### 코드가 말하는 것과 논문이 말하는 것: 요약

TIGER의 알고리즘 자체(식 6–9, 알고리즘 1)는 코드와 일치한다. 문제는 **비교**의 구성이다. (D5, D6, D8) 증폭을 보이는 L1 대 L0 비교는 (i) 100장 표본이고(D8), (ii) L1이 길이 유지·삭제 금지 지시를 받고 TIGER 위험 최선 기록으로 후보를 고르며(D5, D6), (iii) 입력 JSON·원시 출력이 없다(D11). 기준선 표는 TIGER의 증거 그래프를 검증기로 공유한다(D5).

## 정적으로만 읽은 점검

- **상수·기본값:** `PlannerConfig.max_steps = 5`, `alpha_batch = 0.2`, `lambda_conflict = 0.5`, γ = 0.7, K = 3은 표 11의 COCO 줄과 같다. MMHal·VideoHallucer는 설정 파일에서 `max_steps: 3`.
- **무작위성:** 생성·추출·수리 모두 temperature 0.7, top-p 0.9 샘플링이고 시드는 설정으로 전달된다(`seed: 42`가 기본).
- **BERT 입력 경로:** `build_main_table.py`는 참조 캡션을 `ROOT/"data"/"coco_val2014_1000.jsonl"`에서 읽는데 저장소의 파일은 `data/coco/coco_val2014_1000.jsonl`이다. 경로가 없으면 `caption_idx`가 비고 BERT 열이 `nan`이 된다(`if caps_path.exists()`로 조용히 넘어감). 점수 스크립트 사이에 경로 정리가 안 된 흔적이다.
