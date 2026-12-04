# 04. 코드·자료 대조와 주장 판정: OLMo (arXiv:2402.00838)

공식 코드 `allenai/OLMo`(Apache-2.0)를 `repo/`(gitignore)에 `--depth 1`로 clone했습니다. **HEAD `090253dac6688f2532509daa7aa2eb5fae50e956`(2025-11-24, 401 MB)이며 논문 시점이 아닙니다.** 논문 시점 설정은 HEAD의 `configs/official-0724/OLMo-7B.yaml`, `OLMo-1B.yaml`입니다. 비교를 위해 태그 `v0.2.5`(2024-03-07, `a737306e1b71`)의 같은 파일을 `gh api`로 받았고(`data/code_v0.2.5/`, 모델·설정·옵티마이저 코드) 7B 설정은 경로 줄을 뺀 나머지가 HEAD와 같습니다. 코드는 **실행하지 않고 정적으로만** 읽었습니다. 줄 번호는 스케줄·클리핑·AdamW(`optim.py` 456–521, 711–716)가 v0.2.5, 그 밖(`optim.py:829`, `model.py`, `config.py`)은 HEAD 기준입니다. 설정 파일이 논문의 표를 얼마나 다시 만들어 주는지가 요점입니다.

## 1. 논문 ↔ 코드·설정 대조 (D1–D13)

| ID | 항목 | 논문 | 코드·자료 | 판정 |
|---|---|---|---|---|
| D1 | 1B 학습률 스케줄 | §3.2 "모든 크기" 선형 감쇠, 표 5는 7B 기준 | `OLMo-1B.yaml`: `scheduler.name: cosine_with_warmup`, `alpha_f: 0.1`. 7B는 `linear_with_warmup` | **다름.** 1B는 코사인 |
| D2 | 웜업 스텝 | §3.2 "모든 크기에 5000 스텝(약 21B 토큰)" | 7B `t_warmup: 5000`, 1B `t_warmup: 2000`(표 1은 1B 2000) | 본문 문장이 표 1과 설정 둘 다와 다름(표 1이 맞음) |
| D3 | 1B 학습 토큰 | 표 1 "2T", §3.3 "모든 모델 최소 2T" | `OLMo-1B.yaml`: `max_duration: 739_328`(주석 3.1T) = 3.10T. HF 카드 "3 Trillion", 마지막 리비전 `step738020-tokens3095B`. Dolma 논문 부록 D.4도 739,328 스텝(약 3.1T) | **표 1이 틀림.** 3곳이 일치 |
| D4 | 7B 학습 길이와 스케줄 | 2.46T 토큰까지 선형 감쇠(§3.2), 이후 1000 스텝 0까지 감쇠(§4) | `OLMo-7B.yaml`: `max_duration: 2e12T`(2T, 476,837 스텝)이고 `linear_with_warmup`은 `max_steps`에서 최소 학습률(0.1배)에 닿습니다(`optim.py:511-521`, `step >= max_steps`이면 `eta_min` 반환). 2.46T 실행의 설정은 저장소에 없음 | **확인 불가.** 저장소 설정만으로는 2T 이후 학습률이 어떻게 됐는지 알 수 없음. 체크포인트의 `config.yaml`은 HF 리비전에 없음(`config.json`만 있음) |
| D5 | 배치 크기 | 표 1 "~4M 토큰", 표 5 7B "2160 인스턴스" | 7B `global_train_batch_size: 2048`. 리비전 토큰/스텝: 주 7B 4,424,460(= 2160 x 2048), Twin·1B 4,194,304(= 2048 x 2048) | 표 5의 2160은 LUMI 주 실행에 맞고 저장소 설정(2048)은 Twin과 1B 값. **주 실행의 2160 설정이 저장소에 없음**. `device_train_microbatch_size: 2`(2 x 2048 = 4096 토큰/GPU)는 §3.1과 일치 |
| D6 | 기울기 클리핑 | §3.2 "웜업(5000 스텝) 이후 전역 노름 1.0" | 7B: `max_grad_norm: 1.0`, `grad_clip_warmup_steps: 1000`, `grad_clip_warmup_factor: 10.0`. 코드(`optim.py:456-470`): 처음 1000 스텝은 한도가 10.0 | **논문에 없는 설정.** 초기 1000 스텝의 클리핑은 10배 느슨. 논문은 "웜업 이후"라고만 씀 |
| D7 | 가중치 감쇠 | 표 5 "0.1" | `weight_decay: 0.1`. `get_param_groups`(`optim.py:829`): 임베딩 가중치(`decay_embeddings` 기본 False)와 LN·편향은 감쇠 제외, `nn.Linear` 가중치만 감쇠 | 값은 일치, **임베딩 제외는 논문에 없음**(7B에서 임베딩 206M = 3%. 입력 임베딩만 제외, 출력 헤드는 `nn.Linear`라 감쇠) |
| D8 | 초기화 | 언급 없음 | `init_fn: mitchell`(`model.py:493-506, 1183`): 입력층 std 1/sqrt(D), 층별 출력 투영 std 1/sqrt(2·D·(층+1)), 컷오프 3σ, 임베딩 std 1/sqrt(D) | **논문에 없음.** 재현에 필요한 정보 |
| D9 | AdamW ε, β | ε 1e-5, β (0.9, 0.95) | `optim.py:711-716`: `eps=1e-5`(하드코딩), `betas: [0.9, 0.95]` | 일치 |
| D10 | 구조 | 표 1·5 | 7B: `d_model 4096, n_layers 32, n_heads 32, mlp_hidden_size 22016, vocab 50280, embedding_size 50304, weight_tying false, rope true, include_bias false, layer_norm_with_affine false, activation swiglu, block_type sequential, max_sequence_length 2048`. 1B: `d 2048, L 16, H 16, mlp_ratio 8, weight_tying true` | **일치.** 다시 센 파라미터 수가 HF 메타데이터와 정확히 같음(03 V1). 단 표 1의 7B 폭 "4086"은 오기(설정 4096) |
| D11 | 정밀도 | §3.1, 표 5 | `precision: amp_bf16`, `fsdp.precision: mixed`(`config.py:1340-1343`: param bf16, `reduce_dtype` fp32). 소프트맥스는 `model.py:917`에서 `float32`로 계산 후 변환, RoPE는 `rope_full_precision` | 일치 |
| D12 | in-loop 평가 | §2.4 "1,000 스텝마다, 핵심 과제 다수" | `eval_interval: ${save_interval}`(1000). 다운스트림 `piqa, hellaswag, winogrande, openbook_qa, sciq, arc_easy, copa, rte, commitment_bank, mrpc, sst2`. **`boolq`, `arc_challenge`는 주석 처리**("requires implemention of the pmi_dc matrix") | 부분 일치. 표 3의 8과제 중 2개는 이 설정의 in-loop에 없음. 기본 분할은 `validation` |
| D13 | 학습 데이터 | §3.3 "Dolma 2T 표본", 표 2 | 7B·1B 모두 `data.paths`가 `olmo-mix/v1_5-sample/...`(7B 443개, 1B 249개 파일). HF 카드: `v1_5-sample` = "약 1.9T 토큰", `v1_5` = "약 3T" | 표 2의 통계는 Dolma v1.6 준비본(Dolma 표 1과 GB·문서 수 동일). **표 2가 학습 데이터(v1.5 표본)의 구성이라는 증거는 없고** 파일 목록으로 본 표본의 코드 비중(6.2%)이 표 2(12.8%)와 다름(03 §8) |

추가로 확인한 것: 시드 `6198`, 데이터 순서를 같은 시드로 고정(§3.3 "같은 방식으로 섞음")은 설정에서도 그렇습니다. 데이터 경로가 `r2://olmo-data/...`(비공개 R2 버킷 경로)이므로 설정만으로는 학습 데이터를 다시 만들 수 없고, 공개 파일 목록은 HF `allenai/dolma`의 `urls/v1_5-sample.txt`에 있습니다(이 분석에서 받지 않음).

## 2. 논문 내부 일관성 (E1–E10)

| ID | 내용 | 위치 | 판정 |
|---|---|---|---|
| E1 | 7B 폭 4086 | 표 1 | 오기. 표 5와 설정은 4096. v1부터 v4까지 같음 |
| E2 | 웜업 5000(전 크기) 대 표 1의 1B 2000 | §3.2 대 표 1 | 본문이 틀림(D2) |
| E3 | 표 1 1B 2T | 표 1 | 틀림(D3) |
| E4 | MMLU(OLMo+SFT+DPO) 46.2 | 표 4 | 표 8은 46.1. 표 4의 다른 OLMo 값은 표 8과 같음 |
| E5 | 표 2 GB 합 | 표 2 | 행 합 11,498.6 대 총합 11,519(차 20.4 = Gutenberg) |
| E6 | CC 88.8% | §4.2 | 표 2로 재계산 안 됨(81.7–85.5%). 학습 표본 `v1_5-sample` 파일 목록 비중(CC+C4 89.3%)과는 0.5점 안(03 §8) |
| E7 | "7B 변형 4종" | §1(v1과 v4 동일) | §5와 HF 카드는 7B, 7B-Twin-2T 2종만 열거. 다른 두 종(구조·옵티마이저 차이)은 논문에 없음 |
| E8 | "모든 모델에 500개 이상의 중간 체크포인트(1000 스텝 간격)" | §1, §5 | HF `revisions.txt`: 7B 558개(0–557,000 스텝, 1000 간격으로 빈틈없음 ✓), **Twin 300개**(443 중 142개 없음, 카드가 "일부 리비전을 분실"), **1B 335개**(20,000 스텝부터, 대부분 1000 간격). 500+은 7B에만 맞음 |
| E9 | "OLMo-7B는 보조 6과제에서 합산 기준 앞선다" | 표 7 | 평균 차의 |z| 최대 1.3(03 §4.3) |
| E10 | 두 하드웨어에서 "2T 토큰에서 성능이 거의 같다" | §3.4 | 표·그림 없음. 평가 로그 없이는 확인 불가(7B Twin 2T의 표 3 같은 평가가 논문에 없음) |

추가: 표 3과 표 7, 표 6의 산술은 모두 맞습니다(03 §2, §3). 표 4와 표 8의 MMLU 외의 OLMo 값도 일치합니다.

## 3. 주장 판정 (P1–P11, 01의 표와 같은 번호)

| ID | 판정 | 근거 |
|---|---|---|
| P1 개방 범위 | **인용 가능**(단 수정 단서 2개) | 코드·가중치·로그 링크 확인. 체크포인트는 7B 558개 완전, Twin·1B는 부분(E8). W&B 로그는 로그인 없이 못 받음. 데이터는 Dolma(별도 논문) |
| P2 7B 경쟁력 | **구별 가능한 범위에서 인용 가능** | 평균은 Pythia·RPJ보다 높고(z 10, 4.3), LLaMA·MPT와 구별 불가, Falcon·Llama 2에 -1.1~-1.2(경계). 순위 5/7(03 §3, §4) |
| P3 1B 경쟁력 | 약함 | TinyLlama와 평균 구별 불가(+0.9, z 1.5), boolq는 다수 클래스 아래(03 §4.2) |
| P4 어닐링 이득 | **방향만 맞음** | 6/8 과제 상승, 2과제 하락, 평균 +0.28(03 §6) |
| P5 Paloma 합산 경쟁력 | **조건부** | 합산은 MPT와 동순위 1위(그림 판독 오차 안). 오염 제거는 OLMo만(03 §7) |
| P6 큐레이션 출처에서 낮은 효율 | 2/3만 맞음 | WikiText-103, M2D2 Wikipedia 5위, S2ORC는 2위 |
| P7 보조 과제 앞선다 | **근거 없음** | |z| <= 1.3, 과제 다수가 다수 클래스 기준선(03 §4.3) |
| P8 적응 | 방향은 맞음, "대부분 앞선다"는 지표별로 다름 | 03 §9 |
| P9 에너지·탄소 | **재계산 일치** | 03 §2. 단 LUMI 0은 가정, 239 MWh는 PUE 전 합 |
| P10 두 플랫폼 동일 성능 | **확인 불가** | 근거 표 없음. 에너지 효율은 비슷(52 대 55 Wh/M 토큰) |
| P11 학습 순서 재구성 | 설정으로는 불완전 | 시드와 데이터 경로는 있으나 경로가 비공개 버킷, 2.46T 실행의 설정(D4, D5)이 저장소에 없음 |

## 4. 이후 문헌이 확인·수정·반박한 것 (C1–C3)

| ID | 주장 | 상태 |
|---|---|---|
| C1 | OLMo-1.7이 데이터·학습 개선으로 MMLU 24점 향상(52%) | 저자 자신의 논문 §6 각주. OLMo 1.7 카드(Dolma 1.7). **본문 외 검증 안 함** |
| C2 | OLMo의 오염 제거 평가가 다른 모델에 불리 | 논문 §4.2 자신의 서술. 크기 추정은 후속 연구에 없음(이 분석은 문헌 검색 안 함) |
| C3 | FineWeb(91번)·DCLM(92번)이 Dolma를 낮게 평가 | 두 분석의 수치: FineWeb 대 Dolma 1.6 +0.83(SE 1.13), DCLM 7B-1x CORE 35.0(C4 34.2, RW 36.9). **Dolma 버전과 평가 도구가 다르므로 OLMo-7B 점수와 직접 연결되지 않음**(02 §3.2) |

## 5. 학회 확인 (venue_note)

- **ACL 2024 Long Papers, Best Theme Paper Award.** ACL Anthology `2024.acl-long.841`(aclanthology.org, 2026-12-04)에서 제목, 저자, *Proceedings of the 62nd Annual Meeting of the ACL (Volume 1: Long Papers)*, Bangkok 2024-08, 쪽 15789–15809, DOI 10.18653/v1/2024.acl-long.841, **"Award: Best Theme Paper Award"** 표기를 확인했습니다. Crossref에서도 같은 DOI와 쪽수가 확인됩니다. 웹 검색 0회(curl).
- 분석한 본문은 arXiv v4(2024-06-07)이며 ACL 게재본과 본문 차이는 비교하지 않았습니다. v1–v3과의 차이는 03 §5.

## 6. 하지 않은 것

- 코드 실행, 학습 설정의 `r2://` 데이터 접근, HF 리비전의 가중치 다운로드는 하지 않았습니다.
- 논문 제출(2024-02-01) 시점에 가장 가까운 태그 v0.2.3(2024-01-31)과 v0.2.4(2024-02-02)의 설정은 보지 않았습니다. 비교한 것은 v0.2.5와 HEAD의 7B 설정(경로 줄 제외 동일)뿐이고 1B 설정은 HEAD만 읽었습니다.
