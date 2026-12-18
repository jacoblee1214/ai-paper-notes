# 04. 논문과 공식 코드 대조 (정적)

대상: `github.com/i-Eval/FairEval`, 커밋 `453c117a69159fd7b7de2f4e0519bac57bee21f4`(기본 브랜치 main, 마지막 push 2023-09-10). `repo/`(gitignore)에 얕게 받아 **읽기만** 했다. 실행, 설치, API 호출은 하지 않았다. 크기는 약 750 KB이다.

## 1. 저장소 내용

| 파일 | 내용 |
|---|---|
| `FairEval.py` (약 7 KB) | MEC + BPC 평가 스크립트(OpenAI API). 입력은 질문·답변 jsonl, 출력은 문항별 점수·승무패 집계 |
| `question.jsonl` | Vicuna 80문항(`question_id`, `text`, `category`). 범주: generic 10, knowledge 10, roleplay 10, common-sense 10, fermi 10, counterfactual 10, writing 10, coding 7, math 3 |
| `answer/*.jsonl` | gpt35, vicuna-13b, alpaca-13b, gpt-4 답변 (80줄씩, question_id 정렬) |
| `review/review_gpt35_vicuna-13b_human.txt` | **사람 최종 라벨 80줄**(CHATGPT/VICUNA13B/TIE) |
| `run.sh`, `README.md`, `fig/` | 실행 예시, 소개 |

- 라이선스: GitHub 메타데이터상 license 없음(`gh api`의 license = null). 저장소 안에 LICENSE 파일이 없다. 그래서 데이터·코드를 게시본에 넣지 않고 우리가 센 집계만 `data_checks_results.json`에 남겼다.
- 별 150(2026-12-18 확인).
- 읽은 README는 "two simple yet effective strategies"(MEC, BPC)를 말하고 BibTeX는 arXiv 항목이다. 즉 **v1 시점의 방법만** 구현되어 있다.

## 2. 논문 ↔ 코드 차이 (D1–D9)

| # | 논문 (Anthology 판) | 코드 | 영향 |
|---|---|---|---|
| D1 | MEC, BPC, **HITLC(BPDE)**, VANILLA·EC·MEC k=6 변형, 충돌률, 정확도·κ 계산 | `FairEval.py`는 MEC + BPC(`--bpc 0/1`, `-k`)만 구현. HITLC, BPDE, VANILLA, 충돌률, 정확도, κ 코드 없음 | 표 2·4·5와 그림 2·4·5·6을 이 저장소로 재현할 수 없다 |
| D2 | 표 3: "Evaluation evidence / The score of Assistant 1 / 2", 응답을 "response"로 부름 | 프롬프트가 "[The Start of Assistant 1's Answer]", 출력 형식이 "Score of the Assistant 1:". 시스템 프롬프트 "You are a helpful and precise assistant for checking the quality of the answer."가 추가 | 문구 차이. 증거 먼저·점수 나중 구조는 같다. 위치 편향은 문구에 민감할 수 있어(03 §5) 같은 결과를 보장하지 않는다 |
| D3 | 온도 1, k=3, BPC는 순서를 바꾼 같은 호출 (§3.2) | `temperature=1`, `n=k`로 한 번에 k개 표집, BPC면 순서를 바꿔 한 번 더. `max_tokens=512` | 일치. 최대 토큰 수는 논문에 없다 |
| D4 | 모델 `gpt-3.5-turbo`, `gpt-4` (스냅샷 미기재) | 평가자 이름이 `gpt-4`, `gpt-3.5-turbo-0301`만 허용(`raise ValueError`). 답변 파일의 ChatGPT 답은 `gpt-3.5-turbo:20230327` | 스냅샷이 코드에 고정. 현재 API로 같은 결과를 기대할 수 없다(스냅샷 폐기 여부는 이번에 확인하지 않음). `openai.ChatCompletion` 구 인터페이스라 현재 SDK에서는 그대로 돌지 않는다 |
| D5 | 평균 점수가 높은 쪽이 승, 같으면 무승부 (식 (2)) | 같음. 점수는 부동소수 평균이고 `score1 == score2`일 때만 tie | 일치. 점수 격자(1–10 정수)가 거칠면 동점이 잦다 |
| D6 | 비BPC 방법은 "순서를 무작위로 놓고 100회 평균" (§3.2) | `--bpc 0`이면 `[answer1, answer2]` 순서를 **고정**해 한 번 호출. 무작위 100회 평균 코드 없음 | 표 4의 비BPC 행(VANILLA, EC, MEC)을 만든 코드는 공개되지 않았다 |
| D7 | 정상 응답만 점수화 | 점수 줄을 마지막 두 줄에서 파싱하고 실패한 표집은 조용히 버림(`continue`). 모두 실패하면 `ZeroDivisionError` | 버려진 표집 수가 보고되지 않는다. 실효 k가 문항마다 다를 수 있다 |
| D8 | 사람 라벨 3명, 다수결 (§3.1) | **최종 라벨 80개만** 공개. 사람별 라벨, LLM 응답, 점수 원자료 없음 | 표 4의 사람 정확도·κ와 LLM 정확도를 재계산할 수 없다. 우리는 최종 라벨만 썼다(`03`) |
| D9 | 답변은 "Vicuna-13B와 ChatGPT" | 답변 파일 4종은 있으나 Vicuna 버전·ChatGPT 스냅샷 날짜(`20230327`)만 기록, 생성 설정 없음 | 답변 재생성 불가. 80문항·답변은 고정되어 있다 |

## 3. 그 밖에 읽은 것

- `FairEval.py`의 `os.environ["OPENAI_API_KEY"] = "sk-"`는 자리표시자다(키 노출 아님).
- 질문·답변 id 정렬은 4개 파일 모두에서 일치한다(`data_checks_results.json`의 `ids_aligned: true`).
- 사람 라벨 파일에 문항 id가 없고 줄 순서가 question_id 순이라는 설명도 없다. 범주별 패턴(수학 3문항 모두 ChatGPT, Fermi 8/10 ChatGPT)이 기대와 맞아 순서 일치로 가정했다.

## 4. 주장 검증 (C1–C7)

| # | 주장 | 위치 | 판정 |
|---|---|---|---|
| C1 | LLM 평가자의 판정이 응답 순서에 크게 좌우된다 | 표 2 | **지지** (순서 효과 p ≤ 3e-4 모든 경우, `03` §1). 두 모델·한 템플릿 |
| C2 | GPT-4는 앞, ChatGPT는 뒤를 선호한다 | §2.2 | 이 설정에서는 지지. 모델 버전이 표기되지 않아 일반화 불가 |
| C3 | 더 강한 모델이 덜 흔들린다 | §2.2 | 지지 (충돌률 차 36–48%p, `03` §1). 두 모델 비교뿐 |
| C4 | MEC·BPC가 사람과의 일치를 올린다 | 표 4 | **방향은 일관, 크기는 미확정.** +14.4, +9.8%p지만 비짝 구간이 0을 포함하고 짝 p는 0.0005–0.25 범위(`03` §2.3). 항상-ChatGPT 상수(51.25%) 대비 VANILLA는 바닥 이하·근처 |
| C5 | MEC3+BPC3이 MEC k=6보다 낫다(위치 편향이 있고 BPC가 필요) | §3.3 4번 | **미확정.** 1–3문항 차이 |
| C6 | 사람 라벨러 일치가 좋다(κ 0.54) | §3.3 1번 | **오해 소지.** 자기 표가 든 다수결 대비이고 세 사람끼리 Fleiss κ는 약 0.07–0.30(`03` §3.1) |
| C7 | HITLC가 사람 수준 정렬을 39% 싸게 준다 | 표 4, §3.3 5번 | **순환 비교.** 이득 중 무작위 교체로 기대되는 몫이 큼(`03` §4). 비용 산술 GPT-4 −$1.28 설명 안 됨 |

## 5. 재현 제안 (실행하지 않음)

- 공식 코드 실행과 API 호출은 승인 사항이다. 고정 스냅샷이 없어 같은 수치가 나온다고 보장할 수 없고, D1·D6 때문에 표 4를 코드만으로 재현할 수 없다.
- 새 판정자로 80문항을 순서 두 번씩 돌려 문항별 결과를 남기면 짝 검정과 군집 점검이 가능하다.
