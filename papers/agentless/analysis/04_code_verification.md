# 04. 논문 대 공식 코드 (정적 대조)

공식 저장소 `OpenAutoCoder/Agentless`를 `repo/`에 전체 clone(2.5 MB)해 태그 **v1.5.0(커밋 `b150f28465a77a81a7f4776384957a4271f5bd69`, 2024-10-28)** 을 읽었다. 논문 v2(2024-10-29)가 쓰는 파이프라인(재현 테스트 + 4×10 패치)이 이 태그이고, v0.1.0(`a132f72`, 2024-07-02)은 82개 시점(논문 v1)이다. 이후 main에는 7개 커밋(claude 멀티파일 편집 지원, 정규화 수정 등)이 더 있어 이 분석은 쓰지 않았다(main의 마지막 커밋 `5ce5888`). 코드는 읽기만 했고 실행·설치·모델 호출은 하지 않았다. 줄 번호는 v1.5.0 기준이다.

## 1. 구조 대조 (일치)

| 논문 | 코드(파일:줄) | 판정 |
|---|---|---|
| 3단계 파이프라인(위치, 수리, 검증) | `fl/localize.py`(파일·관련요소·편집위치), `repair/repair.py`, `test/*.py`, `repair/rerank.py` | 일치. 단계 순서는 `README_swebench.md`의 명령 순서로 고정(사람이 이어 실행) |
| 파일 수준 상위 3개 | `localize.py:539` `--top_n` 기본 3, `README_swebench.md`도 3 | 일치 |
| 임베딩: text-embedding-3-small, 청크 512, 겹침 0 | `fl/retrieve.py:146–147`, `fl/Index.py:54` | 일치 |
| 무관 폴더를 LLM이 먼저 걸러냄 | `fl/localize.py`(`--irrelevant`), `FL.py:243` `localize_irrelevant` | 일치 |
| 관련 요소는 스켈레톤 입력, 탐욕 | `localize.py`(`--related_level --compress`), 온도 0 (`FL.py:337`) | 일치 |
| 편집 위치 4표본, 온도 0.8 | `README_swebench.md` `--temperature 0.8 --num_samples 4`, `FL.py:596–599` 한 요청에 n=4 | 일치 |
| 문맥 창 ±10줄 | `repair.py:680` 기본 10, README `--context_window=10` | 일치 |
| 위치 집합 4개 × 패치 10개(탐욕 1 + 표본 9, 온도 0.8) | `repair.py:362–397`(탐욕 `temperature=0`, 표본 `temperature=0.8`, `batch_size=max_samples-1`), README `--max_samples 10`을 4번 | 일치(코드 기본값은 20) |
| Search/Replace diff | `repair.py`(`--diff_format`), `util/postprocess_data.py` | 일치 |
| 재현 테스트 40개(탐욕 1 + 표본 39) | `test/generate_reproduction_tests.py:141–190`, README `--max_samples 40` | 일치 |
| 원본에서 "Issue reproduced"를 내지 않는 테스트 제거 | `test/run_reproduction_tests.py:34–63`, `run_tests.py:467–471` | 일치. 다른 두 문자열이 함께 나오면 거부 |
| 정규화 후 최다 출현 테스트 선택 | `generate_reproduction_tests.py:331–481` | 일치 |
| 회귀 테스트: 원본 통과 테스트에서 LLM이 비회귀 테스트를 뺌 | `test/select_regression_tests.py:15–134` | 일치 |
| `PASS_TO_PASS` 미사용 | `run_tests.py:392`, `548`에서 `FAIL_TO_PASS`/`PASS_TO_PASS`를 `"[]"`로 비움. 정답 패치는 `run_reproduction_tests.py:66–87`의 "gold" 모드(94개 재현 테스트 품질 측정, 파이프라인 밖)에서만 쓴다 | 일치 |
| 회귀 실패 수 최소 패치만 남김 | `rerank.py:175–177` | 일치 |
| 재현 테스트 통과 패치만 남기고 없으면 회귀 결과로 후퇴 | `rerank.py:195–214` | 일치 |
| AST 정규화 후 다수결 | `rerank.py:228–268`, `util/postprocess_data.py:380–440`(`ast.unparse`, docstring·주석 제거) | 일치 |
| 비용 계산 | `dev/util/cost.py`: 입력 $5, 출력 $15 / 백만 토큰, 임베딩 $0.02 / 백만 | 논문 비용과 같은 방식(D14) |

## 2. 차이 (D1–D14)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | §3.1.1: 상위 N개 파일. 두 방법에서 "가장 많이 공통으로 나온 파일" | LLM 프롬프트는 "최대 5개"(`FL.py:42`)를 요구하고, `combine.py:33–42`가 LLM 상위 3개와 검색 상위 3개를 `Counter.most_common`으로 합친 뒤 이후 단계가 `found_files[:top_n]`(`localize.py:176`)으로 3개로 자른다 | 공통 파일이 앞에 오고 나머지는 LLM 파일이 먼저. 논문 서술과 같은 방향이나 동률 처리(LLM 우선)는 논문에 없다 |
| D2 | §3.1.1: 임베딩 검색으로 관련 파일 | 청크 100개를 가져온 뒤 파일로 모음(`Index.py:269` `similarity_top_k=100`) | 논문에 없음. 파일 순위는 청크 순위에 의존 |
| D3 | §3.1.2: 스켈레톤으로 압축 | 추가로 `--compress_assign`: 30줄을 넘는 대입문을 앞 10줄·뒤 10줄만 남김(`localize.py:544–546`) | 논문에 없는 압축 규칙. 입력 길이와 비용(표 2)에 영향 |
| D4 | §4: 출력 길이 언급 없음 | 모든 LLM 호출의 `max_tokens`가 고정: 무관 폴더 목록 2,048(`FL.py:268`), 파일·관련 요소·편집 위치 300(`FL.py:234`), 수리·재현 테스트·회귀 테스트 선택 1,024(`repair.py:367,395`, `generate_reproduction_tests.py:145,174`, `select_regression_tests.py`) | 긴 패치가 1,024 토큰에서 잘릴 수 있다. 잘린 패치는 구문 검사에서 탈락(D5). 논문에 없음 |
| D5 | §3.2: Search/Replace로 패치 생성 | 후처리가 (가) 구문 오류(`ast.parse`)와 (나) 빈 줄만 바꾼 패치를 버림(`repair.py:535–547`). flake8 치명 오류 검사(`postprocess_data.py:37–`)도 계산하지만 결과(`lint_success`)를 필터에 쓰지 않고 로그만 남긴다 | 논문에는 필터 단계가 없다(v1 리더보드 README는 "문법 오류 제거"를 적음). 표 3의 수치는 이 필터를 거친 뒤 값 |
| D6 | §3.2: 수리 한 번에 편집 위치 집합당 문맥을 연결 | 응답에서 **첫 파일의 편집만** 적용(`repair.py:150` 주석 "Let's only edit the first file")하고, 정규화도 첫 파일만(`postprocess_data.py:394` `file_changes[0]`) | 다중 파일 패치를 낼 수 없다. Lite 정답 패치가 대부분 한 파일이라 영향이 작으나 논문에 없음 |
| D7 | §3.3.2: LLM이 비회귀 테스트를 식별 | 통과 목록이 문맥 길이를 넘으면 목록을 반으로 자르는 루프(`select_regression_tests.py:102–111`)가 있고, 한 번만(탐욕) 호출한다. 자른 뒤 남은 목록만 "회귀 테스트"가 된다 | 긴 목록에서 회귀 테스트 일부를 조용히 잃는다. 논문에 없음. 이 단계의 비용은 $0.01 |
| D8 | §3.3.1: 정규화(주석, 공백, 테스트 이름) | 테스트 이름 정규화가 "마지막 줄을 `(`로 나눈 앞부분"을 `test_func`로 치환하는 휴리스틱(`generate_reproduction_tests.py:343–350`) | 마지막 줄이 호출문이 아니면 엉뚱한 문자열이 치환될 수 있음. 논문 서술은 일반적 |
| D9 | §3.3.2: 가장 많이 나온 패치 선택 | 동률은 **먼저 나온 샘플**이 이김(`rerank.py:228–268`, `(vote, -first_appear_idx)`) | 첫 샘플은 탐욕이라 동률일 때 탐욕 패치가 우선. 논문에 없음 |
| D10 | §4: 이슈당 40 패치로 최종 선택 | `README_swebench.md`의 마지막 `rerank.py` 예시는 `--patch_folder .../repair_sample_1/ --num_samples 10`(한 폴더, 10개)이다. 40개에서 고르려면 폴더 4개를 쉼표로 이어 `--num_samples 40`(`rerank.py:21–23`의 인터벌 계산)을 써야 한다. 코드 기본값도 11 | 문서대로 실행하면 논문 설정(40개)이 아니라 10개에서 고른다. 재현 시 함정 |
| D11 | §3.3.1: 재현 테스트가 없으면 회귀로 후퇴 | 맞다. 다만 "재현 테스트 없음"과 "있지만 모든 패치가 실패"를 같은 분기로 처리(`rerank.py:195–214`)하고 재현 결과가 문항당 1개가 아니면 `False`(`rerank.py:51–62`) | 논문 서술과 같은 동작. 구현 세부 |
| D12 | 표 1: % Correct Location 열 | 계산 코드가 저장소에 없음(`classification/`과 `dev/util/`에 없음) | 이 열은 코드로 재현할 수 없다 |
| D13 | §6.1 분류 | `classification/README.md`는 "논문과 조금 다르다"고 적지만 v1.5.0 태그의 CSV는 그림 8과 전 항목 일치(`03` §2.1) | 문서가 낡음. 분류 파일은 v1 논문(252문항, 정보 부족 9.3%)이 아니라 v2에 맞는다 |
| D14 | 표 1: Avg. $ Cost | `OpenAIChatDecoder.codegen`(`model.py:42–90`)은 n개 표본 중 첫 응답에만 프롬프트 토큰을 계산하고 나머지는 0으로 둔다 | OpenAI 청구 방식과 같아 비용은 현실적이나 **Docker 테스트 실행 비용과 재시도 호출은 빠진다**. 논문 비용을 "총 비용"으로 읽으면 안 된다 |

## 3. 검증 요약

- 논문의 샘플 수, 온도, 문맥 창, 파일 수, 임베딩 설정은 코드의 인자와 README 명령에 그대로 있다.
- 논문에 없는 설정이 결과에 영향을 줄 수 있는 곳: 출력 토큰 상한(D4), 구문·빈 줄 필터(D5), 첫 파일만 편집(D6), 회귀 테스트 목록 반 자르기(D7), 동률 처리(D9).
- 재현을 막는 곳: 파이프라인이 사람이 이어 실행하는 명령 여러 개이고(약 15단계), 40개 선택을 위한 `rerank.py` 명령이 README 예시와 다르다(D10). 평가는 수정한 SWE-bench 하네스를 쓴다는 문장(§4)이 있으나 수정 내용은 저장소에 `agentless/test/run_tests.py`의 복사본으로만 있다.
- 부정행위 경로: 파이프라인이 `FAIL_TO_PASS`/`PASS_TO_PASS`, 정답 패치, `hints`를 쓰지 않는다는 점을 코드에서 확인했다(위 표). 리더보드 제출 README의 체크리스트("pass@1", "PASS_TO_PASS 미사용", "hints 미사용")와 일치한다. 단 pass@1이라는 표기는 40개 패치 중 하나를 고르는 파이프라인의 단일 제출을 뜻하며 같은 문항의 반복 실행이 없다는 뜻이다.

## 4. 재현 제안(실행하지 않음)

- 위치 찾기와 수리 전체(약 $0.70/문항 × 300 = 약 $210 gpt-4o, 최대 40회 패치 + 재현 테스트 40회): API 승인과 Docker가 필요해 이 맥에서는 하지 않는다. 소수 문항(예: 20)부터 하는 안을 제안만 한다.
- 코드를 실행하지 않고도 할 수 있는 것: 릴리스 zip(724 MB)에서 `repair_sample_*/output_*_processed.jsonl`과 회귀·재현 결과를 받아 40개 패치 중 문항별 선택 규칙(`rerank.py`)을 다시 돌려 절제(다수결, +회귀, +재현)를 문항별로 재계산하는 일은 CPU만으로 된다. 이 맥에서는 다운로드 크기(724 MB)가 커서 하지 않고 제안만 한다.
