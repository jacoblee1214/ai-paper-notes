# 04. 코드 대조와 소견: FineWeb (arXiv:2406.17557)

공식 처리 코드 `huggingface/datatrove`(Apache-2.0)를 `repo/`에 얕게 clone해(HEAD `90242a8aae5d`, 2026-12-02, 39 MB) **정적으로만** 읽었습니다. 실행, import, 설치는 하지 않았습니다. **이 HEAD는 논문(2024-06/10) 시점이 아니라 2026-12 판입니다.** 논문 판과의 차이는 git 이력이 얕아 확인하지 못했습니다. 평가 설정은 데이터셋 저장소의 `lighteval_tasks.py`(14.7 KB)와 README를 읽었습니다.

## 1. 논문 ↔ 코드 대조 (D1–D9)

일치하는 것은 D7에 모았습니다.

| 번호 | 논문 | 코드 | 판단 |
|---|---|---|---|
| **D1** | §3 본문의 순서: 추출 → 기본 필터 → 덤프별 MinHash → C4 필터(§3.5) → 맞춤 필터(§3.6), 각 필터 절제는 중복 제거된 기준선 위. §3.7의 최종 설명도 같은 순서. 반면 부록 A 데이터시트는 "URL, trafilatura, fastText, MassiveText 필터, C4, 맞춤 필터, MinHash, PII" 순 | `examples/fineweb.py`: URLFilter → Trafilatura → LanguageFilter → GopherRepetition → GopherQuality → C4(terminal punct 끔) → FineWebQuality → (파일로 씀) → MinHash 4단계 → PIIFormatter | **본문 서술과 코드·데이터시트의 순서가 다릅니다**(필터 뒤 중복 제거). 절제 실험은 "중복 제거 뒤 필터"로 했으나 최종 파이프라인은 "필터 뒤 중복 제거"입니다. 군집 대표로 남는 문서가 달라져 결과 차이가 있을 수 있고 논문에 순서 비교 실험은 없습니다 |
| **D2** | §3.6 중복 줄 문자 비율 임계 "≥ 0.1(제거 12.47%)", 표 2는 "≤ 0.01" | `FineWebQualityFilter(char_duplicates_ratio=0.01)`, `ratio > 0.01`이면 제거 | **본문의 0.1은 오타로 보이고 코드와 표 2는 0.01입니다**(제거 비율 12.47%도 표 2의 0.01 행에 붙어 있음. 본문은 MassiveText 원 임계값 0.2와 견주어 0.1이라 씀) |
| **D3** | §3.6: 맞춤 필터는 세 가지(줄 끝 구두점, 중복 줄 문자 비율, 짧은 줄 비율) | 같은 필터가 **네 번째 검사 `list_ratio`**(줄바꿈 수 / 단어 수 > 0.3이면 제거, `new_line_ratio=0.3`)를 포함 | **논문에 서술도 절제도 없는 필터가 코드에 있습니다.** 표 2의 후보 16개에도 이 지표가 없습니다(가까운 것은 line-with-most-3-words-ratio). 공개 데이터는 이 검사가 적용된 것으로 보입니다(코드 기준) |
| **D4** | §3.5: "C4 필터 중 terminal punctuation 외 전부", 목록은 javascript, 정책 문구, lorem ipsum, curly bracket, 너무 짧은 문서, 단어 길이 | `C4QualityFilter(filter_no_terminal_punct=False)`. 나머지 기본값이 모두 켜짐: `min_num_sentences=5`, `min_words_per_line=3`, `max_word_length=1000`, 인용 표기 제거(`remove_citations=True`) | 논문이 열거한 것보다 많은 동작이 기본값으로 켜져 있습니다(줄 단위 편집 포함). 일부는 "너무 짧은 문서"로 읽을 수 있습니다 |
| **D5** | §3.4: 군집마다 한 문서를 **무작위로** 유지 | `MinhashDedupCluster`: union-find(크기 기준 합침)의 **루트**를 유지. 같은 크기면 `.dups` 쌍에서 먼저 나온 문서의 루트. 코드 주석이 "쌍을 처리하는 순서에 좌우되고 품질·출처 우선순위는 없다"고 적음 | 실질적으로 임의이지만 무작위 추첨은 아닙니다(순서 의존, 결정적) |
| **D6** | §3.4, 부록 E.1: 5-gram, 해시 112개, 14버킷 × 8 | `MinhashConfig(n_grams=5, num_buckets=14, hashes_per_bucket=8, hash_config=HashConfig(hash_fc="sha1", precision=64))`. 해시는 메르센 소수 2^61 - 1 아핀 변환. **shingling 전에 텍스트 정규화**(`TextNormConfig`: 소문자, 공백, 구두점 제거, 분음 부호, **숫자 정규화**)를 함 | 설정은 일치합니다. **정규화는 논문에 없는 선택**입니다(숫자와 구두점만 다른 문서도 중복으로 잡힘). 코드 주석의 "s = 0.8에서 0.924"는 우리 계산 0.9235와 같습니다 |
| **D7(일치)** | fastText 영어 점수 ≥ 0.65, MassiveText 임계값 원본, 이메일·IP 익명화 | `LanguageFilter(language_threshold=0.65)`, `GopherRepetitionFilter`·`GopherQualityFilter` 기본값(dup_line_frac 0.3, top-2gram 0.2, dup 5–10gram 0.15–0.10 등 MassiveText 값), `PIIFormatter` | 일치. 줄 끝 구두점 `< 0.12`(코드)와 "≤ 0.12"(본문), 짧은 줄 `> 0.67`과 "≥ 0.67"은 경계가 한 칸 다름(영향 무시 가능) |
| **D8** | §3.2: trafilatura | `Trafilatura(favour_precision=True)` | 논문이 `favour_precision`(텍스트가 줄어도 정확한 추출을 선호)을 언급하지 않았습니다. 추출기 비교(그림 1)가 이 옵션 설정의 결과입니다 |
| **D9** | 공개 범위: 코드와 모델 | datatrove에는 위 처리 파이프라인과 별도의 중복 제거 예제(`url_deduplication.py`, `sentence_deduplication.py`, `exact_substrings.py`)가 있음. **FineWeb-Edu 분류기의 학습·주석 코드, 전역 MinHash 실험 스크립트, 집계 점수를 계산하는 스크립트, nanotron 학습 설정은 이 저장소에 없음**(nanotron·lighteval은 별도 저장소). 데이터셋 README의 "1.8B 모델 설정은 곧 링크를 추가"라는 문구가 그대로 | 논문이 "모든 설계를 문서화하고 코드를 공개"한다고 했으나 분류기 학습(§4)과 집계 정의는 코드로 재현할 수 없습니다. 집계 점수의 정의는 공개 CSV의 컬럼으로 우리가 복원했습니다(`03` §3.1) |

### 평가 설정 대조 (`lighteval_tasks.py`)

- `max_samples=1000`을 실행 인자로 주고 파일 상단에 적음(논문 §3.1과 일치). 모든 과제 0-shot(`custom|<과제>|0|1`), 지표는 `loglikelihood_acc`와 `loglikelihood_acc_norm_nospace`. 집계는 이 파일에 없음(우리가 복원한 정의는 8개 벤치마크의 `acc_norm` 단순 평균).
- **MMLU는 57과목 각각을 따로 돌리고 선택지를 문자가 아니라 정답 문장 전체로 비교**(파일 주석: 문자 답 방식은 소형 모델에서 거의 무작위). 논문 본문에는 이 평가 방식이 적혀 있지 않습니다(§3.1은 "MMLU"만 씀).
- ARC는 `arc:easy`와 `arc:challenge` 두 과제(test 분할). 공개 CSV의 `arc` 컬럼은 둘의 평균(문항 격자 2000으로 확인, `03` §3.1).
- 데이터셋 README: "1.8B 파라미터, 27B 토큰"(논문 1.71B, 28B). 이 차이의 이유는 `03` §1(묶음 여부 센 방식 추정).

## 2. 논문 안의 일관성 소견 (E1–E8)

| 번호 | 소견 | 근거 |
|---|---|---|
| E1 | 그림 10·16의 집계가 그림 3·5·9와 공개 CSV보다 평균 0.9–1.0점 높고, 그림 16의 8개 벤치마크 막대 평균보다도 평균 1.10 높다. RefinedWeb 하나가 그림 3에서는 48.45, 그림 10에서는 49.58. 순위는 그림 10에서 C4 > RefinedWeb, CSV에서 RefinedWeb > C4 | `03` §4 |
| E2 | §3.6 본문 "짧은 줄 비율 ≥ 0.67로 3.73% 제거"인데 표 2는 0.67에 3.37%, 0.69에 3.73%(숫자 자리 바꿈 가능) | 표 2, §3.6 |
| E3 | 같은 절 "중복 줄 문자 비율 ≥ 0.1"은 코드·표 2의 0.01과 다름(D2) | §3.6 |
| E4 | 2013-48 덤프에서 남은 데이터를 "원자료의 10%"라 쓰지만 같은 문단의 토큰 수로는 31/(31+460) = 6.3% | §3.4 |
| E5 | 그림 3 캡션 "전역 MinHash는 소폭 향상": 그림에서 읽은 기본 필터 대비 차이 +0.1(끝점 -0.1). 그림 9 캡션·§3.7 "각 단계가 향상": 350B에서 C4 필터 +0.5, 맞춤 필터 +0.3(끝점 +0.1)로 잡음 폭(0.5–1.5)보다 작음 | `03` §5.1, §5.3 |
| E6 | "임계값 3에서 F1 82%"는 두 클래스 평균 F1(0.827)이고 양성 F1은 0.68(어느 평균인지 논문·모델 카드에 없음). 주석 표본 수도 논문(460k), 모델 카드(450k 학습, 46,867 보류), 주석 데이터셋(467,424)이 다름 | `03` §6.1 |
| E7 | 시드 정보 없음: 필터 절제는 "데이터셋 버전마다 모델 2개 평균"이라고만 적고 그림에 오차 막대, 분산, 개별 곡선이 없다. 공개 CSV는 350B 비교 7개 한 번씩. §3.1의 "실행 사이 분산이 작은 벤치마크 선택" 기준은 이 자료로 확인 불가이고, 확인 가능한 두 기준 중 SIQA는 단조 증가 기준(Spearman -0.04), WinoGrande는 무작위 대비 3.5 SE로 약함 | `03` §3.3, §3.4 |
| E8 | §3.1은 "28B는 Chinchilla 최적 부근"이라 쓰지만 1.71B에서 28B는 16.3 토큰/파라미터로 20배 규칙(34.3B)의 82% | `03` §1 |

## 3. 이후·동시기 문헌과의 관계 (C1–C3, 초록 수준)

| 번호 | 논문 | 이 논문의 어떤 주장과 닿나 | 확인 수준 |
|---|---|---|---|
| C1 | DCLM(arXiv:2406.11794, NeurIPS 2024 D&B) | P11: 모델 기반 품질 필터가 이득이 크다. DCLM 초록도 "모델 기반 필터링이 핵심"이라고 결론. 독립 팀이 같은 시기에 같은 방향. 평가 설계는 DCLM이 412M–7B, 53개 평가로 더 넓음(초록) | 초록. 92번 분석 후 세부 비교 |
| C2 | A Bitter Lesson for Data Filtering(arXiv:2605.19407, 2026) | P11, P12의 일반성: 계산이 충분하면 "필터 없는 것이 최선"이고 큰 모델은 "나쁜" 데이터에서도 이득(초록). 이 논문의 이득은 1.71B, 350B 이하(소형·저계산)에서 측정된 것이라 직접 반증은 아니고 **적용 범위를 한정**. FineWeb-Edu의 유지율 8.7%는 필터가 가장 공격적인 쪽 | 초록. 271번은 이 논문의 결론이 규모 의존일 수 있다는 가장 직접적인 후속 증거 후보 |
| C3 | Nemotron-CC(arXiv:2412.02595, ACL 2025) | P11: 초록이 FineWeb-Edu와 DCLM을 "공격적 모델 기반 필터링으로 벤치마크 이득을 얻었으나 데이터 90%를 버려 장기 학습에 부적합"하다고 평가. 이 논문의 우리 계산 8.7%(1.3T/15T)와 일치. 대안으로 분류기 앙상블, 합성 재작성, 휴리스틱 필터 축소를 제시 | 초록 |
| (미확인) | 중복 제거(P3–P7) | 덤프별이 전역보다 낫다는 결론과 이후 문헌(DCLM의 중복 제거 선택 포함)의 대조는 92번, 99번 분석 대기. 이번에는 확인하지 않음 | 없음 |

## 4. 학회 확인

- **NeurIPS 2024 Datasets & Benchmarks 트랙, 스포트라이트.** `neurips-2024-orals-posters.json`(neurips.cc, 4,610개 항목, 2026-12-03 받음, `.scratch/neurips24.json`)에서 제목 "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"(id 97513)를 찾았고, `decision: "Accept (Spotlight)"`, `topic: "Datasets and Benchmarks"`, `session: "Poster Session 4 West"`, `event_type: "Spotlight Poster"`, proceedings 주소 `proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html`입니다. reading_list의 "스포트라이트 ✓"와 일치합니다.
- 분석한 본문은 arXiv v2(2024-10-31, "38th Conference on Neural Information Processing Systems (NeurIPS 2024) Track on Datasets and Benchmarks" 표기)이며 proceedings 게재본과의 본문 차이는 비교하지 않았습니다.
- 웹 검색 0회.

## 5. 이번에 하지 않은 것

- datatrove 코드 실행, 설치, 소규모 데이터에의 시험 실행.
- 분류기 가중치와 절제 모델(105개) 다운로드, 평가 재현(모델 추론).
- 15T 데이터셋과 샘플 파일 다운로드.
- 이 HEAD 이전 커밋과의 비교(얕은 clone).
