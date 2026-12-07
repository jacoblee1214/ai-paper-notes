# 02. 계보와 관계: PAIChecker

## 1. 계보

벤치마크의 "정답 판정이 믿을 만한가"를 따지는 갈래 안에서, 이 논문은 **채점 오라클이 아니라 과제 정의(이슈-PR 짝)** 의 결함을 센다는 점이 다릅니다.

| 시기 | 연구 | 무엇을 | 이 논문과의 관계 |
|---|---|---|---|
| 2023–24 | SWE-bench(Jimenez 외, ICLR 2024) | 이슈-PR 짝 2,294문항, 테스트로 채점 | 짝짓기 방식(정규식으로 PR 설명의 이슈 참조를 뽑음)이 불일치의 원인이라고 지목(§1). 이 저장소 `swe_bench/` |
| 2024-08 | SWE-bench Verified(OpenAI) | 사람 주석으로 500문항 선별(명세 부족·테스트 과도 문항 제외) | 이 논문의 예비 연구 대상. 사람이 걸렀어도 13.6%가 남는다는 것이 출발점(§2.1.1) |
| 2024-10 | SWE-Bench+(Aleithan 외, arXiv:2410.06992) | 해답 누출·약한 테스트 | 논문 §8이 "해답 누출"의 선행으로 인용 |
| 2025 | SPICE(Oliva 외, ASE 2025) | SWE-bench식 데이터의 이슈 명확도·테스트 범위·노력 추정 자동 라벨 | 가장 가까운 자동 점검기. 644문항 비교(§8). 우리 재계산 κ = 0.10(`03` §7) |
| 2025-03 | Are "Solved Issues" Really Solved?(Wang 외, ICSE 2026) | 통과 패치가 정답과 다르게 동작하는 비율 | 오라클이 **너무 약해** 틀린 패치를 통과시키는 방향. 이 논문은 반대로 오라클이 **과제 밖을 요구해** 맞는 패치를 기각하는 방향. 이 저장소 `swebench_solved_issues/` |
| 2025-06 | UTBoost(Yu 외, arXiv:2506.09289) | 테스트 보강으로 해결률 재평가 | 논문 §8 인용. 이 저장소에 폴더 없음 |
| 2026-02 | OpenAI, "Why we no longer evaluate SWE-bench Verified" | 일관되게 못 푼 138문항의 59.4%에 테스트·명세 결함(좁은 테스트 35.5%, 넓은 테스트 18.8%), 오염 증거 | 논문 §2.2.2가 "동시기 분석과 결론이 일치"라고 적고, §8이 SC가 겹친다고 적음(`03` §8 대조) |
| 2026-03 | SWE-ABS(Yu 외, arXiv:2603.00520) | 적대적으로 테스트를 강화 | 같은 연구실 계열(저자 겹침: Xu, He). 논문 §8 인용 |
| 2026-07 | **PAIChecker** | 짝짓기 단계의 불일치 분류와 점검기 | |

## 2. 가까운 대안

- **SPICE:** 이슈 명확도·테스트 범위 라벨. 같은 SWE-Gym 644문항에서 SPICE 143, PAIChecker 281 플래그이고 공통 78입니다. 우리 계산으로 κ 0.10(우연보다 조금 위)이라 두 점검기는 사실상 다른 구성을 잽니다. 어느 쪽이 사람 라벨에 가까운지는 논문에 없습니다.
- **OpenAI 감사(2024 주석, 2026 재감사):** 사람 주석. 구분은 "문제 진술과 테스트의 관계"이고 PR의 이력(후속 PR, 다른 이슈)은 보지 않습니다. PAIChecker는 후속 PR과 토론을 봐서 DP·FP·IS를 잡습니다.
- **PatchDiff(`swebench_solved_issues/`):** 에이전트가 낸 통과 패치를 검사합니다. 문항 단위 겹침은 `03` §8.
- **ABC 점검표(`agentic_benchmark_checklist/`):** 벤치마크 수준 점검표이고 문항 수준 점검이 아닙니다.

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 | 어디서 |
|---|---|---|
| `swe_bench/` | 이슈-PR 짝과 F2P∧P2P 채점의 정의. 짝짓기 방식이 불일치의 원인. 채점 코드 구멍(SKIPPED F2P)은 별개의 오라클 결함 | `03` §8 |
| `swebench_solved_issues/` | 반대 방향의 오라클 결함(거짓 통과). Verified 500에서 문항 단위로 겹쳐 봄: 두 결함은 거의 다른 문항 | `03` §8 |
| `agentic_benchmark_checklist/` | ABC는 SWE-bench에 과제 타당성(T) 위반이 없다고 판정. PAIChecker의 68/500은 이 판정과 어긋나는 증거 | `03` §9 |
| `construct_validity/` | 벤치마크 445편 체계적 검토. PAIChecker는 "과제 구성"의 결함이고, 현상·과제·지표 중 과제와 지표 사이 | `03` §9 |
| `agents_that_matter/` | 순위를 정확도만으로 읽지 말라는 비판. 이 논문의 재순위도 표본 오차 대비 점검이 필요 | `03` §5 |
| `validation_evidence/`, `bug_repro_cogen/`, `tdd_codegen_theory/` | 에이전트 쪽 검증 신호와 오라클의 약점. 오라클 자체가 어긋나 있을 때는 이 신호들의 해석도 달라짐 | — |

## 4. 구성 요소 출처

- 열린 코딩과 신뢰도: 근거 이론(Stol 외 2016) 기반 정성 연구 관행, Cohen's κ(Pérez 외 2020 인용).
- 서브에이전트 구조: Mini-SWE-Agent(Yang 외)를 개조해 curl과 GitHub API를 줌.
- 분류 기준 IS의 "보고서 세 요소(재현 코드, 실제 동작, 기대 동작)": Bettenburg 외 2008 "What makes a good bug report?"와 저장소 이슈 템플릿.
- 라벨 안내 질문: OpenAI의 SWE-bench 주석 지침서에서 가져옴.

## 5. 공식 저장소와 자료 (GitHub API, 확인 2026-12-07)

| 항목 | 값 |
|---|---|
| 저장소 | `github.com/manyiResearch/PAIChecker` |
| 라이선스 | MIT |
| 별 / 생성 / 마지막 push | 17 / 2026-07-30 / 2026-08-07 |
| 커밋 | `0f0a2aee`(분석 시점 main) |
| 크기 | 1.6 MB(API `size`), `labelled_data/swe-bench-analysis.csv` 6.8 MB(문항 본문과 131개 에이전트 해결 여부 포함), `swe_gym_all.csv` 80 KB, `swe_bench_multilingual.csv` 11 KB |
| 내용 | 파이썬 파이프라인(`src/`), 프롬프트(`src/config/multi_swe_detector.yaml`), Codex·Claude Code 스킬, 입력 형식 문서, 예시 한 건, 라벨 CSV 셋 |
| 없는 것 | 점검기 예측 결과(어느 백본·방법의 것도), 기준선 코드·프롬프트, 표 3·4·5의 문항별 출력, 현실 점검 78건 목록 |
| 실행 환경 | Python 3.13+, litellm 호출(`caching=True`), 온도 설정 없음 |

받은 것: 라벨 CSV 셋만 `data/`에 둡니다(합계 6.9 MB, gitignore). 저장소 clone은 하지 않았고 프롬프트·파이프라인 파일 몇 개를 `.scratch/`에서 정적으로 읽었습니다. 실행, 설치, 모델 호출은 하지 않았습니다.

## 6. 학회

ASE 2026(41st IEEE/ACM International Conference on Automated Software Engineering, 뮌헨, 2026-10-12–16) 연구 트랙. 확인: `conf.researchr.org/track/ase-2026/ase-2026-research-track`의 일정 표에서 이 논문 항목이 `prog-track` 표지 "Research Papers"로 표시됨(같은 시간대 칸에 Industry Showcase·NIER·Tools 트랙 행사가 함께 나열되어 있어 표지로 구별). Crossref DOI 10.1145/3832783.3837557: proceedings-article, 제목과 저자 3명 일치, 논문집 pp. 3315–3327(13쪽), 발행 2026-10-07, Crossref 라이선스 필드 CC BY 4.0(ACM 오픈 액세스 판).
