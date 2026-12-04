# 02. 계보와 관련 작업: Precise Debugging Benchmark (arXiv:2604.17338)

## 1. 계보 (논문 §6과 부록 A에 근거, 직접 읽음)

| 줄기 | 작업 | PDB와의 관계 |
|---|---|---|
| 코드 생성 평가 | HumanEval(Chen 2021), APPS, BigCodeBench(Zhuo 2024), LiveCodeBench(Jain 2024) | 원본 과제와 단위 테스트의 출처. 테스트 적절성은 "상류 요건"(§3.3)이라며 PDB가 책임지지 않음 |
| 디버깅 벤치마크 | Defects4J(Just 2014), DebugBench(Tian 2024), 다국어 코드 수리 벤치마크(Liu 2024), CodeEditorBench(Guo 2024), SWE-bench(Jimenez 2023) | 모두 단위 테스트 통과만 채점한다는 것이 PDB의 비판점. DebugBench 40문항에 PDB 지표를 적용해 격차가 재현된다고 보고(표 7) |
| 버그 합성 | 돌연변이 테스트(PIT, mutmut, Jia & Harman 2011), 결함 주입, SWE-smith(Yang 2025a) | PDB는 연산자 기반 변이 대신 ODC 분류에 조건화한 LLM 생성을 씀. 파일럿에서 연산자 기반은 "프런티어 모델이 통과·정밀도 90% 이상이라 변별 불가"였다고 함(부록 A, 데이터 미제시). 기본 변이 연산자는 23개 하위 유형 중 10개만 덮는다고 함(표 5) |
| 결함 분류 | ODC(Chillarege 1992) | 8유형 중 코드 수준으로 표현되는 5유형을 사용(Function, Interface, Documentation 제외) |
| 패치 최소성 | 검색 기반 자동 프로그램 수리의 패치 크기 기준, AdaPR(Dai 2025: 위치 파악과 선호 학습으로 최소 수정 생성) | 패치 최소성을 목표로 삼은 선행. PDB는 이를 평가 지표로 만들고 학습 보상으로의 사용은 열어 둠 |
| 에이전트 디버깅 | FixAgent(Lee 2025), RepairAgent(Bouzenia 2025), COAST(Yang 2025b), SWE-agent | PDB의 반복·에이전트 실험(§5.2)의 대상. 자체 구현의 간단한 3회 반복이고 SWE-agent류를 직접 돌리지는 않음(Claude-Code만 예외) |
| 후속 | PreciseCoder(공식 README의 후속 작업 안내): 정밀도 보상으로 코딩 모델을 강화학습 | 이 논문이 "다음 일"로 적은 학습 활용(부록 G)을 저자들이 이어 감. 본 분석에서는 읽지 않음 |

- 새로 한 것으로 주장하는 것(§1): (i) 어떤 코딩 데이터셋이든 디버깅 벤치마크로 바꾸는 파이프라인, (ii) 편집 정밀도와 버그 재현율, (iii) 이 지표로 본 모델 비교와 반복·에이전트 결과.
- 새롭지 않은 것: 한 줄 버그 합성(돌연변이 테스트, DebugBench), 테스트 통과 외 지표 필요성(코드 리뷰 가능성, 최소 패치 선호), "대규모 재작성은 검토하기 어렵다"는 문제의식(§1이 근거로 Sobania 2023을 인용).

## 2. 가까운 대안과 비교

| 작업 | 질문 | PDB와의 차이 |
|---|---|---|
| DebugBench(Tian 2024) | 모델이 인공 버그를 고치는가 | 통과율만. PDB는 같은 데이터의 40문항에 정밀도를 더해 보임 |
| SWE-bench Solved Issues(arXiv:2503.15223) | 통과한 패치가 정말 맞는가 | 같은 문제의식의 실제 버그 쪽: 통과했지만 정답과 다르게 동작하는 패치 규모를 실측. PDB는 "정답과 다른 곳을 건드린 정도"를 줄 단위로 재지만 동작이 다른지는 재지 않음 |
| ImpossibleBench(arXiv:2510.20270) | 모델이 테스트를 악용하는가 | 테스트 악용을 "통과 = 명세 위반"인 과제로 잼. PDB 초록의 "unit tests를 hack한다"는 표현은 악용이 아니라 과한 재작성을 가리킴 |
| Self-Repair(arXiv:2306.09896) | 피드백 품질이 수리 이득을 바꾸는가 | 수리 후 통과율만 봄. 수리가 얼마나 넓게 고쳤는지는 보지 않음. PDB의 반복 실험은 통과를 올리면서 정밀도는 그대로라고 주장 |
| Teaching LLMs to Self-Debug(arXiv:2304.05128) | 실행 결과와 설명으로 반복 디버깅 | 반복의 이득만 봄. PDB는 이 반복이 편집 범위를 넓힌다는 반대 면을 제시 |
| Error Location and Correction(arXiv:2311.08516) | 위치를 알면 수정이 되는가 | 오라클 위치를 주면 수정이 좋아진다는 선례. PDB는 위치 파악을 정밀도·재현율로 암묵적으로 잼(어디를 건드렸는가) |

## 4. 공개 자료 표 (확인일 2026-12-04)

| 자료 | 위치 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 공식 코드 | `github.com/Bill1235813/PDB` | MIT | 별 6, 마지막 push 2026-10-15, 커밋 `fbfa901`, clone 81 MB(결과 46 MB, 데이터 25 MB 포함) |
| 프로젝트·리더보드 | `precise-debugging-benchmark.github.io`(저장소 `Precise-Debugging-Benchmark/...github.io`, 마지막 push 2026-10-15) | (확인 안 함) | |
| 벤치마크 | HF `Precise-Debugging-Benchmarking/PDB-Single`(5,751), `PDB-Single-Full`(7,589), `PDB-Multi`(256), `PDB-Wild`(484) | MIT | 각 0.1–0.9 MB parquet |
| 모델 출력과 점수 | HF `Precise-Debugging-Benchmarking/PDB-Results` | MIT | 전체 750 MB, 점수 파일 `eval_results/`는 파일당 12.3 MB 이하(합 약 217 MB), 출력 `debug_results/`는 파일당 최대 22 MB |
| 후속 | PreciseCoder(공식 README 안내, `precise-coder-rl.github.io`) | | 읽지 않음 |
| 학회 | NeurIPS 2026 Evaluations & Datasets 트랙 포스터 | | `neurips.cc/virtual/2026/poster/139017`(reading_list 14절, 2026-12-03 확인) |

arXiv 판: v1 2026-04-19, v5 2026-10-05(분석 판). v1–v4는 읽지 않아 판 간 차이는 확인하지 못했습니다(v5 표 1에 2026-04 이후에 나온 모델이 들어 있어 판 사이에 내용이 바뀐 것은 분명합니다).
