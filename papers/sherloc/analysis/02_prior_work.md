# 02. 계보, 가까운 대안, 이 저장소의 관련 분석

## 1. 계보와 구성 요소의 출처

| 구성 요소 | SHERLOC의 쓰임 | 출처(논문 참고문헌) |
|---|---|---|
| 추론과 도구 호출을 섞는 루프 | 단일 추론 LLM이 도구 4개를 번갈아 부름 | ReAct(Yao 외, 2023), CoT(Wei 외, 2022), Toolformer(Schick 외, 2023) |
| 이슈 기반 정보 검색식 위치 찾기 | 비교 대상 | BugLocator(2012), BLUiR(2013), AmaLgam(2014), SWERank(Gangi Reddy 외, ICLR 2026, 학습한 검색-재순위) |
| 에이전트식 위치 찾기 | 직접 경쟁 대상 | LocAgent(ACL 2025, 코드 그래프), OrcaLoca(ICML 2025, 우선순위 행동 스케줄링), CoSIL(ASE 2025), SWE-Debate(ICSE 2026, 다중 에이전트 토론), RepoSearcher/ToolTrain(ICSE 2026, 도구 통합 RL) |
| 실행 신호 기반 결함 위치 찾기 | 실행하지 않는다는 점에서 구별 | 스펙트럼 기반(Jones 2002, Abreu 2007), 변이 기반(Moon 2014), AutoFL(Kang 2024, 실패하는 테스트가 한 개 필요) |
| 위치 찾기와 수리의 분리 | 위치·진단을 수리 에이전트에 주입 | Agentless(Xia 외, FSE 2025), AutoCodeRover(2024), SWE-agent(2024), OpenHands(ICLR 2025) |
| 암묵 지식 통제 | 마스킹·섞기 통제 | SWE-Bench Illusion(Liang 외, ICSE-SEIP 2026): 모델이 추론하지 않고 기억한다는 지적 |
| 통계 | 짝지은 부트스트랩, McNemar, Holm | Dror 2018, McNemar 1947, Edwards 1948, Holm 1979 |
| 소견 품질 판정 | 정답 패치를 본 GPT-5.2 판정자 | OpenAI 시스템 카드(GPT-5.2) |

새로움은 방법보다 평가 축에 있습니다. 위치 찾기 방법 자체(도구 4개, 20턴 루프)는 SWE-agent류 도구 설계의 작은 변형이고, 저자가 내세우는 차별점은 (1) 훈련·다중 에이전트 없이 최고 파일 수준 점수, (2) 위치와 함께 진단 소견을 내고 그 소견이 수리 해결률을 바꾸는지를 10셀 격자에서 잰 것입니다. SWE-Debate와 OrcaLoca도 자유 형식 보고서를 낸다고 논문이 인정하므로(§1), "진단을 낸다"는 점 자체는 처음이 아니고 "진단을 수리에 주입해 해결률과 토큰을 재고 품질별로 나눴다"가 새 부분입니다.

## 2. 가까운 대안

| 대안 | 같은 점 | 다른 점 |
|---|---|---|
| SWERank | Lite 파일 수준 정확도 비교 대상 | 학습한 검색-재순위(32B 재순위기). 진단 없음 |
| SWE-Debate | 자유 형식 보고서와 수정 계획까지 냄 | 다중 에이전트 토론. SHERLOC은 단일 모델 |
| OrcaLoca | 에이전트식, 보고서 출력 | 행동 스케줄링과 거리 인지 문맥 가지치기. 모델 Qwen-32B에서 Verified 56.78% |
| ToolTrain(RepoSearcher) | Verified recall 비교(68.03%) | 도구 통합 강화학습으로 훈련. SHERLOC은 훈련 없음 |
| Agentless 위치 찾기 단계 | 위치 찾기를 수리와 분리 | 고정 파이프라인, 진단 없는 위치만 전달. 이 저장소 `agentless/` |
| 에이전트 기준선(SWE-agent, OpenHands) | 하류 수리 틀 | SHERLOC은 이들의 첫 소스 편집 이전 구간을 외부 위치 찾기로 대체 |

## 3. 이후의 변화

- 이 분석 시점(2026-12-05)에서 SHERLOC 인용 논문이나 후속 재현을 확인하지 못했습니다(웹 검색을 쓰지 않았고 공식 저장소의 이슈·PR 목록도 읽지 않았습니다). 확인한 것은 공식 저장소가 2026-12-04까지 푸시되고 있고 SHERLOC 레시피는 2026-08-27 커밋 `cb54e911`(PR #1520) 이후 따로 수정되지 않았다는 점뿐입니다(`gh api commits?path=recipes/sherloc`).
- 공식 레시피는 위치 찾기 코드와 SWE-bench 채점 코드만 담고 하류 수리 주입, GPT-5.2 판정자, 패치 없는 검증기, 문항별 결과는 담지 않습니다(`04`).

## 4. 이 저장소의 관련 분석과의 관계

| 폴더 | 인용 카드의 핵심 | SHERLOC과의 관계 |
|---|---|---|
| `agentless/` | 고정 3단계, 위치 찾기와 수리 분리, Lite 96/300 | 같은 벤치마크의 위치 찾기 단계. Agentless는 위치만 넘기고 SHERLOC은 진단까지 넘김. Lite-S 분류(정보 부족·오도)가 Lite 위치 찾기 정확도 해석에 쓰임 |
| `openhands/` | 이벤트 스트림 플랫폼, CodeAct | SHERLOC의 하류 수리 틀 중 하나 |
| `swe_agent/` | ACI 설계, 도구 인터페이스 | 하류 수리 틀 중 하나이자 SHERLOC 도구 설계의 직접 선행 |
| `swe_bench/` | Lite·Verified의 구성 | 위치 찾기 정답이 정답 패치의 파일·줄이라는 점의 출처 |
| `swebench_solved_issues/` | 해결 판정 패치 877개를 개발자 테스트로 재검사 | 해결률이 정답 패치 동작과 일치하는지의 한계. 하류 해결률 해석에 필요 |
| `self_repair/` | 자기 수리의 이득은 피드백(진단) 품질에 달림 | 진단 품질이 수리를 좌우한다는 같은 주장의 코드 생성판. SHERLOC은 이를 저장소 수준에서 관측 데이터로 확인 |
| `error_location_correction/` | 오류 찾기가 약하고 오라클 위치를 주면 수정이 좋아짐 | 위치(진단)를 주입하면 수정이 개선된다는 같은 구조 |
| `agentdebug/` | 근본 원인 단계 찾기와 교정 피드백, 재실행 | 진단을 수리 에이전트에 주입하는 설계의 일반 에이전트판 |
| `precise_uncoupled/` | 리뷰어 정밀도와 비판 반영(업테이크)이 분리됨 | 진단 품질과 수정 결과를 따로 재는 같은 문제의식. SHERLOC은 품질을 판정자로, 결과를 해결률로 잼 |
| `impossiblebench/`, `swebench_solved_issues/` | 테스트를 악용하거나 검증이 놓치는 경로 | SHERLOC의 해결률은 숨은 테스트 통과라 이 한계를 공유 |
| `reflexion/`, `critic/`, `cannot_self_correct/` | 자기 반성과 외부 피드백의 효과 | SHERLOC의 진단은 같은 모델이 아니라 더 큰 별도 모델이 만든 외부 피드백 |
| `agentracer/`, `who_and_when/`, `mast/` | 실패 귀인 | 진단의 정답성을 정답 패치로 채점하는 방식과 대비(귀인 벤치마크는 주석자·판정자 사용) |
| `upward_deception/`, `trace_reward_hacking/` | 에이전트의 실패 은닉·보고 | SHERLOC은 수리 에이전트의 자기 보고를 재지 않음 |

폴더가 `ls`로 확인되는 이름만 적었습니다. 이 묶음의 다른 논문(`pararecover/`, `reskill/`, `verification_trap/`)은 아직 없어 링크하지 않았습니다.

## 5. GitHub·자료 표

| 자료 | 내용 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| `NVIDIA-NeMo/Skills` (모노레포) | NeMo-Skills, `recipes/sherloc/` 포함 | Apache-2.0 | 1,073 | 2026-12-04 | 저장소 전체 약 400 MB(`gh api`의 size 399,630 KB). sparse checkout으로 `recipes/sherloc/`(536 KB)만 읽음 |
| `recipes/sherloc/` | 위치 찾기 루프, 도구, 프롬프트, SWE-bench 채점, 단위 테스트 | Apache-2.0 | - | 레시피 커밋 2026-08-27(`cb54e911`) | 읽은 커밋 `b123c1ac994f105a0624c099725229bfd1fd19d8`(2026-12-03) |
| SWE-bench Verified / Lite | 데이터와 정답 패치 | 공개(HF `princeton-nlp`) | - | - | 받지 않음. 저장소 스냅샷 pickle은 공식 레시피에도 없음 |
| 논문 PDF | Anthology 판 29쪽(1.3 MB), arXiv v2 31쪽, v1 26쪽 | CC BY 4.0(arXiv, Anthology) | - | - | v2에만 NVIDIA 저작권 고지 |
