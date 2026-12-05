---
title: "Self-Programmed Execution을 표로 다시 계산해 봤습니다: 모델이 쓴 프로그램이 턴 전이를 정할 때 무엇이 검증되었나"
date: 2026-12-06
venue: "NeurIPS 2026 구두"
venue_note: "NeurIPS 2026 구두. 공식 목록 neurips.cc/static/virtual/data/neurips-2026-orals-posters.json에서 id 155632, eventtype Oral, decision Accept (oral)을 확인했습니다(2026-12-06). 분석 판은 arXiv v3(2026-11-06)입니다."
tags: [LLM 에이전트, 하네스, 오케스트레이션, 코딩 에이전트, 평가 통계, 검증 모드]
paper: "Self-Programmed Execution for Language-Model Agents (arXiv:2605.06898)"
code: "https://github.com/lukejoconnor/spell"
summary: "에이전트의 턴 전이와 종료를 하네스가 아니라 모델이 쓴 프로그램이 정하게 하는 SPE와 그 구현 Spell을 논문 표와 공개 파일로 다시 계산했습니다. 코딩 벤치마크의 경쟁력은 동등성 검정이 아니고, 보고된 짝 검정 7개를 Holm으로 묶으면 AppWorld만 남으며, 공개된 AppWorld 문항별 표의 Spell 열은 논문과 다릅니다. 표 12의 Codex 행은 가격표로 재현되지 않고 비용 순서 불변 문장은 쌍 2개에서 어긋납니다. 모델 호출과 코드 실행은 하지 않았습니다."
---

# Self-Programmed Execution을 표로 다시 계산해 봤습니다

*Self-Programmed Execution*(O'Connor, NeurIPS 2026 구두, arXiv:2605.06898)은 에이전트의 턴 사이 상태 전이를 하네스가 아니라 **모델 완성 자체가 프로그램**이 되어 정하게 합니다(SPE). 하네스는 그 프로그램을 평가만 합니다. 구현은 Lisp 방언 Spell이고, 학습되지 않은 기존 모델이 문맥 속에서 Spell을 배워 Terminal-Bench, SWE-bench Lite 등을 푸는지 같은 모델의 Codex CLI, mini-swe-agent, Claude Code와 비교합니다. 논문 표(v3)와 공개 파일(AppWorld 문항별 표, 가지치기 추적 지표)로 재계산했고 코드는 정적으로만 읽었습니다. **모델 호출, 에이전트 실행, 코드 실행은 하지 않았습니다.**

## 형식 결과는 맞지만 "정책 없음"은 정상 경로의 말입니다

정리 2.5는 `x* := let c = lm q in eval c`가 평가기의 SPE 상태라는 것이고, 증명은 모든 경계 상태의 인용이 허용되는 완성이라는 한 줄입니다. 따름정리 2.6(보편성)도 같은 방식으로 나옵니다. 논문 스스로 "어떤 정책이 표현되느냐가 아니라 누가 책임지느냐가 달라진다"고 적으니, 이것은 표현력 결과이고 모델 능력이나 이득에 대한 주장이 아닙니다. 또 증명은 순수 코어 언어에 대한 것이라, 실제 Spell에 남는 하네스 고정 부분(시스템 프롬프트의 작업 흐름 지침 약 2.8k 단어, 복구 최대 2회, 달러·깊이 상한)은 형식 밖입니다. 관찰된 프로그램도 대부분 턴마다 자기 호출 하나, 도구 묶음 호출, 컨텍스트 가지치기로 이뤄진 ReAct 변형이었고 명시적 `!llm-self`는 0회였습니다.

## "코딩에서 경쟁력이 있다"는 동등성이 아닙니다

GPT-5.4 medium에서 SWE-bench Lite는 Spell 171, Codex 172(짝 p=1.0), Terminal-Bench(80)는 36 대 39(p=0.549)입니다. 행마다 한 번 실행했고 문항별 결과는 공개되어 있지 않아, 불일치 쌍 수를 논문의 p값에서 복원하거나 가정했습니다. TB는 불일치 11쌍(4 대 7)으로 복원되고 Codex − Spell 구간은 [−4.3, +11.8]%p입니다. SWE는 불일치율 10%를 가정하면 [−3.3, +4.0]%p입니다. 즉 ±4%p 정도의 차이는 배제하지 못합니다. 비용은 같은 노력에서 코딩 두 벤치마크의 모든 셀에서 Spell이 1.3–3.2배 낮고 총 토큰은 3.0–7.4배 적습니다(본문의 "약 4배"는 요약). 다만 비용이 같은 지점끼리는 격차가 사라집니다(Codex low 38/80, $39.43 대 Spell high 40/80, $40.72).

![비용-정확도](images/own_frontier.png)

## 짝 검정 7개를 한 묶음으로 보정하면 AppWorld만 남습니다

논문이 보고하는 Spell 대 X 짝 비교는 7개(그림 4의 4개, mini-swe-agent 2개, Opus 1개)입니다. 정확 부호 검정을 재현하고 Holm을 걸면 AppWorld(0.002)가 0.014로 남고, mini-swe-agent가 TB에서 "유의하게" 높다(0.0215)는 0.129, LongBench 열세(0.041)는 0.205입니다. 사전 지정 가설이 아니므로 묶음은 임의이고 "보정에 약하다"의 크기를 보는 용도입니다.

![p값과 Holm](images/own_pvalues.png)

## 공개된 AppWorld 문항별 표가 논문과 다릅니다

공개된 `appworld_obs5_per_item.tsv`(57행)를 다시 세면 Codex 열은 논문과 일치하지만(36/57, $10.98) Spell 열은 27/57, $27.62, 최대 항목 비용 $2.94로 논문의 24/57, $32.99, $2.40과 다릅니다. 공개 표의 입력은 2026-05-01 실행이고 논문의 최종 실행인지는 확인할 수 없습니다. 방향(Spell이 낮음)은 같지만 불일치 쌍이 (1, 13)에서 (2, 11)로 바뀌어 p가 0.0018에서 0.0225가 되고, 4개 비교 묶음 Holm 뒤 0.09로 유의하지 않습니다.

## 비용 회계 두 곳이 어긋납니다

- 표 12의 평균 토큰에 가격표를 곱하면 Spell 행은 보고 비용과 1% 안에서 맞지만 Codex 행은 보고 비용의 57–58%(TB $27.32 대 $46.96, SWE $91.42 대 $161.82)만 설명됩니다. Codex의 출력 열(5k/항목)이 추론 토큰을 뺀 값으로 보입니다.
- 부록 C.6.2는 "달러 상한 재산정이 어떤 비교 쌍의 비용 순서도 바꾸지 않는다"고 쓰지만, (Spell default high $40.72, Codex medium $46.96 → $40.67)과 (Spell `:coding` high $37.88, Codex low $39.43 → $37.83)에서 $0.05 차이로 순서가 뒤집힙니다. 결론에는 영향이 없습니다.

## 종료 선언과 실패 처리는 측정되지 않았습니다

SPE에서 종료는 모델이 자기 호출 없는 마지막 표현식을 내는 것입니다. 하네스가 끝을 확인하지 않는 점은 Codex CLI도 같고, 성공은 외부 채점이 정합니다. 논문은 모델의 성공 주장을 기록하거나 채점과 대조하지 않습니다. 대리 지표로 오류 행을 뺀 실행 중 미해결 비율을 세면 TB Spell 51.4%, Codex 46.6%, SWE 43.0%와 42.7%로 구별되지 않습니다(과제 난이도가 지배). 오케스트레이션 게임에서는 전화 게임의 보고서가 7/8인데 추적 감사 통과는 4/8이었습니다. 판정자는 LLM이고 비동기 게임의 판정자 GPT-5.6 Sol은 피검 모델이기도 합니다.

![게임](images/own_games.png)

## 코드와 논문의 차이

- SWE-Lite에서 Spell에 깊이 상한 50이 걸리는데(코드 기본값) 본문에는 없고, 이 상한이 SWE low의 3개 행을 오류로 만듭니다.
- 표 16의 "제어 형식은 드물다"는 `let`, `map`, `get`, `apply`, `if` 등 11개 형식만 센 결과입니다(`loop`, `cond`, `reduce` 등은 계수하지 않음).
- 복구 한도(읽기와 평가 공유 2회)와 TB 셸 명령 600초 상한(120초가 한 과제의 학습을 죽여 조정했다는 코드 주석)은 논문에 없습니다.
- 같은 런타임 안에 하네스 고정 ReAct(`react.spl`, 최대 30단계)가 있는데 비교에 쓰이지 않았습니다.
- TB·SWE·LongBench의 문항별 결과는 공개되어 있지 않아 짝 검정을 외부에서 재현할 수 없습니다.

## 인용할 때

arXiv v3, 행마다 한 번 실행, GPT-5.4 중심입니다. 토큰·비용 이점은 코딩 벤치마크에 한정되고 LongBench·AppWorld에서는 비용이 같거나 Spell이 더 큽니다. 모델 간 비교(그림 2)는 32과제이고 v1에서 부분집합을 바꾸자 GPT-5.4의 SWE 32과제 해결률이 71.9%에서 51.6%로 달라졌으니 순위를 인용하지 마세요. 이 글의 짝지은 검정 일부는 복원 또는 가정 기반 민감도입니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [Self-Programmed Execution (arXiv:2605.06898) 논문 분석](analysis/01_paper_analysis.md)
- [Self-Programmed Execution: 계보, 가까운 대안, 이 저장소의 관련 분석](analysis/02_prior_work.md)
- [Self-Programmed Execution: 검산과 통계](analysis/03_analysis.md)
- [Self-Programmed Execution: 논문 대 코드 대조, 주장 검증, 내부 불일치](analysis/04_code_verification.md)
