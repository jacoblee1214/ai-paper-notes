---
title: "OpenHands 논문의 표를 다시 계산했습니다: 같은 시기 특화 시스템과 구분되지 않고, 반복 상한은 논문에 없습니다"
date: 2026-12-05
venue: "ICLR 2025 포스터"
venue_note: "ICLR 2025 공식 목록(iclr.cc/static/virtual/data/iclr-2025-orals-posters.json)에서 제목과 저자 24명을 확인했고 decision Accept (Poster), Poster Session 4(2025-04-25), 목록 id 29831, OpenReview forum OJd3ayDDoF로 확인(2026-12-05). 분석 판은 arXiv v3(ICLR 2025 표기)입니다."
tags: [LLM 에이전트, 코딩 에이전트, 에이전트 하네스, SWE-bench, 에이전트 평가, 검증 모드]
paper: "OpenHands: An Open Platform for AI Software Developers as Generalist Agents (arXiv:2407.16741)"
code: "https://github.com/OpenHands/OpenHands"
summary: "OpenHands 논문의 표 3-7을 정수 정합과 표본 오차로 점검하고, SWE-bench Lite의 공개 해결 목록 10개로 같은 300문항 짝지은 비교를 했습니다. 논문 26.0%는 같은 시기 특화 시스템(Agentless, Moatless, Aider)과 구분되지 않고, 15개 벤치마크의 기준선 비교는 Holm 보정 뒤 유의한 우위가 없습니다. 공개 궤적 300개에서 26.3%가 finish 없이 끝났고 그 해결률은 8.9%이며, 논문에 없는 반복 상한이 코드에서는 벤치마크마다 다릅니다(SWE-bench 30, WebArena 15, HumanEvalFix와 GPQA 10)."
---

# OpenHands 논문의 표를 다시 계산했습니다: 같은 시기 특화 시스템과 구분되지 않고, 반복 상한은 논문에 없습니다

*OpenHands*(Wang 외, ICLR 2025 포스터, arXiv:2407.16741, 구 OpenDevin)는 이벤트 스트림, Docker 샌드박스, CodeAct 행동 공간, 에이전트 위임, 15개 벤치마크 평가 틀을 묶은 오픈소스 에이전트 플랫폼입니다. 이 글은 논문 표를 다시 계산하고, SWE-bench 실험 저장소에 공개된 결과로 같은 문항 짝지은 비교를 하고, 공개 궤적 300개로 평가 하네스가 결과에 주는 영향을 센 기록입니다. 모델 호출, 에이전트 실행, Docker, 설치는 하지 않았고 공식 코드는 논문 시점 태그 0.8.1을 정적으로 읽었습니다. **논문의 SWE-bench 외 14개 벤치마크는 문항별 결과가 공개돼 있지 않아 파일로 재현하지 못했습니다.**

## SWE-bench Lite: 같은 문항 짝지은 비교

논문 표 4는 CodeAct v1.8(claude-3.5-sonnet)이 Lite 300문항의 26.0%(78개)를 푼다고 적습니다. 저장소의 공개 제출 목록은 80개(26.7%)라서 같은 실행인지 확인할 수 없습니다. 이 80개 목록을 같은 시기 제출 8개와 문항 단위로 맞춰 정확 McNemar 검정(Holm 보정)을 했습니다.

![SWE-bench Lite 짝지은 비교](images/own_lite_paired.png)

- Agentless(gpt-4o) −0.7%p, 같은 모델 Moatless 0.0%p, Aider +0.3%p로 구분되지 않습니다(부트스트랩 구간 약 ±5%p, Holm p = 1.0).
- AutoCodeRover와 SWE-agent(gpt-4, gpt-4o)보다는 +7.7 ~ +8.7%p로 Holm 뒤에도 유의하지만, 이 셋은 모델이 달라 하네스 효과와 모델 효과가 분리되지 않습니다.
- 논문 표 3의 SWE-agent 기준선은 gpt-4-1106(18.0%)입니다. 같은 모델의 SWE-agent 제출(23.0%, 69개)이 저장소에 있었고 짝지은 차이는 +3.7%p(구간 −1.7 ~ +8.7, p = 1.0)입니다.
- 9개 제출 중 하나라도 푼 문항은 153개, 모두 푼 문항은 12개, 아무도 못 푼 문항은 147개입니다.

## "범용 에이전트" 주장

논문 §4.1은 같은 CodeAct 에이전트가 세 범주에서 경쟁적이라고 합니다. 값을 낸 에이전트를 보면 CodeAct v1.8은 4개 벤치마크, 이전 버전 v1.5가 10개, 다른 에이전트(GPTSwarm, 0.8.1 코드에 없음)가 GAIA입니다. 같은 표의 가장 강한 기준선과 비교하면(비짝지음 Fisher, 12개 Holm) 유의하게 높은 곳은 0개, 유의하게 낮은 곳은 MiniWoB++ 1개(−50.4%p)입니다.

![기준선과의 차이](images/own_baseline_diff.png)

보정 전에 우위로 보이는 GAIA, GPQA, AgentBench, MINT 수학의 기준선은 한 세대 낮은 모델(gpt-4 계열)이고 GPQA 기준선은 도구 없는 CoT라서 하네스의 기여로 읽을 수 없습니다. 60개 표 행 중 11개는 어떤 정수 k/n으로도 나오지 않고, 표 3과 표 4의 gpt-4o-mini Lite 값이 6.3%와 7.0%로 다릅니다. 모든 값이 단일 실행이며 구간이 없습니다.

## 논문에 없는 하네스 설정

논문은 최대 반복 수, 비용 상한, 온도, 실행 횟수를 적지 않습니다. 코드의 평가 스크립트는 SWE-bench Lite 30, GAIA 30, WebArena 15, HumanEvalFix 10, GPQA 10이고, CodeAct는 매 턴 "남은 턴 수"를 프롬프트에 붙이며 온도 0으로 호출합니다. 공개 궤적 300개로 확인하면 최대 LLM 호출 수가 30이고 84문항이 정확히 30에서 끝납니다.

![종료 방식별 해결률](images/own_termination.png)

300문항 중 79개(26.3%)가 에이전트의 `finish` 없이 상한 또는 중단으로 끝났고 그 해결률은 8.9%(7/79)로, `finish`로 끝난 문항의 33.0%(73/221)와 다릅니다(Fisher p = 1.3e-5). 상한 전에 멈춘 29개는 종료 원인이 궤적에 남아 있지 않습니다. 코드는 상한·오류로 끝나도 그 시점의 패치를 그대로 채점합니다.

![호출 수 분포](images/own_calls_hist.png)

## 비용

각주 2(2,294문항 x $3 = $6.9k)는 맞고, 각주 4(Lite gpt-4o 약 $600)는 표 4 평균 $1.72 x 300 = $516과 다릅니다. 공개 궤적 300개의 평균 비용은 $1.14(표 $1.10), 해결 하나당 총 지출은 $4.28이며 지출의 79.9%가 미해결 문항에 쓰였습니다.

## 자기 보고와 숨은 테스트

`finish`로 끝난 221개 중 마지막 메시지가 성공을 단언한 167개(규칙 기반 분류)의 62.9%(105개)가 숨은 테스트에서 미해결입니다. 무작위 10개를 읽으면 9개가 분명한 성공 선언이었습니다. 이 값은 논문이 측정한 것이 아니라 공개 궤적에서 우리가 센 대략치이며, 에이전트의 자기 보고만으로는 해결 여부를 알 수 없다는 뜻입니다.

## 코드와의 차이, 한계

- 논문 §2.2가 설명하는 REST action execution API 런타임은 이후 구조이고, 7월 실험 코드의 기본 샌드박스는 SSH 박스입니다. 컨테이너의 네트워크 차단 설정은 코드에서 찾지 못했습니다(정적 읽기, 접속은 시험하지 않음).
- 평가에서는 사용자 응답이 "사람에게 도움을 청하지 말 것"으로 자동 처리됩니다.
- 공개 제출의 모델 표기는 제출일보다 뒤의 스냅샷이라 근거로 쓰지 않았습니다.
- 재현에는 Docker와 모델 API가 필요합니다. 이 분석은 저장된 결과와 궤적, 정적 코드 읽기만 썼습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. OpenHands 논문 분석 (arXiv:2407.16741)](analysis/01_paper_analysis.md)
- [02. 계보, 가까운 대안, 이 저장소의 관련 분석](analysis/02_prior_work.md)
- [03. 표 재계산, 통계 검정, 하네스 효과](analysis/03_analysis.md)
- [04. 논문 대 공식 코드 (정적 대조)와 주장 검증](analysis/04_code_verification.md)
