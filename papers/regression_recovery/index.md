---
title: "회귀를 고치는 회복은 얼마나 어려운가: Repair-the-Repair의 결과 파일 재계산"
date: 2026-12-27
venue: "AAMAS 2027 Findings"
venue_note: "arXiv 댓글(\"Accepted to Findings of AAMAS 2027\")과 논문 본문의 ACM Reference Format에 적혀 있습니다. AAMAS 2027 공식 채택 목록은 접속하지 못해 확인하지 못했습니다(공식 목록 미확인)."
tags: [코딩 에이전트, SWE-bench, 회귀, 회복, 통계 검증, 검증 모드]
paper: "Patch-Conditioned Regression Recovery from Partial Success in Coding Agents (arXiv:2612.41320)"
project: "https://arxiv.org/abs/2612.41320"
summary: "Repair-the-Repair는 SWE-bench 43이슈에서 표적은 고쳤지만 회귀가 있는 67개 상태에서 회귀만 고치는 회복을 잽니다(Recovery@1 11.9-23.9%). 공개된 결과 CSV로 본문 수치는 모두 재현했습니다. 그러나 Effect-Aware 조건은 논문 설명과 달리 정적 분석 맥락과 추론 지시를 더 준 것이고, 조건 효과는 다중 보정 뒤 유의하지 않으며, PASS_TO_PASS 목록이 빈 8상태가 회귀로 편입되고 모델마다 다르게 채점된 흔적이 있습니다. 같은 규칙이면 헤드라인은 11.9-20.9%입니다."
---

# 회귀를 고치는 회복은 얼마나 어려운가

*Patch-Conditioned Regression Recovery from Partial Success in Coding Agents*(Lang Hong Nguyet Anh, Ho Viet Duc Luong, 하노이 과학기술대, AAMAS 2027 Findings)는 에이전트가 이슈를 고치면서 원래 되던 것을 깨뜨린 상태에서 출발해, 회귀만 고치고 고친 것은 유지하는지를 잽니다. 저자가 Hugging Face에 공개한 아티팩트(2 MB)에 상태별 결과 CSV가 있어, **논문의 표를 그림에서 읽지 않고 직접 다시 셀 수 있었습니다.** 모델 호출, SWE-bench 하니스 실행, 설치는 하지 않았고 프롬프트와 코드는 정적으로만 읽었습니다. 논문이 CC BY 4.0이지만 PDF에 출판사 저작권 고지가 있어 논문 그림은 쓰지 않고 결과 파일에서 다시 그렸습니다.

## 논문이 주장하는 것

1. 시작 상태는 F2P(표적 테스트) 통과, P2P(기존 테스트) 실패인 상태 67개(43이슈, 14이슈는 2–6상태)입니다(식 3, 17). 회복이 둘 다 통과하면 성공입니다.
2. Qwen3-Coder, Gemini 3 Flash, MiniMax M2.5가 한 번 시도했을 때 완전 회복률은 11.9–23.9%이고 표적만 유지한 경우가 회귀만 수리한 경우보다 많습니다(§6.1).
3. Generic 지시에 비해 Effect-Aware 지시는 "두 의무를 명시"해 회귀 수리를 모든 모델에서 올리지만 완전 회복에는 모델마다 다르게 작용합니다(§6.2).
4. 같은 이슈의 다른 상태에서는 결과가 달라지므로 회복 가능성은 이슈-상태 쌍의 성질입니다(§6.3).

## 재계산하면 맞는 것

67상태 × 6개 설정의 5분류(성공, 표적만, 회귀만, 실패, 무효) 개수에서 본문의 모든 퍼센트가 그대로 나옵니다(예: Qwen Generic 16/25/2/2/22, Recovery@1 23.9%). McNemar(Qwen 7 대 6, p = 1.0; Gemini 0 대 6, p = 0.031; MiniMax 4 대 4, p = 1.0), Gemini의 ΔRec +9.0%p [1.5, 17.8], 이슈 단위 상태 의존 개수, 부록 C의 변경 줄 수 상관(0.20, 0.11)이 모두 일치합니다.

![회복 결과 분포](images/own_outcomes.png)

*공개 결과 CSV에서 다시 센 6개 설정의 결과 분포(논문 그림 3과 같은 양). 무효 편집이 33–55%이고 유효 편집 중 성공은 21–36%입니다.*

## 해석이 흔들리는 곳

**1. Effect-Aware의 정체.** 논문은 이 조건이 "이미 목표를 고쳤지만 회귀를 도입했음을 명시"한다고 설명하지만, 공개 프롬프트에서는 **Generic도 "회귀를 도입했을 수 있다"고 말합니다.** 실제 차이는 정적 분석으로 만든 변경 심볼, 효과 라벨(RETURN, EXCEPTION 등 6종), 호출자 코드와 "A–E 순서로 추론하라"는 지시입니다. 테스트 이름이나 정답은 어느 조건에도 없습니다. 그러므로 측정한 것은 "의무를 명시한 효과"가 아니라 "맥락과 지시를 더 준 효과"이고 둘이 분리되지 않습니다.

**2. 조건 효과는 보정 뒤 유의하지 않습니다.** Gemini의 p = 0.031은 세 모델 Holm 후 0.094, 3모델 × 4지표 12검정 Holm 후 0.375입니다. "회귀 수리(RRR)가 세 모델에서 오른다"는 순증가 5, 5, 2상태이고 McNemar p는 0.38, 0.125, 0.77입니다. 67상태 설계에서 불일치 쌍이 13개일 때 p < 0.05에 필요한 차이는 순증가 9상태(13.4%p)입니다.

![짝 비교](images/own_paired.png)

*Effect-Aware 빼기 Generic의 차이와 이슈 군집 부트스트랩 95% 구간(10,000회, 시드 42), 정확 McNemar p(보정 전).*

**3. 빈 PASS_TO_PASS 8상태.** 공개 과제 계약에서 8상태(django-14672 4, pytest-7168 1, sphinx-8595 3)는 P2P 목록이 비어 있습니다. 식 1의 정의(전부 통과일 때 PASS)로는 이 상태들이 "P2P 실패"일 수 없습니다. 공개 코드 `status_from_report`는 빈 그룹을 FAIL로 돌립니다. 게다가 이 8상태에서 Qwen은 유효한 편집이 전부 성공(7/7)으로, Gemini·MiniMax는 전부 표적만(성공 0/26)으로 판정되어 같은 상태에 모델별로 반대 규칙이 적용된 것으로 보입니다(원 평가 로그가 없어 코드와 결과 파일로 추론). 같은 규칙으로 맞추면 헤드라인은 11.9–23.9%가 아니라 11.9–20.9%이고 조건 비교 결론은 유지됩니다.

**4. 비대칭은 설계의 기본값입니다.** 시작 상태가 (표적 고침, 회귀 있음)이므로 아무 의미 없는 유효 편집은 정의상 "표적만"이 됩니다. 아티팩트에는 회복 편집(원시 응답, 파싱된 편집)이 없어서 "회귀를 못 고친다"와 "보수적으로 건드리지 않는다"를 가를 수 없습니다. 논문 부록 A는 원시 응답을 공개한다고 쓰지만 파일에 없습니다.

**5. 상태 의존의 기준선.** 이슈 단위 개수는 모두 재현되지만 "한 쌍이라도 다르면 발산" 정의는 상태가 많은 이슈에 유리합니다. 새로 계산한 기준선에서 두 편집이 모두 유효한 쌍의 결과 상이 비율은 같은 이슈 안이 13–50%, 다른 이슈 사이가 56–68%입니다. 같은 이슈의 상태가 오히려 더 비슷하게 행동하고, 발산의 대부분(Gemini 9/10, MiniMax 12/13)은 SEARCH 블록 적용 가능성 차이입니다. 같은 상태의 반복 생성이 없어 잡음 바닥도 알 수 없습니다.

![상태 의존 기준선](images/own_divergence.png)

*두 편집이 모두 유효한 쌍에서 결과가 다른 비율. 쌍은 독립이 아니며 이슈별 쌍 수가 1–15로 고르지 않습니다.*

**6. "자기 행동에서의 회복"이 아닙니다.** 후보 58/67은 2025년 공개 SWE-bench 제출(aegis, Codev, Refact 등)의 패치이고 회복 모델은 그것을 만들지 않았습니다. 측정하는 것은 타 시스템 패치의 회귀 수정입니다.

## 인용할 때

- 인용 가능: 벤치 구성(67/43/14/38/42), 낮은 완전 회복률(조건과 위 단서 포함), 상태에 따라 결과가 달라질 수 있다는 관찰.
- 단서 필요: Effect-Aware의 효과(정체가 다름), 비대칭의 해석, 상태 의존(기준선).
- 확인되지 않은 것: 회귀를 의무로 명시하면 회귀 수리가 유의하게 는다는 주장, 에이전트가 자기 행동에서 회복하지 못한다는 해석.
- 재현하지 않은 것: LLM 회복 편집 생성, SWE-bench Docker 하니스 평가, 편입의 플래키 재검증(API 호출·Docker 필요).

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Hugging Face DataRepo/pcrr-artifact 를 data/pcrr-artifact/ 에 받아 둘 것
python3 analysis/pcrr_checks.py && python3 analysis/plot_figs.py
```

재계산은 CPU에서 수 초, 메모리 약 120 MB입니다(numpy, pandas, scipy, matplotlib). 아티팩트에는 라이선스 선언이 없어 데이터는 이 게시본에 넣지 않았습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Patch-Conditioned Regression Recovery from Partial Success in Coding Agents (arXiv:2612.41320)](analysis/01_paper_analysis.md)
- [02. 선행 연구와 관계](analysis/02_prior_work.md)
- [03. 재계산과 통계 검증](analysis/03_analysis.md)
- [04. 주장 검증과 불일치](analysis/04_claim_verification.md)
