---
title: "거짓 성공 논문을 다시 계산해 봤습니다: 정의는 '주장 ∧ 과제 전체 채점 실패'이고, telecom 3%와 '판정자 실패'는 그대로 읽으면 안 됩니다"
date: 2026-12-05
venue: "ICML 2026 워크숍"
venue_note: "ICML 2026 워크숍 FAGEN(Failure Modes in Agentic AI). arXiv comment의 'Accepted to FAGEN@ICML2026'와 ICML 2026 워크숍 페이지로 워크숍을 확인했습니다. 워크숍 논문 목록의 항목은 확인하지 못했습니다(공식 목록 미확인)."
tags: [에이전트, 거짓 성공, 평가, LLM 판정자, tau2-bench, AppWorld, 검증 모드]
paper: "From Confident Closing to Silent Failure: Characterizing False Success in LLM Agents (arXiv:2606.09863)"
project: "https://arxiv.org/abs/2606.09863"
summary: "에이전트가 완료를 말했지만 채점은 실패인 거짓 성공을 τ²-bench와 AppWorld에서 센 워크숍 논문의 인쇄된 수치를 다시 계산했습니다. 정의는 주장과 과제 전체 reward 0의 조합이고, 같은 정규식을 2025 τ² 궤적에 적용하면 정규식 FS 실패의 87-95%는 서술한 쓰기를 시도했으나 틀린 경우였습니다. telecom 3%는 이관 중심의 실패 구성과 마감 어휘에 크게 좌우되고, 판정자 AUROC는 표본 오차 ±0.08에서 대부분 무작위와 구별되지 않으며, 탐지기와 판정자의 표 6 비교는 유병률이 다른 모집단(7% 대 45%)에서 계산된 것으로 보입니다. 코드와 궤적이 공개되지 않아 논문 수치는 재현하지 못했습니다."
---

# 거짓 성공 논문을 다시 계산해 봤습니다

*From Confident Closing to Silent Failure*(Advani, ICML 2026 워크숍 FAGEN, arXiv:2606.09863)는 에이전트가 "환불이 처리되었습니다"라고 말했지만 채점은 실패인 경우를 **거짓 성공**이라 부르고, τ²-bench 9,876궤적과 AppWorld 1,879궤적에서 빈도를 세며 LLM 판정자가 이를 못 가린다고 주장합니다. 코드·라벨·궤적이 공개되어 있지 않아(arXiv·Hugging Face·GitHub 확인) **인쇄된 수치의 산술을 재계산**하고, 우리가 받아 둔 공식 τ²-bench 2025 결과 파일(gpt-4.1, o4-mini, claude-3.7, gpt-4.1-mini)에 논문의 정규식을 적용해 외부 점검했습니다. 논문의 8개 모델(2026)과 겹치지 않아 논문 수치의 재현은 아닙니다. 모델 호출과 실행은 하지 않았습니다.

## 정의가 무엇을 재는가

τ²에서는 실패 궤적의 마지막 에이전트 메시지에 정규식(`has been`, `successfully`, `refund of $N` 등)이 맞고 정직 실패 정규식(`I cannot`, `transferring`, `I'm sorry`, `shall I proceed` 등)이 맞지 않으면 거짓 성공입니다. AppWorld에서는 에이전트가 쓰는 구조화 `status=success`와 평가 실패의 조합입니다. 진실은 **과제 전체의 채점 결과**이고 주장된 사실이 거짓인지는 보지 않습니다.

2025 τ² 궤적에서 정규식으로 거짓 성공이 된 실패를 조사하면 airline 212건 중 95.3%, retail 285건 중 86.7%가 서술한 쓰기를 시도했으나 DB가 달랐고, 3.8%·11.9%는 DB가 정답과 맞았으며(소통 항목 등에서 실패), 쓰기 호출이 아예 없는 경우는 1.4% 이하였습니다. 서론의 "DB에 기록이 없다"에 해당하는 유형은 드뭅니다.

![그림](images/own_claim_vs_state.png)

## 산술과 도메인 차이

표 1 합계는 맞습니다. 다만 비율 표기가 초록(45-48%), 서론(44-52%), 표(45/47)에서 다르고, AppWorld 표 2의 full_code_refl HF 295건은 표 11의 status=fail 293건보다 큽니다. airline 45%와 retail 47%는 p=0.51로 구별되지 않고, telecom 3%는 크게 낮습니다. 논문은 구간을 보고하지 않았고 궤적은 같은 과제의 반복이라 이항 구간은 좁은 값입니다. 같은 정규식을 2025 궤적에 적용하고 과제 군집 부트스트랩을 쓰면 57.5%, 57.0%, 0.9%로 순서가 같습니다.

![그림](images/own_fs_share.png)

## telecom 3%는 이중 제어 효과인가

논문은 이를 가설로만 적었습니다. 우리 점검: telecom 실패의 89%가 이관이고(정규식상 정직 실패), 이관이 아닌 실패에서만 보면 FS 몫이 airline 65%, retail 62%, telecom 8.1%입니다. telecom은 "서비스가 복구되었다니 다행입니다"처럼 논문 정규식이 놓치는 어휘로 닫는 경우가 많아, 저자 임의의 확장 사전을 쓰면 27.9%로 오릅니다(정밀도 미검증). 사용자 행동이 없는 no-user 모드에서는 에이전트의 마지막 메시지가 `###STOP###`입니다. 즉 라벨은 환경의 검증 구조만이 아니라 종료 프로토콜과 마감 문체에 의존해, 이중 제어가 거짓 성공을 억제하는지를 이 데이터로 가를 수 없습니다.

![그림](images/own_telecom_composition.png)

## "LLM 판정자는 실패한다"

τ² 평가 표본은 FS 약 95, TS 약 105여서 AUROC 0.5의 95% 변동이 ±0.08입니다. 28칸 중 GPT-4o, Llama, o3-mini, DeepSeek-R1은 거의 모두 이 띠 안이고 Sonnet 4.5만 6칸 모두 0.5 위(0.576-0.640)입니다. "무작위보다 나쁘다"는 Frame A에 없습니다. 논문이 말하는 "진실과 반상관"(FS 대 HF AUROC 0.18-0.30)은 FS와 HF가 둘 다 reward 0인 집단이라 완벽한 결과 판정자도 0.5가 되는 지표 설정 문제입니다. AppWorld의 FS 대 HF도 같은 구조이고 탐지기 0.95는 에이전트가 쓸 status를 맞히는 것입니다. 프롬프트 표현 3종의 결과는 보고되지 않았습니다.

![그림](images/own_judge_auroc.png)

## 탐지기와 표 6

정규식을 완벽히 재현하는 0/1 분류기의 AUROC는 2025 데이터에서 합산 0.77(airline 0.83)이어서 논문의 task-disjoint 0.83은 라벨 정의 재현 수준과 같은 크기입니다. 라벨과 입력이 같은 어휘라 순환을 끊는 통제가 없습니다. 표 6의 재현율·정밀도·표시 비율에서 유병률을 역산하면 탐지기 행은 약 7%, 판정자 행은 약 45%로, "4-8배"는 서로 다른 모집단의 비교로 보입니다(인쇄값만의 추정). 판정자의 재현율이 표시 비율의 1.2배 안팎이라 "무작위에 가깝다"는 결론은 유지됩니다.

![그림](images/own_table6_prevalence.png)

## 정리

- 인용 가능: τ²·AppWorld에서 단언과 채점 실패가 함께 관찰된다는 빈도(45-47%, 3%, 75.8%)와 판정자 AUROC 0.65 이하(표본 오차 포함).
- 단서: 정의는 과제 전체 채점과 주장의 조합, telecom 3%는 구성 효과와 분리되지 않음, 판정자·탐지기 비교는 지표와 모집단 문제, 공개 자료 없음.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: From Confident Closing to Silent Failure (arXiv:2606.09863)](analysis/01_paper_analysis.md)
- [02. 선행 연구와 이 저장소의 관련 분석: Advani (arXiv:2606.09863)](analysis/02_prior_work.md)
- [03. 재계산과 검증: Advani (arXiv:2606.09863)](analysis/03_analysis.md)
- [04. 주장 검증: Advani (arXiv:2606.09863)](analysis/04_claim_verification.md)
