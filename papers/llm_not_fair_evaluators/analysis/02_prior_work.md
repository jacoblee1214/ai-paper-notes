# 02. 계보와 관련 연구

## 1. 이 논문이 서 있는 자리

| 갈래 | 내용 | 이 논문과의 관계 |
|---|---|---|
| 기계 평가 지표의 한계 | BLEU, ROUGE, BERTScore, BARTScore는 응답의 의도 정렬을 재지 못한다(§1) | 동기 |
| LLM-as-a-judge 파이프라인 | Vicuna 평가(Zheng 외 2023)가 GPT-4에게 두 응답을 점수와 설명으로 비교시킨다(표 1). 이 템플릿이 이 논문의 분석 대상 | 대상 |
| LLM의 입력 민감성 | 프롬프트 지시·순서에 대한 민감성(Dong 외 2022, Turpin 외 2023, Bowman 2023 등, §1) | 이유 |
| 선택지 순서 편향(객관식) | 같은 시기에 객관식 선택지 순서 민감성이 따로 보고됨(Pezeshkpour & Hruschka 2023, arXiv:2308.11483, 제목·저자는 arXiv API로 확인) | 같은 현상의 다른 과제 |

구성 요소별 출처: 쌍 비교 판정 템플릿과 Vicuna 파이프라인은 논문이 인용한 Zheng 외(2023)의 것이다. 위치 교환(BPC)과 같은 완화책은 2023-06의 MT-Bench 논문(`llm_as_judge/`에서 분석)도 쓰므로 거의 같은 시기의 독립 작업으로 보아야 하고(이 논문 v1은 2023-05-29), 이 논문의 고유한 부분은 (a) 충돌률 지표와 80문항 사례, (b) 증거 선행(EC)·다중 표집(MEC), (c) BPDE로 사람을 부르는 시점 선택이다. 누가 먼저인지는 이 문서에서 판정하지 않는다.

## 2. 후속 문헌이 한 일 (arXiv API로 제목·저자·학회 메모만 확인, 내용은 확인하지 않음)

| 논문 | arXiv | 메모 |
|---|---|---|
| Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (Zheng 외) | 2306.05685 | 이 저장소 `llm_as_judge/`에서 분석. 위치·장황함·자기 선호 편향 측정, 공개 판정 2,400개에서 GPT-4 비일관 15.8% |
| Benchmarking Cognitive Biases in LLMs as Evaluators (Koo 외) | 2309.17012 | ACL 2024(Findings, Crossref와 arXiv comment로 확인). 여러 인지 편향을 평가자 관점에서 측정 |
| Large Language Models Are Not Robust Multiple Choice Selectors (Zheng 외) | 2309.03882 | ICLR 2024 스포트라이트(arXiv comment). 객관식 선택지 순서 편향 |
| Evaluating LLMs at Evaluating Instruction Following (Zeng 외, LLMBar) | 2310.07641 | ICLR 2024(arXiv comment). 지시 따르기 판정자의 정확도 평가 |
| Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge (Ye 외) | 2410.02736 | 판정자 편향을 체계적으로 정량화하는 프레임워크 |
| Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge (Shi 외) | 2406.07791 | AACL-IJCNLP 2025(arXiv comment). 위치 편향 전용 체계적 연구 |

- 위 표는 제목·저자·학회 표기만 arXiv API로 확인했고 본문은 읽지 않았다. 무엇을 확인·수정·반박했는지는 이 문서가 주장하지 않는다. 후속 문헌에 대한 서술은 인용 전에 본문을 읽고 확인해야 한다.
- 이 저장소에서 가장 가까운 분석: `llm_as_judge/`(MT-Bench 위치 편향과 순서 교환 완화, 같은 80문항 규모), `simplex_judges/`(정답 없이 판정자 점수로 후보 순위를 매길 때의 식별 가능성), `rubric_artifacts/`(루브릭 문구만으로 판정자 라벨이 예측되는 정도), `paichecker/`, `ppi_evaluation/`(판정자 오차를 사람 라벨 표본으로 보정하는 통계), `agentjudgebench/`.

## 3. 이 저장소 다른 분석과의 비교

| 폴더 | 겹치는 점 | 다른 점 |
|---|---|---|
| `llm_as_judge/` | 둘 다 GPT-4 쌍 판정의 위치 편향. 같은 80문항 규모(MT-Bench 80, Vicuna 80) | 그쪽은 사람 전문가 3,355표와 판정 2,400개 공개 데이터로 구간·κ를 재계산. 이 논문은 원자료가 없고 라벨은 최종 80개뿐 |
| `simplex_judges/` | 판정자가 후보 사이에 일정하다는 가정(불변성)이 필요 | 이 논문은 위치가 후보 점수를 바꾸는 불변성 위반의 한 예로 읽을 수 있다 |
| `rubric_artifacts/` | 판정이 입력의 비본질적 요소에 좌우된다는 점 | 그쪽은 루브릭 문구, 이쪽은 응답 순서 |
| `ppi_evaluation/`, `paichecker/` | 사람 라벨 소표본으로 판정자를 보정·점검 | 이 논문의 HITLC는 사람이 일부 문항을 직접 바꾸는 방식이라 통계적 보정이 아니다 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문(arXiv) | arxiv.org/abs/2305.17926 | arXiv 비독점 배포 라이선스(nonexclusive-distrib/1.0, abs 페이지 확인 2026-12-18) | v1 2023-05-29, v2 2023-08-30. 두 판 모두 제목이 같음 |
| 논문(Anthology) | aclanthology.org/2024.acl-long.511/ | Anthology 목록 페이지 CC BY 4.0 표기. 분석한 PDF에는 "©2024 Association for Computational Linguistics" 표기 | ACL 2024 long, 9440–9450쪽, Bangkok, DOI 10.18653/v1/2024.acl-long.511 |
| 공식 코드 | github.com/i-Eval/FairEval | 없음 | 별 150, 마지막 push 2023-09-10, 750 KB, 커밋 453c117 |
| 질문·답변·사람 라벨 | 위 저장소 | 없음 | 80문항, 답변 4종, 최종 라벨 80개 |
