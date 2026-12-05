# Sampling Is Not Curiosity (arXiv:2611.10501, NeurIPS 2026 포지션 트랙 스포트라이트) 분석 노트

*Sampling Is Not Curiosity: Why LLM Agents Should Investigate*(arXiv v1)는 온도, best-of-N, 탐색, RAG가 같은 분포를 다르게 뽑거나 다른 문맥에 조건화하는 것일 뿐 에이전트의 환경 모델을 갱신하지 않으므로 호기심이 아니라고 주장하며, 호기심의 구조적 정의(다섯 약속)를 제안합니다. 논문에는 실험도 정리도 없어서, 주장 14개의 유형별 검증, 인용된 경험 근거(Engländer 외, WorldLLM 표 1 등)의 원문 대조와 재계산, 표집 천장과 질문 선택의 정확 계산, 다른 폴더의 재계산 결과와의 지지·반례 대조를 했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2611.10501에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문 본문, 인용 논문의 표(스크립트에 전사)이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **공개 코드가 없는 포지션 논문입니다.** WorldLLM 재계산은 표의 ±를 시드 간 표준편차로 가정했습니다(표준오차 가정 민감도는 결과 JSON에 있음).
- **재현하려면**(행동 시험 구현) 모델 API와 환경 코드가 필요합니다. 제안만 했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제와 입장, 다섯 약속, 진단과 반론, 행동 시험, 한계, 주장 C1-C14 |
| `analysis/02_prior_work.md` | 계보, 논문이 비교하지 않은 대안, 관련 분석 요약, 자료 표 |
| `analysis/03_analysis.md` | 인용 근거 대조, 논거의 닫힌 식 점검, 저장소 재계산 결과와의 대조 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 내부 어긋남 I1-I5, 지지·반례 종합, 인용 가이드 |
| `analysis/formal_checks.py`, `worldllm_recheck.py`, `cited_numbers_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://arxiv.org/pdf/2611.10501 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
cd analysis
python3 -I formal_checks.py && python3 -I worldllm_recheck.py && python3 -I cited_numbers_check.py
python3 -I plot_figures.py    # matplotlib
```

표의 입력은 각 스크립트에 전사되어 있고 인용 논문의 원문 표와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)입니다. 인용 논문은 Engländer 외, WorldLLM, Elmoznino 외가 CC BY 4.0이고 Audran-Reiss 외는 CC BY-NC-SA 4.0입니다(요지만 인용). 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
