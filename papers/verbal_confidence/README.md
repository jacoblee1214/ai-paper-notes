# verbal_confidence (arXiv:2601.07767) 분석 노트

*Are LLM Decisions Faithful to Verbal Confidence?*(Wang, Zhou, Devic, Fu, EMNLP 2026 본회의)의 표 1-6(60행)과 PDF 벡터 곡선(그림 2-7)에서 다시 계산한 자료입니다. 점수 규칙(정답 +1, 오답 -λ, 기권 0)의 최적 문턱 τ = λ/(1+λ)를 유도해 검산하고, 표의 내부 일관성, 그림 곡선과 표의 일치, 저벌점 구간 역산, "항상 기권" 기준과 π* 사후 강제의 효용 분해, 정책 일관성(PC)과 확신 수준의 상관, 가정한 문항 수에서의 최악 표준오차를 점검했습니다. **공식 코드와 문항별 결과가 공개되지 않아 인쇄 표와 그림만 썼고, 모델 호출, 추론, 학습, 설치는 하지 않았습니다.** 논문 그림은 넣지 않았고(분석 판 PDF에 ACL 저작권 고지), 데이터셋 문항과 모델 응답 원문도 옮기지 않았습니다. 원문은 aclanthology.org/2026.emnlp-main.759(분석 판), arxiv.org/abs/2601.07767(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 C1-C11, 판본 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검증 |
| `analysis/04_claim_verification.md` | 주장 검증과 논문 내부의 어긋남 D1-D7 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산(1초, 메모리 14 MB) |
| `analysis/digitize_figures.py`, `figure_curves.json` | PDF 벡터 곡선 판독(축 눈금 글자 위치로 보정) |
| `analysis/recompute_figures.py`, `figure_results.json` | 그림 대 표 검증, 기권 역산, 지시 소거 비교 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
# 원문 PDF를 analysis/ 옆 paper/paper.pdf 로 받은 뒤(digitize_figures.py만 필요)
curl -L -o paper/paper.pdf https://aclanthology.org/2026.emnlp-main.759.pdf
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/digitize_figures.py      # PyMuPDF 필요
OMP_NUM_THREADS=1 python3 -I analysis/recompute_figures.py
python3 -I analysis/plot_figures.py
```

표 1-6의 인쇄값은 `recompute.py` 안의 상수입니다(논문에서 옮김, arXiv v1과 60행 모두 같음). 그림 곡선 값은 `figure_curves.json`이고 `recompute_figures.py`가 고벌점 4점 평균을 표 값과 대조합니다(최대 차 0.0033). 문항 수는 논문에 없어 공개 벤치마크 크기를 가정한 곳은 문서에 "가정"이라고 적었습니다.

## 출처와 라이선스

논문 PDF(Anthology 판)에는 "©2026 Association for Computational Linguistics" 고지가 있어 그림을 쓰지 않았습니다. arXiv v1은 CC BY 4.0입니다. 평가 자료(HLE MIT, GPQA, GSM8K)는 받지 않았습니다. 공식 코드는 없습니다.
