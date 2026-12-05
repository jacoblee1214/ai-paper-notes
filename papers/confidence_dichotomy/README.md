# The Confidence Dichotomy (arXiv:2601.07264, ACL 2026) 분석 노트

*The Confidence Dichotomy*(Anthology 판, 25쪽)의 표 1-11을 다시 계산하고 14개 주장을 검증한 자료입니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 aclanthology.org/2026.acl-long.520 또는 arXiv:2601.07264에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 학습, 설치는 하지 않았습니다.** 입력은 논문에 인쇄된 표이고 스크립트는 numpy, scipy, matplotlib로 수 초 안에 돕니다.
- **공식 코드와 문항별 결과를 찾지 못했습니다.** 그래서 ECE 구간 수 민감도, 부트스트랩 구간, 방법 간 짝지은 검정은 하지 못했습니다.
- **재현하려면** Search-R1, SimpleTIR 틀의 GRPO 훈련(GPU)이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 이분법의 조작화, CAR와 MSCR, 결과, 두 판의 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 전사 정합, 이분법 식별성, ECE·Brier·AUROC, 완화의 트레이드오프, 보상 동치 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

표 입력은 `recompute.py`에 직접 전사되어 있습니다(표 2는 18행을 논문 텍스트와 대조해 일치 확인).

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
