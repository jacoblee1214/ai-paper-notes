# negative_only_po (arXiv:2611.17287) 분석 노트

*Negative-Only Policy Optimization for One-Sided Verifiable Rewards*(Xu, He, Zhang, Wang, An, NeurIPS 2026 스포트라이트)의 인쇄된 표와 식에서 다시 계산한 자료입니다. 한쪽 검증(OSV)의 형식 정의와 항등식, 표 형태 softmax에서 음성 전용·양성 전용·NOPO·GRPO 기울기 추정량의 정확한 기대와 분산(개수 구성 열거, 유리수 검산), 표 2·3·4·6·8·9·10 재계산, 통계 점검, 주장 검증을 담았습니다. 공식 코드와 결과 파일이 공개되지 않아 코드 대조는 없습니다. **모델 학습, 추론, 몬테카를로, API 호출, 설치는 하지 않았습니다.** 논문 그림은 넣지 않고 자체 그래프만 넣었습니다. 원문은 arxiv.org/abs/2611.17287(v1, CC BY 4.0)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, OSV 정의, 방법(식 번호), 설정, 주장 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 항등식, 기울기 추정량 검산, 표 재계산, 통계 점검 |
| `analysis/04_claim_verification.md` | 주장 C1-C14 판정 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산과 통계(1초, 메모리 12 MB) |
| `analysis/estimator_check.py`, `estimator_check_results.json` | 기울기 추정량의 정확한 열거와 sympy 검산(3초, 메모리 71 MB) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy, scipy
OMP_NUM_THREADS=1 python3 -I analysis/estimator_check.py    # numpy, sympy
python3 -I analysis/plot_figures.py                         # matplotlib
```

표의 인쇄값은 `recompute.py` 안의 상수입니다(논문에서 옮김). 문제 수 CodeContests 239, LCB 175는 표 8, ZebraLogic 160은 표 2 값의 격자(1/160)에서 추정했습니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 PDF에 회사·출판사 저작권 고지가 없습니다. 이 게시본은 논문 그림을 쓰지 않았습니다. 원문 PDF와 공식 코드(없음)는 넣지 않았습니다.
