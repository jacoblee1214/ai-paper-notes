# entropy_preserving_rl (arXiv:2603.11682) 분석 노트

*Entropy-Preserving Reinforcement Learning*(Petrenko 외, ICLR 2026 포스터)의 표, 식, PDF 벡터에서 읽은 학습 곡선을 다시 본 자료입니다. 표 1–4의 ΔH 내부 정합과 그림 6과의 불일치, 시드 3개의 점수 비교 통계, 식 검산(정리 1, 따름정리 2, 명제 3, REPO-D와 엔트로피 보너스), 클립 경계(정리 2)와 bf16 격자 효과(정리 3), 누적 엔트로피 상관의 시계 혼입, 주장 검증 C1-C12를 담았습니다. **모델 학습, 추론, 몬테카를로, API 호출, 설치, 가중치·데이터 다운로드, 코드 실행은 하지 않았습니다.** 논문 그림은 넣지 않고(arXiv 비독점 배포 라이선스) 자체 그래프만 넣었습니다. 원문은 arxiv.org/abs/2603.11682(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 통계, 식 검산, 곡선 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12 |
| `analysis/digitize_figures.py`, `digitize_results.json` | PDF 벡터 그림에서 곡선과 점 읽기 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 검산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

원문 PDF를 `paper/paper.pdf`에 받아 둡니다(`curl -L -o paper/paper.pdf https://arxiv.org/pdf/2603.11682`).

```bash
python3 -I analysis/digitize_figures.py                     # pymupdf, numpy
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy, scipy
python3 -I analysis/plot_figures.py                         # matplotlib
```

곡선 값은 PDF 벡터 선분에서 축 눈금 글자로 보정해 읽은 것이라 인쇄된 수치가 아닙니다. 표의 인쇄값은 `recompute.py`의 상수입니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(CC BY 아님)라 논문 그림을 넣지 않았습니다. 원문 PDF는 넣지 않았습니다. 공식 코드는 찾지 못했습니다.
