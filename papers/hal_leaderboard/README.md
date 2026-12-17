# Holistic Agent Leaderboard (arXiv:2510.11977) 분석 노트

*Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation*(Kapoor 외, ICLR 2026 포스터)의 부록 리더보드 표 A13-A21(184행)을 다시 계산하고, 파레토 전선의 통계적 구분 가능성, 추론 노력·스캐폴드 주장, 로그 분석 표 A2-A4의 산술과 Wilson 구간을 검증한 자료입니다. 논문의 수치를 만든 과제별 결과와 전사(HF 113 GB, 암호화)는 받지 않았고 하네스(GitHub)는 정적으로만 읽었습니다. **모델 호출, 에이전트 실행, 시뮬레이션, 설치는 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림과 원문 PDF는 넣지 않았고, 그림은 모두 부록 표 값으로 다시 그린 것입니다. 원문은 arxiv.org/abs/2510.11977에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 구성 요소, 헤드라인 결과와 근거 위치, 한계, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 표 일관성, 파레토 재계산과 구간, 추론 노력, 스캐폴드, 로그 분석 산술 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 가정 A1-A6 |
| `analysis/parse_tables.py`, `hal_tables.json` | 논문 텍스트에서 부록 표 추출 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산(결정적, Fisher·Wilson·이항) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2510.11977v1
pdftotext -layout paper/paper.pdf paper/paper.txt
python3 -I analysis/parse_tables.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 수 초이고 메모리는 15 MB 이하입니다(numpy, scipy, matplotlib 필요). 추출 결과 `hal_tables.json`이 함께 들어 있어 PDF 없이 `recompute.py`와 `plot_figures.py`만 돌려도 됩니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 이 폴더의 분석과 스크립트는 논문 부록 표의 수치를 다시 계산한 것이며 원문 PDF와 논문 그림은 포함하지 않습니다.
