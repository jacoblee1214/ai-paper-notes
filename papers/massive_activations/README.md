# Massive Activations in LLMs (arXiv:2402.17762) 분석 노트

*Massive Activations in Large Language Models*(Sun, Chen, Kolter, Liu, COLM 2024)의 표 1–6과 공식 코드를 다시 계산하고 대조한 자료입니다. 표 1의 "massive" 기준, 표 2의 변동계수, 표 3의 0 대체·평균 대체(확률 수준과 짝지은 검정력), 식 3·5·6의 항등식, GPT-2 학습 설정 산술, 표 4–6의 ImageNet 정확도 구간을 점검했습니다. **저자가 항목별 출력을 공개하지 않아 논문 인쇄 표와 공식 코드 상수만 썼고, 모델 추론, 학습, 가중치·데이터 다운로드, 설치, 공식 코드 실행은 하지 않았습니다.** 논문 그림은 옮기지 않았고 그림은 모두 직접 그렸습니다. 원문은 arxiv.org/abs/2402.17762(v2)와 openreview.net/forum?id=F7aAhfitX6에서 받을 수 있고 공식 코드는 github.com/locuslab/massive-activations(MIT, 커밋 6521c05)입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장 C1–C8, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조 K1–K6, D1–D10 |
| `analysis/tables_recompute.py`, `tables_recompute_results.json` | 표·식 재계산 (결정적, 난수 표본 없음, 1초 미만) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/tables_recompute.py
python3 -I analysis/plot_figures.py
```

논문의 인쇄 수치(표 1–6, 그림 10의 눈금 어림값)와 코드 상수는 `tables_recompute.py` 안의 상수입니다(논문과 공식 저장소에서 옮김). 제로샷 5과제의 문항 수와 ImageNet 검증 50,000장은 논문에 없어 표준 크기를 가정한 값입니다.

## 출처와 라이선스

논문의 arXiv 라이선스는 비독점 배포(nonexclusive-distrib)라 논문 그림은 넣지 않았습니다. 공식 코드는 MIT이지만 게시본에 넣지 않았습니다.
