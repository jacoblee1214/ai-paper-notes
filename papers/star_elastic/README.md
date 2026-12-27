# Star Elastic: Many-in-One Reasoning LLMs with Efficient Budget Control (arXiv:2605.07182) 분석 노트

NVIDIA의 논문(arXiv v1, 2026-05-08, ICML 2026 포스터)이 주장한 "정확도 최대 16%, 지연 1.9배"와 표 1·4·14, 메모리 표를 다시 계산하고, 공개 config로 파라미터·메모리를 직접 세고, 문항 수를 역산해 표본 오차를 검정하고, 공개 슬라이싱 스크립트와 논문을 대조한 자료입니다. 논문 원문 PDF와 그림, 체크포인트, 슬라이싱 스크립트는 넣지 않았습니다(arXiv:2605.07182와 Hugging Face의 NVIDIA 체크포인트에서 받을 수 있습니다). 모델 추론, 학습, 가중치 다운로드는 하지 않았습니다.

## 요약

- 16.1은 6개 벤치마크 평균의 점수 차(퍼센트 포인트, 상대 약 43%)이고 기준선 사고 예산 1k에서만 나옵니다. 1.9배는 기준선 4k 정확도에 맞춘 다른 동작점이며 64k는 +2.4점입니다.
- 하이브리드 곡선은 후보의 포락선이고 작은 모델만 쓰는 통제 곡선이 없어 "단계 분리"의 몫을 분리할 수 없습니다.
- "비슷한 크기의 독립 학습 모델과 같거나 낫다"는 표 1이 지지하지 않습니다. 12B는 Qwen3-30B-A3B보다 4칸에서 12–28점 낮습니다.
- 파라미터는 config로 31.58B, 23.59B, 12.43B가 재현되고 메모리 표의 GB는 GiB입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 주장, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 |
| `analysis/04_code_verification.md` | 논문 대 공개물 D1–D10, 주장 C1–C7 |
| `analysis/*_check.py`, `*_results.json` | 재계산(표준 라이브러리, 수 초) |
| `analysis/plot_figures.py` | 그래프 세 장(matplotlib) |
| `report/figures/` | 직접 그린 그래프 세 장 |

## 재실행

```bash
pip install matplotlib
python3 analysis/param_memory_check.py
python3 analysis/table_stats_check.py
python3 analysis/budget_control_check.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 올라와 있으나 PDF에 회사 저작권 고지가 있어 논문 그림은 넣지 않았습니다. 그래프는 모두 직접 그렸습니다.
- 논문 표 값과 그림 1(오른쪽)에 인쇄된 주석 값은 스크립트에 옮겨 적었습니다. 기준선 점수는 그림 판독값(±1점)입니다.
