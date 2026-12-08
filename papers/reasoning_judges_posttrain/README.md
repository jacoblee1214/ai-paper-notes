# Examining Reasoning LLMs-as-Judges in Non-Verifiable LLM Post-Training (arXiv:2603.12246, EMNLP 2026) 분석 노트

Liu, Yu, Su 외(EMNLP 2026 본회의, ACL Anthology 2026.emnlp-main.2496)의 인쇄된 표 1-9, 그림 2의 값, 그림 3-17의 곡선 판독값으로 정적 일치도의 구간, 판정자 13개의 정적-동적 상관(부트스트랩), 곡선 단위 Fisher 검정과 Holm, Arena-Hard 표 6-9의 이웃 순위 구분 가능성과 스타일 제어 효과, 학습 규모를 다시 계산했습니다. 공식 코드와 곡선 원자료는 공개되지 않았습니다. 모델 호출, 학습, 설치, 시뮬레이션은 하지 않았습니다. 논문은 `https://aclanthology.org/2026.emnlp-main.2496/`와 `https://arxiv.org/abs/2603.12246`에서 받을 수 있습니다.

## 요약

- 비추론 판정자로 학습한 정책은 9/9 곡선에서 gold 점수가 붕괴하고, 증류한 추론 판정자(4B, 8B)로 학습한 정책은 6/6 곡선에서 gold 점수가 오르나 저자는 그 상승이 판정자를 겨냥한 적대적 출력이라고 보고합니다.
- 미세조정 뒤 정적 alpha 격차는 -1.1에서 +2.0점이고 판정자 13개의 정적 alpha-결과 Spearman은 -0.00 [-0.60, +0.57]입니다.
- 곡선 단위 비교는 Holm 뒤에도 유의하지만 판정자 단위의 최소 가능 p는 0.10이고 시드 반복이 없습니다. gold가 교사이자 최종 평가자라 순환입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 판정자·정책 설계, 시드, 최종 평가자, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_claim_verification.md` | 주장 검증(C1-C12) |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 4장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요. 논문 텍스트(paper/paper.txt)는 recompute.py가 Arena-Hard 표를 파싱할 때 읽습니다.
curl -L https://aclanthology.org/2026.emnlp-main.2496.pdf -o paper/paper.pdf
pdftotext -layout paper/paper.pdf paper/paper.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 0.1초
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 그림 판독 값(CURVES)과 표 값은 논문 PDF에서 옮긴 것이니 원문과 대조해 쓰세요(곡선 판독 오차 약 0.3점).

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(분석한 Anthology PDF 첫 쪽에 학회 저작권 표기가 있음). 그래프는 모두 우리가 계산 결과로 그렸습니다.
