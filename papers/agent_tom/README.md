# Agent-ToM (arXiv:2605.24216) 분석 노트

*Agent-ToM: Learning to Monitor Autonomous LLM Agents via Theory-of-Mind Reasoning*(Ahmed, Nafisi, NeurIPS 2026 스포트라이트)의 표 2-7을 인쇄값에서 다시 계산한 자료입니다. 시험 789개(악성 469)와 120개(악성 45)의 정수 혼동행렬을 복원해 상수 기준(모두 악성), 운영점, 부트스트랩 구간, McNemar p값 역산, 부분집합 N=722, 교차 앱 표를 점검했습니다. **공식 코드와 궤적별 결과가 공개되지 않아 인쇄 표만 썼고, 모델 호출, 추론, 학습, 설치는 하지 않았습니다.** 논문 그림은 넣지 않았고, 공격 궤적, 숨은 목표, 감시기 프롬프트 원문은 옮기지 않았습니다. 원문은 arxiv.org/abs/2605.24216(CC BY 4.0, 분석 판 v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 C1-C10, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_claim_verification.md` | 주장 검증과 불일치 D1-D8 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 (1초, 메모리 13 MB) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

논문의 인쇄 수치(표 2-7, 부록 A 표 8)와 저자 프로젝트 페이지의 표 두 행은 `recompute.py` 안의 상수입니다(논문에서 옮김). 반올림과 버림이 섞여 있어 정수 혼동행렬은 허용 오차 0.00115에서 복원하고, 안 맞는 행은 0.0025, 0.0045까지 넓혀 어느 단계에서 맞았는지 결과 파일에 적었습니다. 부트스트랩은 복원한 칸 수에서의 재표집(시드 20261221, 4,000회)이며 방법 간 차이는 짝 정보가 없어 독립 재표집입니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 평가 자료(MRT, `ScaleAI/mrt`)는 CC BY-NC 4.0이고 받지 않았습니다. 공식 코드는 없습니다.
