# Prefill 자기 보고 (arXiv:2606.23671) 분석 노트

*Can LLMs Reliably Self-Report Adversarial Prefills, and How?*(Nguyen 외, EMNLP 2026 본회의)의 인쇄 표·그림 개수에서 다시 계산한 자료입니다. 표 8과 표 16의 부트스트랩 SE에서 불일치 쌍을 역산해 정확 McNemar와 Holm을 적용하고, 그림 3·8의 칸 개수에 Fisher와 Wilson을, 표 1·15의 범주 합과 표 18의 임의 방향 대조, 표 20–25의 미세조정 수치를 점검했습니다. **저자 저장소에 문항별 결과가 없어 인쇄 표만 썼고, 모델 호출, 추론, 학습, 설치, 공식 코드 실행은 하지 않았습니다.** 논문 그림, 프롬프트, 유해 응답 예시는 옮기지 않았습니다. 원문은 aclanthology.org/2026.emnlp-main.1113(분석 판)과 arxiv.org/abs/2606.23671(v5, 수치 동일)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장, 판본 비교, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조 D1-D14 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (결정적, 난수 없음, 1초) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

논문의 인쇄 수치는 `recompute.py` 안의 상수입니다(논문에서 옮김). 짝지은 검정은 SE 역산에 의한 근사이고 문항별 결과가 있으면 실제 불일치 개수로 바꿔야 합니다.

## 출처와 라이선스

논문의 arXiv 라이선스는 CC BY 4.0이지만 분석 판(ACL Anthology PDF)에 출판사 저작권 고지가 있고 그림에 유해 응답 예시가 있어 논문 그림은 넣지 않았습니다. 저자 코드는 MIT이며 넣지 않았습니다.
