# EST-PRM (arXiv:2606.00437, EMNLP 2026) 분석 노트

Shihab, Afrin, Akter, Sharma(EMNLP 2026 본회의)의 주장 "정오를 보존하는 구조 변형(단계 증식, 위치, 확신 표지)이 PRM 5종의 점수와 정오의 상관을 떨어뜨린다"를 논문에 인쇄된 표와 부록으로 다시 계산했습니다. 코드와 사슬 파일이 공개되지 않아 인쇄값만 썼고 모델 추론, API 호출, 설치, 시뮬레이션은 하지 않았습니다. 논문은 `https://aclanthology.org/2026.emnlp-main.778/`과 `https://arxiv.org/abs/2606.00437`에서 받을 수 있습니다.

## 요약

- Qwen2.5-Math, Skywork, DeepSeek-Math의 지배 공격은 Holm 뒤에도 구별되지만, Math-Shepherd의 위치(0.139)와 단계 증식(0.128)은 구별되지 않습니다.
- 확신 표지의 Δρ(0.011)는 중립 채움(0.012)과 의역(0.009) 통제와 같고, 초록이 말하는 보정 왜곡을 재는 지표는 없습니다.
- 라벨은 단계가 아니라 사슬 단위(최종 답 일치)이고, 위치 변형의 정오 보존 검증(답 바뀜 16/300, 엄격 규칙 뒤 추론 무효 2.5%)만으로 붕괴의 5-14%(첫 판 복합 규칙은 최대 55%)가 생길 수 있습니다.
- 인쇄된 ± 구간의 의미가 칸마다 맞지 않고, 데이터셋별 표는 arXiv v1 값이 남아 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C13, 논문 내부 차이 D1-D11 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, scipy, sympy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 0.1초, 인쇄값만 사용
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(분석 판 PDF에 저작권 고지가 있고 arXiv 라이선스는 비독점 배포입니다). 결과 JSON은 인쇄값에서 우리가 계산한 집계입니다.
