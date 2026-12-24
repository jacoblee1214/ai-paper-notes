# When Rubrics Fail: Error Enumeration as Reward (arXiv:2603.05659, ECCV 2026) 분석 노트

Ikezogwo, Seyfioglu, Krishna, Bouyarmane(ECCV 2026 스포트라이트)의 주장 "참조 답이 없는 과제에서는 VLM이 오류를 세어 낸 점수 보상(IEC)이 루브릭 보상(RaR)과 직접 점수 보상보다 낫다"를 논문에 인쇄된 표 1-6, 8-10과 부록 식으로 다시 계산했습니다. 공식 코드와 벤치마크(MDressBench)가 공개되지 않아 인쇄값만 썼고 판정 호출, 학습, 설치, 시뮬레이션은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2603.05659`에서 받을 수 있습니다.

## 요약

- IEC 대 RaR은 CEC가 낮은 방향이 8개 지표 x 2개 참조 유형에서 모두 일치하지만, 표의 +-가 프롬프트 수준인지 출력 수준인지 알 수 없어 CEC 차이의 z가 2.2-2.8에서 14-17까지 갈립니다. IEC 대 Direct는 CEC 상대 1.5%로 구별되지 않습니다.
- 표 8, 9의 all 행은 범주 크기(79/122/149) 가중 평균이 아니고 원피스 행에 가깝습니다(CEC 최대 0.29 차이).
- 사람 평가(표 3)는 표본 수가 25로는 정수 비율이 되지 않고 평가자 수와 일치도가 없으며 top-5는 무작위(0.625)와 같은 정보량입니다.
- 표 6의 "8개 중 6개 최고"는 외부 SFT 6개와만 비교할 때이고 Direct 행을 넣으면 4/8입니다. 부록 식 (20)은 오류 수가 아니라 평균 가중치로 인쇄되어 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 논문 내부 차이 D1-D8 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 0.1초, 인쇄값만 사용
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(가상 착장 결과가 사람 사진입니다). 논문은 arXiv에서 CC BY 4.0입니다. 결과 JSON은 인쇄값에서 우리가 계산한 집계입니다.
