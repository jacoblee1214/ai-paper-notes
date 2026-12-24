# Numerical Visual CoT (NV-CoT, arXiv:2602.23959, NeurIPS 2026 구두) 분석 노트

Zhao, Zhu, Zhou, Zhu, Yue, Zhang의 주장 "시각 CoT의 영역 지정을 연속 4차원 좌표(가우시안·라플라스 정책)로 바꾸면 V*와 HR-Bench 점수가 오른다"를 논문 v2에 인쇄된 표와 공식 코드(`https://github.com/kesenzhao/NV-CoT`)로 다시 확인했습니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치는 하지 않았고 체크포인트와 데이터는 받지 않았습니다. 논문은 `https://arxiv.org/abs/2602.23959`에서 받을 수 있습니다.

## 요약

- V* 단일 호출 RL의 +2.6점은 191문항 중 순증가 5문항이라 어떤 짝 구성에서도 정확 McNemar p < 0.05가 불가능하고(최소 0.0625), 표 1의 27개 쌍 비교 중 13개가 같은 상태입니다. 문항별 예측이 없어 짝 검정은 못 했습니다.
- 무작위·중앙·오라클 영역, 숫자 토큰 설계, 영점 헤드 통제가 없고 모든 칸이 단일 실행입니다. RL의 국소화 정밀도 정량 근거가 없습니다(IoU는 SFT만).
- "32B를 모든 벤치마크에서 넘는다"는 V* 공간에서 틀리고(86.8 대 88.1), 표 1의 굵은 글씨가 ZoomEye-7B가 더 높은 두 칸에 붙어 있으며, 기준선 10칸은 문항 수의 정수 개수와 맞지 않습니다.
- 공개 코드는 Qwen3-VL에서 텍스트 박스를 낸 뒤 ±0.15 잔차를 보정하는 다른 구현(σ 고정 가우시안, 16 GPU, V* 평가만)이라 논문 표를 재현하지 못합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 주장 검증 C1-C17, 코드 대조 D1-D12 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 2장, 논문 그림 3장(그림 2, 3, 4) |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 이내, 인쇄값만 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 두 장을 씀
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림 3장(그림 2, 3, 4의 차트)은 원 논문(CC BY 4.0)에서 가져왔고 출처는 arXiv:2602.23959입니다. 나머지 그림과 결과 JSON은 인쇄값에서 우리가 계산한 것입니다. 공식 코드와 원문 PDF는 넣지 않았습니다.
