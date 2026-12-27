# On the Nonlinearity of Learning Rate Scaling for LLM Training (arXiv:2606.29158) 분석 노트

Yang 외(Tsinghua, NeurIPS 2026 스포트라이트)를 검증 모드로 분석한 노트입니다. 저자가 공개한 `adamw_wsd` 표(CC BY 4.0)에서 최적 학습률, 곡률, 표 2의 외삽을 다시 맞췄고 공식 코드(MIT)는 정적으로만 읽었습니다. **모델 학습, 추론, 몬테카를로·부트스트랩, 설치는 하지 않았고 전 학습 궤적 3.8 GB는 받지 않았고 64M `adamw_ws` 10개(451 MB)만 받아 η_eff를 쟀습니다.** 논문은 CC BY 4.0이라 차트인 논문 그림 2, 3, 4를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF와 공개 데이터는 넣지 않았습니다(arxiv.org/abs/2606.29158).

## 검증 결과 (요약)

- 곡률의 부호(위로 휨)는 데이터축 24칸 중 23칸, 모델축 6행 모두 재현됩니다. 표 1 모델축은 1,072M 없이도 0.0054 이내에서 일치합니다.
- 곡률의 크기는 추정기에 달려 있습니다(64M 0.001-0.074, 417M 0.027-0.083). 가장 큰 모델(707M)의 데이터축 곡률은 논문 표 1에서도 1.1 SE입니다.
- 곡률이 만드는 최대 이탈은 격자 간격의 0.12-0.36배입니다. 곡선 모양을 고정한 합성 곡선에서 3차 적합의 가짜 곡률은 0.003 이하이고 물결 SD는 0.04-0.08입니다. 모양이 D에 따라 변하는 효과는 합성 곡선에서 꼬리 지수에 따라 +0.038에서 -0.086(64M, 실측 0.0614)이라 배제하지 못합니다.
- 표 2의 D축 η 행은 β >= 37.63 %에서 오차 0.003, 손실 차 0.1e-4 이내로 재현됩니다. 시험 점은 (100B, 707M) 하나입니다.
- AdamW 유효 학습률 식의 대수는 맞지만(재귀 대 닫힌 식 2e-12) 최적 학습률에서 학습 길이가 평형 시간의 2.4-32배이고 실측 갱신 크기를 넣은 식 14의 a_eff는 0.0150으로 실측 0.0081의 1.9배라 설명의 정량 근거는 부분적입니다. 64M의 η_eff 실측(a_raw 0.0614에서 a_eff 0.0081, 논문 0.0057)은 방향이 맞지만 감쇠 구간 가정에 따라 -0.022에서 0.029까지 변하고, 다른 크기는 검증하지 못했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 자료 표 |
| `analysis/03_analysis.md` | 공개 표 재계산(곡률, 표 2, 설명) |
| `analysis/04_code_verification.md` | 코드 대조 D1-D10, 주장 검증 C1-C10 |
| `analysis/load_data.py`, `lrfit.py` | 공개 표 읽기, 3차 적합과 곡률 적합 |
| `analysis/check_*.py`, `check_*_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 2, 3, 4와 직접 그린 그래프 |

## 재실행

공개 데이터(huggingface.co/datasets/neurips2026lrtransfer/LR-Transfer-Trajectory, CC BY 4.0)의 `LRTransferData/adamw_wsd/<은닉차원>_<k>.csv`(36 MB)를 `data/hf/adamw_wsd/`에 받아 둡니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/check_curvature.py && python3 analysis/check_table2.py && python3 analysis/check_hole_mech.py
python3 analysis/check_alias.py && python3 analysis/check_eq23.py && python3 analysis/plot_figs.py
```

각 스크립트는 CPU에서 1초 안팎, 메모리 약 10 MB입니다(numpy, scipy, matplotlib 필요).

## 출처와 라이선스

논문과 공개 데이터는 CC BY 4.0, 공식 코드(github.com/ZaiwenYang/LRTransfer)는 MIT입니다. 데이터 파일 자체는 이 폴더에 넣지 않았고 파생 수치와 직접 그린 그림만 넣었습니다.
