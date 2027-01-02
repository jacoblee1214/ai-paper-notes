# rl_incentivize_reasoning (arXiv:2504.13837) 분석 노트

*Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*(Yue 외, 분석 판 arXiv v5, NeurIPS 2025 구두)의 수치를 본문에 인쇄된 표와 원문 PDF의 벡터 곡선에서 읽은 값(보정 오차 최대 0.07점), 닫힌 식과 정확 검정으로 다시 계산하고, 공식 코드와 정적으로 대조한 기록입니다(차이 D1-D7, 주장 C1-C13). 저자는 문항별 정답 여부와 표본 출력을 공개하지 않았고, 모델 추론, 학습, API 호출, 코드 실행, 가중치 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장 A1-A12, 한계, 판본 차이(v1-v5) |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 식 2 검산, 표 2·5·6 정확 검정, 곡선 읽기와 보정 검증, 교차 k와 문항 수 환산, 해상도, 표 3·4 재계산, 로그 오즈 토이 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D7, 주장 검증 C1-C13 |
| `analysis/passk_checks.py`, `passk_checks_results.json` | 식 2, 표 2-6, ΔSE, Wilson(난수 없음) |
| `analysis/digitize_*.py`, `digitize_*_results.json` | 원문 PDF 벡터 곡선 읽기(그림 2, 3, 4, 7, 8, 9, 10, 11) |
| `analysis/curves_analysis.py`, `curves_analysis_results.json` | 교차 k, 문항 수 환산, 정확 검정 범위, 로그 오즈 토이 |
| `analysis/digitize_appx.py`, `curves_appx_analysis.py` + 결과 JSON | 부록 그림 12·13·16·17·18 곡선 읽기와 문항 수 환산 |
| `analysis/digitize_hist.py`, `hist_analysis.py` + 결과 JSON | 그림 14·5 히스토그램 막대 읽기, 항등식 점검, 로그 오즈 토이의 히스토그램 예측 |
| `analysis/digitize_followups.py`, `followups_analysis.py` + 결과 JSON | 후속 3편(ProRL, CoT-Pass@K, Invisible Leash)의 공개 값 검산 |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프(자체 다섯 장)와 논문 그림 차트 다섯 장 |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2504.13837     # v5(최신). 곡선 읽기와 그림 자르기에 필요
OMP_NUM_THREADS=1 python3 -I analysis/passk_checks.py           # numpy, scipy
python3 -I analysis/digitize_fig2.py                            # pymupdf, numpy (paper/paper.pdf 필요)
python3 -I analysis/digitize_fig8.py
python3 -I analysis/digitize_extra.py
OMP_NUM_THREADS=1 python3 -I analysis/curves_analysis.py        # numpy, scipy
python3 -I analysis/digitize_appx.py && python3 -I analysis/digitize_hist.py    # pymupdf, numpy
OMP_NUM_THREADS=1 python3 -I analysis/curves_appx_analysis.py && OMP_NUM_THREADS=1 python3 -I analysis/hist_analysis.py   # numpy, scipy
# 후속 3편: .scratch/b6/에 PDF 3개를 받은 뒤(주소는 digitize_followups.py 머리말)
python3 -I analysis/digitize_followups.py && python3 -I analysis/followups_analysis.py
python3 -I analysis/plot_figures.py                             # matplotlib
python3 report/crop_figures.py                                  # pymupdf, Pillow
```

논문의 인쇄값은 `passk_checks.py` 안의 상수입니다. 읽은 값의 보정 오차는 `digitize_fig8_results.json`의 `_calibration`에 있습니다.

## 출처와 라이선스

논문은 arXiv 라이선스 CC BY 4.0이며 차트 다섯 장(그림 2, 3, 4, 8, 9)을 출처(Yue 외 2025)와 함께 넣었습니다. 원문 PDF와 공식 코드는 넣지 않았습니다. 공식 코드 저장소에는 자체 LICENSE 파일이 없습니다.
