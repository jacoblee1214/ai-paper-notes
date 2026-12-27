# Muon is Scalable for LLM Training (arXiv:2502.16982) 분석 노트

Muon의 두 규모 확대 기법(weight decay, 행렬 모양별 갱신 RMS 보정)의 식을 검산하고, 무작위 행렬에 갱신 한 스텝을 적용해 갱신 RMS와 Newton–Schulz 성질을 확인하고, 그림 1(a)의 점으로 스케일링 법칙을 다시 적합하고, 비용과 벤치마크 표본 오차를 계산하고, 공개 코드를 정적으로 대조한 자료입니다. 학습과 모델 실행은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv CC BY-NC-ND 4.0).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 방법, 주장 C1–C10과 근거 위치 |
| `analysis/02_prior_work.md` | 계보와 자료 정보 |
| `analysis/03_analysis.md` | 식 검산, 스케일링 재적합, 비용, 표본 오차 |
| `analysis/04_code_verification.md` | 논문과 공개 코드 대조(D1–D16) |
| `analysis/*.py`, `*_results.json`, `fig1a_points.json` | 검산 스크립트와 결과 |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

저자 코드(`MoonshotAI/Moonlight`)를 `repo/`에, 논문을 `paper/paper.pdf`에, HF `moonshotai/Moonlight-16B-A3B`의 `config.json`을 `.scratch/moonlight_config.json`에 둡니다(가중치는 필요 없습니다).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/muon_update_check.py
python3 -I analysis/digitize_fig1a.py
python3 -I analysis/scaling_refit.py
python3 -I analysis/cost_and_eval.py
python3 -I analysis/make_figures.py
```

## 출처와 라이선스

- 논문: arXiv CC BY-NC-ND 4.0(abs 페이지 확인). 그림은 넣지 않았습니다.
- 저자 코드는 MIT이며 이 폴더에 넣지 않았고 실행하지 않았습니다.
