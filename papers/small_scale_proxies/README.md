# Small-scale proxies for large-scale Transformer training instabilities (arXiv:2309.14322) 분석 노트

큰 Transformer의 학습 불안정(attention logit 성장, 출력 logit 발산)을 작은 모델에서 재현하고 qk-layernorm과 z-loss로 막는 논문의 식을 검산하고, 무작위 초기화 모듈에 순전파·역전파 한 번과 닫힌 식 갱신 10스텝을 적용해 성질을 확인하고, 그림 1, 6, 8, 9, 10의 점을 PDF 벡터에서 읽어 LR sensitivity와 최대 logit 외삽을 다시 계산하고, 공개 코드(NanoDO)를 정적으로 대조한 자료입니다. 학습과 모델 실행은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 방법, LR sensitivity 정의, 주장 C1–C10과 근거 위치 |
| `analysis/02_prior_work.md` | 출처와 이후 문헌(초록·기억 수준 표시), 자료 정보 |
| `analysis/03_analysis.md` | LR sensitivity 재계산, logit 식, qk-layernorm 상한, z-loss·layernorm 기울기, ε, 그림 9 재적합, weight decay |
| `analysis/04_code_verification.md` | 논문과 공개 코드 대조(D1–D16) |
| `analysis/*.py`, `*_results.json`, `*_points.json` | 검산 스크립트와 결과 |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

논문을 `paper/paper.pdf`에 둡니다(`curl -L -o paper/paper.pdf https://arxiv.org/pdf/2309.14322`). `fig*_points.json`은 이미 들어 있어 PDF가 없어도 `lr_sensitivity_recompute.py`와 `make_figures.py`는 돕니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/digitize_fig1.py              # pymupdf, numpy
python3 -I analysis/lr_sensitivity_recompute.py   # numpy
python3 -I analysis/digitize_fig9.py
python3 -I analysis/digitize_bottom_panels.py
python3 analysis/instability_checks.py            # torch, numpy (최대 약 430 MB)
python3 -I analysis/make_figures.py
```

## 출처와 라이선스

- 논문: arXiv 비독점 배포 라이선스 1.0(abs 페이지 확인). 그림은 넣지 않았습니다.
- 공식 코드 `google-deepmind/nanodo`는 Apache-2.0이며 이 폴더에 넣지 않았고 실행하지 않았습니다.
