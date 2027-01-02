# spurious_rewards (arXiv:2506.10947) 분석 노트

*Spurious Rewards: Rethinking Training Signals in RLVR*(Shao 외, 분석 판 arXiv v2, ICML 2026 포스터)의 수치를 본문에 인쇄된 값, 원문 PDF의 벡터 그림에서 읽은 값(곡선 끝값이 그림 1의 인쇄 증분과 20셀 중 19셀에서 0.1점 이내), 저자 저장소의 자료 파일, 닫힌 식과 전수 열거, 정확 검정으로 다시 계산하고 공식 코드와 정적으로 대조한 기록입니다(차이 D1-D11, 주장 C1-C14). 저자는 실행별 응답과 학습 로그를 공개하지 않았고, 모델 추론, 학습, API 호출, 코드 실행, 가중치 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장 A1-A13, 한계, 판본 차이(v1, v2) |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 그림 1 읽기와 문항 수 환산, 측정 도구 잡음, 시드 9개, 모델 계열 표, AMC 서술 대조, 표 1·2·3·5 재계산, 클리핑 편향 전수 열거, 저자 자료 점검 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D11, 주장 검증 C1-C14 |
| `analysis/digitize_figs.py`, `digitize_seeds.py` + 결과 JSON | 원문 PDF 벡터 읽기(그림 1, 2, 3, 8, 10) |
| `analysis/stats_checks.py`, `clip_bias_enumeration.py`, `data_checks.py` + 결과 JSON | 정확 검정 범위와 표 산술, 클리핑 편향 전수 열거, 저자 자료 점검 |
| `analysis/digitize_appx_figs.py`, `appx_figs_analysis.py` + 결과 JSON | 그림 12·13·15·16 곡선 읽기와 문항 환산 |
| `analysis/clip_bias_extension.py` + 결과 JSON | 클리핑 편향 전수 열거의 확장 |
| `analysis/digitize_followups.py`, `followups_analysis.py` + 결과 JSON | 후속 3편의 수치 검산 |
| `analysis/plot_figures.py`, `report/figures/` | 자체 차트 다섯 장 |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2506.10947                    # v2(최신). 곡선 읽기에 필요
git clone --depth 1 https://github.com/ruixin31/Spurious_Rewards.git repo      # 256 MB, data_checks.py에만 필요
OMP_NUM_THREADS=1 python3 -I analysis/digitize_figs.py && python3 -I analysis/digitize_seeds.py   # pymupdf, numpy, scipy (paper/paper.pdf 필요)
OMP_NUM_THREADS=1 python3 -I analysis/stats_checks.py                          # numpy, scipy
OMP_NUM_THREADS=1 python3 -I analysis/clip_bias_enumeration.py                 # numpy
python3 -I analysis/digitize_appx_figs.py && python3 -I analysis/appx_figs_analysis.py   # pymupdf, numpy
OMP_NUM_THREADS=1 python3 -I analysis/clip_bias_extension.py                  # numpy
# 후속 3편: .scratch/b6/에 PDF 3개를 받은 뒤(주소는 digitize_followups.py 머리말)
python3 -I analysis/digitize_followups.py && python3 -I analysis/followups_analysis.py
python3 -I analysis/data_checks.py                                             # 표준 라이브러리, repo/ 필요
python3 -I analysis/plot_figures.py                                            # matplotlib
```

논문의 인쇄값은 `stats_checks.py` 안의 상수입니다.

## 출처와 라이선스

논문은 arXiv 라이선스 CC BY-NC-SA 4.0이라 논문 그림은 넣지 않았고, 직접 계산한 값과 그림에서 읽은 값으로 다시 그린 차트(캡션에 "그림에서 읽은 값")만 넣었습니다. 원문 PDF와 공식 코드, 저자 자료 파일은 넣지 않았습니다. 공식 코드 저장소에는 자체 LICENSE 파일이 없습니다.
