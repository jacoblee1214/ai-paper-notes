# Self-Distilled RLVR (arXiv:2604.03128, NeurIPS 2026 스포트라이트) 분석 노트

*Self-Distilled RLVR*(Yang 외 9명, arXiv v2)의 식(정리 1, 명제 1, 식 14–16)을 고정된 작은 배열로 검산하고, 표 2와 그림 1b를 옮겨 적어 비짝 검정(Holm 보정)으로 다시 계산하고, 저자 공개 저장소(`iie-ycx/RLSD`, 커밋 aca313b)를 정적으로 읽어 논문 서술과 맞춘 자료입니다. 논문은 CC BY 4.0이며 차트인 그림 1, 3, 5만 넣었고 나머지 그래프는 모두 우리가 그렸습니다. 논문은 arXiv:2604.03128에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **학습, 모델 추론, 시뮬레이션, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 논문 표와 고정 배열이고 `numpy`·`scipy`로 수 초(최대 RSS 약 15 MB) 안에 돕니다.
- **평가 코드, 벤치마크별 결과 파일, 체크포인트가 공개되어 있지 않아** 문항 짝 검정은 하지 못했고 비짝 검정과 짝지은 McNemar의 손익분기 불일치율로 범위를 냈습니다.
- **학습 재현에는 H200 8장 노드 4개급이 쓰였습니다**(논문 §5.1). 이 폴더는 학습을 재현하지 않습니다.
- **저자 코드와 데이터는 이 폴더에 넣지 않았습니다.** 아래 절차로 받으면 `04`의 코드 대조를 직접 확인할 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 진단, 방법(식 13–16, 알고리즘 1), 실험, 한계, v1 대 v2 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 표 재계산, 문항 수 격자 점검, 비짝 검정, 그림 1b 대조, λ 일정, 부호 보존, 계산량 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 정적 대조(D1–D10) |
| `analysis/recompute.py`, `recompute_results.json` | 표 옮겨 적기와 통계(scipy) |
| `analysis/derivation_check.py`, `derivation_results.json` | 식 검산(numpy, 고정 배열, 난수 없음) |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프 세 장과 논문 그림 세 장 |

## 재실행

```bash
# 공식 저장소(정적으로만 읽음, 약 2.6 MB), 커밋 aca313b 기준
git clone --depth 1 https://github.com/iie-ycx/RLSD repo
# 원문 PDF (crop_figures.py가 paper/paper.pdf를 읽음)
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2604.03128v2
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # scipy
OMP_NUM_THREADS=1 python3 -I analysis/derivation_check.py   # numpy
cd analysis && python3 -I plot_figures.py                   # matplotlib
```

각 스크립트는 자기 폴더에 결과 JSON을 씁니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0입니다. 차트인 그림 1, 3, 5는 그대로 잘라 넣었고 출처는 위 arXiv 번호입니다.
- 저자 저장소(GitHub 라이선스 필드 없음, README는 EasyR1의 Apache-2.0과 같다고 씀)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
