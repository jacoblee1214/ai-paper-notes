# uncertainty_in_words (arXiv:2205.14334) 분석 노트

*Teaching Models to Express Their Uncertainty in Words*(Lin, Hilton, Evans, TMLR 2022)의 표 1·2·4·5와 공식 과제 생성기(`configs.py`)에서 다시 계산한 자료입니다. 상수 기준선의 항등식 MSE = a(1-a) + (c-a)^2 로 풀 정확도를 역산해 표들의 정합을 확인하고, 평가 기본률을 아는 상수 대비 기술 점수, 짝 차이의 최악 표본 오차 한계, MAD의 표본 잡음 바닥, 라벨 구조, 논문과 코드의 차이를 점검했습니다. **공식 저장소는 생성기뿐(난수 시드 없음)이고 문항·모델·결과 파일이 없어 인쇄 표와 생성기만 썼고, 모델 호출, 추론, 학습, 설치는 하지 않았습니다.** 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). 원문은 arxiv.org/abs/2205.14334, 학회 항목은 openreview.net/forum?id=8s8K2UZGTZ(TMLR)에서 볼 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 C1-C10, 판본 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검증 |
| `analysis/04_code_verification.md` | 논문과 코드의 차이 D1-D8, 주장 검증 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산(1초, 메모리 약 11 MB, 난수 없음) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2205.14334v2   # 참고용
git clone --depth 1 https://github.com/sylinrl/CalibratedMath repo   # 정적으로만 읽음
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

표의 인쇄값은 `recompute.py` 안의 상수입니다(논문에서 옮김). 평가 문항 수는 논문에 없어 공식 `main()`의 100/하위 과제를 가정했습니다.

## 출처와 라이선스

arXiv 라이선스는 비독점 배포(`nonexclusive-distrib/1.0`)라 논문 그림을 쓰지 않았습니다. 공식 코드(`sylinrl/CalibratedMath`)에는 라이선스 파일이 없어 게시본에 넣지 않았습니다.
