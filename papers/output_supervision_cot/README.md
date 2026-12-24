# Output Supervision Can Obfuscate the Chain of Thought (arXiv:2511.11584) 분석 노트

*Output Supervision Can Obfuscate the Chain of Thought*(Drori 외, ICLR 2026 포스터, arXiv v1)의 그림 3-7 옆 표와 산점도, 식 5, 공개된 저자 코드를 다시 점검한 자료입니다. 식 5와 두 완화책의 1차 항등식을 고정된 작은 표 정책에서 정확히 검산했고, 산점도의 y(훈련 보상)와 표(과제 보상 - 출력 벌점)의 정합, 표준오차의 가능 범위, 요약 통계 Welch 검정(n=10, Holm), CoT 감지율 차이가 유의하려면 필요한 실행 간 SD, Pareto 비교를 계산했습니다. 공개 코드(커밋 `bc5f5ea`)는 정적으로만 읽고 논문과 대조했습니다(D1-D12). **모델 호출, 추론, 학습, 설치, 다운로드, 공식 코드 실행은 하지 않았습니다.** CoT 원문, 판정자·벌점 프롬프트 전문, 보상 해킹 코드 예시는 옮기지 않았습니다. 원문은 arxiv.org/abs/2511.11584에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 정의·식, 환경, 결과 위치, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 식 검산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 D1-D12, 주장 점검 C1-C6 |
| `analysis/verify_eq5.py`, `verify_eq5_results.json` | 식 5 검산 (결정적, 난수 없음) |
| `analysis/read_fig_points.py`, `fig_points.json` | 산점도 마커 위치 읽기(원문 PDF와 pdfimages 필요)와 그 결과(읽기 오차 약 0.005) |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (결정적) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프와 논문 산점도 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/verify_eq5.py
OMP_NUM_THREADS=1 python3 -I analysis/read_fig_points.py paper/paper.pdf   # 원문 PDF를 paper/에 받아 둘 것
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

논문의 인쇄 수치(그림 3-7 옆 표)와 하이퍼파라미터(표 2-6)는 `recompute.py` 안의 상수이고 산점도 읽기값은 `fig_points.json`입니다(`read_fig_points.py`가 만들며 눈금 위치는 그 안의 상수). 표본 수는 논문의 "10번의 학습 실행"을 가정했습니다.

## 출처와 라이선스

논문은 arXiv 라이선스 CC BY 4.0이고 PDF에 별도 저작권 고지가 없어 그림 3-7의 산점도(`report/figures/paper_fig*.png`)를 출처(Drori 외, arXiv:2511.11584)와 함께 넣었습니다. 논문의 그림 1, 2(삽화)는 넣지 않았습니다. 공식 코드(github.com/jacobcd52/feedback_spillover)는 라이선스 파일이 없어 옮기지 않았습니다.
