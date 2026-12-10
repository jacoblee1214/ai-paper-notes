# CSFM (arXiv:2602.05951) 분석 노트

*Better Source, Better Flow: Learning Condition-Dependent Source Distribution for Flow Matching*(Kim, Park, Jeon, Kim, NeurIPS 2026 포스터)의 식 6 분해와 붕괴 구조를 **유리수와 sympy로 검산**하고, 인쇄된 표를 **다시 계산**해 시드 변동과 시험 표본 오차로 점검한 자료입니다. 공식 저장소(github.com/junwankimm/CSFM, 커밋 0f8f284)는 정적으로만 읽었습니다. **학습, 시뮬레이션, 모델 추론, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v2(2026-05-30)입니다. 논문은 CC BY 4.0이고 PDF에 저작권 고지가 없어 합성 2차원 산점도(그림 2)와 학습 곡선 차트(그림 3·4)만 실었으며 생성 이미지가 든 그림은 싣지 않았습니다. 원문은 arxiv.org/abs/2602.05951(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장별 근거 위치, 한계, 판본 v1 대 v2 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안(CPD, CAR-Flow, CrossFlow, C2OT)과의 차이, 학회 확인, 자료 표 |
| `analysis/03_analysis.md` | 식 검산(분해, 평균 이동 불변, 붕괴, VarReg), 표 재계산, 통계 점검, 계산량 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D8, 일치 K1-K9, 주장 검증 C1-C12 |
| `analysis/derivation_check.py`, `*_results.json` | 유리수 분해, 가우시안 닫힌 식, 연속 방정식, 붕괴 표 |
| `analysis/code_check.py`, `*_results.json` | 정렬 손실의 numpy 전사, 생성기 파라미터와 곱셈-덧셈 수 |
| `analysis/recompute.py`, `*_results.json` | 표 재계산, 노이즈 민감도, GenEval Wilson과 z |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장과 원 논문 그림 |

## 재실행

모든 스크립트는 표에 인쇄된 숫자와 공개 config 값만 씁니다(내려받는 파일 없음).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/derivation_check.py
python3 -I analysis/code_check.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 약 100 MB 이하입니다(numpy, sympy, matplotlib 필요). 난수는 고정 시드의 작은 배열 하나에만 쓰이고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 코드는 루트에 LICENSE 파일이 없어 이 폴더에 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
