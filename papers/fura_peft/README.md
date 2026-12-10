# FuRA (arXiv:2605.22869) 분석 노트

*FuRA: Full-Rank Parameter-Efficient Fine-Tuning with Spectral Preconditioning*(Zhao 외, NeurIPS 2026 포스터)의 식 5·표 2·식 2를 **결정적 numpy로 검산**하고, 학습 파라미터 수와 토큰당 FLOPs를 **정수 산술로 다시 세고**, 인쇄된 표를 **다시 계산**해 시험 표본 오차와 시드 변동으로 점검한 자료입니다. 공식 저장소(github.com/yequanzhao/FuRA, 커밋 9c68151f)는 정적으로만 읽었습니다. **학습, 추론, 시뮬레이션, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v2(2026-10-31)입니다. 논문은 CC BY-NC-SA 4.0이라 논문 그림은 싣지 않았고 우리가 그린 그래프만 넣었습니다. 원문은 arxiv.org/abs/2605.22869(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장별 근거 위치, 한계, 판본 v1 대 v2, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안(PiSSA, MiLoRA, SVFT 등)과의 차이, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 파라미터·FLOPs·메모리, 표 재계산, 통계 점검 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D9, 주장 검증 C1-C10 |
| `analysis/derivation_check.py`, `*_results.json` | 식 검산(중심 차분, 작은 고정 행렬) |
| `analysis/param_flops.py`, `*_results.json` | 학습 파라미터, FLOPs, 활성값 계수 |
| `analysis/recompute.py`, `*_results.json` | 표 평균 재계산, 3시드 격자 점검, Welch 검정, 시험 표본 오차 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

모든 스크립트는 표에 인쇄된 숫자와 공개 모델 config 값만 씁니다(내려받는 파일 없음).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/derivation_check.py
python3 -I analysis/param_flops.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 약 80 MB 이하입니다(numpy, scipy, matplotlib 필요). 난수는 고정 시드의 작은 행렬 생성에만 쓰이고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 CC BY-NC-SA 4.0입니다. 공식 코드는 README가 Apache-2.0이라 밝히나 루트에 LICENSE 파일이 없어 이 폴더에 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
