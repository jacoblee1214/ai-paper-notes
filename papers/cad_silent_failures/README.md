# Done Is Not Correct (arXiv:2611.10063) 분석 노트

Rodrigues, Rodrigues, Reddy G(arXiv 2026)를 검증 모드로 분석한 노트입니다. 저자가 공개한 시도별 기록(코드, 판정, 선언, 확신)에서 **표를 다시 셌습니다**(과제 군집 부트스트랩, 부호 검정, 제외 민감도, 선언 분해). 공식 코드는 정적으로 읽은 뒤 저자 채점기와 공개 속성 사전으로 허용오차 ×0.25–×4 재채점만 실행했고(468건 모두 저자 결과 파일과 일치) **모델 호출, CAD 커널 실행, 설치, 가중치·데이터 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 차트인 논문 그림 1, 2, 3을 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF와 저자 데이터는 넣지 않았습니다(arxiv.org/abs/2611.10063, github.com/rodriguescarson/cad-silent-failure-bench, 데이터 CC BY 4.0, 코드 MIT).

## 검증 결과 (요약)

- 인쇄된 수치는 모두 재현됩니다: 단일 샷 침묵 22/156, 도구 사용 5/156(McNemar 18 대 1), 선언 정밀도 64.1% 대 96.0%, 오라클 강화 18/519, κ 0.64·0.87, 허용오차 표. 침묵률 차의 과제 군집 95% 구간은 [3.9, 19.9] pp입니다.
- 단일 샷 거짓 선언 55건 중 33건은 코드가 안 돌아간 선언이라 침묵 정의에서 빠집니다. "코드가 돌면 선언"만으로 정밀도가 82.0%이고, 도구 사용의 선언하지 않은 30건에 정답은 0건입니다.
- 계약 제거 팔(14/156 대 5/156)은 p=0.056, 군집 구간 [0.6, 11.5] pp입니다. 오라클 강화의 "반대 방향 0건"은 한 방향 설계의 결과이고, 공저자 전문가는 침묵 31건 중 12건을 통과로 읽었습니다.
- 확신 분포는 거의 그대로(0.967 → 0.977)이고 ECE 개선은 선언된 부품의 정확도 상승입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 대 코드·데이터 D1-D10, 주장 검증 C1-C9 |
| `analysis/cad_checks.py`, `cad_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1, 2, 3과 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 저자 저장소의 data/*.jsonl, *.json을 data/에 두고 (primary_population, regraded_full_*, ablation_legacy_*,
# scoring_answer_key, expert_kappa, tolerance_sensitivity)
PYTHONDONTWRITEBYTECODE=1 python3 analysis/cad_checks.py --data data
PYTHONDONTWRITEBYTECODE=1 python3 analysis/plot_figs.py
```

CPU에서 몇 초이고 메모리는 약 14 MB입니다(numpy, matplotlib).

## 출처와 라이선스

논문과 저자 데이터는 CC BY 4.0이고 저자 코드는 MIT입니다. 이 노트의 수치는 저자의 공개 기록에서 다시 센 값입니다.
