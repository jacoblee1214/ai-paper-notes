# Decision Path Tracing for Causal Analysis in Transformers (OpenReview:IbpdnkjhTP, NeurIPS 2026) 분석 노트

*Decision Path Tracing for Causal Analysis in Transformers*(Jo 외, NeurIPS 2026 포스터)의 수치를 다시 계산한 자료입니다. 공식 저장소가 공개한 표본별 추적 결과 5,787개로 표본 수, s*, p, 경로 노드 비율(PSt)을 다시 계산하고, 정리 1과 2의 식을 정수 계산으로 검산하고, 표 2, 3, 5, B, E의 산술과 표본 오차(Wilson, Fisher)를 계산했고, 공식 코드를 정적으로 대조했습니다. 논문은 arXiv에 없고 PDF에 명시적 라이선스 표기가 없어 원문과 논문 그림은 넣지 않았습니다. 그래프는 모두 우리가 다시 그렸습니다(자기 수리 그래프는 논문 그림 3에 인쇄된 숫자를 옮긴 것). 공식 코드는 라이선스가 없어 넣지 않았습니다.

## 구현 가능성 (요약)

- **모델 추론은 하지 않았습니다.** 적중률, FLOPs 비율, 자기 수리, 클래스별 제거, 기준선, IOI 비교, Pythia-12b 확장은 모델 추론이 필요하고 기준선 코드가 공식 저장소에 없어 다시 계산하지 못했습니다.
- **재계산은 작은 CPU 계산입니다.** 스크립트는 모두 수 초 안에 돌고 1 GB 미만의 메모리를 씁니다.
- `recompute_paths.py`는 공식 저장소(`Jo-won/CausalPathTracing`, 커밋 6bd459e)의 `CPT/paper_results/traced_causal_paths`를 읽습니다. 저장소는 이 폴더에 넣지 않았으므로 clone해서 경로를 인자로 주세요. 결과 JSON은 들어 있어 나머지 스크립트와 테스트는 그대로 돕니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표 번호), 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소의 출처, 관련 분석, 저장소 표 |
| `analysis/03_analysis.md` | 재계산과 검산 V1-V20 |
| `analysis/04_code_verification.md` | 논문과 공식 코드 대조 D1-D12 |
| `analysis/recompute_paths.py`, `recompute_paths_results.json` | 공개 추적 결과로 표본 수, s*, p, PSt, 노드 종류별 포함 비율, 합집합 덮개 |
| `analysis/theory_check.py`, `theory_check_results.json` | 정리 1, 2의 식 검산 |
| `analysis/table_checks.py`, `table_checks_results.json` | 표 2, 3, 5, B, E의 산술, Wilson, Fisher |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |
| `analysis/test_checks.py` | 불변식 pytest 11개 |

## 재실행

```bash
git clone --depth 1 https://github.com/Jo-won/CausalPathTracing repo
python3 analysis/recompute_paths.py repo/CPT/paper_results/traced_causal_paths   # numpy
python3 analysis/theory_check.py       # 표준 라이브러리만
python3 analysis/table_checks.py       # numpy, scipy
python3 analysis/plot_figures.py       # matplotlib
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider analysis/test_checks.py -q
```
