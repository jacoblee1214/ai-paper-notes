# SHERLOC: Structured Diagnostic Localization for Code Repair Agents (arXiv:2606.24820, EMNLP 2026) 분석 노트

*SHERLOC*(ACL Anthology 판)의 표를 다시 계산하고, 표 14의 짝지은 통계(McNemar, Holm)를 불일치 쌍 역산으로 복원해 검산하고, 공식 레시피를 정적으로 읽어 논문과 대조한 자료입니다. 논문은 arXiv에서 CC BY 4.0이지만 arXiv v2 PDF에 회사 저작권 고지가 있어 논문 그림과 원문 PDF는 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표에서 옮긴 값이고 스크립트는 numpy, scipy로 수 초 안에 돕니다. 공식 코드는 `recipes/sherloc/`만 sparse checkout해 정적으로 읽었습니다.
- **공식 저장소는 위치 찾기 루프와 SWE-bench 채점 코드만 공개합니다.** 하류 수리 주입, GPT-5.2 판정자, 패치 없는 검증기, 문항별 결과, 저장소 스냅샷이 없어 표 11-19는 재현할 수 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 평가 설정, 결과, 주장 목록, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 짝지은 검정 복원, 진단 품질 분석의 산술, 위치 찾기·비용 검증 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 차이(D1-D8) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 표 11, 14 등에서 옮긴 값)입니다. 코드 확인은 `NVIDIA-NeMo/Skills`의 커밋 b123c1ac994f105a0624c099725229bfd1fd19d8를 읽었습니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0, ACL Anthology도 CC BY 4.0입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드(Apache-2.0)는 읽기만 했고 이 폴더에 복사하지 않았습니다.
