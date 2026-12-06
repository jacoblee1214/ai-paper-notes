# AgentChaos (arXiv:2608.06790, ASE 2026) 분석 노트

*AgentChaos: Chaos Engineering for Agent Systems via Programmatic Fault Injection*(arXiv v1)의 표 3·5–9를 옮겨 적어 산술과 통계(복원 n, 짝지은 McNemar의 가능한 범위, Holm)를 점검하고, 저자 공개 저장소(`IntelligentDDS/AgentChaos`, 커밋 8182b53)를 정적으로 읽어 논문 서술과 대조한 자료입니다. 논문은 arXiv CC BY-NC-ND 4.0이라 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 그렸습니다(논문은 arXiv:2608.06790에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 논문 표이고 `scipy`로 수 초(최대 RSS 약 11 MB) 안에 돕니다.
- **결과 파일(과제별 CSV)이 없어** 과제 단위 짝지은 검정은 하지 못했습니다. 저장소에 CSV가 없고 논문이 가리키는 Zenodo(10.5281/zenodo.21823973)는 2026-12-06에 접속되지 않았습니다.
- **저자 코드와 데이터는 이 폴더에 넣지 않았습니다.** 아래 절차로 받으면 `04`의 코드 대조를 직접 확인할 수 있습니다(7.8 MB).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 설정, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 이 저장소 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 복원 n과 짝지은 McNemar 범위·Holm, 순위 일관성, 영점 대조, 표 6·9 해석 |
| `analysis/04_code_verification.md` | 논문 대 코드 정적 대조, 차이 D1–D11 |
| `analysis/recompute.py`, `recompute_results.json` | 표 옮겨 적기와 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 공식 저장소(정적으로만 읽음, 7.8 MB), 커밋 8182b531 기준
git clone --depth 1 https://github.com/IntelligentDDS/AgentChaos repo
# 재계산(수 초). 입력은 recompute.py 안에 옮겨 적은 논문 표
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py      # scipy 필요
cd analysis && python3 -I plot_figures.py                # matplotlib
```

`recompute.py`는 현재 폴더에 `analysis/recompute_results.json`을 씁니다(저장소 루트에서 실행).

## 출처와 라이선스

- 논문은 arXiv CC BY-NC-ND 4.0이며 이 폴더에는 우리가 그린 그래프만 넣었습니다.
- 저자 저장소(README 배지는 MIT, LICENSE 파일 없음)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
