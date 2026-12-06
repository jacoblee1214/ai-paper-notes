# CAR-bench (arXiv:2601.22027, ACL 2026) 분석 노트

*CAR-bench: Evaluating the Consistency and Limit-Awareness of LLM Agents under Real-World Uncertainty*(Anthology 판, 2026.acl-long.1886)의 표 3·4를 옮겨 적어 산술·알갱이·신뢰 구간을 점검하고, 저자가 공개한 결과 파일 17개(환각·모호성)를 과제·시행 단위로 다시 집계해 표 4와 대조했으며, 공식 저장소(`CAR-bench/car-bench`, 커밋 `ce6dc9d`)를 정적으로 읽어 논문 서술과 대조한 자료입니다. 논문은 arXiv CC BY-NC-ND 4.0이고 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 그렸습니다(논문은 arXiv:2601.22027 또는 aclanthology.org/2026.acl-long.1886에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 논문 표와 저자 공개 결과 파일이고 표준 라이브러리로 수 초(최대 RSS 약 150 MB) 안에 돕니다.
- **결과 파일은 이 폴더에 넣지 않았습니다.** 저자 저장소의 `results/` 중 환각·모호성 17개(173 MB)를 받아 썼습니다. Base 결과(164 MB)는 받지 않아 표 4의 Base 칸은 재계산하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 벤치마크 구성, 채점, 실험, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 산술·알갱이, 신뢰 구간, 공개 결과 재집계, 판정 경로, 일관성, 상수 바닥 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드·결과 파일 정적 대조, 차이 D1-D11 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/find_subset.py` | 표 4의 과제 수를 복원하는 부분집합 탐색 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 공식 저장소(정적으로만 읽음), 커밋 ce6dc9d
git clone --depth 1 --filter=blob:none --sparse https://github.com/CAR-bench/car-bench.git repo
(cd repo && git sparse-checkout set car_bench docs/reference_data/tasks)
# 결과 파일은 gh api로 받아 data/ 에 둔다. 파일 이름은 recompute.py의 FILES 패턴과 맞춘다.
#   gh api repos/CAR-bench/car-bench/contents/<results/... 경로> -H "Accept: application/vnd.github.raw" > data/<이름>.json
# 재계산(수 초)과 그래프(matplotlib)
python3 -I analysis/recompute.py
(cd analysis && python3 -I plot_figures.py)
```

`recompute.py`는 `analysis/recompute_results.json`을 씁니다. `data/`가 없으면 결과 파일 절은 건너뜁니다.

## 출처와 라이선스

- 논문은 arXiv CC BY-NC-ND 4.0(Anthology 판은 CC BY 4.0이나 PDF에 ACL 저작권 고지)이며 이 폴더에는 우리가 그린 그래프만 넣었습니다.
- 저자 저장소(MIT)의 파일은 읽고 계산에만 썼고 이 폴더에 복사하지 않았습니다.
