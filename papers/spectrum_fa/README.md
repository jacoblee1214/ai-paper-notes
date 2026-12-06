# Who is Introducing the Failure? (FAMAS, arXiv:2509.13782, FSE 2026) 분석 노트

*Who is Introducing the Failure? / Spectrum-based Failure Attribution for Multi-Agent Systems*(arXiv v1)의 표 2를 산술로 점검하고, 저자 공개 저장소(`geyu00/FAMAS`, 커밋 9e4fd18)의 군집된 궤적으로 스펙트럼 단계를 다시 계산해 단순 기준선과 짝지은 검정(McNemar, 부트스트랩, Holm)으로 비교한 자료입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 그렸습니다(논문은 arXiv:2509.13782에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 재실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 저자 저장소의 군집된 궤적(`llm_cluster/`), `answers.txt`, `expected_results/`이고 스크립트는 numpy, scipy로 약 12초 안에 돕니다(최대 RSS 약 320 MB).
- **스펙트럼 단계만 재현**했습니다. 재실행(MAS 재구현과 모델은 비공개)과 LLM 요약·군집은 재현하지 않았습니다.
- **저자 데이터는 이 폴더에 넣지 않았습니다.** 아래 절차로 받아야 합니다(sparse checkout 약 26 MB).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(SBFL 이식), 평가, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 이 저장소 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 2 산술, 공개 데이터 재계산, 통과 실행 분포, 단순 기준선과 검정, k·λ·절제, 비용 |
| `analysis/04_code_verification.md` | 논문 대 코드 수식 대조, 차이 D1–D10 |
| `analysis/famas_core.py`, `recompute_famas.py`, `recompute_famas_results.json` | 스펙트럼 단계 재구현, 기준선·검정 |
| `analysis/recompute_tables.py`, `recompute_tables_results.json` | 논문 표 옮겨 적기와 산술 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 1) 저자 저장소를 sparse checkout으로 받는다 (재실행 원 로그 jsonl 132 MB는 제외)
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/geyu00/FAMAS.git repo
cd repo && git sparse-checkout init --no-cone
printf '/*\n!/data/trajectories/\n/data/trajectories/*/*/answers.txt\n/data/trajectories/*/*/llm_cluster/\n' > .git/info/sparse-checkout
git checkout && cd ..
# 2) 재계산. 이 폴더의 analysis/ 와 같은 위치에 repo/ 와 (Who&When 라벨 대조용) 아래 경로가 있어야 한다
OMP_NUM_THREADS=1 python3 -I analysis/recompute_famas.py
python3 -I analysis/recompute_tables.py
cd analysis && python3 -I plot_figures.py
```

`recompute_famas.py`는 `repo/data/...`를 읽고, 과제 누락 9건과 라벨 일치 점검은 Who&When 공식 저장소(github.com/mingyin1/Agents_Failure_Attribution)의 `Who&When/` 폴더가 `../../who_and_when/repo/` 위치에 있을 때만 수행합니다. 없으면 그 점검만 건너뜁니다(결과 JSON에 `label_check_skipped`).

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스이며 이 폴더에는 우리가 그린 그래프만 넣었습니다.
- 저자 저장소(라이선스 표기 없음)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
