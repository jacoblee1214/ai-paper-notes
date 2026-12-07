# PAIChecker (arXiv:2607.28587, ASE 2026) 분석 노트

*PAIChecker: Uncovering and Checking PR-Issue Misalignment in SWE-Bench-Like Benchmarks*(arXiv v2)의 표와 리더보드 영향을 저자가 공개한 사람 라벨 CSV(`manyiResearch/PAIChecker`, 커밋 `0f0a2aee`, MIT)로 다시 계산했습니다. 표 1·2를 라벨로 다시 세고, 표 3의 정확도·정밀도·재현율에서 혼동 행렬을 복원해 상수 바닥(모두 일치, 모두 불일치)과 비교했으며, Verified 500문항 × 131개 에이전트의 해결 여부로 리더보드 재순위(§2.2.2)를 무작위·난이도 맞춤 영가설과 문항 부트스트랩으로 검정했습니다. 점검기 실행, 설치, LLM 호출은 하지 않았습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 그렸습니다. 원문은 `https://arxiv.org/abs/2607.28587`(ASE 2026 논문집 DOI 10.1145/3832783.3837557)에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 점검기 실행, 설치는 하지 않았습니다.** 입력은 라벨 CSV 세 개(6.9 MB)와 스크립트 안에 옮겨 적은 논문 표이고 수 초(최대 RSS 95 MB) 안에 돕니다.
- **점검기 예측과 기준선 코드·프롬프트가 공개되어 있지 않습니다.** 짝지은 검정, 문항별 오류 분석, 반복 안정성은 하지 못했고 표 3에서 복원한 혼동 행렬로 대신했습니다. SWE-Gym 공개 라벨은 2,287행이라 논문의 2,438문항과 다릅니다.
- **재현하려면** 저자의 예측 파일, 또는 점검기를 Verified 500문항에 돌리는 LLM API 호출이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 불일치 정의, 라벨 방법, 점검기 구조, 결과, 판본, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 공식 저장소 표, 학회 |
| `analysis/03_analysis.md` | 표 1·2 재계산, 라벨 신뢰도, 표 3 복원과 상수 바닥, 유의성, 표 4–6 검산, 리더보드 영향, 선행 연구 대조 |
| `analysis/04_code_verification.md` | 공식 저장소 정적 대조 D1–D12 |
| `analysis/recompute.py`, `leaderboard.py`, `overlap_prior.py`, `plot_figures.py`와 `*_results.json`, `leaderboard_agents.csv` | 재계산, 리더보드 검정, 선행 연구 겹침, 그래프 |
| `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 이 폴더에서. 라벨 CSV 받기 (6.9 MB)
mkdir -p data
for f in swe-bench-analysis swe_gym_all swe_bench_multilingual; do
  curl -sL "https://raw.githubusercontent.com/manyiResearch/PAIChecker/0f0a2aee87a3cfb40c92120c47225c4d83cb3dd7/labelled_data/$f.csv" -o data/$f.csv
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
python3 -I analysis/leaderboard.py
# overlap_prior.py는 PatchDiff 결과(Zenodo 10.5281/zenodo.17074796의 PatchDiff_0908.7z를 푼 폴더)가 필요하다
python3 -I analysis/overlap_prior.py <PatchDiff 폴더>
python3 -I analysis/plot_figures.py
```

표 3–6의 입력은 `recompute.py` 안에 전사되어 있고 논문 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다(PDF와 ACM 출판본은 CC BY 4.0 표기). 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다. 공식 저장소의 라벨 CSV에는 GitHub 이슈·패치 본문이 들어 있어 재배포하지 않고 위 명령으로 받습니다.
