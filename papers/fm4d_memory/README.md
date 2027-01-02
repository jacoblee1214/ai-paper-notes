# Can 4D Foundation Models Remember? (arXiv:2609.20819, NeurIPS 2026 E&D 스포트라이트) 분석 노트

He, Averbuch-Elor, Ma(Cornell University)의 PersistBench를 논문 표, 저자가 공개한 리더보드 점수 파일, 공식 평가 코드(`guangzhaohe/PersistBench`)로 다시 확인했습니다. 모델 추론, 판정자 호출, 가중치·영상 다운로드, 코드 실행은 하지 않았습니다(데이터셋은 사례별 메타데이터 `data.db` 2.3 MB만 읽었습니다). 논문은 `https://arxiv.org/abs/2609.20819`, 프로젝트는 `https://guangzhaohe.com/persistbench`, 코드는 `https://github.com/guangzhaohe/PersistBench`에서 볼 수 있습니다.

## 요약

- 표 1의 138개 수치가 저자 공개 점수와 모두 일치하고 66칸 전부에서 안 보이는 구간이 더 낮습니다(최소 하락 9.07 %p).
- 정답은 물체 하나의 마스크·중심·특징이고, Perm의 판정자는 같은 범주의 물체면 외형이 달라도 통과시키는데 입력을 바꾼 음성 대조가 논문에 없습니다.
- Cont와 App는 추적에 성공한 사례만 평균해, 안 보이는 구간에서 정의된 사례가 CUT3R 45%부터 GEN3C 96%까지 모델마다 다르고 표 1에는 없습니다.
- 사례 수준 분산 상한 기준으로 인접 순위 126쌍 중 85쌍이 구분되지 않고, 2,000쌍은 원본 영상 569개에서 나와 군집됩니다.
- 공개 메타데이터로 보면 동적 사례의 88%가 사람이고 동물 8개, 장식 5개라 그림 18의 범주별 비교는 큰 범주 둘 밖에서 구분되지 않으며, 범주 이름은 9개(11칸)로 본문의 "10개"와 다릅니다. 동적 FOV 평균은 균등 50–90도에서 벗어난 67.4도입니다.
- "명시적 조건화가 더 기억한다", "정적이 동적을 예측한다", "360° 모델이 동적에서 특히 떨어진다"는 표에서 약하거나 지지되지 않습니다. 그림 6(a)의 Cont–App 상관 0.54는 표 1에서 0.30입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 비교, 문제, 방법, 실험, 주장, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 정답 정의, 유효 사례 수, 순위 확실성, 상관 재현, 정확 순열 검정, 군집, 사람 연구 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D8, 일치 K1-K10, 주장 검증 C1-C8 |
| `analysis/fm4d_checks.py`, `plot_figs.py` | 재계산과 검정, 그래프 |
| `analysis/fm4d_checks_results.json` | 결과(집계값만) |
| `analysis/persistbench_meta.py`, `persistbench_meta_results.json` | 데이터셋 사례별 메타데이터(`data.db`) 집계(범주, FOV, 가시 창). 원자료는 넣지 않음 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data/leaderboard paper
for f in scores.csv scores.json audit.json benchmark_cases.json README.md; do
  curl -sL https://huggingface.co/spaces/therealguangzhaohe/PersitBenchLeaderboard/resolve/main/$f -o data/leaderboard/$f; done
curl -L https://arxiv.org/pdf/2609.20819 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/fm4d_checks.py          # 재계산, 정확 순열 검정, 군집 (수 초)
python3 analysis/plot_figs.py            # 그래프 (먼저 위 스크립트를 실행)
```

`fm4d_checks.py`는 표 1과 표 3을 `paper/paper.txt`에서 읽고 리더보드 파일에서 유효 사례 수를 읽습니다. 리더보드 파일은 저자가 갱신할 수 있어 다시 받으면 숫자가 바뀔 수 있습니다(2026-12-28 받은 판).

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스이므로 논문 그림은 넣지 않았고, 표 수치와 저자 공개 유효 사례 수로 직접 그린 그래프만 넣었습니다. 리더보드 원본 파일은 라이선스 표기가 없어 넣지 않았고, 데이터셋 `data.db`(CC BY-NC 4.0)도 원본은 넣지 않고 파생 통계만 넣었고 결과 JSON은 우리가 계산한 집계입니다. 공식 코드(MIT)와 데이터셋(CC BY-NC 4.0)은 옮기지 않았습니다.
