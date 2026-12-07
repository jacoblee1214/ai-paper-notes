# The SWE-Bench Illusion (arXiv:2506.12286) 분석 노트

*The SWE-Bench Illusion: When State-of-the-Art LLMs Remember Instead of Reason*(Liang, Garg, Zilouchian Moghaddam, ICSE 2026 SEIP 트랙)의 그림 8-11과 표 2-3을 PDF 막대 라벨에서 읽어 다시 계산한 자료입니다. 비짝 Fisher, Wilson, Newcombe 구간, Holm, 저장소 군집 설계 효과 민감도, 5-gram 겹침의 분해, 표 3의 분모 점검을 하고, 제3자 소규모 복제 자료(kalinplus/swe-bench-illusion, MIT)로 상수 바닥과 군집 상관을 어림했습니다. 저자 공식 코드·데이터는 찾지 못했습니다. **모델 호출, 실행, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY-NC-ND 4.0이고 PDF에 ACM 저작권 고지가 있어 논문 그림은 넣지 않았고 그래프는 모두 우리가 그렸습니다. 원문은 arxiv.org/abs/2506.12286에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 진단 과제 정의, 비교 집합, 결과, 주장 P1-P8, 판본 차이(v1-v4), SEIP 맥락 |
| `analysis/02_prior_work.md` | 계보, 오염 증명 방식 비교, 자료 표 |
| `analysis/03_analysis.md` | 산술 정합성, 그림 8 검정, 군집 민감도, 상수 바닥, 5-gram 분해, 표 3 분모, 제3자 복제 재계산 |
| `analysis/04_claim_verification.md` | 대안 설명 통제 판정 C1-C6, 주장 검증 C7-C13 |
| `analysis/recompute_tables.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
mkdir -p data/kalinplus/data data/kalinplus/outputs
for f in data/verified_100.jsonl data/full_100.jsonl data/external_100.jsonl data/fresh_100.jsonl \
         outputs/gpt-4.1-mini_raw.jsonl outputs/glm-4.7_raw.jsonl; do
  gh api "repos/kalinplus/swe-bench-illusion/contents/$f" -H "Accept: application/vnd.github.raw" > data/kalinplus/$f
done
OMP_NUM_THREADS=1 python3 -I analysis/recompute_tables.py
python3 -I analysis/plot_figures.py
```

복제 파일(약 4.5 MB, 커밋 771715f)은 이 폴더에 넣지 않았습니다. 없으면 `recompute_tables.py`는 제3자 자료 절을 건너뜁니다. 그림 8-11과 표 2-3의 값은 스크립트 안의 상수입니다(PDF의 막대 라벨을 읽어 그림과 대조해 옮겼습니다).

## 출처와 라이선스

논문은 arXiv CC BY-NC-ND 4.0입니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 수치를 다시 계산한 것이고 논문 원문과 그림은 포함하지 않습니다.
