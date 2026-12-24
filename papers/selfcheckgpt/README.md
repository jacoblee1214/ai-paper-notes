# SelfCheckGPT (arXiv:2303.08896) 분석 노트

*SelfCheckGPT*(Manakul, Liusie, Gales, EMNLP 2023)의 평가를 저자가 공개한 주석 자료(WikiBio-GPT-3 238 문단, 1,908 문장)와 논문 표 2-8로 다시 계산한 자료입니다. 기준률과 표 수치, 문단 군집 구조(ICC, 유효 표본 수), 문단 정보만 가진 오라클, 단어 개수만 쓰는 Unigram 변형의 재구현과 문단 군집 부트스트랩 구간, 표본 수 곡선, 상관 구간과 Williams 검정 감도표, 공식 코드 대조, 주장 판정을 다뤘습니다. **모델 추론, API 호출, 설치, 공식 코드 실행은 하지 않았고, 주석 자료와 논문 그림, 데이터셋 문장 예시는 옮기지 않았습니다.** 원문은 aclanthology.org/2023.emnlp-main.557/ 에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본(v1-Anthology), 방법, 자료·주석, 주장과 위치, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 논문 대 코드 D1-D9, 주장 판정 C1-C9 |
| `analysis/recompute_selfcheck.py`, `recompute_results.json` | 재계산 (결정적, 고정 시드 군집 부트스트랩) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
mkdir -p data && curl -L -o data/dataset.json "https://huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination/resolve/main/dataset.json"
OMP_NUM_THREADS=1 python3 -I analysis/recompute_selfcheck.py
OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py
```

주석 자료(`dataset.json`, 5.1 MB)는 CC BY-SA 3.0(위키백과 유래)이라 이 저장소에 넣지 않았습니다. 스크립트는 `data/dataset.json`을 읽고 numpy, scipy, scikit-learn(지표 구현 확인용)이 필요합니다. 표 2-8의 인쇄 수치는 `recompute_selfcheck.py` 안의 상수입니다(논문 PDF에서 옮김).

## 출처와 라이선스

논문 arXiv 라이선스는 CC BY 4.0이지만 분석 판(ACL Anthology PDF)에 "(c) 2023 Association for Computational Linguistics" 고지가 있어 논문 그림은 넣지 않았습니다. 공식 코드(MIT)는 넣지 않았습니다.
