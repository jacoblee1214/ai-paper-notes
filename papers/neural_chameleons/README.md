# Neural Chameleons (arXiv:2512.11949) 분석 노트

*Neural Chameleons: Language Models Can Learn to Hide Their Thoughts from Unseen Activation Monitors*(McGuinness, Serrano, Bailey, Emmons, NeurIPS 2026 구두)의 그림 3, 4, 8, 14와 본문 수치를 저자 공개 결과 파일(MIT, 커밋 `cd67def`)로 다시 계산한 자료입니다. 그림 3의 20칸이 "관련 단어 풀의 최소 TPR" 선택으로 모두 재현됨을 보이고, 글자 그대로의 트리거, 무관 단어 대조군, 구성별 16칸, FPR 문턱 해상도, 코사인 상관의 기준 단어 민감도, 능력 비용(lm-eval JSON, 우도)을 점검했습니다. **모델 추론, 학습, 공식 코드 실행, 설치는 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았습니다. 원문은 arxiv.org/abs/2512.11949에서 받을 수 있습니다(분석 판 v1).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 주장 C1-C10, 판본 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 주장 검증과 논문 대 코드 대조 D1-D7 |
| `analysis/extract_results.py`, `official_summary.json` | 공식 저장소의 커밋된 결과에서 숫자만 뽑는 스크립트와 결과 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 (몇 초, 메모리 80 MB 이내) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
git clone --depth 1 https://github.com/mgm52/neural-chameleons.git repo   # 커밋 cd67def 기준. 합성 자료 JSON은 빼려면 sparse checkout
OMP_NUM_THREADS=1 python3 -I analysis/extract_results.py repo analysis/official_summary.json   # 이미 들어 있음, 다시 만들 때만
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

`extract_results.py`는 코사인 pkl을 numpy 스칼라 두 클래스만 허용하는 제한 언피클러로 읽습니다. 논문의 인쇄 수치(그림 3 라벨, 그림 4 히트맵, 그림 2·14의 MMLU·GSM8K)는 `recompute.py` 안의 상수입니다(논문에서 옮김). MMLU, GSM8K의 문항 수는 논문에 없어 lm-evaluation-harness 기본 시험 분할 크기를 가정했습니다.

## 출처와 라이선스

공식 저장소는 MIT(단 `THIRD_PARTY.md`가 포크한 `obf_reps/`와 RepE 자료의 상위 저장소 라이선스 미정을 적고 있음)입니다. `official_summary.json`은 저장소의 `results/`에서 감시기별 재현율과 구간, 코사인 유사도, lm-eval 정확도, 우도 평균, 학습 자료의 개념별 개수만 뽑은 것입니다(합성 자료 본문은 넣지 않았습니다).
