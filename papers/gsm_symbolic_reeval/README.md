# The Importance of Being Statistically Earnest (arXiv:2605.28700, EMNLP 2026 본회의) 분석 노트

GSM-Symbolic의 "추론 능력 부재" 결론을 혼합 효과 모형과 부트스트랩으로 다시 본 재평가 논문을, 두 논문의 인쇄 표와 공개 GSM-Symbolic 문항 5,000개(Hugging Face, CC BY-NC-ND 4.0)로 다시 계산했습니다. 모델 응답 파일은 공개되어 있지 않아 문항 수준 GLMM 재적합은 하지 못했습니다. 모델 호출, 코드 실행, 설치는 하지 않았습니다. 논문 PDF에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았고 그래프는 모두 우리가 그렸습니다. 원문은 `https://aclanthology.org/2026.emnlp-main.1487/`입니다.

## 구현 가능성 (요약)

- **모델 호출, 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표(스크립트에 전사)와 공개 문항이고 수 초 안에 돕니다.
- **재현하려면** 저자에게 문항 수준 응답을 요청하거나 20개 모델을 다시 추론해 R lme4로 GLMM을 맞춰야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본 비교, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 공식 자료 |
| `analysis/03_analysis.md` | 원 논문 주장 재계산, 검정력, 약점, 숫자 이동 검증 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C8 |
| `analysis/recompute.py`, `dataset_audit.py`, `plot_figures.py`와 `*_results.json` | 재계산, 문항 감사, 그래프 |

## 재실행

```bash
# 이 폴더에서. numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
mkdir -p data/hf && curl -sL -o data/hf/main_test.jsonl \
  https://huggingface.co/datasets/apple/GSM-Symbolic/resolve/main/main/test.jsonl
python3 -I analysis/dataset_audit.py data/hf/main_test.jsonl
python3 -I analysis/plot_figures.py
```

표 1(원 논문), 표 2-4, 14, 15(재평가)의 입력은 `recompute.py` 안에 전사되어 있으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이지만 분석한 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았습니다. 데이터는 CC BY-NC-ND 4.0이라 재배포하지 않습니다(받는 명령만 적음). 재평가 저장소는 라이선스 파일이 없어 복사하지 않았습니다.
