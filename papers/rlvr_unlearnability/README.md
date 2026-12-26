# RLVR Unlearnability (arXiv:2605.16787) 분석 노트

*The Unlearnability Phenomenon in RLVR for Language Models*(Chen, He, Zhao, ICML 2026)의 표 1 재계산, 저자가 공개한 학습 보상 파일(Qwen2.5-0.5B, 기본 GRPO 1회)로 한 군 정의·초기 성공률 점검, 그래디언트 유사도의 정답 rollout 수 의존 모델, 표 2 예의 직접 풀이, 공식 코드 정적 대조를 정리한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행, 가중치 다운로드, API 호출은 하지 않았습니다.** 논문의 arXiv 라이선스가 비독점 배포라 논문 그림은 넣지 않았고 직접 그린 그래프만 있습니다. 공식 코드와 공개 자료, 원문 PDF는 넣지 않았습니다. 원문은 arxiv.org/abs/2605.16787에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 정의, 설정, 주장 A1-A5, 한계 |
| `analysis/02_prior_work.md` | 계보, 이웃 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 1 재계산, 공개 학습 보상 점검, 그래디언트 교란, 추론 품질, 시드 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 K1-K5, D1-D6, 주장 검증 C1-C9 |
| `analysis/unlearn_stats.py`, `unlearn_results.json`, `plot_figures.py` | 재계산 스크립트와 결과 |

## 재실행

`unlearn_stats.py`는 저자 저장소(github.com/yulinchen99/unlearnability-rlvr, Apache-2.0)를 이 폴더 옆 `repo/`에 clone해 `example_data/`를 읽습니다(커밋 1dce7fe).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone --depth 1 https://github.com/yulinchen99/unlearnability-rlvr.git repo
python3 -I analysis/unlearn_stats.py && python3 -I analysis/plot_figures.py
```

numpy, scipy, matplotlib이 필요하고 CPU 한 스레드 수 초, 메모리 약 12 MB입니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 공식 구현은 Apache-2.0이며 포함하지 않았습니다.
