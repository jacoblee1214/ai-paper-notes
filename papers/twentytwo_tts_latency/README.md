# The fastest text-to-speech model (Twenty2 블로그) 분석 노트

Twenty2 Platform의 제품 블로그("The fastest text-to-speech model: first audio chunk in 10 ms", 2026-11-26 갱신)가 보고한 지연 수치를 정의, 산술, 표본 크기로 다시 따져 본 자료입니다. 논문이 아니고 모델 구조와 품질 평가를 공개하지 않은 글이라 측정 주장(C1-C10)만 검증했습니다. 원문(https://www.twentytwo.in/blog/fastest-text-to-speech-model/)은 All rights reserved라 그림과 본문을 넣지 않았고, 우리 분석 문장과 우리가 그린 차트만 있습니다. 원문은 WebFetch로 받은 정리문이라 비교 표의 음성별 값과 부하 곡선의 값은 확인하지 못했습니다. **TTS API 호출, 모델 실행, 측정은 하지 않았습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 글의 주장, 지표 정의, 측정 설정에서 확인되는 것과 안 되는 것 |
| `analysis/02_prior_work.md` | 경쟁 서비스의 지연 표기 정의 |
| `analysis/03_analysis.md` | 지표 분해, 지리 RTT 하한, 백분위 표본 크기, 부하 시험 산술 |
| `analysis/04_claim_verification.md` | 주장 판정 C1-C10 |
| `analysis/recompute.py`, `recompute_results.json` | 모든 재계산 (scipy) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I recompute.py
python3 -I plot_figures.py
```
