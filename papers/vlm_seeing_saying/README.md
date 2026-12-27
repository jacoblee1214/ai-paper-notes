# Are VLMs Seeing or Just Saying? (arXiv:2605.15864) 분석 노트

Shi, Yang 외(ICML 2026 구두)를 검증 모드로 분석한 노트입니다. 공식 코드(`visualswap/visualswap`, 커밋 `b84c052`)는 Base와 Probe 두 설정만 담고 문항별 출력 파일이 없어, 논문 표에 인쇄된 값을 다시 계산하고 코드를 정적으로 읽어 대조했습니다. 표본 오차는 닫힌 식(Wilson, 두 비율 z)입니다. **모델 추론, 학습, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 선 차트인 논문 그림 2, 3, 4를 출처와 함께 넣었고 이미지 예시·프롬프트·모델 출력이 든 그림은 넣지 않았습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2605.15864).

## 검증 결과 (요약)

- 15개 모델 모두 이미지 교체 뒤 정확도가 17.9-60.3%p 떨어집니다(800문항, Wilson ±3.4%p). 표 2, 3, 4, 5, 11, 12, 13, 16의 평균과 합계는 모두 일치합니다.
- "Thinking이 약 3배 취약"은 Qwen3-VL 32B, 30B-A3B, 235B(2.6-2.7배)에서만 맞고, probe 정확도로는 Kimi-VL이 반대(+6.0%p)이며 Qwen2.5-VL 기반 3개는 구별되지 않습니다. 추론 사슬 길이가 교란일 수 있습니다(길이를 맞춘 보간에서 Instruct와 같음, 가설).
- Thinking의 probe 정확도는 규모와 무관(8B 36.6, 235B 34.1)하고 Instruct는 규모로 오릅니다(+14.7%p). "큰 모델이 더 나쁨"은 Δ의 인공물입니다.
- 표 3·11의 열 라벨이 본문·코드와 뒤바뀌어 있고, 표 6의 σ는 3.1-4.9인데 본문은 "σ ≤ 1.1"이며, 표 10의 ERNIE "Instruct" 링크가 사전학습 Base 모델입니다.
- probe에서도 시각 주의는 개입 뒤 1.5-2.2배 오릅니다(Multi-turn 1.95-4.98배). 주의 2배 증폭은 대조군이 없고 격차의 35-46%만 메웁니다.
- "성찰 문장이 시각 재확인을 일으키지 않는다"는 인과 해석에는 성찰 문장 없는 이어 쓰기, I_a 그대로 둔 probe, 같은 길이의 R_a 대조가 빠져 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 표본 오차, 길이 맞춤 점검 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D9, 주장 검증 C1-C16 |
| `analysis/vlm_seeing_saying_checks.py`, `vlm_seeing_saying_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 2, 3, 4와 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/vlm_seeing_saying_checks.py && python3 analysis/plot_figs.py
```

재계산은 CPU에서 1초 안팎이고 메모리는 약 13 MB입니다(표준 라이브러리만, 그래프는 matplotlib 필요).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 코드 저장소와 HuggingFace 데이터는 라이선스가 표기되어 있지 않아 이 노트에 넣지 않았고, 인용한 수치는 논문의 값입니다. 길이 맞춤 점검에서 쓴 R_a 토큰 수는 논문 그림 2, 3의 사례 한 건에서 눈으로 읽은 값입니다(읽기 오차 약 ±150토큰).
