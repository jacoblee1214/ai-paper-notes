# VideoMAE (arXiv:2203.12602) 분석 노트

Tong et al.(NeurIPS 2022)의 VideoMAE를 구현 모드로 분석한 노트입니다. 튜브 마스킹, 보이는 토큰만 처리하는 인코더, 마스크 토큰을 받는 디코더, 가린 큐브에서만 계산하는 정규화 픽셀 손실을 무작위 초기화한 작은 PyTorch 모듈로 짜서(CPU, 학습 없음, pytest 34개) 성질을 확인했습니다. 논문 PDF는 넣지 않았고, 논문 그림은 CC BY 4.0이라 차트인 그림 3과 4만 출처를 밝히고 넣었습니다. 공식 코드(`MCG-NJU/VideoMAE`, 라이선스 파일은 CC BY-NC 4.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 논문 표 5-7의 "GFLOPs" 열은 FLOPs가 아니라 곱셈-덧셈(MAC) 수입니다. 일곱 행이 닫힌 식(블록 12nd² + 2n²d, 큐브 임베딩)과 0.2% 안에서 맞습니다.
- 90% 마스킹에서 인코더 MAC은 12.7배 줄지만(어텐션 n² 항 덕에 토큰 비 9.8보다 큼) 디코더가 사전학습 순전파의 53%를 차지해 합계 절감은 5.65배(95%에서 7.07배, 디코더 66%)에서 포화합니다.
- 무작위 마스킹에서 가린 큐브의 같은 위치 다른 시간 칸에 보이는 짝이 있을 확률은 90%에서 0.52, 95%에서 0.30이고 튜브는 0입니다(작은 격자의 전수 열거와 분수로 일치). 논문 표 1b에는 누출을 맞춘 대조가 없어 방식과 비율의 효과가 분리되지 않습니다.
- 가린 큐브의 픽셀을 바꿔도 인코더 출력은 정확히 같고, 손실은 가린 큐브에서만 계산됩니다. 논문 식(독립 Bernoulli)은 가린 수가 영상마다 달라 배치 처리가 안 되어 공식 코드는 칸마다 정확한 개수를 씁니다.
- 자료 효율 서술의 "작을수록 격차가 커진다"는 처음부터 대비로만 단조이고, UCF101·HMDB51 값은 본문 헤드라인과 다른 75%·3200-4800에폭 레시피입니다.
- 이후 문헌: ST-MAE는 시공간 무관 무작위 마스킹이 최선이라고 보고, VideoMAE V2는 디코더도 마스킹, V-JEPA는 특징 예측(모두 arXiv 초록만 읽음).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·표 재계산, 이후 문헌 C1-C8과 공식 코드 정적 대조 D1-D10, 논문 표의 소견 E1-E8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 34개 |
| `analysis/arith_checks.py`, `arith_results.json` | 표 5-7 GFLOPs·파라미터, 사전학습 비용 분해, 누출 닫힌 식, 표 정합 |
| `analysis/r1_copy_baseline.py`, `r6_scripts_static.py`와 결과 json | 합성 영상의 같은 위치 복사 기준선(닫힌 식·전수 열거), 공식 scripts 전수 파싱과 표 9·10 대조(r6은 공식 clone이 있어야 다시 돌릴 수 있음) |
| `analysis/saved_tensor_measure.py`, `saved_tensor_measure_results.json` | 보관 텐서 원소 수 적합과 표 1a 메모리 대조 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장과 논문 그림 3, 4 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q
python3 arith_checks.py
python3 saved_tensor_measure.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2203.12602v3, CC BY 4.0. `figures/paper_fig3.png`와 `paper_fig4.png`는 논문 그림 3과 4의 차트를 잘라낸 것입니다(출처: Tong et al., VideoMAE, CC BY 4.0). 나머지 그래프는 우리가 그렸습니다.
- 공식 코드는 `LICENSE` 파일이 CC BY-NC 4.0(비상업)이며 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다.
