# Segment Anything (arXiv:2304.02643) 분석 노트

Kirillov et al.(ICCV 2023, Best Paper Honorable Mention)의 Segment Anything을 구현 모드로 분석한 노트입니다. 프롬프트 인코더(무작위 푸리에 위치 부호화), 양방향 어텐션 마스크 디코더, 모호성 인식 최솟값 손실, 좌표 변환과 마스크 후처리, 영상 임베딩 재사용 예측기, 창·전역 어텐션 ViT 인코더를 무작위 초기화한 작은 PyTorch 모듈로 짜서(CPU, 학습 없음, pytest 24개) 성질을 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드(`facebookresearch/segment-anything`, Apache-2.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 점 1개 프롬프트의 디코더는 1.811 GMACs로 ViT-H 인코더 2,980.5 GMACs의 0.061%입니다(닫힌 식이 FlopCounter와 정확히 일치). 논문의 "1% 미만"은 맞지만 프롬프트 하나당 비용이고, 영상 임베딩 하나에 프롬프트가 1,646개를 넘으면 디코더 총합이 인코더 1회를 넘습니다. SA-1B 자동 단계(영상당 점 3,072개, 인코더 21회)에서는 8.9%입니다.
- 영상 임베딩을 한 번 계산하고 프롬프트마다 디코더만 돌린 결과는 매번 인코더까지 다시 돌린 결과와 비트 단위로 같습니다(인코더 호출 1회 대 5회). 배치 디코딩도 순차 디코딩과 같습니다.
- 최솟값 손실은 마스크 3개 중 하나에만 마스크 기울기를 보내고 IoU 머리는 모두에서 학습합니다. 닫힌 식 반례에서 단일 출력 손실 2.896 대 마스크 2개 최솟값 4.9e-6입니다.
- 출력 토큰은 IoU 1 + 마스크 4(다중 3 + 단일 1)이고, 점 n개는 프롬프트 토큰 n+1개(빈 점)입니다. 공식 좌표 변환은 엄밀한 화소 중심 대응과 0.5(1 - s) 화소 어긋납니다.
- 논문 그림 13의 ViT-H 636M은 신경 목을 뺀 백본(636.1M)과 일치하고 ViT-B 91M은 재현하지 못했습니다. 그림 6 범례로 "36배"는 38.0배, "400배"는 418배입니다. 학습 코드는 공식 저장소에 없습니다.
- 이후 문헌(초록 수준): 인코더 경량화 계열은 디코더를 유지해 비용 분해가 뒤집히고(MobileSAM 인코더 8 ms, 디코더 4 ms), 의료·은폐 장면과 고품질 경계에서는 한계가 보고됐습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식·비용 검산, 이후 문헌 C1-C10과 공식 코드 정적 대조 D1-D8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 24개 |
| `analysis/scale_arith.py`, `scale_arith_results.json` | 인코더·디코더 MAC·파라미터 닫힌 식, SA-1B 규모, Wilson 구간 |
| `analysis/r1_encoder_configs.py`, `r2_checkpoint_sizes.py`, `r3_open_images.py`와 결과 json | SAM 2·MobileSAM·EfficientSAM·EdgeSAM 인코더 MAC(공식 소스, meta 장치), 체크포인트 크기 대조, Open Images 정확한 수 재계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install torch matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 scale_arith.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2304.02643v1, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 Apache-2.0이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다. SA-1B 데이터셋은 별도 연구용 라이선스입니다.
