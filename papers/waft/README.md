# WAFT (arXiv:2506.21526) 분석 노트

Wang, Deng의 *WAFT: Warping-Alone Field Transforms for Optical Flow*(ICLR 2026 구두)를 구현 모드로 분석한 노트입니다. 광학 흐름에서 상관 볼륨을 고해상도 특징 워핑으로 바꾼 설계를, 고정 시드 무작위 특징으로 워핑 연산과 상관 룩업의 성질을 확인하고(PyTorch CPU, pytest 35개) 논문 표를 다시 계산했습니다. 학습, 모델 추론, 체크포인트·데이터셋 사용은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2506.21526, 공식 코드는 github.com/princeton-vl/WAFT, BSD-3-Clause).

## 결과 요약

- 워핑은 부분 상관 볼륨의 중심 한 칸입니다. RAFT식 "볼륨에서 보간"과 "특징에서 보간 후 내적"이 1e-4 안에서 같고, 워핑은 항등 흐름에서 원본을 복원하며 zeros 패딩에서 경계 밖은 정확히 0입니다. 논문의 부분 볼륨 채널 수 r²는 (2r+1)²의 오기입니다.
- 학습 없는 선형 워핑 읽기는 변위가 특징 상관 길이를 넘으면 실패하고, 반지름 r의 상관 argmax는 r 안에서 정확합니다. 544×960 입력에서 갱신 ViT가 2,040 토큰 전역 어텐션을 돌리므로 비용이 워핑에서 갱신 모듈로 옮겨 갑니다.
- 서술 속 "N% 이상 감소" 다섯 개는 지표마다 다른 변형의 최고 값이고 단일 변형은 다섯 개를 모두 만족하지 못합니다. 표 2 부분집합에서 KITTI 전체는 2위, Sintel final은 3위입니다.
- Ambush 1을 빼면 표 6의 1위는 DDVM(1.360)이고 WAFT-Twins-a2는 1.639입니다. 표 6의 SAMFlow Avg 칸은 두 값의 순서가 뒤바뀌어 있고, §5.5 상관 변형 대 워핑 메모리 차이(11.7 GiB)는 표 1의 SEA-RAFT 차이와 정확히 같아 인용하기 어렵습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌, 검산·표 재계산, 주장 C1–C12와 불일치 D1–D7 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 35개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 표 재계산과 산술, 포착 범위 토이와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2506.21526v3, arXiv 비독점 배포 라이선스(CC가 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 BSD-3-Clause이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명과 정적 읽기로 직접 짰습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
