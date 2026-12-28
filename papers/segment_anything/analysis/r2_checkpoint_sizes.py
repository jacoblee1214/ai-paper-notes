"""R2: 논문 그림 13의 ViT-B/L/H 파라미터(91M, 308M, 636M)를 공식 체크포인트 크기(HEAD 요청, 다운로드 없음)와 우리 산술에 맞춘다.

체크포인트는 float32 state_dict이므로 파일 크기 / 4 = 파라미터 수 + 피클·키 이름 덧붙임(수십 KB 수준)이다.
우리 파라미터 수는 scale_arith_results.json(닫힌 식, 공식 build_sam.py 설정과 meta 장치 센 값이 정확히 일치: r1_encoder_configs_results.json의 sam_check).
실행: python r2_checkpoint_sizes.py -> r2_checkpoint_sizes_results.json (네트워크: HEAD 요청 3회)
"""
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
base = json.loads((HERE / "scale_arith_results.json").read_text())
URL = "https://dl.fbaipublicfiles.com/segment_anything/{}.pth"
CK = {"ViT-B": "sam_vit_b_01ec64", "ViT-L": "sam_vit_l_0b3195", "ViT-H": "sam_vit_h_4b8939"}
PAPER = {"ViT-B": 91e6, "ViT-L": 308e6, "ViT-H": 636e6}  # 그림 13 오른쪽
dec, pe = base["decoder_params"], base["prompt_encoder_params"]
res = {}
for n, name in CK.items():
    req = urllib.request.Request(URL.format(name), method="HEAD")
    size = int(urllib.request.urlopen(req, timeout=30).headers["Content-Length"])
    e = base["encoder_params_by_size"][n]
    total = e["total_with_neck"] + dec + pe
    res[n] = dict(checkpoint=name + ".pth", bytes=size, params_from_size=size / 4,
                  ours_encoder_with_neck=e["total_with_neck"], ours_encoder_without_neck=e["without_neck"], ours_total=total,
                  size_over_ours_total=size / 4 / total, size_minus_ours_total_bytes=size - 4 * total,
                  paper=PAPER[n], paper_minus_with_neck=PAPER[n] - e["total_with_neck"], paper_minus_without_neck=PAPER[n] - e["without_neck"])
(HERE / "r2_checkpoint_sizes_results.json").write_text(json.dumps(res, indent=1))
for n, r in res.items():
    print(n, f"파일/4 = {r['params_from_size']/1e6:.3f}M, 우리 전체 {r['ours_total']/1e6:.3f}M (차이 {r['size_minus_ours_total_bytes']/1e3:.1f} KB), "
          f"인코더 목 포함 {r['ours_encoder_with_neck']/1e6:.2f}M, 목 제외 {r['ours_encoder_without_neck']/1e6:.2f}M, 논문 {r['paper']/1e6:.0f}M")
