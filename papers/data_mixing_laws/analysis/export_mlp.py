"""repo/data/5Mix/mix5mlp.pt 의 가중치(암시적 도메인 MLP, K=1,3,5,10,30)를 JSON으로 옮긴다.
torch가 필요하다. weights_only=True로만 읽는다(임의 코드 실행 방지).

실행(저장소 루트에서 아닌, 논문 폴더 안에서): OMP_NUM_THREADS=1 <torch가 있는 python> analysis/export_mlp.py
결과: data/mix5mlp.json (gitignore, repo/에 라이선스 파일이 없어 게시하지 않음)
"""
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
sd = torch.load(HERE / "repo" / "data" / "5Mix" / "mix5mlp.pt", map_location="cpu", weights_only=True)
out = {}
for k, v in sd.items():
    out[str(k)] = {n: t.detach().numpy().tolist() for n, t in v.items()}
(HERE / "data").mkdir(exist_ok=True)
(HERE / "data" / "mix5mlp.json").write_text(json.dumps(out))
print({k: {n: list(__import__("numpy").array(t).shape) for n, t in v.items()} for k, v in out.items()})
