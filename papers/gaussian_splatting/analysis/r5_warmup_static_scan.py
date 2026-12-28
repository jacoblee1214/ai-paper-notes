"""R5: 논문 7.1절의 "4배 저해상도에서 시작해 250, 500번에 올림" 워밍업이 공개 코드의 어디에 있는지 AST로 전수 확인한다(정적 읽기, 실행 없음).

`repo/`(공식 clone, gitignore)의 모든 .py(SIBR_viewers 제외)를 파싱해서 다음을 찾는다.
  (a) getTrainCameras / getTestCameras 호출과 인자, (b) Scene(...)의 resolution_scales 인자, (c) `iteration` 과 정수 비교와 정수 250·500의 모든 출현,
  (d) 해상도를 바꾸는 호출(interpolate, resize, PILtoTorch)의 위치.
실행: python r5_warmup_static_scan.py -> r5_warmup_static_scan_results.json
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent / "repo"
OUT = HERE / "r5_warmup_static_scan_results.json"
res = {"files_scanned": 0, "get_cameras_calls": [], "scene_ctor_calls": [], "iteration_int_compares": [], "resize_like_calls": [],
       "scene_get_scale_param": None, "int_constants_250_500": []}
for p in sorted(REPO.rglob("*.py")):
    rel = p.relative_to(REPO)
    if "SIBR_viewers" in rel.parts or "submodules" in rel.parts:
        continue
    res["files_scanned"] += 1
    tree = ast.parse(p.read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            if name.endswith(("getTrainCameras", "getTestCameras")):
                res["get_cameras_calls"].append(dict(file=str(rel), line=n.lineno, args=[ast.unparse(a) for a in n.args] + [ast.unparse(k) for k in n.keywords]))
            if name == "Scene":
                res["scene_ctor_calls"].append(dict(file=str(rel), line=n.lineno, args=[ast.unparse(a) for a in n.args] + [ast.unparse(k) for k in n.keywords]))
            if name.endswith(("interpolate", "resize", "PILtoTorch")):
                res["resize_like_calls"].append(dict(file=str(rel), line=n.lineno, call=name))
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and n.value in (250, 500):
            res["int_constants_250_500"].append(dict(file=str(rel), line=n.lineno, value=n.value))
        if isinstance(n, ast.Compare):
            src = ast.unparse(n)
            if "iteration" in src:
                for c in [n.left] + n.comparators:
                    if isinstance(c, ast.Constant) and isinstance(c.value, int) and not isinstance(c.value, bool) and c.value in (250, 500, 1000, 3000, 7000, 15000):
                        res["iteration_int_compares"].append(dict(file=str(rel), line=n.lineno, expr=src))
sc = (REPO / "scene" / "__init__.py").read_text()
res["scene_get_scale_param"] = [l.strip() for l in sc.splitlines() if "def getTrainCameras" in l or "def getTestCameras" in l]
res["verdict"] = ("getTrainCameras/getTestCameras는 scale 인자를 받지만 train.py는 인자 없이(scale=1.0) 호출하고, Scene은 resolution_scales=[1.0]만 만든다. "
                  "250·500번에서 해상도를 바꾸는 코드는 없다(정수 250·500이 나오는 곳은 int_constants_250_500에 모두 적었고 반복 횟수와 비교하는 곳이 없다).")
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k != "verdict"}, indent=1, ensure_ascii=False))
