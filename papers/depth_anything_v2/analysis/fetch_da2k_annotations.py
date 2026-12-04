"""DA-2K.zip(약 681 MB)에서 annotations.json만 HTTP Range로 읽어 data/da2k_annotations.json에 저장한다(약 0.2 MB 전송).
이미지는 받지 않는다. 실행: python3 -I analysis/fetch_da2k_annotations.py"""
import io, os, zipfile, urllib.request
URL = "https://huggingface.co/datasets/depth-anything/DA-2K/resolve/main/DA-2K.zip"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "da2k_annotations.json")

class RangeFile(io.RawIOBase):
    def __init__(self):
        r = urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"))
        self.url, self.n, self.p, self.got = r.geturl(), int(r.headers["Content-Length"]), 0, 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else self.n + o
        return self.p
    def read(self, k=-1):
        k = self.n - self.p if k < 0 else min(k, self.n - self.p)
        if k <= 0: return b""
        rq = urllib.request.Request(self.url, headers={"Range": f"bytes={self.p}-{self.p + k - 1}"})
        b = urllib.request.urlopen(rq).read(); self.p += len(b); self.got += len(b); return b
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

f = RangeFile()
z = zipfile.ZipFile(io.BufferedReader(f, 1 << 16))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "wb").write(z.read("DA-2K/annotations.json"))
print("saved", OUT, "bytes fetched", f.got)
