"""ingest.py — 文档 → 分块 → 向量化 → 入库 qdrant

纯标准库（urllib + json），零第三方依赖。文档只支持 UTF-8 文本（.txt/.md/.csv），
PDF/Word 需先转文本（可用 pandoc 或后续扩展）。

用法:
    python ingest.py your_doc.txt          # 单文件入库
    python ingest.py ./docs/               # 目录下所有 txt/md/csv 入库
"""
import json
import os
import sys
import io
import uuid
from typing import Any
from urllib.request import Request, urlopen

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

CONFIG = json.load(open(os.path.join(os.path.dirname(__file__), "config.json"), encoding="utf-8"))
SUPPORTED = {".txt", ".md", ".csv", ".json"}


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = Request(url, data=json.dumps(payload).encode("utf-8"),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _embed(text: str) -> list[float]:
    """调用本机 Ollama bge-m3 得到向量。"""
    res = _post(f"{CONFIG['ollama']['base_url']}/api/embeddings",
                {"model": CONFIG["ollama"]["embed_model"], "prompt": text})
    return res["embedding"]


def _chunks(text: str) -> list[str]:
    """按固定大小 + 重叠切块，保留段落边界。"""
    size, overlap = CONFIG["chunk_size"], CONFIG["chunk_overlap"]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) > size and buf:
            chunks.append(buf)
            buf = p
        else:
            buf = (buf + "\n\n" + p).strip()
        while len(buf) > size:  # 超长段落继续切
            chunks.append(buf[:size])
            buf = buf[size - overlap:]
    if buf:
        chunks.append(buf)
    return [c for c in chunks if c]


def _ensure_collection(embed_dim: int) -> None:
    """qdrant 创建集合用 PUT /collections/{name}。已存在则跳过。"""
    url = f"{CONFIG['qdrant']['url']}/collections/{CONFIG['qdrant']['collection']}"
    try:
        urlopen(Request(url), timeout=10)
        return  # 已存在
    except Exception:
        pass
    payload = {"vectors": {"size": embed_dim, "distance": "Cosine"}}
    req = Request(url, data=json.dumps(payload).encode("utf-8"),
                  headers={"Content-Type": "application/json"}, method="PUT")
    urlopen(req, timeout=30)


def _upsert(points: list[dict[str, Any]]) -> None:
    """qdrant 覆盖写点用 PUT /points。"""
    url = f"{CONFIG['qdrant']['url']}/collections/{CONFIG['qdrant']['collection']}/points?wait=true"
    req = Request(url, data=json.dumps({"points": points}).encode("utf-8"),
                  headers={"Content-Type": "application/json"}, method="PUT")
    urlopen(req, timeout=60)


def ingest_file(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    chunks = _chunks(text)
    src = os.path.basename(path)
    points = []
    for i, chunk in enumerate(chunks):
        vec = _embed(chunk)
        if i == 0:
            _ensure_collection(len(vec))
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{src}:{i}"))  # qdrant 要求合法 UUID
        points.append({
            "id": pid,
            "vector": vec,
            "payload": {"src": src, "chunk_idx": i, "text": chunk},
        })
        if len(points) >= 20:  # 批量写，避免请求过大
            _upsert(points)
            points = []
    if points:
        _upsert(points)
    print(f"  [ingest] {src}: {len(chunks)} chunks → qdrant")
    return len(chunks)


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    if os.path.isdir(target):
        files = [os.path.join(target, f) for f in os.listdir(target)
                 if os.path.splitext(f)[1].lower() in SUPPORTED]
    elif os.path.isfile(target):
        files = [target]
    else:
        print(f"路径不存在: {target}")
        return 1

    total = 0
    for f in files:
        total += ingest_file(f)
    print(f"完成: {len(files)} 个文件, {total} 个 chunk 入库")
    return 0


if __name__ == "__main__":
    sys.exit(main())
