"""retrieve.py — 语义检索：query → bge-m3 嵌入 → qdrant 检索 top_k"""
import json
import os
from typing import Any
from urllib.request import Request, urlopen

CONFIG = json.load(open(os.path.join(os.path.dirname(__file__), "config.json"), encoding="utf-8"))


def embed_text(text: str) -> list[float]:
    req = Request(f"{CONFIG['ollama']['base_url']}/api/embeddings",
                  data=json.dumps({"model": CONFIG["ollama"]["embed_model"], "prompt": text}).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["embedding"]


def retrieve(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """返回按相关度排序的片段列表（含 score 与 payload）。"""
    k = top_k or CONFIG["top_k"]
    vec = embed_text(query)
    url = f"{CONFIG['qdrant']['url']}/collections/{CONFIG['qdrant']['collection']}/points/search"
    payload = {"vector": vec, "limit": k, "with_payload": True}
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=30) as resp:
        hits = json.loads(resp.read().decode("utf-8"))["result"]
    return [{"score": round(h["score"], 3), "text": h["payload"].get("text", ""),
             "src": h["payload"].get("src", "")} for h in hits]
