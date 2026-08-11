"""generate.py — 基于检索片段用 qwen3:8b 生成回答（带来源引用）。"""
import json
import os
from typing import Any
from urllib.request import Request, urlopen

CONFIG = json.load(open(os.path.join(os.path.dirname(__file__), "config.json"), encoding="utf-8"))

SYSTEM_PROMPT = (
    "你是企业私有知识库问答助手。只依据提供的参考资料回答，不要编造。"
    "回答要准确、简洁；如果资料里没有答案，明确说'资料中没有找到'。"
    "回答末尾用 [来源: 文件名] 标注依据的片段。"
)


def _format_context(hits: list[dict[str, Any]]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(f"[片段{i} 来源:{h['src']}] {h['text']}")
    return "\n\n".join(parts)


def generate(query: str, hits: list[dict[str, Any]], model: str | None = None) -> str:
    m = model or CONFIG["ollama"]["chat_model"]
    context = _format_context(hits)
    user = f"参考资料：\n{context}\n\n问题：{query}"
    payload = {
        "model": m,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user}],
        "stream": False,
    }
    req = Request(f"{CONFIG['ollama']['base_url']}/api/chat",
                  data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]
