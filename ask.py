"""ask.py — CLI 问答入口（零依赖可跑）。

用法:
    python ask.py "你的问题"          # 检索 + 生成回答
    python ask.py "问题" --no-gen     # 只检索，不调模型（调试用）
"""
import json
import sys
import io

import generate
import retrieve

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python ask.py \"问题\" [--no-gen]")
        return 1
    query = sys.argv[1]
    no_gen = "--no-gen" in sys.argv

    print(f"[检索] {query}")
    hits = retrieve.retrieve(query)
    if not hits:
        print("没有检索到相关片段")
        return 0
    for h in hits:
        print(f"  · [{h['score']}] ({h['src']}) {h['text'][:60]}...")

    if no_gen:
        return 0

    print("\n[生成] qwen3:8b ...")
    answer = generate.generate(query, hits)
    print("\n" + answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
