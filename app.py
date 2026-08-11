"""app.py — FastAPI 接口（可选，需 pip install fastapi uvicorn）。

端点:
    POST /query    {"question": "..."} → {"answer", "sources"}
    POST /ingest   {"path": "/abs/doc.txt"} → {"chunks"}
"""
import json
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

import generate
import ingest
import retrieve

app = FastAPI(title="RAG-KB", description="本地私有知识库问答")


class QueryBody(BaseModel):
    question: str


class IngestBody(BaseModel):
    path: str


@app.post("/query")
def query(body: QueryBody) -> dict:
    hits = retrieve.retrieve(body.question)
    answer = generate.generate(body.question, hits) if hits else "知识库中没有相关片段。"
    return {
        "answer": answer,
        "sources": [{"src": h["src"], "score": h["score"]} for h in hits],
    }


@app.post("/ingest")
def ingest_doc(body: IngestBody) -> dict:
    p = Path(body.path)
    if not p.is_file():
        return {"error": f"文件不存在: {body.path}"}
    n = ingest.ingest_file(str(p))
    return {"file": p.name, "chunks": n}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
