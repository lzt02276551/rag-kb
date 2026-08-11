# RAG-KB — 本地私有知识库问答系统

企业私有部署的 RAG（检索增强生成）知识库：把文档变成可问的问答系统，**数据不出本机**。
纯 Python 标准库实现核心链路，本机 Ollama（qwen3:8b 生成 + bge-m3 嵌入）+ Qdrant（向量库）。

## 架构

```
文档(.txt/.md/.csv) → ingest.py 分块 → bge-m3 嵌入 → qdrant 入库
                                                        ↓
问题 → retrieve.py 语义检索(top_k) → generate.py qwen3 生成回答(带来源引用)
```

## 快速开始

```bash
# 1. 入库（单文件或目录）
python ingest.py your_doc.txt
python ingest.py ./docs/

# 2. 问答（CLI）
python ask.py "你的问题"
python ask.py "你的问题" --no-gen   # 只看检索结果，不调模型
```

## API 模式（可选，需安装依赖）

```bash
pip install fastapi uvicorn
python app.py                      # 启动 http://127.0.0.1:8000
```

- `POST /query` `{"question": "..."}` → `{"answer": "...", "sources": [...]}`
- `POST /ingest` `{"path": "/path/to/doc.txt"}` → `{"chunks": N}`

## 配置（config.json）

| 字段                   | 说明                      |
| ---------------------- | ------------------------- |
| `ollama.base_url`      | 本机 Ollama 地址          |
| `ollama.embed_model`   | 嵌入模型（默认 bge-m3）   |
| `ollama.chat_model`    | 生成模型（默认 qwen3:8b） |
| `qdrant.collection`    | 向量集合名                |
| `chunk_size / overlap` | 分块参数                  |
| `top_k`                | 检索片段数                |

## 为什么适合私有部署

- 全链路本机运行，文档数据不经过任何第三方
- 纯标准库，零第三方依赖（核心链路）
- 换任何 Ollama 模型即可升级生成质量
