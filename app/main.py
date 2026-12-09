import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import hyde, llm
from .store import store

app = FastAPI(title="HyDE RAG")
STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_BYTES = 10 * 1024 * 1024
ALLOWED = (".txt", ".md", ".pdf")


class Query(BaseModel):
    question: str


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return {"ok": True, "api_key_set": llm.has_key(), "model": llm.model_name(),
            "files": store.files, "chunks": len(store.chunks)}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    res = {}
    for f in files:
        name = os.path.basename(f.filename or "file")
        if not name.lower().endswith(ALLOWED):
            raise HTTPException(400, f"{name}: only {', '.join(ALLOWED)} allowed")
        data = await f.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{name}: exceeds 10MB")
        try:
            res[name] = store.add(name, data)
        except Exception as e:
            raise HTTPException(400, f"{name}: could not parse ({e})")
    return {"added": res, "files": store.files, "chunks": len(store.chunks)}


@app.post("/api/query")
def query(q: Query):
    if not q.question.strip():
        raise HTTPException(400, "Empty question")
    try:
        return hyde.run(store, q.question.strip())
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, str(e))


@app.delete("/api/documents")
def clear():
    store.clear()
    return {"ok": True}
