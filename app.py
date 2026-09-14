import socket

from model import GenerateDocsRequest, GenerateMultiRepoDocsRequest
from docgen.config import app, llm_base_url, logger
from docgen.doc_kb import generate_doc_kb as generate_doc_kb_impl
from docgen.doc_multirepo import generate_multirepo_docs as generate_multirepo_docs_impl
from docgen.doc_tree import (
    build_directory_batches,
    build_directory_tree,
    generate_doc_hierachical_processing as generate_doc_hierachical_processing_impl,
)

@app.post("/generate-docs")
async def generate_docs(request: GenerateDocsRequest):
    if request.use_openkb:
        return await generate_doc_kb_impl(request)
    return await generate_doc_hierachical_processing_impl(request)

@app.post("/generate-multirepo-docs")
async def generate_multirepo_docs(request: GenerateMultiRepoDocsRequest):
    return await generate_multirepo_docs_impl(request)

@app.get("/health")
async def health_check():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        result = sock.connect_ex(("vllm-api.scch.at", 443))
        sock.close()

        connectivity_status = "OK" if result == 0 else f"FAILED (connect result: {result})"

        return {
            "status": "healthy",
            "llm_connectivity": connectivity_status,
            "llm_base_url": llm_base_url,
            "timestamp": "now",
        }
    except Exception as exc:
        return {
            "status": "unhealthy",
            "error": str(exc),
            "llm_base_url": llm_base_url,
            "timestamp": "now",
        }

@app.get("/")
async def root():
    logger.info("Root endpoint accessed")
    return {
        "message": "Code Documentation Generator API",
        "endpoints": ["/generate-docs", "/generate-multirepo-docs", "/health"],
    }


__all__ = [
    "GenerateDocsRequest",
    "GenerateMultiRepoDocsRequest",
    "app",
    "logger",
    "build_directory_batches",
    "build_directory_tree",
    "generate_docs",
    "generate_multirepo_docs",
    "health_check",
    "root",
]
