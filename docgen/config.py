import logging
import os
import sys
from datetime import datetime

import openai
from fastapi import FastAPI

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    stream=sys.stdout,
    level=log_level,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("docgen")
logger.setLevel(log_level)

app = FastAPI(
    title="Code Documentation Generator",
    description="Generate markdown documentation from GitHub repositories using LLM",
)


llm_base_url = os.getenv("LLM_BASE_URL", "https://vllm-api.scch.at/v1")
llm_model = os.getenv("LLM_MODEL", "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4")
llm_api_key = os.getenv("LLM_API_KEY", "EMPTY")

_llm_context_size_env = os.getenv("LLM_CONTEXT_SIZE")
llm_context_size_override = None
if _llm_context_size_env:
    try:
        llm_context_size_override = int(_llm_context_size_env)
    except ValueError:
        logger.warning("LLM_CONTEXT_SIZE=%r is not a valid integer; ignoring it", _llm_context_size_env)

_DEFAULT_LLM_MAX_CONCURRENT_REQUESTS = 4
_llm_max_concurrent_requests_env = os.getenv("LLM_MAX_CONCURRENT_REQUESTS")
llm_max_concurrent_requests = _DEFAULT_LLM_MAX_CONCURRENT_REQUESTS
if _llm_max_concurrent_requests_env:
    try:
        llm_max_concurrent_requests = max(int(_llm_max_concurrent_requests_env), 1)
    except ValueError:
        logger.warning(
            "LLM_MAX_CONCURRENT_REQUESTS=%r is not a valid integer; using default of %d",
            _llm_max_concurrent_requests_env, _DEFAULT_LLM_MAX_CONCURRENT_REQUESTS,
        )

kb_root = os.getenv("KNOWLEDGE_BASE_ROOT", "/kb")
doc_tree_state_dir = os.getenv("DOC_TREE_STATE_DIR", os.path.join(os.getcwd(), ".docgen_state"))
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
resources_dir = os.getenv("RESOURCES_DIR", os.path.join(_repo_root, "resources"))

# 'resources/prompts/' holds one subfolder per 'doctype' (e.g. 'general/', the built-in set, or a
# customer-specific 'company/' a deployment adds alongside it) rather than the prompt files directly, so a
# deployment can ship one or more alternate prompt sets without touching the built-in one. Which doctype is
# used is a per-request choice (see 'model.GenerateDocsRequest.doctype') resolved at prompt-load time in
# 'docgen/prompt_loader.py'; 'DEFAULT_DOCTYPE' is only the fallback used when a request doesn't specify one.
# 'PROMPTS_DIR' overrides the *root* directory doctypes are resolved under (default
# 'resources/prompts/'), for pointing at a doctypes root outside 'resources/' entirely.
DEFAULT_DOCTYPE = os.getenv("DEFAULT_DOCTYPE", "general")
prompts_root_dir = os.getenv("PROMPTS_DIR", os.path.join(resources_dir, "prompts"))
openai_api_key = os.getenv("OPENAI_API_KEY", "")
openai_model = os.getenv("OPENAI_MODEL", "gpt-4o")

logger.info("Application initialized with log level %s", log_level)
logger.info("Configured LLM base URL: %s", llm_base_url)
logger.info("Configured LLM API key: %s", "set" if llm_api_key and llm_api_key != "EMPTY" else "EMPTY (no auth)")
logger.info("Configured LLM context size override: %s", llm_context_size_override or "none (auto-detected/defaulted at runtime)")
logger.info("Configured max concurrent LLM requests: %d", llm_max_concurrent_requests)
logger.info("Configured knowledge base root: %s", kb_root)
logger.info("Configured OpenAI model: %s", openai_model)
logger.info("Configured prompts root dir: %s (default doctype: %s)", prompts_root_dir, DEFAULT_DOCTYPE)
_default_doctype_dir = os.path.join(prompts_root_dir, DEFAULT_DOCTYPE)
if not os.path.isdir(_default_doctype_dir):
    logger.warning(
        "Default doctype directory %r does not exist (DEFAULT_DOCTYPE=%r) — prompt loading will fail for "
        "any request that doesn't specify a valid 'doctype' of its own",
        _default_doctype_dir, DEFAULT_DOCTYPE,
    )

openai.api_key = llm_api_key
openai.api_base = llm_base_url
os.makedirs(kb_root, exist_ok=True)


__all__ = [
    "app",
    "logger",
    "llm_base_url",
    "llm_model",
    "llm_api_key",
    "llm_context_size_override",
    "llm_max_concurrent_requests",
    "kb_root",
    "doc_tree_state_dir",
    "resources_dir",
    "DEFAULT_DOCTYPE",
    "prompts_root_dir",
    "openai_api_key",
    "openai_model",
    "datetime",
]
