from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import httpx
import tempfile
import os
import hashlib
import json
from git import Repo
from git.exc import GitCommandError
import openai
import glob
from collections import defaultdict
import logging
import re
import sys
import time
from datetime import datetime
from openai.error import APIError, Timeout, APIConnectionError, ServiceUnavailableError
from urllib.parse import urlsplit, urlunsplit, quote
  

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    stream=sys.stdout,
    level=log_level,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("docgen")
logger.setLevel(log_level)
  

app = FastAPI(
    title="Code Documentation Generator",
    description="Generate markdown documentation from GitHub repositories using LLM"
)
logger.info("Application initialized with log level %s", log_level)
  

class GenerateDocsRequest(BaseModel):
    url: str
    # Optional credentials for private repositories (HTTPS only)
    token: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    # Optional raw mode: if true, returns all sources as one large markdown file without LLM processing
    raw: Optional[bool] = False


class MultiGenerateDocsRequest(BaseModel):
    # A project URL (e.g. https://github.com/my-org) or a repo URL
    project_url: str
    # Optional explicit list of repo clone URLs to override auto-discovery
    repo_urls: Optional[List[str]] = None
    token: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    raw: Optional[bool] = False
  

class SummarizeDocumentRequest(BaseModel):
    document: str
    # Optional word-limit parameters (defaults match current prompt)
    total_max_words: Optional[int] = 600
    overview_min_words: Optional[int] = 80
    overview_max_words: Optional[int] = 150
    tagline_max_words: Optional[int] = 25
    # If true, use the OpenKB knowledge base + OpenAI for summarization; if false, call the LLM directly
    use_openkb: Optional[bool] = True
  

# Initialize vLLM client for documentation generation
llm_base_url = os.getenv("LLM_BASE_URL", "https://vllm-api.scch.at/v1")
# llm_model = os.getenv("LLM_MODEL", "Qwen/Qwen3.6-27B-FP8")
llm_model = os.getenv("LLM_MODEL", "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4")
kb_root = os.getenv("KNOWLEDGE_BASE_ROOT", "/kb")
openai_api_key = os.getenv("OPENAI_API_KEY", "")
openai_model = os.getenv("OPENAI_MODEL", "gpt-4o")

CONFIG_FILE_SUFFIXES = (
    'package.json',
    'setup.py',
    'requirements.txt',
    'pom.xml',
    'dockerfile',
    'docker-compose.yml',
    '.gitignore',
)
  

logger.info("Configured LLM base URL: %s", llm_base_url)
logger.info("Configured knowledge base root: %s", kb_root)
logger.info("Configured OpenAI model: %s", openai_model)
  

# For vLLM (openai 0.28.0), we set the global variables
openai.api_key = "EMPTY"
openai.api_base = llm_base_url
os.makedirs(kb_root, exist_ok=True)
  

def get_document_hash(document: str) -> str:
    """Return a stable hash for the input document."""
    if not document or not isinstance(document, str):
        raise ValueError("Document must be a non-empty string")
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


def get_or_create_openkb_knowledge_base(document: str, kb_root_dir: str) -> str:
    """Get or create a persistent OpenKB knowledge base directory for the document."""
    document_hash = get_document_hash(document)
    kb_dir = os.path.join(kb_root_dir, document_hash)
    kb_path = os.path.join(kb_dir, "knowledge_base.md")

    if os.path.exists(kb_path):
        logger.info("Reusing existing knowledge base for document hash %s", document_hash)
        return kb_path

    os.makedirs(kb_dir, exist_ok=True)
    with open(kb_path, "w", encoding="utf-8") as kb_file:
        kb_file.write(document.strip() + "\n")

    logger.info("Created new knowledge base for document hash %s at %s", document_hash, kb_path)
    return kb_path


def build_authenticated_clone_url(repo_url: str, username: Optional[str] = None, password: Optional[str] = None, token: Optional[str] = None) -> str:
    """Return an https clone URL with credentials injected when provided.

    Supports GitHub and GitLab HTTPS URLs. Only injects credentials for
    URLs that start with http:// or https://. Credentials are URL-quoted.
    """
    if not repo_url or not isinstance(repo_url, str):
        raise ValueError("repo_url must be a non-empty string")

    parsed = urlsplit(repo_url)
    if parsed.scheme not in ("http", "https"):
        # SSH or other transport; return original URL and let SSH auth handle it
        return repo_url

    # If neither token nor username/password provided, return original
    if not token and not username and not password:
        return repo_url

    # Build userinfo
    if token:
        # Use token as username for maximum compatibility: https://{token}@host/...
        userinfo = quote(token, safe='')
        if password:
            userinfo += ":" + quote(password, safe='')
    else:
        user = quote(username or "", safe='')
        pwd = quote(password or "", safe='')
        userinfo = f"{user}:{pwd}" if user or pwd else ""

    netloc = parsed.netloc
    if userinfo:
        netloc = f"{userinfo}@{parsed.netloc}"

    new_url = urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return new_url


def call_openai_gpt(prompt: str) -> str:
    """
    Call OpenAI's GPT API for summarization using openai 0.28.0 client.
    """
    if not openai_api_key or openai_api_key == "EMPTY":
        raise ValueError("OPENAI_API_KEY environment variable must be set for summarization")
    
    try:
        # Temporarily switch to OpenAI's production API for this call
        original_key = openai.api_key
        original_base = openai.api_base
        
        openai.api_key = openai_api_key
        openai.api_base = "https://api.openai.com/v1"
        
        response = openai.ChatCompletion.create(
            model=openai_model,
            messages=[{"role": "user", "content": prompt}],
            timeout=None
        )
        
        # Restore vLLM configuration
        openai.api_key = original_key
        openai.api_base = original_base
        
        if response.choices and response.choices[0].message:
            return response.choices[0].message.content.strip()
        else:
            raise RuntimeError("OpenAI returned no valid response")
    except Exception as e:
        logger.error("OpenAI GPT request failed: %s", str(e))
        # Restore vLLM configuration on error
        openai.api_key = "EMPTY"
        openai.api_base = llm_base_url
        raise


def query_openkb(query: str, knowledge_base_path: str) -> str:
    """
    Execute the user query against the knowledge base using OpenAI GPT.
    """
    if not query or not isinstance(query, str):
        raise ValueError("Query must be a non-empty string")
    if not knowledge_base_path or not os.path.exists(knowledge_base_path):
        raise ValueError("Valid knowledge base path is required")

    with open(knowledge_base_path, "r", encoding="utf-8") as kb_file:
        knowledge_base = kb_file.read()

    prompt = f"""{query}

Knowledge base:
{knowledge_base}"""

    return call_openai_gpt(prompt)


def call_llm_with_retry(**kwargs):
    """
    Retry transient LLM failures without changing application functionality.
    """
    retries = 4
    delay = 5
  

    for attempt in range(retries):
        try:
            logger.debug("Calling LLM (attempt %d/%d)", attempt + 1, retries)
            return openai.ChatCompletion.create(**kwargs)
  

        except (APIError, Timeout, APIConnectionError, ServiceUnavailableError) as e:
            logger.warning(
                "Transient LLM error on attempt %d/%d: %s",
                attempt + 1,
                retries,
                str(e)
            )
  

            if attempt == retries - 1:
                logger.error("LLM request failed after %d attempts", retries)
                raise
  

            time.sleep(delay)
            delay *= 2
  
  

def is_binary_file(file_path):
    """Check if a file is binary by looking for null bytes in the first chunk"""
    try:
        with open(file_path, 'rb') as f:
            chunk = f.read(1024)
            return b'\x00' in chunk
    except (IOError, OSError):
        return True
  

def analyze_repository_structure(repo_path):
    """Collect all files from the repository, excluding .md files"""
    all_files = []
    for root, dirs, files in os.walk(repo_path):
        for file in files:
            file_path = os.path.join(root, file)
            if not file_path.lower().endswith('.md'):
                all_files.append(file_path)
    return all_files
  
  

def select_key_files(all_files, repo_path, max_chars=None):
    """Select all non-binary files for documentation input (no priority sorting)"""
    if all_files is None:
        logger.error("select_key_files called with None files")
        return []
  

    selected_files = []
    total_chars = 0
  

    for file_path in all_files:
        if is_binary_file(file_path):
            logger.debug("Skipping binary file: %s", os.path.relpath(file_path, repo_path))
            continue
  

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if content is None:
                    continue
                content_length = len(content)
  

                if max_chars is not None and total_chars + content_length > max_chars:
                    remaining_chars = max_chars - total_chars
                    if remaining_chars > 1000:
                        content = content[:remaining_chars]
                        selected_files.append((file_path, content))
                        total_chars += len(content)
                        logger.info("Selected file with truncated content: %s", os.path.relpath(file_path, repo_path))
                    logger.warning("Reached max_chars limit while selecting files")
                    return selected_files
  

                selected_files.append((file_path, content))
                total_chars += content_length
        except (UnicodeDecodeError, IOError) as e:
            logger.debug("Skipping unreadable file %s: %s", os.path.relpath(file_path, repo_path), e)
            continue
  

    logger.info("select_key_files returning %d files", len(selected_files))
    return selected_files if selected_files is not None else []
  
  

def generate_documentation_batch(code_content, batch_type="general"):
    """Generate documentation for a batch of code"""
    if batch_type == "overview":
        prompt = f"""Analyze this repository configuration and generate a brief summary including:
- Project dependencies and requirements
- Technology stack and build configuration
- Key configuration files and their purposes
  

Repository config:
{code_content[:8000]}"""
    elif batch_type == "readme":
        prompt = f"""Based on the configuration files, generate project documentation including:
- Project dependencies and setup requirements
- Build and deployment configuration
- Technology stack and tools used
  

Config files:
{code_content[:10000]}"""
    else:
        prompt = f"""Generate documentation for the following code files. Include:
- Overview of the code structure
- Key functions/classes and their purposes
- Important implementation details
  

Code:
{code_content[:12000]}"""
  

    try:
        if code_content is None:
            raise RuntimeError("code_content is None")
        if not isinstance(code_content, str):
            raise RuntimeError(f"code_content is not a string: {type(code_content)}")
  

        logger.debug("Sending OpenAI request for batch_type=%s content_len=%d", batch_type, len(code_content))
        chat_completion = call_llm_with_retry(
            model=llm_model,
            messages=[{"role": "user", "content": prompt}],
            timeout=None
        )
  

        logger.debug("OpenAI response type: %s", type(chat_completion))
        logger.debug("OpenAI response: %s", chat_completion)
  

        if not hasattr(chat_completion, 'choices') or not chat_completion.choices:
            logger.error("OpenAI response missing choices: %s", chat_completion)
            raise RuntimeError("LLM returned invalid response structure")
  

        choice = chat_completion.choices[0]
        logger.debug("Choice type: %s, choice: %s", type(choice), choice)
  

        if hasattr(choice, 'message') and choice.message:
            content = getattr(choice.message, 'content', None)
            logger.debug("Content from choice.message.content: %s", content)
        elif hasattr(choice, 'text'):
            content = choice.text
            logger.debug("Content from choice.text: %s", content)
        else:
            content = getattr(choice, 'content', None)
            logger.debug("Content from choice.content: %s", content)
  

        if content is None:
            logger.warning("OpenAI returned None content for batch_type=%s; response=%s", batch_type, chat_completion)
            raise RuntimeError("LLM returned None documentation content")
  

        if isinstance(content, str) and content.strip():
            logger.info("OpenAI returned documentation chunk with length %d for batch_type=%s", len(content), batch_type)
            return content
        elif isinstance(content, str):
            logger.warning("OpenAI returned empty string content for batch_type=%s", batch_type)
            raise RuntimeError("LLM returned empty documentation content")
        else:
            logger.warning("OpenAI returned non-string content (type=%s) for batch_type=%s: %s", type(content), batch_type, content)
            return str(content)
    except Exception as e:
        logger.exception("OpenAI request failed for batch_type=%s", batch_type)
        raise HTTPException(status_code=500, detail=f"Error generating documentation: {str(e)}")
  
  

def combine_documentation(docs):
    """Combine multiple documentation pieces into a cohesive document"""
    if docs is None:
        logger.error("combine_documentation called with None docs")
        return "Error: No documentation sections provided."
  

    logger.debug("combine_documentation called with docs: %s", docs)
    logger.debug("docs types: %s", [type(doc) for doc in docs])
  

    valid_docs = []
    for doc in docs:
        if doc is None:
            logger.debug("Skipping None doc")
            continue
        if not isinstance(doc, str):
            logger.warning("Skipping non-string doc (type=%s): %s", type(doc), doc)
            continue
        if doc.startswith("Error"):
            logger.debug("Skipping error doc: %s", doc[:50])
            continue
        valid_docs.append(doc)
  

    logger.debug("valid_docs after filtering: %s", len(valid_docs))
  

    if not valid_docs:
        logger.warning("No valid documentation sections were generated: %s", docs)
        return "No documentation could be generated."
  

    combined = "# Project Documentation\n\n"
  

    for i, doc in enumerate(valid_docs):
        combined += doc + "\n\n---\n\n"
  

    if len(valid_docs) > 1:
        combined += "## Summary\n\nThis documentation was generated from analyzing key files in the repository. For complete understanding, review the source code directly.\n"
  

    logger.debug("combine_documentation returning: %s...", combined[:100])
    return combined
  
  



def split_text_into_chunks(text: str, max_chars: int = 12000, overlap: int = 200):
    """Split text into character-based chunks with optional overlap."""
    if not isinstance(text, str):
        raise ValueError("Text must be a string")
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start = max(end - overlap, end)
    return chunks


def summarize_document_chunk(chunk: str, chunk_index: int = None, total_chunks: int = None) -> str:
    """Summarize a chunk of generated documentation into a concise markdown snippet."""
    if not chunk or not isinstance(chunk, str):
        raise ValueError("Chunk must be a non-empty string")

    prefix = ""
    if chunk_index is not None and total_chunks is not None:
        prefix = f"Summarize chunk {chunk_index}/{total_chunks}.\n\n"

    prompt = f"""{prefix}Summarize the following documentation segment into a concise markdown summary.
Preserve the most important concepts, architecture insights, features, and usage details.
Keep the output factual, compact, and easy to read. Output valid Markdown only.

Documentation segment:
{chunk}"""

    return call_openai_gpt(prompt)


def reduce_document_by_chunk_summarization(document: str, chunk_max_chars: int = 12000, final_threshold_chars: int = 14000, max_iterations: int = 3) -> str:
    """Reduce a very large document by summarizing it in chunks until it becomes compact enough."""
    if not document or not isinstance(document, str):
        raise ValueError("Document must be a non-empty string")

    current_document = document
    for iteration in range(1, max_iterations + 1):
        if len(current_document) <= final_threshold_chars:
            logger.info("Document is within final threshold after %d iteration(s)", iteration - 1)
            return current_document

        chunks = split_text_into_chunks(current_document, max_chars=chunk_max_chars)
        logger.info("Chunk summarization iteration %d: %d chunk(s)", iteration, len(chunks))

        summarized_chunks = []
        for idx, chunk in enumerate(chunks, start=1):
            try:
                summary = summarize_document_chunk(chunk, chunk_index=idx, total_chunks=len(chunks))
                summarized_chunks.append(summary.strip())
            except Exception:
                logger.exception("Failed to summarize chunk %d/%d", idx, len(chunks))
                raise

        next_document = "\n\n".join([chunk for chunk in summarized_chunks if chunk])
        if not next_document:
            logger.warning("Chunk summarization produced no output on iteration %d", iteration)
            return current_document

        if len(next_document) >= len(current_document):
            logger.warning("Document did not shrink after iteration %d; stopping reduction", iteration)
            return next_document

        logger.info("Document shrank from %d chars to %d chars after iteration %d", len(current_document), len(next_document), iteration)
        current_document = next_document

    logger.info("Reached max reduction iterations; returning compacted document of %d chars", len(current_document))
    return current_document
@app.post("/generate-docs")
async def generate_docs(request: GenerateDocsRequest):
    # Mask any embedded credentials in the logged URL
    try:
        parsed_req = urlsplit(request.url)
        netloc = parsed_req.hostname or parsed_req.netloc
        if parsed_req.port:
            netloc = f"{netloc}:{parsed_req.port}"
        masked_url = urlunsplit((parsed_req.scheme, netloc, parsed_req.path, parsed_req.query, parsed_req.fragment))
    except Exception:
        masked_url = "<invalid-url>"
    logger.info("Received documentation request for %s", masked_url)
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_name = request.url.split('/')[-1].replace('.git', '')
            repo_path = os.path.join(temp_dir, repo_name)
            logger.info("Cloning repository %s into %s", request.url, repo_path)
  

            try:
                # Build an authenticated clone URL when credentials are provided
                clone_url = build_authenticated_clone_url(
                    request.url,
                    username=getattr(request, 'username', None),
                    password=getattr(request, 'password', None),
                    token=getattr(request, 'token', None),
                )

                # Do not log credentials; log original repo host/path only
                logger.info("Cloning repository into %s", repo_path)
                Repo.clone_from(clone_url, repo_path)
            except GitCommandError as git_error:
                logger.error("Git clone failed: %s", str(git_error))
                raise HTTPException(status_code=400, detail=f"Failed to clone repository: {str(git_error)}")
            except Exception as clone_error:
                logger.error("Unexpected error during cloning: %s", str(clone_error))
                raise HTTPException(status_code=500, detail=f"Error cloning repository: {str(clone_error)}")
  

            structure = analyze_repository_structure(repo_path)
            logger.info("Repository structure analyzed: %d files found (excluding .md)", len(structure))
  

            if structure is None:
                logger.error("analyze_repository_structure returned None")
                raise HTTPException(status_code=500, detail="Failed to analyze repository structure")
  

            selected_files = select_key_files(structure, repo_path)
            if selected_files is None:
                logger.error("select_key_files returned None, using empty list")
                selected_files = []
            file_names = [os.path.basename(fp) for fp, _ in selected_files]
            logger.info("Selected %d files for documentation: %s", len(selected_files), file_names)
  

            if not selected_files:
                logger.warning("No processable files found in repository %s", request.url)
                raise HTTPException(status_code=400, detail="No processable files found in the repository")
  

            # If raw mode is enabled, return all sources as a single markdown file without LLM processing
            if getattr(request, 'raw', False):
                logger.info("Raw mode enabled: compiling all sources into single markdown file")
                raw_content = "# Project Source Code\n\n"
                for file_path, content in selected_files:
                    rel_path = os.path.relpath(file_path, repo_path)
                    raw_content += f"## {rel_path}\n\n```\n{content}\n```\n\n"
                logger.info("Raw mode: returning %d bytes of combined source", len(raw_content))
                return {"documentation": raw_content}
  

            documentation_sections = []
  

            overview_content = ""
            for file_path, content in selected_files:
                rel_path = os.path.relpath(file_path, repo_path).lower()
                if any(rel_path.endswith(f) for f in CONFIG_FILE_SUFFIXES):
                    overview_content += f"\n# {os.path.basename(file_path)}\n{content[:2000]}\n"
  

            if overview_content:
                logger.info("Generating config overview documentation")
                overview_doc = generate_documentation_batch(overview_content, "readme")
                documentation_sections.append(overview_doc)
  

            source_content = ""
            batch_size = 0
            max_batch_size = 8000
  

            for file_path, content in selected_files:
                logger.debug("Processing file %s", file_path)
                if content is None:
                    logger.warning("Skipping file with None content: %s", file_path)
                    continue
                if not isinstance(content, str):
                    logger.warning("Skipping file with non-string content (type=%s): %s", type(content), file_path)
                    continue
  

                rel_path = os.path.relpath(file_path, repo_path).lower()
  

                if any(rel_path.endswith(f) for f in CONFIG_FILE_SUFFIXES):
                    continue
  

                if batch_size + len(content) > max_batch_size and source_content:
                    logger.info("Processing code batch with %d bytes", batch_size)
                    if source_content.strip():
                        batch_doc = generate_documentation_batch(source_content, "code")
                        documentation_sections.append(batch_doc)
  

                    source_content = ""
                    batch_size = 0
  

                try:
                    source_content += f"\n# File: {os.path.relpath(file_path, repo_path)}\n{content}\n"
                    batch_size += len(content)
                except TypeError as te:
                    logger.warning("Error adding file content (type=%s): %s", type(content), te)
                    continue
  

            if source_content.strip():
                logger.info("Processing final code batch with %d bytes", batch_size)
                batch_doc = generate_documentation_batch(source_content, "code")
                documentation_sections.append(batch_doc)
  

            logger.info("Generated %d documentation sections", len(documentation_sections))
  

            final_documentation = combine_documentation(documentation_sections)
            if final_documentation is None:
                logger.error("combine_documentation returned None")
                final_documentation = "Error: Failed to generate documentation."
            logger.info("Final documentation length: %d", len(final_documentation))
            if not final_documentation.strip() or final_documentation.strip() == "# Project Documentation":
                logger.warning("Final documentation is empty or only header after combining sections")
            return {"documentation": final_documentation}
  

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error generating documentation for %s", request.url)
        raise HTTPException(status_code=500, detail=f"Error generating documentation: {str(e)}")


@app.post("/generate-and-summarize")
async def generate_and_summarize(request: GenerateDocsRequest):
    """Combine the generate-docs and summarize-document flows.

    - Accepts the same input as `/generate-docs`.
    - Runs the documentation generation pipeline.
    - Summarizes the generated documentation using the existing summarize flow.
    - Returns the summarization output (same shape as `/summarize-document`).
    """
    logger.info("Received generate-and-summarize request")
    try:
        gen_result = await generate_docs(request)

        # Extract documentation text robustly from the generate_docs result
        doc_text = None
        if isinstance(gen_result, dict):
            for key in ("documentation", "readme", "result", "content"):
                if key in gen_result and isinstance(gen_result[key], str):
                    doc_text = gen_result[key]
                    break
            if doc_text is None:
                # Fall back to the first string value or a JSON dump
                for v in gen_result.values():
                    if isinstance(v, str) and v.strip():
                        doc_text = v
                        break
                if doc_text is None:
                    doc_text = json.dumps(gen_result)
        elif isinstance(gen_result, str):
            doc_text = gen_result
        else:
            doc_text = str(gen_result)

        # Reuse the summarization endpoint logic
        summarize_req = SummarizeDocumentRequest(document=doc_text)
        summary_resp = await summarize_document(summarize_req)
        return summary_resp
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in generate-and-summarize flow")
        raise HTTPException(status_code=500, detail=f"Error generating and summarizing documentation: {str(e)}")
  
  



@app.post("/generate-and-summarize-chunked")
async def generate_and_summarize_chunked(request: GenerateDocsRequest):
    """Generate documentation and reduce it via chunked summarization for very large repositories."""
    logger.info("Received generate-and-summarize-chunked request")
    try:
        gen_result = await generate_docs(request)

        # Extract documentation text robustly from the generate_docs result
        doc_text = None
        if isinstance(gen_result, dict):
            for key in ("documentation", "readme", "result", "content"):
                if key in gen_result and isinstance(gen_result[key], str):
                    doc_text = gen_result[key]
                    break
            if doc_text is None:
                for v in gen_result.values():
                    if isinstance(v, str) and v.strip():
                        doc_text = v
                        break
                if doc_text is None:
                    doc_text = json.dumps(gen_result)
        elif isinstance(gen_result, str):
            doc_text = gen_result
        else:
            doc_text = str(gen_result)

        if not doc_text or not isinstance(doc_text, str):
            raise HTTPException(status_code=500, detail="Invalid generated documentation content")

        compact_doc = reduce_document_by_chunk_summarization(doc_text)

        if len(compact_doc) <= 14000:
            summarize_req = SummarizeDocumentRequest(document=compact_doc)
            summary_resp = await summarize_document(summarize_req)
            return summary_resp

        logger.info(
            "Compacted document still large (%d chars) after chunked reduction; returning compacted document without final summary",
            len(compact_doc)
        )
        return {"summary": compact_doc}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in generate-and-summarize-chunked flow")
        raise HTTPException(status_code=500, detail=f"Error generating and chunked-summarizing documentation: {str(e)}")


async def list_github_repos_for_project(project_url: str, token: Optional[str] = None) -> List[str]:
    """Return a list of HTTPS clone URLs for repos under a given GitHub user or org.

    If the provided URL points to a specific repo, return it as a single-item list.
    """
    try:
        parsed = urlsplit(project_url)
        host = parsed.hostname or parsed.netloc
        if host not in ("github.com", "www.github.com"):
            logger.debug("Not a GitHub URL: %s", project_url)
            return []

        path = parsed.path.strip('/')
        if not path:
            return []

        segments = path.split('/')
        # repo URL (owner/repo)
        if len(segments) >= 2:
            repo_owner = segments[0]
            repo_name = segments[1]
            # return the original repo URL (prefer https clone URL)
            if project_url.endswith('.git') or project_url.startswith('http'):
                return [project_url]
            return [f"https://github.com/{repo_owner}/{repo_name}.git"]

        owner = segments[0]

        headers = {}
        if token:
            headers['Authorization'] = f'token {token}'

        async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
            # Try orgs first, then users
            org_url = f"https://api.github.com/orgs/{owner}/repos?per_page=100"
            user_url = f"https://api.github.com/users/{owner}/repos?per_page=100"

            resp = await client.get(org_url)
            if resp.status_code == 200:
                items = resp.json()
            else:
                resp = await client.get(user_url)
                if resp.status_code == 200:
                    items = resp.json()
                else:
                    logger.warning("GitHub API failed for %s (org then user): %s / %s", owner, org_url, user_url)
                    return []

        clone_urls = []
        for item in items:
            if isinstance(item, dict) and 'clone_url' in item:
                clone_urls.append(item['clone_url'])

        return clone_urls
    except Exception:
        logger.exception("Failed to list GitHub repos for project %s", project_url)
        return []


@app.post("/generate-multi-repo-docs")
async def generate_multi_repo_docs(request: MultiGenerateDocsRequest):
    """Generate combined documentation for multiple repositories discovered from a project URL or provided explicitly.

    - If `repo_urls` is provided, use that list directly.
    - Otherwise, if `project_url` references a GitHub user/org, enumerate repos via the GitHub API.
    - For each repo, call the existing `generate_docs` flow and combine the outputs.
    """
    logger.info("Received multi-repo documentation request for %s", request.project_url)
    try:
        # Determine repo list
        if request.repo_urls:
            repo_list = request.repo_urls
        else:
            repo_list = await list_github_repos_for_project(request.project_url, request.token)

        if not repo_list:
            # If we couldn't discover multiple repos, but the URL looks like a single repo, fall back to single-run
            parsed = urlsplit(request.project_url)
            segments = parsed.path.strip('/').split('/') if parsed.path else []
            if len(segments) >= 2:
                repo_list = [request.project_url]
            else:
                raise HTTPException(status_code=400, detail="No repositories found for the given project URL")

        documentation_pieces = []
        for repo_url in repo_list:
            try:
                gen_req = GenerateDocsRequest(
                    url=repo_url,
                    token=request.token,
                    username=request.username,
                    password=request.password,
                    raw=request.raw,
                )
                gen_result = await generate_docs(gen_req)

                # extract documentation text robustly
                doc_text = None
                if isinstance(gen_result, dict):
                    for key in ("documentation", "readme", "result", "content"):
                        if key in gen_result and isinstance(gen_result[key], str):
                            doc_text = gen_result[key]
                            break
                    if doc_text is None:
                        for v in gen_result.values():
                            if isinstance(v, str) and v.strip():
                                doc_text = v
                                break
                        if doc_text is None:
                            doc_text = json.dumps(gen_result)
                elif isinstance(gen_result, str):
                    doc_text = gen_result
                else:
                    doc_text = str(gen_result)

                documentation_pieces.append(f"# Repository: {repo_url}\n\n" + doc_text)
            except HTTPException as he:
                documentation_pieces.append(f"Error: Failed to process {repo_url}: {he.detail}")
            except Exception as e:
                logger.exception("Unhandled error generating docs for %s", repo_url)
                documentation_pieces.append(f"Error: Exception processing {repo_url}: {str(e)}")

        combined = combine_documentation(documentation_pieces)
        return {"documentation": combined, "repos_processed": len(documentation_pieces)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in multi-repo generation for %s", request.project_url)
        raise HTTPException(status_code=500, detail=f"Error generating multi-repo documentation: {str(e)}")
@app.post("/summarize-document")
async def summarize_document(request: SummarizeDocumentRequest):
    logger.info("Received document summary request")
    try:
        if not request.document or not isinstance(request.document, str):
            raise HTTPException(status_code=400, detail="Document content must be a non-empty markdown string")

        total_max = getattr(request, "total_max_words", 600) or 600
        overview_min = getattr(request, "overview_min_words", 80) or 80
        overview_max = getattr(request, "overview_max_words", 150) or 150
        tagline_max = getattr(request, "tagline_max_words", 25) or 25

        query = f"""Create a concise, polished README.md document for this repository based on the available knowledge base.

    Transform low-level source-code-derived documentation into a high-level repository page intended for developers discovering the project for the first time.

    STRICT LENGTH REQUIREMENTS:
    - Entire output: maximum {total_max} words
    - Keep sections compact
    - Prefer short paragraphs and bullet lists
    - Include only the most important information

    Output valid Markdown only.

    Structure:

    # <Project Name>

    ## Overview
    Write a clear introduction ({overview_min}–{overview_max} words) explaining:
    - what the software is
    - its purpose
    - the problem it solves
    - who it is for
    - its major capabilities

    This should read like a polished open-source README introduction.

    Immediately after the overview add:

    **Repository Description:**  
    Generate a GitHub-style project tagline:
    - one sentence
    - maximum {tagline_max} words
    - explain what the project is and why it exists
    - focus on value
    - avoid implementation details
    - avoid generic phrases like 'A tool that...'

    ## Features
    List only the most important features or capabilities.
    Use 4–8 bullets maximum.

    ## Architecture Overview
    Describe the overall architecture at a high level:
    - major system parts
    - interaction model
    - important design patterns only if strongly supported

    Do not invent architectural styles.

    ## Main Components
    List only the major subsystems or modules.

    For each component include:
    - component name
    - short purpose

    Merge related files, classes, and internal structures into larger conceptual groups.

    ## Technology Stack
    List only technologies central to understanding the system:
    - frameworks
    - platforms
    - databases
    - infrastructure
    - protocols

    Ignore low-level dependencies.

    ## Use Cases
    Provide a short list of practical use cases or scenarios.

    ## Contributing
    Write a short generic contribution note encouraging pull requests and issue reporting.

    Rules:
    - Convert implementation details into high-level concepts.
    - Never list all classes, files, methods, or APIs.
    - Ignore utilities and internal helper structures.
    - Merge similar concepts together.
    - Rank findings internally and include only the most important concepts.
    - Focus on clarity over completeness.
    - Avoid speculation.
    - Write like a senior engineer preparing a polished open-source repository README.
    - Output only Markdown."""

        use_openkb = getattr(request, "use_openkb", True)
        if use_openkb:
            kb_path = get_or_create_openkb_knowledge_base(request.document, kb_root)
            summary_text = query_openkb(query, kb_path)
        else:
            # Call the LLM directly for summarization (bypass OpenKB)
            summary_text = call_openai_gpt(query)

        return {"summary": summary_text}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error summarizing document")
        raise HTTPException(status_code=500, detail=f"Error summarizing document: {str(e)}")
  

@app.get("/health")
async def health_check():
    """Health check endpoint that also tests LLM connectivity"""
    try:
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        result = sock.connect_ex(('vllm-api.scch.at', 443))
        sock.close()

        if result == 0:
            connectivity_status = "OK"
        else:
            connectivity_status = f"FAILED (connect result: {result})"

        return {
            "status": "healthy",
            "llm_connectivity": connectivity_status,
            "llm_base_url": llm_base_url,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "llm_base_url": llm_base_url,
            "timestamp": datetime.now().isoformat()
        }
  
  

@app.get("/")
async def root():
    logger.info("Root endpoint accessed")
    return {
        "message": "Code Documentation Generator API",
        "endpoints": ["/generate-docs", "/summarize-document", "/health"]
    }