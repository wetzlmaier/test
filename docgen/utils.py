import functools
import hashlib
import json
import os
import tempfile
import threading
import time
from typing import Optional

import openai
import requests
from fastapi import HTTPException
from git import Git, Repo
from git.exc import GitCommandError
from openai.error import APIConnectionError, APIError, ServiceUnavailableError, Timeout
from urllib.parse import quote, urlsplit, urlunsplit

from docgen.config import (
    kb_root,
    llm_api_key,
    llm_base_url,
    llm_context_size_override,
    llm_max_concurrent_requests,
    llm_model,
    logger,
    openai_api_key,
    openai_model,
)

# Process-wide cap on requests in flight to 'LLM_BASE_URL' at once (see 'call_llm_with_retry'), regardless
# of which flow or how many repositories/files are being processed concurrently — file/directory/repository
# summarization all run across thread pools (per-repository in doc_tree.py, per-repository-in-parallel in
# doc_multirepo.py), so without a shared cap here a large or multi-repository request could otherwise fire
# far more simultaneous requests than a self-hosted GPU inference backend can handle at once.
_llm_request_semaphore = threading.BoundedSemaphore(llm_max_concurrent_requests)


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


_TOKEN_USERNAME_PLACEHOLDER = "oauth2"


def build_authenticated_clone_url(repo_url: str, username: Optional[str] = None, password: Optional[str] = None, token: Optional[str] = None) -> str:
    """Return an https clone URL with credentials injected when provided.

    A bare access token is always embedded as the *password* half of basic auth ('<username>:<token>@',
    using '_TOKEN_USERNAME_PLACEHOLDER' when no explicit username is given) rather than as a bare
    'token@' username. GitHub accepts a token used as either half of basic auth, but GitLab only accepts
    it as the password half — a bare-username token is silently rejected, and git then falls through to an
    interactive password prompt that fails outright in this non-interactive service. Pairing it with a
    placeholder username satisfies both hosts without needing to special-case which one 'repo_url' points
    at.
    """
    if not repo_url or not isinstance(repo_url, str):
        raise ValueError("repo_url must be a non-empty string")

    parsed = urlsplit(repo_url)
    if parsed.scheme not in ("http", "https"):
        return repo_url

    if not token and not username and not password:
        return repo_url

    if token:
        user = quote(username or _TOKEN_USERNAME_PLACEHOLDER, safe="")
        userinfo = f"{user}:{quote(token, safe='')}"
    else:
        user = quote(username or "", safe="")
        pwd = quote(password or "", safe="")
        userinfo = f"{user}:{pwd}" if user or pwd else ""

    netloc = parsed.netloc
    if userinfo:
        netloc = f"{userinfo}@{parsed.netloc}"

    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def call_openai_gpt(prompt: str) -> str:
    """Call the configured LLM endpoint for summarization.

    Passes 'api_key'/'api_base' as per-call keyword arguments (supported by openai<1.0's
    ChatCompletion.create) instead of mutating the global 'openai.api_key'/'openai.api_base' —
    that mutation was not thread-safe and would race when multiple repositories are documented
    concurrently (see docgen/doc_multirepo.py).
    """
    if not openai_api_key or openai_api_key == "EMPTY":
        raise ValueError("OPENAI_API_KEY environment variable must be set for summarization")

    try:
        response = openai.ChatCompletion.create(
            model=openai_model,
            messages=[{"role": "user", "content": prompt}],
            timeout=None,
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )

        if response.choices and response.choices[0].message:
            return response.choices[0].message.content.strip()
        raise RuntimeError("OpenAI returned no valid response")
    except Exception as exc:
        logger.error("OpenAI GPT request failed: %s", str(exc))
        raise


def query_openkb(query: str, knowledge_base_path: str) -> str:
    """Execute the user query against the knowledge base using the configured LLM."""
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
    """Retry transient LLM failures without changing application functionality.

    Each attempt's actual network call is gated by '_llm_request_semaphore', so at most
    'LLM_MAX_CONCURRENT_REQUESTS' requests are ever in flight to 'LLM_BASE_URL' at once, however many
    files/directories/repositories are being summarized concurrently elsewhere in the process — the
    semaphore is only held for the call itself, not the backoff sleep below, so a request waiting out a
    transient failure doesn't keep occupying a concurrency slot other pending work could use.
    """
    retries = 4
    delay = 5

    for attempt in range(retries):
        try:
            logger.debug("Calling LLM (attempt %d/%d)", attempt + 1, retries)
            with _llm_request_semaphore:
                return openai.ChatCompletion.create(**kwargs)
        except (APIError, Timeout, APIConnectionError, ServiceUnavailableError) as exc:
            logger.warning("Transient LLM error on attempt %d/%d: %s", attempt + 1, retries, str(exc))
            if attempt == retries - 1:
                logger.error("LLM request failed after %d attempts", retries)
                raise
            time.sleep(delay)
            delay *= 2


_DEFAULT_LLM_CONTEXT_SIZE_TOKENS = 8192


@functools.lru_cache(maxsize=1)
def get_llm_context_size() -> int:
    """Return the configured LLM's context window size in tokens, used to size the chunk-splitting
    fallback in 'docgen/file_doc.py' for inputs too large for a single request.

    Resolution order:
      1. The 'LLM_CONTEXT_SIZE' environment variable, if set — an explicit override, no network call.
      2. A live lookup against 'LLM_BASE_URL'/model/info' — the model-metadata endpoint LiteLLM proxies
         expose (present when that URL points at a LiteLLM gateway rather than a bare vLLM server),
         looked up for the configured 'llm_model' and read from its 'model_info.max_input_tokens'
         (falling back to 'model_info.max_tokens').
      3. A conservative built-in default, if neither of the above is available/reachable — e.g. a bare
         vLLM server with no such endpoint, or any request failure.

    Cached for the life of the process: this makes at most one network call ever, not one per
    documentation request.
    """
    if llm_context_size_override:
        return llm_context_size_override

    try:
        response = requests.get(
            f"{llm_base_url.rstrip('/')}/model/info",
            headers={"Authorization": f"Bearer {llm_api_key}"},
            timeout=10,
        )
        response.raise_for_status()
        for entry in response.json().get("data", []):
            if entry.get("model_name") != llm_model:
                continue
            model_info = entry.get("model_info") or {}
            context_size = model_info.get("max_input_tokens") or model_info.get("max_tokens")
            if context_size:
                logger.info("Resolved LLM context size for %s from %s/model/info: %s tokens", llm_model, llm_base_url, context_size)
                return int(context_size)
    except Exception as exc:
        logger.warning(
            "Could not resolve LLM context size for %s from %s/model/info; using default of %d tokens: %s",
            llm_model, llm_base_url, _DEFAULT_LLM_CONTEXT_SIZE_TOKENS, exc,
        )
        return _DEFAULT_LLM_CONTEXT_SIZE_TOKENS

    logger.warning(
        "%s/model/info did not list a context size for model %s; using default of %d tokens",
        llm_base_url, llm_model, _DEFAULT_LLM_CONTEXT_SIZE_TOKENS,
    )
    return _DEFAULT_LLM_CONTEXT_SIZE_TOKENS


def is_binary_file(file_path):
    """Check if a file is binary by looking for null bytes in the first chunk."""
    try:
        with open(file_path, "rb") as handle:
            chunk = handle.read(1024)
            return b"\x00" in chunk
    except (IOError, OSError):
        return True


def analyze_repository_structure(repo_path):
    """Collect all files from the repository, excluding markdown files."""
    all_files = []
    for root, dirs, files in os.walk(repo_path):
        for file_name in files:
            file_path = os.path.join(root, file_name)
            if not file_path.lower().endswith(".md"):
                all_files.append(file_path)
    return all_files


def _matches_repo_relative_pattern(rel_path, pattern):
    """Check a single ignore/restrict pattern against a repo-root-relative, forward-slash path.

    A pattern starting with '/' denotes a folder anchored at the repository root and matches that folder
    plus everything inside it (e.g. '/resources' matches 'resources' and 'resources/anything/deeper.py').
    A folder pattern may also be written with an explicit trailing '/*' (e.g. '/helloworld/*') as an
    alternate, more glob-like spelling of the same thing — '/helloworld' and '/helloworld/*' both match
    'helloworld' and everything recursively beneath it (e.g. 'helloworld/test', 'helloworld/resources').
    A pattern without a leading '/' denotes a single exact file path from the repository root.
    """
    if not pattern:
        return False
    if pattern.startswith("/"):
        folder = pattern.strip("/")
        if folder.endswith("/*"):
            folder = folder[: -len("/*")].strip("/")
        return bool(folder) and (rel_path == folder or rel_path.startswith(folder + "/"))
    return rel_path == pattern.strip("/")


def _matches_any_repo_relative_pattern(rel_path, patterns):
    return any(_matches_repo_relative_pattern(rel_path, pattern) for pattern in (patterns or []))


def _get_gitignored_relative_paths(repo_path, relative_paths):
    """Return the subset of relative_paths (repo-root-relative, forward-slash) ignored per the repo's own .gitignore.

    Delegates to git itself (via GitPython's Repo.ignored, backed by 'git check-ignore') rather than
    reimplementing gitignore pattern semantics, so nested .gitignore files, negation, etc. all behave
    exactly as they would for a real git checkout.
    """
    if not relative_paths:
        return set()
    try:
        return set(Repo(repo_path).ignored(*relative_paths))
    except Exception as exc:
        logger.warning("Could not evaluate .gitignore for %s; treating no files as gitignored: %s", repo_path, exc)
        return set()


DOCGEN_DIRNAME = ".docgen"
DOCGEN_CONFIG_FILENAME = "config.json"


def _load_repo_docgen_config(repo_path):
    """Load '<repo_path>/.docgen/config.json' if present, returning its ('ignore_items', 'include_items') lists.

    Lets a repository ship its own default file-selection rules alongside its '.docgen/prompts/' overrides.
    Missing file, unreadable JSON, or a non-list value for either key is treated as "not configured" (logged
    and ignored) rather than failing the whole documentation request.
    """
    config_path = os.path.join(repo_path, DOCGEN_DIRNAME, DOCGEN_CONFIG_FILENAME)
    if not os.path.isfile(config_path):
        return [], []

    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("Could not read %s; ignoring repository file-selection config: %s", config_path, exc)
        return [], []

    if not isinstance(config, dict):
        logger.warning("%s does not contain a JSON object; ignoring repository file-selection config", config_path)
        return [], []

    ignore_items = config.get("ignore_items") or []
    include_items = config.get("include_items") or []
    if not isinstance(ignore_items, list):
        logger.warning("%s: 'ignore_items' is not a list; ignoring it", config_path)
        ignore_items = []
    if not isinstance(include_items, list):
        logger.warning("%s: 'include_items' is not a list; ignoring it", config_path)
        include_items = []
    return ignore_items, include_items


def _dot_prefixed_segment_is_explicit_include_target(rel_path, include_items):
    """Whether a dot-prefixed segment of 'rel_path' (e.g. '.settings' in 'a/.settings/b.prefs') is itself
    the exact target of an 'include_items' pattern, rather than merely nested inside some broader,
    non-dot-prefixed directory the pattern whitelists.

    'include_items' can name a dot-prefixed path directly (e.g. '/a/.settings') to whitelist it — but
    whitelisting a plain directory (e.g. '/a') must not implicitly pull in every dotfile beneath it.
    """
    if not include_items:
        return False

    targets = set()
    for pattern in include_items:
        if not pattern:
            continue
        if pattern.startswith("/"):
            folder = pattern.strip("/")
            if folder.endswith("/*"):
                folder = folder[: -len("/*")].strip("/")
            if folder:
                targets.add(folder)
        else:
            targets.add(pattern.strip("/"))

    prefix = ""
    for segment in rel_path.split("/"):
        prefix = f"{prefix}/{segment}" if prefix else segment
        if segment.startswith(".") and prefix in targets:
            return True
    return False


def select_key_files(all_files, repo_path, max_chars=None, ignore_items=None, include_items=None):
    """Select all non-binary files for documentation input.

    'ignore_items'/'include_items' here are the values from the API request. If the repository itself
    ships a '.docgen/config.json' with its own 'ignore_items'/'include_items', those are used as the
    default — but a non-empty list from the request always overrules the repository's config for that
    field entirely (replaced, not merged).

    Inclusion/exclusion precedence (after resolving request vs. repository config for each field):
      - A dot-prefixed file or directory (e.g. '.git', '.classpath', '.settings/foo.prefs') is excluded,
        even when it sits inside a directory 'include_items' explicitly whitelists — whitelisting a plain
        directory selects real source content beneath it, never its tooling/IDE dotfiles. The exception is
        a dot-prefixed path 'include_items' names directly (see '_dot_prefixed_segment_is_explicit_include_target'),
        which is included same as any other explicit whitelist entry.
      - Otherwise, if the resolved 'include_items' is non-empty, ONLY files matching it are selected —
        this whitelist overrides '.gitignore' and 'ignore_items' (but never the dot-prefix exclusion above).
      - Otherwise, a file is excluded if it is ignored per the repository's own '.gitignore', or matches
        'ignore_items'.

    Both 'ignore_items' and 'include_items' use the same pattern syntax (see _matches_repo_relative_pattern):
    a leading '/' denotes a folder, no leading '/' denotes a single exact file path, both relative to the
    repository root.
    """
    if all_files is None:
        logger.error("select_key_files called with None files")
        return []

    repo_ignore_items, repo_include_items = _load_repo_docgen_config(repo_path)
    ignore_items = ignore_items if ignore_items else repo_ignore_items
    include_items = include_items if include_items else repo_include_items

    whitelist_mode = bool(include_items)

    relative_paths = {file_path: os.path.relpath(file_path, repo_path).replace(os.sep, "/") for file_path in all_files}
    gitignored_paths = set() if whitelist_mode else _get_gitignored_relative_paths(repo_path, list(relative_paths.values()))

    selected_files = []
    total_chars = 0

    for file_path in all_files:
        rel_path = relative_paths[file_path]

        # Skip dot-prefixed files/directories (e.g. .git, .classpath, .settings/foo.prefs) — unless
        # 'include_items' names that dot-prefixed path directly rather than just a non-dot ancestor of it.
        if rel_path.startswith(".") or "/." in rel_path:
            if not (whitelist_mode and _dot_prefixed_segment_is_explicit_include_target(rel_path, include_items)):
                logger.debug("Skipping dot-prefixed file/directory: %s", rel_path)
                continue

        if whitelist_mode:
            if not _matches_any_repo_relative_pattern(rel_path, include_items):
                logger.debug("Skipping file not in include_items: %s", rel_path)
                continue
        else:
            if rel_path in gitignored_paths:
                logger.debug("Skipping gitignored file: %s", rel_path)
                continue

            if _matches_any_repo_relative_pattern(rel_path, ignore_items):
                logger.debug("Skipping file matched by ignore_items: %s", rel_path)
                continue

        # Skip binary files
        if is_binary_file(file_path):
            logger.debug("Skipping binary file: %s", rel_path)
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                content = handle.read()
                if not content:
                    logger.debug("Skipping empty file: %s", rel_path)
                    continue

                content_length = len(content)

                # Handle max_chars limit
                if max_chars is not None:
                    if total_chars + content_length > max_chars:
                        remaining_chars = max_chars - total_chars
                        if remaining_chars > 1000:
                            content = content[:remaining_chars]
                            selected_files.append((file_path, content))
                            total_chars += len(content)
                            logger.info("Selected file with truncated content: %s", rel_path)
                        logger.warning("Reached max_chars limit while selecting files")
                        return selected_files

                selected_files.append((file_path, content))
                total_chars += content_length

        except (UnicodeDecodeError, IOError) as exc:
            logger.debug("Skipping unreadable file %s: %s", rel_path, exc)
            continue

    logger.info("select_key_files returning %d files", len(selected_files))
    return selected_files


def combine_documentation(docs):
    """Combine multiple documentation pieces into a cohesive document."""
    if docs is None:
        logger.error("combine_documentation called with None docs")
        return "Error: No documentation sections provided."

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

    if not valid_docs:
        logger.warning("No valid documentation sections were generated: %s", docs)
        return "No documentation could be generated."

    combined = "# Project Documentation\n\n"
    for doc in valid_docs:
        combined += doc + "\n\n---\n\n"

    if len(valid_docs) > 1:
        combined += "## Summary\n\nThis documentation was generated from analyzing key files in the repository. For complete understanding, review the source code directly.\n"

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


def clone_repository_at_branch(clone_url: str, repo_path: str, branch: Optional[str] = None) -> str:
    """Clone 'clone_url' into 'repo_path', checking out 'branch' if given. Returns the checked-out
    commit's SHA, so callers can record exactly which commit a generated result corresponds to.

    Passing 'branch' straight through to GitPython's 'clone_from' lets git resolve and check it out as
    part of the single clone operation, exactly as 'git clone --branch <branch>' would from the command
    line, rather than cloning the default branch first and switching afterward. Omitting it (the default)
    checks out the repository's own default branch, unchanged from before this parameter existed.
    """
    if branch:
        repo = Repo.clone_from(clone_url, repo_path, branch=branch)
    else:
        repo = Repo.clone_from(clone_url, repo_path)
    return repo.head.commit.hexsha


def resolve_remote_commit_id(clone_url: str, branch: Optional[str] = None) -> Optional[str]:
    """Return the SHA of the remote's current HEAD for 'branch' (or its default branch if omitted),
    via 'git ls-remote' — no clone needed.

    Used to cheaply check whether a repository/branch has moved since it was last documented, without
    the cost of a full clone, so an unchanged commit can skip straight to a stored result. Returns None
    (rather than raising) on any failure — an unreachable remote or the like just means "can't confirm
    freshness", and the caller falls back to doing a full clone and regenerating, exactly as it would if
    this function didn't exist.
    """
    try:
        output = Git().ls_remote(clone_url, branch or "HEAD")
        first_line = (output or "").strip().splitlines()[0] if output else ""
        sha = first_line.split()[0] if first_line else ""
        return sha or None
    except Exception as exc:
        logger.warning("Could not resolve remote commit for branch %s: %s", branch or "(default)", exc)
        return None


def clone_repository(request) -> str:
    """Clone a repository into a temporary directory and return the repository path."""
    with tempfile.TemporaryDirectory() as temp_dir:
        repo_name = request.url.split("/")[-1].replace(".git", "")
        repo_path = os.path.join(temp_dir, repo_name)
        logger.info("Cloning repository %s into %s", request.url, repo_path)

        try:
            clone_url = build_authenticated_clone_url(
                request.url,
                username=getattr(request, "username", None),
                password=getattr(request, "password", None),
                token=getattr(request, "token", None),
            )
            Repo.clone_from(clone_url, repo_path)
        except GitCommandError as git_error:
            logger.error("Git clone failed: %s", str(git_error))
            raise HTTPException(status_code=400, detail=f"Failed to clone repository: {str(git_error)}")
        except Exception as clone_error:
            logger.error("Unexpected error during cloning: %s", str(clone_error))
            raise HTTPException(status_code=500, detail=f"Error cloning repository: {str(clone_error)}")

        return repo_path


__all__ = [
    "analyze_repository_structure",
    "build_authenticated_clone_url",
    "call_llm_with_retry",
    "call_openai_gpt",
    "clone_repository",
    "clone_repository_at_branch",
    "combine_documentation",
    "get_document_hash",
    "get_llm_context_size",
    "get_or_create_openkb_knowledge_base",
    "is_binary_file",
    "query_openkb",
    "reduce_document_by_chunk_summarization",
    "resolve_remote_commit_id",
    "select_key_files",
    "split_text_into_chunks",
    "summarize_document_chunk",
]
