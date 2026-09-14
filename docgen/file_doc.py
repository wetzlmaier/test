import math
import re

from docgen.config import llm_model, logger
from docgen.utils import call_llm_with_retry, get_llm_context_size
from docgen.prompt_loader import build_output_language_instruction, load_file_type_instructions, load_shared_prompt_template, render_prompt


_MIN_CHARS_TO_SPLIT = 2000
_MAX_SPLIT_DEPTH = 3

_CHARS_PER_TOKEN_ESTIMATE = 4
_COMPLETION_TOKEN_RESERVE = 2000
_CHUNK_OVERLAP_CHARS = 2000


_CONTEXT_LENGTH_ERROR_MARKERS = (
    "context_length_exceeded",
    "context length",
    "context window",
    "maximum context length",
    "too many tokens",
)


def _is_context_length_error(exc) -> bool:
    """Whether 'exc' looks like the LLM backend rejected the request for being too large for its context
    window, rather than some other failure (auth, network, malformed response, ...) that splitting the
    input into chunks would not fix.

    Matched by message substring rather than exception type/code: the exact exception class and 'code'
    attribute for this condition vary across OpenAI-compatible backends (vLLM, LiteLLM, ...), but they all
    phrase the rejection in terms of "context length"/"context window"/"too many tokens" in the message.
    """
    message = str(exc).lower()
    return any(marker in message for marker in _CONTEXT_LENGTH_ERROR_MARKERS)


# Sentinel prefix of the placeholder 'summarize_text_with_llm' returns when generation failed outright.
# Callers persist generated documentation in hash-keyed caches (see 'docgen.doc_tree.DocTreeStateStore'
# and 'DocResultStore'), where such a placeholder must never be stored or reused as though it were real
# documentation: the node's input hash is unchanged on the next run, so a cached failure would be
# considered valid forever and that node would never be regenerated short of a full 'regenerate' of the
# whole repository. '_documentation_failure_marker'/'is_failed_documentation' are the only places that
# write and recognize it.
_DOCUMENTATION_FAILURE_PREFIX = "_Documentation generation failed"


def _documentation_failure_marker(reason) -> str:
    """Return the placeholder standing in for documentation that could not be generated."""
    return f"{_DOCUMENTATION_FAILURE_PREFIX} ({reason})._"


def is_failed_documentation(documentation) -> bool:
    """Whether 'documentation' is, or embeds, a failed-generation placeholder rather than real documentation.

    Matched as a substring rather than a prefix: a directory note keeps its generated body but has a
    contents section appended after the fact (see 'docgen.doc_tree.summarize_directory_node'), and state
    files written before failures stopped being persisted may already hold such a decorated placeholder —
    both must still be recognized so they can be treated as cache misses and regenerated.
    """
    return isinstance(documentation, str) and _DOCUMENTATION_FAILURE_PREFIX in documentation


def _usable_chars_per_chunk() -> int:
    """How many characters of a chunk's own body (excluding overlap) fit comfortably in one request,
    given the configured LLM's context window (see 'get_llm_context_size'), reserving headroom for the
    model's completion and using a rough 4-chars-per-token estimate (no model-specific tokenizer needed
    for chunk-sizing purposes)."""
    usable_tokens = max(get_llm_context_size() - _COMPLETION_TOKEN_RESERVE, 1000)
    usable_chars = usable_tokens * _CHARS_PER_TOKEN_ESTIMATE
    return max(usable_chars - 2 * _CHUNK_OVERLAP_CHARS, usable_chars // 2)


def _plan_chunk_count(text_len: int) -> int:
    """How many overlapping chunks 'text_len' characters need so that none of them exceeds the usable
    per-request budget — as few as the context size allows, never fewer than 2 (this is only called after
    a single request has already proven too large)."""
    return max(2, math.ceil(text_len / _usable_chars_per_chunk()))


def _split_into_overlapping_chunks(text, num_chunks):
    """Split 'text' into 'num_chunks' overlapping pieces of roughly equal size.

    The overlap means content straddling a chunk boundary appears in both neighboring chunks rather than
    being cut cleanly (and potentially losing context) at an arbitrary character offset.
    """
    length = len(text)
    if num_chunks <= 1:
        return [text]

    base_size = math.ceil(length / num_chunks)
    chunks = []
    start = 0
    for i in range(num_chunks):
        end = min(start + base_size, length)
        if end <= start:
            break
        chunk_start = max(start - _CHUNK_OVERLAP_CHARS, 0) if i > 0 else start
        chunk_end = min(end + _CHUNK_OVERLAP_CHARS, length) if i < num_chunks - 1 else end
        chunks.append(text[chunk_start:chunk_end])
        start = end
    return chunks


def _summarize_via_chunk_split(text, purpose, split_depth):
    """Fallback for a 'text' too large for the LLM's context window: split it into as many overlapping
    chunks as its size and the model's context window (see 'get_llm_context_size') require, summarize
    each independently, then merge all the summaries into one coherent piece of documentation via a
    further LLM call.

    'split_depth' bounds recursion (see 'summarize_text_with_llm') — each chunk, and the merge step
    itself, goes through the normal LLM call and so could in principle hit the same context-length error
    again (e.g. an extreme input needing more chunks than fit under '_MAX_SPLIT_DEPTH' levels); past the
    depth cap that stage falls through to the ordinary "generation failed" marker for its piece rather
    than splitting further.
    """
    num_chunks = _plan_chunk_count(len(text))
    chunks = _split_into_overlapping_chunks(text, num_chunks)
    logger.warning(
        "LLM summarization for %s hit a context-length error; splitting %d-char input into %d overlapping chunk(s) (split depth %d)",
        purpose, len(text), len(chunks), split_depth,
    )

    chunk_summaries = [
        summarize_text_with_llm(chunk, f"{purpose} (part {idx} of {len(chunks)})", _split_depth=split_depth + 1)
        for idx, chunk in enumerate(chunks, start=1)
    ]

    failed_parts = [idx for idx, summary in enumerate(chunk_summaries, start=1) if is_failed_documentation(summary)]
    if failed_parts:
        # Merging what's left would produce documentation that looks complete but silently misses whatever
        # the failed chunks covered — and, being indistinguishable from a good result, would be cached as
        # final. Failing the whole piece instead keeps it out of the caches, so the next run retries it.
        logger.error(
            "LLM summarization for %s failed for %d of %d chunk(s) (part(s) %s); not merging a partial result",
            purpose, len(failed_parts), len(chunks), ", ".join(str(part) for part in failed_parts),
        )
        return _documentation_failure_marker(
            f"{len(failed_parts)} of {len(chunks)} chunks of this oversized input could not be summarized"
        )

    parts_block = "\n\n".join(
        f"--- Part {idx} of {len(chunk_summaries)} ---\n{summary}"
        for idx, summary in enumerate(chunk_summaries, start=1)
    )
    merge_prompt = (
        f"The {len(chunk_summaries)} pieces of documentation below were generated separately from "
        f"{len(chunk_summaries)} overlapping segments of the same larger input, because the full input was "
        "too large for the LLM's context window in one pass. Merge them into a single, coherent piece of "
        "documentation: combine and de-duplicate content that appears in more than one part (from the "
        "overlap), preserve every distinct detail found in any part, and resolve any conflicting statements "
        "in favor of whichever is more specific. Output only the merged documentation, in the same format "
        f"as the parts below.\n\n{parts_block}"
    )
    return summarize_text_with_llm(merge_prompt, f"Merge the {len(chunk_summaries)}-part documentation for: {purpose}", _split_depth=split_depth + 1)


def summarize_text_with_llm(text, purpose, _split_depth=0):
    """Generate a concise structured summary with the configured LLM.

    If the LLM rejects 'text' for exceeding its context window, and the recursion depth from prior splits
    ('_split_depth', internal — always 0 for a fresh call) hasn't hit '_MAX_SPLIT_DEPTH', falls back to
    splitting 'text' into as many overlapping chunks as needed, summarizing each, and merging the results
    (see '_summarize_via_chunk_split').

    On failure this returns a placeholder ('_documentation_failure_marker') rather than raising, so one
    unlucky file/directory doesn't abort a whole repository's run. Callers that cache generated
    documentation must therefore check 'is_failed_documentation' before persisting or reusing a result.
    """
    if not text or not isinstance(text, str):
        return ""

    prompt = f"{purpose}\n\n{text}"
    try:
        chat_completion = call_llm_with_retry(
            model=llm_model,
            messages=[{"role": "user", "content": prompt}],
            timeout=None,
        )

        if not hasattr(chat_completion, "choices") or not chat_completion.choices:
            raise RuntimeError("LLM returned invalid response structure")

        choice = chat_completion.choices[0]
        if hasattr(choice, "message") and choice.message:
            content = getattr(choice.message, "content", None)
        elif hasattr(choice, "text"):
            content = choice.text
        else:
            content = getattr(choice, "content", None)

        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, str):
            return ""
        return str(content)
    except Exception as exc:
        if _split_depth < _MAX_SPLIT_DEPTH and _is_context_length_error(exc) and len(text) > _MIN_CHARS_TO_SPLIT:
            return _summarize_via_chunk_split(text, purpose, _split_depth)
        logger.error("LLM summarization failed for %s: %s", purpose, exc)
        return _documentation_failure_marker(exc)


_SYMBOLS_LINE_PATTERN = re.compile(r"^[ \t]*SYMBOLS:[ \t]*(.*)$", re.MULTILINE)


def _split_symbols_from_documentation(documentation):
    """Split a trailing 'SYMBOLS: a, b, c' marker line off generated file documentation."""
    if not documentation:
        return documentation or "", []

    match = _SYMBOLS_LINE_PATTERN.search(documentation)
    if not match:
        return documentation, []

    clean_documentation = (documentation[: match.start()] + documentation[match.end():]).strip()
    symbols_text = match.group(1).strip()
    if not symbols_text or symbols_text.lower() == "none":
        return clean_documentation, []

    symbols = [symbol.strip() for symbol in symbols_text.split(",")]
    symbols = [symbol for symbol in symbols if len(symbol) >= 3]
    return clean_documentation, symbols


def generate_file_documentation(rel_path, content, repo_path=None, documentation_language=None, doctype=None):
    """Generate structured documentation and extracted key symbols for a single file's content.

    Shared by the hierarchical clustering flow (doc_tree.py) and the knowledge-base flow (doc_kb.py) so
    both document individual files identically. Returns (documentation, symbols) — documentation contains
    no links since file-level docs are meant to be leaves, and symbols is the list of key identifier names
    (classes, functions, REST endpoints, constants) the documentation calls out, extracted from a trailing
    'SYMBOLS:' marker line the prompt asks the LLM to emit. 'documentation_language' is an ISO 639-1 code (e.g.
    'de') controlling the natural language of the generated documentation; 'en' (the default) adds no
    extra instruction. 'doctype' selects which prompt set's 'file_documentation.prompt'/'types/' instructions
    to use (see 'docgen.prompt_loader.resolve_doctype').
    """
    file_prompt = render_prompt(
        load_shared_prompt_template("file_documentation", repo_path=repo_path, doctype=doctype),
        FILE_PATH=rel_path,
        FILE_TYPE_INSTRUCTIONS=load_file_type_instructions(rel_path, repo_path=repo_path, doctype=doctype),
        FILE_CONTENT=content,
        LANGUAGE_INSTRUCTION=build_output_language_instruction(documentation_language),
    )
    raw_file_summary = summarize_text_with_llm(file_prompt, f"Document this source file ({rel_path})")
    documentation, symbols = _split_symbols_from_documentation(raw_file_summary)
    logger.info("Generated summary for file %s (length: %d, symbols: %d)", rel_path, len(documentation), len(symbols))
    return documentation, symbols


__all__ = [
    "generate_file_documentation",
    "is_failed_documentation",
    "summarize_text_with_llm",
]
