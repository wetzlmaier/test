import hashlib
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import HTTPException
from git.exc import GitCommandError

from model import GenerateDocsRequest
from docgen.config import logger
from docgen.file_doc import generate_file_documentation, is_failed_documentation, summarize_text_with_llm
from docgen.utils import analyze_repository_structure, build_authenticated_clone_url, clone_repository_at_branch, resolve_remote_commit_id, select_key_files
from docgen.prompt_loader import build_mermaid_diagram_instruction, build_output_language_instruction, load_prompt_template, load_shared_prompt_template, render_prompt, resolve_doctype


DEFAULT_DOC_TREE_STATE_DIR = os.getenv("DOC_TREE_STATE_DIR", os.path.join(os.getcwd(), ".docgen_state"))

# Below this many files needing (re)generation across the whole repository, the thread-pool overhead isn't worth it.
PARALLEL_FILE_DOC_THRESHOLD = 3
MAX_FILE_DOC_WORKERS = int(os.getenv("MAX_FILE_DOC_WORKERS", "8"))


def _hash_text(value: str) -> str:
    """Return a stable SHA-256 hash for a text payload."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _repo_state_key(repo_key: Optional[str]) -> str:
    return hashlib.sha256(str(repo_key or "default").encode("utf-8")).hexdigest()


def _repo_branch_key(url: Optional[str], branch: Optional[str]) -> str:
    """Combine a repository URL and branch into the single key both 'DocTreeStateStore' (per-node hash
    state) and 'DocResultStore' (latest full result) are keyed by, so two branches of the same repository
    never share cached state/results — each branch is tracked, and can move, independently."""
    return f"{url or ''}@@{branch or ''}"


def _generation_params_key(request: GenerateDocsRequest) -> str:
    """Hash of the request fields (besides the repository content itself) that affect what
    'generate_doc_hierachical_processing' produces for a commit.

    'DocResultStore' only reuses a stored result when this matches too — otherwise a request that only
    changed e.g. 'include_diagrams' or 'documentation_language' would silently get back a stale result
    generated under different settings, for the same unchanged commit.
    """
    payload = {
        "ignore_items": sorted(getattr(request, "ignore_items", None) or []),
        "include_items": sorted(getattr(request, "include_items", None) or []),
        "documentation_language": (getattr(request, "documentation_language", None) or "en").strip().lower(),
        "include_diagrams": sorted(str(d).upper() for d in (getattr(request, "include_diagrams", None) or [])),
        "doctype": resolve_doctype(getattr(request, "doctype", None)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class DocTreeStateStore:
    """Persist hash-based documentation state for a repository tree in a JSON file.

    The tree itself is represented as a flat dict keyed by each node's repo-relative path (e.g.
    'src/utils', 'src/utils/helper.py') rather than nested JSON objects mirroring the directory
    structure — every node is reachable in O(1) by path, and the whole tree loads/saves as one atomic
    JSON write, without the overhead of one file per node.

    Only successfully generated documentation is ever stored: a node whose LLM call failed is passed to
    'discard_node_state' instead of 'set_node_state', and a failed entry left behind by an older version
    of this code is treated as a cache miss on read (see 'is_failed_documentation'). Storing one would
    poison the cache permanently — the node's content hash doesn't change on the next run, so the stored
    failure would keep matching and the node would never be regenerated.

    Entries are pruned as well as added: every run drops the entries whose path no longer exists in the
    repository (see '_discard_vanished_nodes'), so the store tracks the repository as it is now instead of
    accumulating the documentation of every file that ever existed in it.
    """

    def __init__(self, repo_key: Optional[str], storage_dir: Optional[str] = None):
        self.storage_dir = storage_dir or DEFAULT_DOC_TREE_STATE_DIR
        os.makedirs(self.storage_dir, exist_ok=True)
        self.repo_key = repo_key or "default"
        self.state_path = self._state_path_for(self.repo_key, self.storage_dir)
        self._state = self._load_state()

    @staticmethod
    def _state_path_for(repo_key: Optional[str], storage_dir: str) -> str:
        return os.path.join(storage_dir, f"{_repo_state_key(repo_key)}.json")

    @staticmethod
    def clear(repo_key: Optional[str], storage_dir: Optional[str] = None) -> None:
        """Delete the persisted per-node hash state for 'repo_key', if any — used when a 'regenerate'
        request should throw away all prior state for a repository/branch rather than reuse any of it."""
        storage_dir = storage_dir or DEFAULT_DOC_TREE_STATE_DIR
        state_path = DocTreeStateStore._state_path_for(repo_key, storage_dir)
        if os.path.exists(state_path):
            os.remove(state_path)

    def _load_state(self):
        if not os.path.exists(self.state_path):
            return {}
        with open(self.state_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}

    def _persist_state(self):
        with open(self.state_path, "w", encoding="utf-8") as handle:
            json.dump(self._state, handle, indent=2, sort_keys=True)

    def get_node_state(self, node_path: str):
        return self._state.get(node_path)

    def discard_node_state(self, node_path: str) -> None:
        """Drop any persisted state for 'node_path'.

        Used when a node's documentation could not be generated, so neither the just-failed result nor a
        stale entry from an earlier run can later be mistaken for a valid cache hit for this node.
        """
        if self._state.pop(node_path, None) is not None:
            self._persist_state()

    def node_paths(self):
        """Return every node path currently held, sorted so callers iterate deterministically."""
        return sorted(self._state)

    def discard_node_states(self, node_paths) -> dict:
        """Drop every entry in 'node_paths' in one pass and return what was removed, keyed by path.

        Persists once rather than once per entry. The removed entries are returned rather than thrown
        away because a pruned file's documentation is still worth something: see
        '_index_moved_file_documentation', which reuses it for a file that turns out to have been
        renamed rather than deleted.
        """
        removed = {}
        for node_path in node_paths:
            entry = self._state.pop(node_path, None)
            if entry is not None:
                removed[node_path] = entry
        if removed:
            self._persist_state()
        return removed

    def set_node_state(self, node_path: str, node_type: str, content_hash: Optional[str], documentation_hash: Optional[str], documentation: Optional[str], summary: Optional[str], symbols: Optional[list] = None, documentation_language: Optional[str] = None, doctype: Optional[str] = None):
        self._state[node_path] = {
            "node_type": node_type,
            "content_hash": content_hash,
            "documentation_hash": documentation_hash,
            "documentation": documentation,
            "summary": summary,
            "symbols": symbols or [],
            "documentation_language": documentation_language,
            "doctype": doctype,
        }
        self._persist_state()


class DocResultStore:
    """Persist the latest full documentation result for a (repository URL, branch) pair, alongside the
    commit and generation-parameters it was produced from.

    This is what lets a repeat request skip cloning and regenerating entirely: if the remote's current
    commit (see 'docgen.utils.resolve_remote_commit_id') matches what's stored, and the request's
    generation-affecting parameters (see '_generation_params_key') also match, the stored result is
    returned as-is. Stored in the same directory as 'DocTreeStateStore', under its own file per
    repository/branch so clearing one store never touches the other.

    A result in which any note failed to generate is deliberately not stored (see
    'generate_doc_hierachical_processing'): this cache is checked before anything else and keyed only by
    commit, so storing a partially failed result would keep serving it for as long as the repository sits
    on that commit — the per-node retry in 'DocTreeStateStore' would never even be reached.
    """

    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = storage_dir or DEFAULT_DOC_TREE_STATE_DIR
        os.makedirs(self.storage_dir, exist_ok=True)

    def _result_path(self, repo_key: Optional[str]) -> str:
        return os.path.join(self.storage_dir, f"{_repo_state_key(repo_key)}.result.json")

    def get(self, repo_key: Optional[str]) -> Optional[dict]:
        path = self._result_path(repo_key)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError) as exc:
            logger.warning("Could not read cached result at %s; ignoring it: %s", path, exc)
            return None

    def set(self, repo_key: Optional[str], commit_id: str, params_key: str, result: dict) -> None:
        path = self._result_path(repo_key)
        payload = {"commit_id": commit_id, "params_key": params_key, "result": result}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)

    def clear(self, repo_key: Optional[str]) -> None:
        path = self._result_path(repo_key)
        if os.path.exists(path):
            os.remove(path)


def build_directory_batches(selected_files, repo_path, max_batch_chars: int = 24000):
    """Group source files by directory so each batch stays within one directory."""
    if not selected_files:
        return []

    files_by_directory = defaultdict(list)
    for file_path, content in selected_files:
        if content is None or not isinstance(content, str):
            continue
        rel_path = os.path.relpath(file_path, repo_path)
        directory = os.path.dirname(rel_path) or "."
        files_by_directory[directory].append((rel_path, content))

    batches = []
    for directory in sorted(files_by_directory):
        files_in_directory = sorted(files_by_directory[directory], key=lambda item: item[0])
        current_batch = []
        current_size = 0

        for rel_path, content in files_in_directory:
            content_length = len(content)
            if current_batch and current_size + content_length > max_batch_chars:
                batches.append(current_batch)
                current_batch = []
                current_size = 0

            current_batch.append((rel_path, content))
            current_size += content_length

        if current_batch:
            batches.append(current_batch)

    return batches


def build_directory_tree(selected_files, repo_path):
    """Build a directory tree where each node stores its own files and child directories.

    Each directory level gets its own node created exactly once (including empty intermediate
    directories that hold no files directly but do hold subdirectories), keyed by walking up via
    os.path.dirname until reaching the root — this avoids treating a deeply nested directory as a
    direct child of the root, which would duplicate it in the tree.
    """
    root_node = {"path": ".", "files": [], "children": []}
    if not selected_files:
        return root_node

    nodes_by_path = {".": root_node}

    def get_or_create_node(directory):
        if directory in nodes_by_path:
            return nodes_by_path[directory]
        parent_directory = os.path.dirname(directory) or "."
        parent_node = get_or_create_node(parent_directory)
        node = {"path": directory, "files": [], "children": []}
        nodes_by_path[directory] = node
        parent_node["children"].append(node)
        return node

    for file_path, content in selected_files:
        if content is None or not isinstance(content, str):
            continue
        rel_path = os.path.relpath(file_path, repo_path)
        directory = os.path.dirname(rel_path) or "."
        node = get_or_create_node(directory)
        node["files"].append((rel_path, content))

    return root_node


def _vault_join(node_path, filename):
    """Join a vault-relative directory path and filename using forward slashes."""
    if node_path in (".", "", None):
        return filename
    normalized_dir = node_path.replace(os.sep, "/")
    return f"{normalized_dir}/{filename}"


def _assign_sibling_note_stems(candidates):
    """Resolve filename collisions among sibling notes. candidates: list of (key, preferred_stem, fallback_stem)."""
    used_stems = set()
    resolved = {}
    for key, preferred_stem, fallback_stem in candidates:
        stem = preferred_stem
        if stem in used_stems:
            stem = fallback_stem
            suffix = 2
            while stem in used_stems:
                stem = f"{fallback_stem}-{suffix}"
                suffix += 1
        used_stems.add(stem)
        resolved[key] = stem
    return resolved


def _extract_file_entries(node):
    """Extract this node's own (rel_path, content) file entries, tolerating tuple/list/dict shapes."""
    entries = []
    for file_entry in node.get("files", []):
        if isinstance(file_entry, (tuple, list)) and len(file_entry) >= 2:
            rel_path, content = file_entry[0], file_entry[1]
        elif isinstance(file_entry, dict):
            rel_path = file_entry.get("path")
            content = file_entry.get("content")
        else:
            continue
        entries.append((rel_path, content))
    return entries


def _resolve_note_paths(node_path, file_rel_paths, child_results):
    """Assign vault-relative note paths for this node's own files and its child directories, avoiding name collisions.

    A directory's note is a sibling of its own folder, so it lives alongside the parent's own files;
    hence a file (e.g. 'utils.py') and a subdirectory (e.g. 'utils/') under the same parent can collide
    on the same note name and need disambiguation.
    """
    candidates = []
    for rel_path in file_rel_paths:
        filename = os.path.basename(rel_path)
        stem, _ext = os.path.splitext(filename)
        candidates.append((("file", rel_path), stem, filename))
    for child_result in child_results:
        child_path = child_result["path"]
        dir_name = os.path.basename(child_path.rstrip(os.sep))
        candidates.append((("dir", child_path), dir_name, f"{dir_name}-dir"))

    resolved_stems = _assign_sibling_note_stems(candidates)

    file_note_paths = {
        rel_path: _vault_join(node_path, f"{resolved_stems[('file', rel_path)]}.md")
        for rel_path in file_rel_paths
    }
    child_note_paths = {
        child_result["path"]: _vault_join(node_path, f"{resolved_stems[('dir', child_result['path'])]}.md")
        for child_result in child_results
    }
    return file_note_paths, child_note_paths


def _build_contents_section(file_note_paths, child_note_paths):
    """Build a deterministic '## Contents' section linking every own file/subdirectory note.

    Link injection only catches literal mentions in the LLM-generated prose, which is unreliable —
    the root README prompt explicitly discourages listing every file, so relying on prose alone would
    leave the root note disconnected from its own children. This guarantees every note is reachable
    from its parent regardless of what the generated text happens to mention.
    """
    lines = []
    for rel_path, note_path in sorted(file_note_paths.items()):
        lines.append(f"- [{os.path.basename(rel_path)}]({note_path})")
    for child_path, note_path in sorted(child_note_paths.items()):
        dir_name = os.path.basename(child_path.rstrip(os.sep))
        lines.append(f"- [{dir_name}/]({note_path})")

    if not lines:
        return ""
    return "## Contents\n" + "\n".join(lines)


_CONTENTS_SECTION_MARKER = "\n## Contents\n"
_CONTENTS_LINE_PATTERN = re.compile(r"^- \[[^\]]*\]\([^)\s]+\)$")


def _strip_trailing_contents_section(text):
    """Remove a trailing machine-generated '## Contents' block from a stored directory note.

    Earlier versions appended the Contents section before caching the note, so a state file written by
    one of them would otherwise gain a second Contents block every time its note is reused (they are now
    appended after the fact, see 'summarize_directory_node'). Only the last such block is considered, and
    only when every non-empty line under it is a '- [alias](target)' entry — a '## Contents' heading the
    LLM wrote itself, with real prose beneath it, is left untouched. Idempotent, so it is safe to run on
    every read.
    """
    if not text:
        return text

    marker_index = text.rfind(_CONTENTS_SECTION_MARKER)
    if marker_index == -1:
        return text

    tail_lines = [line.strip() for line in text[marker_index + len(_CONTENTS_SECTION_MARKER):].splitlines()]
    tail_lines = [line for line in tail_lines if line]
    if not tail_lines or not all(_CONTENTS_LINE_PATTERN.match(line) for line in tail_lines):
        return text
    return text[:marker_index].rstrip()


_NOTE_LINK_PATTERN = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")


def _immediate_link_synonyms(file_note_paths, child_note_paths):
    """Map the bare names a node's own linking instructions actually showed the LLM (e.g.
    'x.component.html' or 'utils/', plus the same with a stray '.md' tacked on) to the resolved
    note path each one corresponds to.

    A bare basename/dirname is only safe to use as a synonym key at this immediate level: within a
    single directory, filenames and subdirectory names are guaranteed unique by the filesystem
    itself, so there's no risk of one file's name shadowing an unrelated one elsewhere in the tree.
    """
    synonyms = {}
    for rel_path, note_path in file_note_paths.items():
        normalized_rel_path = rel_path.replace(os.sep, "/")
        basename = os.path.basename(rel_path)
        synonyms[normalized_rel_path] = note_path
        synonyms[f"{normalized_rel_path}.md"] = note_path
        synonyms[basename] = note_path
        synonyms[f"{basename}.md"] = note_path
    for child_path, note_path in child_note_paths.items():
        normalized_child_path = child_path.replace(os.sep, "/").rstrip("/")
        dir_name = os.path.basename(child_path.rstrip(os.sep))
        synonyms[normalized_child_path] = note_path
        synonyms[f"{normalized_child_path}/"] = note_path
        synonyms[dir_name] = note_path
        synonyms[f"{dir_name}/"] = note_path
    return synonyms


def _descendant_link_synonyms(child_results):
    """Recursively map every file/subdirectory anywhere beneath (not just directly under) a node
    to its resolved note path, keyed only by its full repo-relative path (and that path with a
    stray '.md' appended) — never by a bare basename/dirname, which is only unambiguous among
    direct siblings and could otherwise misdirect a repair to the wrong file elsewhere in the tree.

    Needed because the LLM is only ever given exact link targets for a node's *immediate* children
    (see '_build_linking_instructions'); when its prose reaches deeper — e.g. describing a
    subdirectory's own internal files after reading about them in that subdirectory's summary — it
    has no assigned target to copy and reliably invents one from the file's real on-disk name/path
    instead, which '_repair_note_links' can then catch and correct using this map.
    """
    synonyms = {}
    for child_result in child_results:
        child_path = child_result.get("path")
        note_path = child_result.get("note_path")
        if child_path and note_path:
            normalized_child_path = child_path.replace(os.sep, "/").rstrip("/")
            synonyms[normalized_child_path] = note_path
            synonyms[f"{normalized_child_path}/"] = note_path
        for file_summary in child_result.get("file_summaries", []):
            rel_path = file_summary.get("path")
            file_note_path = file_summary.get("note_path")
            if rel_path and file_note_path:
                normalized_rel_path = rel_path.replace(os.sep, "/")
                synonyms[normalized_rel_path] = file_note_path
                synonyms[f"{normalized_rel_path}.md"] = file_note_path
        synonyms.update(_descendant_link_synonyms(child_result.get("children", [])))
    return synonyms


_BACKTICKED_LINK_PATTERN = re.compile(r"`(\[[^\]]*\]\([^)\s]+\))`")


def _strip_link_backticks(text):
    """Remove stray backticks the LLM sometimes wraps around a whole Markdown link (e.g.
    `` `[abc](abc.md)` ``), a habit carried over from backticking plain filenames/identifiers.
    Left alone, the backticks turn the link into a literal code span instead of a clickable link.
    """
    if not text:
        return text
    return _BACKTICKED_LINK_PATTERN.sub(r"\1", text)


def _repair_note_links(text, synonyms):
    """Rewrite '[alias](target)' Markdown links whose target is a known synonym for a note's
    real path (see '_immediate_link_synonyms'/'_descendant_link_synonyms') rather than the path
    itself, preserving the alias text. Links that are already correct, or whose target isn't a
    recognized synonym at all, are left untouched.
    """
    text = _strip_link_backticks(text)
    if not text or not synonyms:
        return text

    def _replace(match):
        alias, target = match.group(1), match.group(2)
        canonical = synonyms.get(target)
        if not canonical or canonical == target:
            return match.group(0)
        return f"[{alias}]({canonical})"

    return _NOTE_LINK_PATTERN.sub(_replace, text)


def _unlink_missing_note_links_in_text(text, live_note_paths):
    """Turn links to notes that don't exist into their plain alias text, returning (text, links removed).

    Only note links are considered: a target that isn't a '.md' vault path, or that is an external URL or
    a bare anchor, is left exactly as written.
    """
    if not text:
        return text, 0

    removed = 0

    def _replace(match):
        nonlocal removed
        alias, target = match.group(1), match.group(2)
        if target in live_note_paths or "://" in target or target.startswith("#") or not target.lower().endswith(".md"):
            return match.group(0)
        removed += 1
        return alias or target

    return _NOTE_LINK_PATTERN.sub(_replace, text), removed


def _unlink_missing_note_links(node, live_note_paths):
    """Strip links to notes that no longer exist from every note in the tree, returning how many went.

    The last line of defence against a deleted or renamed file leaving traces behind. A directory note
    reused from cache can still contain a prose link to a note that has since gone: '_repair_note_links'
    only rewrites targets it recognizes as a synonym for a note that exists, and deliberately leaves
    anything else alone, so a link to a note that was removed outright survives it. Rather than leave an
    unresolvable link in the vault, the link is dissolved into the text it was wrapping.

    'live_note_paths' is the set of note paths the current run actually produces (the keys
    'collect_vault_files' would return), so this is only ever run once the whole tree is summarized.
    """
    if not node:
        return 0

    node["summary"], total = _unlink_missing_note_links_in_text(node.get("summary"), live_note_paths)
    for file_summary in node.get("file_summaries", []):
        file_summary["summary"], removed = _unlink_missing_note_links_in_text(file_summary.get("summary"), live_note_paths)
        total += removed
    for child in node.get("children", []):
        total += _unlink_missing_note_links(child, live_note_paths)
    return total


def _build_linking_instructions(file_note_paths, file_symbols, child_note_paths, documentation_language=None, repo_path=None, doctype=None):
    """Build a prompt block telling the LLM which notes it may link to and how, so IT decides placement and phrasing.

    A blind regex/mention-matching pass over the generated text can't tell whether a match is actually
    relevant, so it either over-links generic words or misses paraphrased mentions entirely. Handing the
    LLM the exact note targets (plus permission to reuse links already present in the child summaries it's
    given, which may point deeper into the tree than this directory's own immediate contents) lets it place
    links only where they make sense and propagate deep links upward through the hierarchy naturally.
    """
    target_lines = []
    for rel_path, note_path in sorted(file_note_paths.items()):
        symbols = file_symbols.get(rel_path) or []
        symbols_suffix = f" — documents: {', '.join(symbols)}" if symbols else ""
        target_lines.append(f"- {os.path.basename(rel_path)} -> {note_path}{symbols_suffix}")
    for child_path, note_path in sorted(child_note_paths.items()):
        dir_name = os.path.basename(child_path.rstrip(os.sep))
        target_lines.append(f"- {dir_name}/ -> {note_path}")

    if not target_lines:
        return ""

    return render_prompt(
        load_prompt_template("doc_tree", "linking_instructions", repo_path=repo_path, doctype=doctype),
        LINK_TARGETS="\n".join(target_lines),
        LANGUAGE_INSTRUCTION=build_output_language_instruction(documentation_language),
    )


def collect_vault_files(node):
    """Flatten a summarized directory tree into a dict of {vault_relative_path: markdown_content} for file and directory notes."""
    vault_files = {}
    if not node:
        return vault_files

    for file_summary in node.get("file_summaries", []):
        note_path = file_summary.get("note_path")
        if note_path:
            vault_files[note_path] = file_summary.get("summary", "")

    own_note_path = node.get("note_path")
    if own_note_path:
        vault_files[own_note_path] = node.get("summary", "")

    for child in node.get("children", []):
        vault_files.update(collect_vault_files(child))

    return vault_files


def _flatten_file_entries(node):
    """Collect every (rel_path, content) file entry anywhere in the tree, recursively.

    'build_directory_tree' groups each file under exactly one directory node, so this cannot yield
    the same rel_path twice.
    """
    entries = list(_extract_file_entries(node))
    for child in node.get("children", []):
        entries.extend(_flatten_file_entries(child))
    return entries


def _discard_vanished_nodes(state_store: DocTreeStateStore, repo_path):
    """Prune the state entries whose path no longer exists in the freshly cloned repository, and return
    them keyed by path.

    Existence is tested against the clone on disk rather than against the tree being documented, because
    a node missing from the tree has not necessarily been deleted — it may have been excluded by a changed
    'ignore_items'/'include_items', or skipped by 'select_key_files' as binary/hidden. Those entries are
    still valid and keep their cached documentation; only paths that are genuinely gone from the
    repository are dropped. State keys come from 'os.path.relpath(file_path, repo_path)', so they map back
    onto the clone one-for-one, and the repository root key '.' resolves to 'repo_path' itself.

    Called before any documentation is generated, so that a run which fails part-way still leaves the
    store free of dead entries, and so the entries it removes are available to '_resolve_file_documentation_batch'
    as the pool of candidates a renamed file can inherit its documentation from.
    """
    vanished = [
        node_path for node_path in state_store.node_paths()
        if not os.path.exists(os.path.join(repo_path, node_path))
    ]
    removed = state_store.discard_node_states(vanished)
    if removed:
        removed_paths = sorted(removed)
        logger.info(
            "Pruned %d cached node(s) no longer present in the repository (%s%s)",
            len(removed_paths), ", ".join(removed_paths[:5]), ", ..." if len(removed_paths) > 5 else "",
        )
    return removed


def _index_moved_file_documentation(moved_candidates, documentation_language_key, doctype_key):
    """Index just-pruned file entries by content hash, so a file that was renamed or moved rather than
    deleted can inherit the documentation already generated for its old path instead of costing a fresh
    LLM call.

    Only entries that would have been a valid cache hit at their old path qualify — a file node, real
    (non-failed) documentation, and the same documentation language and doctype as this run. Candidates
    are indexed in sorted path order so that two removed files with identical content resolve to the same
    winner on every run.
    """
    index = {}
    for old_path in sorted(moved_candidates or {}):
        entry = moved_candidates[old_path] or {}
        content_hash = entry.get("content_hash")
        documentation = entry.get("documentation")
        if (
            entry.get("node_type") != "file"
            or not content_hash
            or not documentation
            or is_failed_documentation(documentation)
            or entry.get("documentation_language") != documentation_language_key
            or entry.get("doctype") != doctype_key
        ):
            continue
        index.setdefault(content_hash, (old_path, entry))
    return index


def _retarget_documentation(documentation, old_rel_path, new_rel_path):
    """Rewrite a moved file's documentation to name the path it now lives at.

    The file prompt puts the path into the prose twice ("Analyze the file '<path>'" and "File path:
    <path>", see 'resources/prompts/general/file_documentation.prompt'), so documentation inherited by a
    renamed file would otherwise keep naming the file it was originally generated for. Both spellings of
    the repository-relative path are replaced (forward-slash and the platform separator), followed by the
    bare basename — skipped when the basename didn't change, which is the case for the whole subtree of a
    renamed directory. Each match is guarded on both sides so 'util.py' is never rewritten inside
    'myutil.py' or 'util.pyc'.

    Prose that refers to the file without spelling its name out ("the util module") is not caught, and
    keeps the old wording until the file's content changes and its documentation is regenerated for real.
    """
    if not documentation or not isinstance(documentation, str):
        return documentation

    replacements = []
    for old_variant, new_variant in (
        (old_rel_path.replace(os.sep, "/"), new_rel_path.replace(os.sep, "/")),
        (old_rel_path.replace("/", os.sep), new_rel_path.replace("/", os.sep)),
        (os.path.basename(old_rel_path), os.path.basename(new_rel_path)),
    ):
        if old_variant != new_variant and (old_variant, new_variant) not in replacements:
            replacements.append((old_variant, new_variant))

    for old_variant, new_variant in replacements:
        documentation = re.sub(
            rf"(?<![\w./\\-]){re.escape(old_variant)}(?![\w])",
            lambda _match, value=new_variant: value,
            documentation,
        )
    return documentation


def _resolve_file_documentation_batch(
    directory_tree,
    repo_path,
    state_store: DocTreeStateStore,
    force_full_generation: bool,
    documentation_language: Optional[str],
    documentation_language_key: str,
    doctype: Optional[str] = None,
    doctype_key: Optional[str] = None,
    moved_candidates: Optional[dict] = None,
):
    """Generate (or reuse cached) documentation for every file in the whole repository in a single pass.

    Doing this once up front, across the entire tree, rather than one directory at a time inside
    'summarize_directory_node', matters because most real repositories spread their files across many
    small directories — parallelizing only within each directory's own files rarely has enough files at
    once to be worth a thread pool, so almost all generation would still happen one file after another.
    Flattening first means a repository-wide batch of pending files is what gets parallelized, regardless
    of how thinly they're spread across directories. State-store writes stay confined to this single
    calling thread, after the parallel batch completes, so DocTreeStateStore never has to be thread-safe.

    Files whose generation failed are still returned in the result — the tree needs something in their
    place — but are not written to the state store, and a stored failure from an older run counts as a
    cache miss, so a transient LLM error costs those files one extra run rather than a permanent entry.

    'moved_candidates' is the entries '_discard_vanished_nodes' just pruned. Since the cache is keyed by
    path, a renamed or moved file is a miss at its new path even though its content is untouched; matching
    the pruned entries by content hash turns that miss back into a reuse, so renaming a file — or a whole
    directory — costs no LLM calls at all rather than re-documenting everything under it.
    """
    valid_entries = [
        (rel_path, content) for rel_path, content in _flatten_file_entries(directory_tree)
        if isinstance(content, str) and content.strip()
    ]
    moved_index = {} if force_full_generation else _index_moved_file_documentation(moved_candidates, documentation_language_key, doctype_key)

    resolved = {}
    pending = []
    for rel_path, content in valid_entries:
        file_hash = _hash_text(content)
        existing_file_state = None if force_full_generation else state_store.get_node_state(rel_path)
        moved_from = moved_index.get(file_hash)
        if (
            not force_full_generation
            and existing_file_state
            and existing_file_state.get("content_hash") == file_hash
            and existing_file_state.get("documentation_language") == documentation_language_key
            and existing_file_state.get("doctype") == doctype_key
            and existing_file_state.get("documentation")
            and not is_failed_documentation(existing_file_state.get("documentation"))
        ):
            resolved[rel_path] = (file_hash, existing_file_state.get("documentation"), existing_file_state.get("symbols") or [])
        elif moved_from:
            old_path, moved_entry = moved_from
            logger.info("Reusing the documentation of %s for moved/renamed file %s (identical content)", old_path, rel_path)
            resolved[rel_path] = (
                file_hash,
                _retarget_documentation(moved_entry.get("documentation"), old_path, rel_path),
                moved_entry.get("symbols") or [],
            )
        else:
            pending.append((rel_path, content, file_hash))

    def _generate(pending_item):
        rel_path, content, file_hash = pending_item
        file_summary, symbols = generate_file_documentation(rel_path, content, repo_path=repo_path, documentation_language=documentation_language, doctype=doctype)
        return rel_path, file_hash, file_summary, symbols

    if len(pending) > PARALLEL_FILE_DOC_THRESHOLD:
        with ThreadPoolExecutor(max_workers=min(len(pending), MAX_FILE_DOC_WORKERS)) as executor:
            for rel_path, file_hash, file_summary, symbols in executor.map(_generate, pending):
                resolved[rel_path] = (file_hash, file_summary, symbols)
    else:
        for pending_item in pending:
            rel_path, file_hash, file_summary, symbols = _generate(pending_item)
            resolved[rel_path] = (file_hash, file_summary, symbols)

    for rel_path, (file_hash, file_summary, symbols) in resolved.items():
        if is_failed_documentation(file_summary):
            logger.warning(
                "Documentation for %s could not be generated; not caching the failure, so the next run retries this file",
                rel_path,
            )
            state_store.discard_node_state(rel_path)
            continue
        state_store.set_node_state(
            rel_path,
            "file",
            file_hash,
            _hash_text(file_summary or ""),
            file_summary,
            file_summary,
            symbols=symbols,
            documentation_language=documentation_language_key,
            doctype=doctype_key,
        )

    return resolved


def summarize_directory_node(
    node,
    repo_path,
    file_doc_cache: dict,
    max_batch_chars: int = 24000,
    repo_key: Optional[str] = None,
    state_store: Optional[DocTreeStateStore] = None,
    force_full_generation: bool = False,
    documentation_language: Optional[str] = None,
    include_diagrams: Optional[list] = None,
    doctype: Optional[str] = None,
):
    """Recursively build directory documentation from file-level documentation and child-directory summaries.

    Linking is LLM-driven rather than a post-hoc regex pass: each directory's prompt is given the exact
    note path for each of its own files/subdirectories (plus the key symbols each file documents), and is
    instructed to insert Obsidian links itself wherever a mention is actually relevant. Because the child
    summaries are included as prompt content, a directory can also see links its children already embedded
    (which may reach deeper into the tree than its own immediate contents) and reuse them directly — so a
    link to a leaf file placed two levels down naturally propagates upward as ancestors write about it.

    'documentation_language' is an ISO 639-1 code (e.g. 'de') controlling the natural language of the generated
    documentation; it is part of the per-file cache key so switching languages between runs regenerates
    file documentation instead of incorrectly reusing a previous run's cached text in the old language.

    'file_doc_cache' is '_resolve_file_documentation_batch's output for the *entire* repository, computed
    once by the caller before recursion starts — every file anywhere in the tree has already been
    generated (in parallel, where there was enough pending work to justify it) or resolved from cache by
    the time any node runs, so this function only ever looks its own files up here rather than generating
    them itself.

    'include_diagrams' is the request's list of 'model.DiagramType' values ('COMPONENT'/'SEQUENCE', both,
    or empty/None for no diagram) controlling which Mermaid diagram(s), if any, the directory/repository
    prompts are told to include alongside their textual description; it is folded into the directory-level
    cache key (see 'directory_documentation_hash' below) so changing it between runs regenerates the note
    even though the underlying file/child summaries themselves haven't changed.

    'doctype' selects which prompt set drives directory/repository summarization (see
    'docgen.prompt_loader.resolve_doctype'); like 'include_diagrams', it is folded into the directory-level
    cache key so switching doctypes regenerates every note even if the underlying file/child summaries
    (already regenerated for the new doctype by '_resolve_file_documentation_batch') happen to be unchanged.

    A directory with no files of its own and exactly one subdirectory (e.g. 'src/main/java' holding only
    'abc/') is a pass-through: it has nothing to say that its one subdirectory doesn't already say, so it
    borrows that subdirectory's summary, hash, and note path verbatim instead of spending an LLM call and a
    duplicate note on it — see 'is_pass_through_directory' below. This is skipped for the repository root,
    which always gets its own polished README regardless of how the top level is shaped.
    """
    if state_store is None:
        state_store = DocTreeStateStore(repo_key or repo_path, storage_dir=DEFAULT_DOC_TREE_STATE_DIR)

    node_path = node.get("path", ".")
    file_entries = _extract_file_entries(node)

    valid_file_entries = [
        (rel_path, content) for rel_path, content in file_entries
        if isinstance(content, str) and content.strip()
    ]

    logger.info(
        "Summarizing directory '%s' (%d own file(s), %d subdirectory/subdirectories)",
        node_path, len(valid_file_entries), len(node.get("children", [])),
    )

    file_summaries = []
    file_documentation_parts = []
    file_symbols = {}
    for rel_path, _content in valid_file_entries:
        file_hash, file_summary, symbols = file_doc_cache[rel_path]
        file_symbols[rel_path] = symbols
        file_summaries.append({"path": rel_path, "summary": file_summary, "hash": file_hash, "symbols": symbols})
        file_documentation_parts.append(f"File: {rel_path}\n{file_summary}")

    child_results = []
    for child in sorted(node.get("children", []), key=lambda child_node: child_node["path"]):
        child_result = summarize_directory_node(
            child,
            repo_path,
            file_doc_cache,
            max_batch_chars=max_batch_chars,
            repo_key=repo_key,
            state_store=state_store,
            force_full_generation=force_full_generation,
            documentation_language=documentation_language,
            include_diagrams=include_diagrams,
            doctype=doctype,
        )
        child_results.append(child_result)

    # A directory with no files of its own and exactly one subdirectory contributes nothing beyond what
    # that subdirectory already says, so its "documentation" is just that subdirectory's, verbatim — no
    # LLM call, no separate note. This is the only pass-through case: with 0 or 2+ children there's a real
    # decision (empty vs. which of several subdirectories) worth writing about, so those still get one.
    is_pass_through_directory = node_path != "." and not valid_file_entries and len(child_results) == 1

    resolvable_child_results = [child_result for child_result in child_results if not child_result.get("is_pass_through")]
    file_note_paths, child_note_paths = _resolve_note_paths(
        node_path,
        [file_summary["path"] for file_summary in file_summaries],
        resolvable_child_results,
    )
    for child_result in child_results:
        if child_result.get("is_pass_through"):
            child_note_paths[child_result["path"]] = child_result["note_path"]
    for file_summary in file_summaries:
        file_summary["note_path"] = file_note_paths[file_summary["path"]]
    for child_result in child_results:
        child_result["note_path"] = child_note_paths[child_result["path"]]

    file_documentation = "\n\n".join(file_documentation_parts) if file_documentation_parts else ""

    if is_pass_through_directory:
        only_child = child_results[0]
        logger.info(
            "Directory '%s': pass-through (no own files, only subdirectory '%s') — reusing its documentation instead of generating a new one",
            node_path, os.path.basename(only_child["path"].rstrip(os.sep)),
        )
        node_summary = only_child.get("summary", "")
        directory_documentation_hash = only_child.get("hash", "")
    else:
        child_summaries = []
        for child_result in child_results:
            child_summaries.append(f"Subdirectory: {child_result['path']}\n{child_result['summary']}")

        directory_documentation_parts = []
        for file_summary in file_summaries:
            directory_documentation_parts.append(file_summary["summary"])
        for child_result in child_results:
            directory_documentation_parts.append(child_result.get("summary", ""))
        directory_documentation = "\n\n".join(filter(None, directory_documentation_parts)) if directory_documentation_parts else ""
        include_diagrams_key = sorted({diagram_type.upper() for diagram_type in (include_diagrams or [])})
        doctype_key = resolve_doctype(doctype)
        directory_documentation_hash = _hash_text(f"{directory_documentation}\ninclude_diagrams={include_diagrams_key}\ndoctype={doctype_key}")

        link_synonyms = _immediate_link_synonyms(file_note_paths, child_note_paths)
        link_synonyms.update(_descendant_link_synonyms(child_results))

        existing_directory_state = None if force_full_generation else state_store.get_node_state(node_path)
        if (
            not force_full_generation
            and existing_directory_state
            and existing_directory_state.get("content_hash") == directory_documentation_hash
            and existing_directory_state.get("summary")
            and not is_failed_documentation(existing_directory_state.get("summary"))
        ):
            # Link repair runs on a reused note too, not just a freshly generated one: a note whose text
            # is unchanged can still be pointing at a note path that has moved since (a renamed sibling,
            # or a stem that stopped colliding), and re-running the same rewrite the fresh branch does
            # re-points it for free.
            node_summary_body = _repair_note_links(_strip_trailing_contents_section(existing_directory_state.get("summary")), link_synonyms)
        else:
            linking_instructions = _build_linking_instructions(file_note_paths, file_symbols, child_note_paths, documentation_language, repo_path, doctype)

            prompt_parts = []
            if file_documentation:
                prompt_parts.append(f"Full documentation of this directory's own files:\n{file_documentation}")
            if child_summaries:
                prompt_parts.append("Child directory summaries:\n" + "\n\n".join(child_summaries))

            additional_context = "\n\n".join(filter(None, [linking_instructions.strip(), "\n\n".join(prompt_parts)]))

            if node_path == ".":
                if prompt_parts:
                    summary_prompt = render_prompt(
                        load_shared_prompt_template("repository_documentation", repo_path=repo_path, doctype=doctype),
                        ADDITIONAL_CONTEXT=additional_context,
                        LANGUAGE_INSTRUCTION=build_output_language_instruction(documentation_language),
                        MERMAID_DIAGRAM=build_mermaid_diagram_instruction(include_diagrams, "repository", repo_path=repo_path, doctype=doctype),
                    )
                else:
                    summary_prompt = "No content available for this repository."
            elif prompt_parts:
                summary_prompt = render_prompt(
                    load_prompt_template("doc_tree", "directory_documentation", repo_path=repo_path, doctype=doctype),
                    NODE_PATH=node_path,
                    ADDITIONAL_CONTEXT=additional_context,
                    LANGUAGE_INSTRUCTION=build_output_language_instruction(documentation_language),
                    MERMAID_DIAGRAM=build_mermaid_diagram_instruction(include_diagrams, "directory", repo_path=repo_path, doctype=doctype),
                )
            else:
                summary_prompt = "No content available for this directory."

            logger.info(
                "Directory '%s': writing final documentation note (prompt ~%d chars)",
                node_path, len(summary_prompt),
            )
            node_summary_body = summarize_text_with_llm(summary_prompt, f"Summarize this directory ({node_path})") if summary_prompt else "No content available for this directory."
            logger.info("Directory '%s': final documentation note ready (%d chars)", node_path, len(node_summary_body or ""))
            node_summary_body = _repair_note_links(node_summary_body, link_synonyms)

        if is_failed_documentation(node_summary_body):
            logger.warning(
                "Documentation for directory '%s' could not be generated; not caching the failure, so the next run retries this directory",
                node_path,
            )
            state_store.discard_node_state(node_path)
        else:
            state_store.set_node_state(
                node_path,
                "directory",
                directory_documentation_hash,
                _hash_text(node_summary_body or ""),
                node_summary_body,
                node_summary_body,
            )

        # The Contents section is appended after the note is stored, and outside the cache decision
        # above, so that only the generated prose is ever cached. It is derived entirely from the note
        # paths resolved for this run, so rebuilding it every time is free — and it means a directory
        # whose own prose was reused from cache still gets a Contents list that matches the tree as it
        # is now, instead of replaying one that still links a file that has since been deleted or renamed.
        contents_section = _build_contents_section(file_note_paths, child_note_paths)
        node_summary = f"{node_summary_body}\n\n{contents_section}" if contents_section else node_summary_body

    return {
        "path": node_path,
        "note_path": child_results[0]["note_path"] if is_pass_through_directory else ("README.md" if node_path == "." else None),
        "file_summaries": file_summaries,
        "file_documentation": file_documentation,
        "_file_entries": file_entries,
        "summary": node_summary,
        "children": child_results,
        "files": [rel_path for rel_path, _ in file_entries if isinstance(rel_path, str)],
        "hash": directory_documentation_hash,
        "is_pass_through": is_pass_through_directory,
    }




def print_directory_tree(node, indent: str = ""):
    """Pretty-print the directory tree structure using the logger."""
    if not node:
        logger.info(f"{indent}(empty)")
        return

    # Log current directory
    logger.info(f"{indent}📁 {node.get('path', '.')}/")

    # Log files in the current directory
    files = node.get("files", [])
    for file_entry in files:
        if isinstance(file_entry, dict):
            file_path = file_entry.get("path", "unknown")
        elif isinstance(file_entry, (tuple, list)) and len(file_entry) >= 1:
            file_path = file_entry[0]
        else:
            file_path = str(file_entry)
        logger.info(f"{indent}  📄 {file_path}")

    # Recursively log child directories
    for child in node.get("children", []):
        print_directory_tree(child, indent + "  ")

async def generate_doc_hierachical_processing(request: GenerateDocsRequest):
    """Generate documentation for a repository using recursive directory-based clustering.

    Beyond the existing per-file/per-directory hash cache ('DocTreeStateStore'), this also keeps the
    latest full result for the (repository URL, branch) pair ('DocResultStore'). Before doing any
    cloning, the remote's current commit is checked (see 'resolve_remote_commit_id') — if it matches what
    the stored result was generated from, and the request's generation-affecting parameters haven't
    changed either (see '_generation_params_key'), that stored result is returned as-is, with no clone and
    no LLM calls at all. 'request.regenerate' skips this entirely and throws away all prior state (both
    stores) for this repository/branch before generating fresh.

    Neither cache ever records a failed generation: a note that failed is left out of 'DocTreeStateStore',
    and a result containing one is not written to 'DocResultStore' at all. A repeat request therefore
    retries just the failed notes and reuses everything else, without needing 'regenerate' — which would
    throw away the successful notes too.

    Files and directories that have disappeared from the repository since the last run leave nothing
    behind: their cache entries are pruned up front ('_discard_vanished_nodes'), no note is produced for
    them, and any link left pointing at one is dissolved before the result is returned
    ('_unlink_missing_note_links'). A file that was renamed or moved rather than deleted is matched back
    to its pruned entry by content hash and inherits its documentation, so a rename costs no LLM calls.
    """
    logger.info("Received clustering-based documentation request")
    try:
        branch = getattr(request, "branch", None)
        repo_key = _repo_branch_key(request.url, branch)
        force_full_generation = bool(getattr(request, "regenerate", False))
        params_key = _generation_params_key(request)

        result_store = DocResultStore(storage_dir=DEFAULT_DOC_TREE_STATE_DIR)
        clone_url = build_authenticated_clone_url(request.url, token=getattr(request, "token", None))

        if force_full_generation:
            logger.info("regenerate=True: discarding stored state/result for %s (branch %s)", request.url, branch or "<default>")
            result_store.clear(repo_key)
            DocTreeStateStore.clear(repo_key, storage_dir=DEFAULT_DOC_TREE_STATE_DIR)
        else:
            remote_commit = resolve_remote_commit_id(clone_url, branch)
            cached_result = result_store.get(repo_key)
            if (
                remote_commit
                and cached_result
                and cached_result.get("commit_id") == remote_commit
                and cached_result.get("params_key") == params_key
            ):
                logger.info(
                    "No new commits for %s (branch %s) since last run (commit %s); returning stored result",
                    request.url, branch or "<default>", remote_commit,
                )
                return cached_result["result"]

        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_name = request.url.split("/")[-1].replace(".git", "")
            repo_path = os.path.join(temp_dir, repo_name)
            logger.info("Cloning repository %s into %s", request.url, repo_path)

            try:
                commit_id = clone_repository_at_branch(clone_url, repo_path, branch=branch)
            except GitCommandError as git_error:
                logger.error("Git clone failed: %s", str(git_error))
                raise HTTPException(status_code=400, detail=f"Failed to clone repository: {str(git_error)}")
            except Exception as clone_error:
                logger.error("Unexpected error during cloning: %s", str(clone_error))
                raise HTTPException(status_code=500, detail=f"Error cloning repository: {str(clone_error)}")

            structure = analyze_repository_structure(repo_path)
            if structure is None:
                raise HTTPException(status_code=500, detail="Failed to analyze repository structure")

            selected_files = select_key_files(
                structure,
                repo_path,
                ignore_items=getattr(request, "ignore_items", None),
                include_items=getattr(request, "include_items", None),
            )
            if selected_files is None:
                selected_files = []

            if not selected_files:
                raise HTTPException(status_code=400, detail="No processable files found in the repository")

            state_store = DocTreeStateStore(repo_key=repo_key, storage_dir=DEFAULT_DOC_TREE_STATE_DIR)
            moved_candidates = {} if force_full_generation else _discard_vanished_nodes(state_store, repo_path)
            directory_tree = build_directory_tree(selected_files, repo_path)
            print_directory_tree(directory_tree)

            documentation_language = getattr(request, "documentation_language", None)
            documentation_language_key = (documentation_language or "en").strip().lower()
            doctype = getattr(request, "doctype", None)
            doctype_key = resolve_doctype(doctype)
            file_doc_cache = _resolve_file_documentation_batch(
                directory_tree,
                repo_path,
                state_store,
                force_full_generation,
                documentation_language,
                documentation_language_key,
                doctype=doctype,
                doctype_key=doctype_key,
                moved_candidates=moved_candidates,
            )

            summarized_tree = summarize_directory_node(
                directory_tree,
                repo_path,
                file_doc_cache,
                repo_key=repo_key,
                state_store=state_store,
                force_full_generation=force_full_generation,
                documentation_language=documentation_language,
                include_diagrams=getattr(request, "include_diagrams", None),
                doctype=doctype,
            )
            vault_files = collect_vault_files(summarized_tree)
            unlinked = _unlink_missing_note_links(summarized_tree, set(vault_files))
            if unlinked:
                logger.info(
                    "Dissolved %d link(s) to notes that no longer exist (their files were deleted or renamed since the linking note was written)",
                    unlinked,
                )
                vault_files = collect_vault_files(summarized_tree)
            result = {
                "documentation": summarized_tree.get("summary", ""),
                "tree": summarized_tree,
                "vault_files": vault_files,
            }
            failed_notes = sorted(path for path, content in vault_files.items() if is_failed_documentation(content))
            if failed_notes:
                logger.warning(
                    "Not storing the result for %s (branch %s) at commit %s: %d of %d note(s) could not be generated (%s%s). "
                    "The next run regenerates exactly those, reusing the cached state of every other node.",
                    request.url, branch or "<default>", commit_id, len(failed_notes), len(vault_files),
                    ", ".join(failed_notes[:5]), ", ..." if len(failed_notes) > 5 else "",
                )
            else:
                result_store.set(repo_key, commit_id=commit_id, params_key=params_key, result=result)
            return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in clustering summarization for %s", request.url)
        raise HTTPException(status_code=500, detail=f"Error generating clustered documentation: {str(exc)}")


__all__ = [
    "build_directory_batches",
    "build_directory_tree",
    "collect_vault_files",
    "generate_doc_hierachical_processing",
    "summarize_directory_node",
]