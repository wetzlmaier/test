import json
import os
import re
from typing import Optional

from docgen.config import DEFAULT_DOCTYPE, logger, prompts_root_dir, resources_dir

TYPE_PROMPTS_SUBDIR = "types"
DEFAULT_FILE_TYPE_PROMPT_NAME = "default"
DOCGEN_DIRNAME = ".docgen"
REPO_PROMPTS_DIRNAME = "prompts"

DEFAULT_DOCUMENTATION_LANGUAGE_CODE = "en"
LANGUAGE_CODES_PATH = os.path.join(resources_dir, "language_codes.json")


def resolve_doctype(doctype: Optional[str] = None) -> str:
    """Normalize a requested 'doctype' to the value actually used to pick a prompt folder: the given
    value, trimmed, or 'DEFAULT_DOCTYPE' if none was given (or it was blank).

    Centralized so every cache key and prompt lookup that cares about 'doctype' agrees on the same
    normalized value — e.g. an omitted 'doctype' and one explicitly set to the default's name must hash
    identically for 'DocResultStore'/'DocTreeStateStore' cache keys to reuse each other's results.
    """
    normalized = (doctype or "").strip()
    return normalized or DEFAULT_DOCTYPE


def _doctype_fallback_chain(doctype: Optional[str] = None) -> list:
    """The ordered list of doctypes to try a prompt file under: the requested (or default) doctype, then
    'DEFAULT_DOCTYPE' as a base to inherit from — deduplicated, so a request for the default doctype
    itself (explicitly or via omission) doesn't check the same folder twice.

    This is what lets a doctype ship only the handful of prompts it actually wants to customize (e.g. just
    'doc_tree/directory_documentation.prompt') and silently inherit everything else — every other prompt,
    every other file-type instruction, every diagram prompt — from 'DEFAULT_DOCTYPE' ('general' unless
    overridden), rather than needing to be a complete, self-contained copy of it.
    """
    resolved_doctype = resolve_doctype(doctype)
    if resolved_doctype == DEFAULT_DOCTYPE:
        return [resolved_doctype]
    return [resolved_doctype, DEFAULT_DOCTYPE]


def _resolve_template_path(rel_template_path: str, repo_path: Optional[str] = None, doctype: Optional[str] = None) -> str:
    """Resolve a template's relative path (e.g. 'diagrams/component_directory.prompt') against, in order:
    the requested doctype's per-repository override, the requested doctype's built-in copy, the base
    'DEFAULT_DOCTYPE' doctype's per-repository override, and finally 'DEFAULT_DOCTYPE's built-in copy —
    the first one that actually exists on disk wins.

    A repository being documented can override any prompt belonging to a given doctype by shipping the
    same relative path under its own '.docgen/prompts/<doctype>/' folder (e.g.
    '.docgen/prompts/company/diagrams/component_directory.prompt' overrides
    '<prompts_root_dir>/company/diagrams/component_directory.prompt' when 'doctype' is 'company') — a
    repository can define a doctype of its own that doesn't exist in '<prompts_root_dir>' at all (e.g.
    'someother'). Neither a repository-defined doctype nor a server-side one needs to be complete: any
    prompt it doesn't ship is inherited from 'DEFAULT_DOCTYPE' instead (see '_doctype_fallback_chain').
    If nothing in the fallback chain has the file either, the requested doctype's own built-in path is
    returned so the resulting 'FileNotFoundError' points at the most relevant location.
    """
    for candidate_doctype in _doctype_fallback_chain(doctype):
        if repo_path:
            override_path = os.path.join(repo_path, DOCGEN_DIRNAME, REPO_PROMPTS_DIRNAME, candidate_doctype, rel_template_path)
            if os.path.isfile(override_path):
                return override_path
        built_in_path = os.path.join(prompts_root_dir, candidate_doctype, rel_template_path)
        if os.path.isfile(built_in_path):
            return built_in_path
    return os.path.join(prompts_root_dir, resolve_doctype(doctype), rel_template_path)


def load_prompt_template(module: str, name: str, repo_path: Optional[str] = None, doctype: Optional[str] = None) -> str:
    """Load a prompt template file '<module>/<name>.prompt', from the active doctype's folder or, if the
    repository being documented ships its own override for that doctype, from
    '<repo_path>/.docgen/prompts/<doctype>/'.

    'module' groups templates by the part of the application that uses them, e.g. 'doc_tree' for the
    hierarchical clustering flow or 'doc_kb' for the knowledge-base flow.
    """
    template_path = _resolve_template_path(os.path.join(module, f"{name}.prompt"), repo_path, doctype)
    with open(template_path, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def load_shared_prompt_template(name: str, repo_path: Optional[str] = None, doctype: Optional[str] = None) -> str:
    """Load a prompt template file '<name>.prompt' that isn't scoped to a single flow, from the active
    doctype's folder or, if the repository being documented ships its own override for that doctype, from
    '<repo_path>/.docgen/prompts/<doctype>/'.

    Used for templates like file documentation and the polished repository summary, which are reused
    by both the hierarchical clustering flow and the knowledge-base flow.
    """
    template_path = _resolve_template_path(f"{name}.prompt", repo_path, doctype)
    with open(template_path, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def render_prompt(template: str, **placeholders) -> str:
    """Substitute '{{PLACEHOLDER}}' (or '{{ PLACEHOLDER }}', whitespace around the name is optional) tokens
    in a prompt template with the given values."""
    rendered = template
    for key, value in placeholders.items():
        pattern = re.compile(r"\{\{\s*" + re.escape(key) + r"\s*\}\}")
        replacement = "" if value is None else str(value)
        rendered = pattern.sub(lambda _match, _replacement=replacement: _replacement, rendered)
    return rendered


def _file_type_prompt_stem(rel_path: str) -> Optional[str]:
    """Return the file extension (without the leading dot, lowercased) used to pick a file-type prompt file."""
    _, ext = os.path.splitext(rel_path)
    return ext[1:].lower() if ext else None


def load_file_type_instructions(rel_path: str, repo_path: Optional[str] = None, doctype: Optional[str] = None) -> str:
    """Load file-type-specific documentation instructions for rel_path, for the given doctype.

    Resolution order (each of the two steps below internally follows the repo-override-then-built-in,
    doctype-then-'DEFAULT_DOCTYPE' chain described in '_resolve_template_path'):
      1. The extension-specific 'types/<ext>.prompt', anywhere in the fallback chain — lets a specific
         repository or doctype customize how a given language gets documented (e.g. a house style for
         Java files) without needing to touch anything else.
      2. 'types/default.prompt', anywhere in the fallback chain — generic fallback for unrecognized or
         extensionless files, tried only once no extension-specific prompt was found anywhere above.
    """
    stem = _file_type_prompt_stem(rel_path)

    candidate_paths = []
    if stem:
        candidate_paths.append(_resolve_template_path(os.path.join(TYPE_PROMPTS_SUBDIR, f"{stem}.prompt"), repo_path, doctype))
    candidate_paths.append(_resolve_template_path(os.path.join(TYPE_PROMPTS_SUBDIR, f"{DEFAULT_FILE_TYPE_PROMPT_NAME}.prompt"), repo_path, doctype))

    for candidate_path in candidate_paths:
        if os.path.isfile(candidate_path):
            with open(candidate_path, "r", encoding="utf-8") as handle:
                return handle.read().strip()

    resolved_doctype = resolve_doctype(doctype)
    raise FileNotFoundError(
        f"No file-type prompt found for '{rel_path}' and no default.prompt available under "
        f"{os.path.join(prompts_root_dir, resolved_doctype, TYPE_PROMPTS_SUBDIR)} for doctype '{resolved_doctype}'"
    )


def _load_language_names() -> dict:
    """Load the language-code -> language-name mapping used to build the output-language instruction."""
    with open(LANGUAGE_CODES_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_output_language_instruction(documentation_language: Optional[str]) -> str:
    """Build the '{{LANGUAGE_INSTRUCTION}}' value telling the LLM which natural language to write in.

    'en' (the default) produces an empty string, so English output requires no extra instruction. Any
    other recognized ISO 639-1 code (looked up in language_codes.json) produces
    'The output must be in <Language> language.'. An unrecognized code is logged and ignored (treated
    like the default) rather than failing the whole documentation request over a typo'd language code.
    """
    code = (documentation_language or DEFAULT_DOCUMENTATION_LANGUAGE_CODE).strip().lower()
    if code == DEFAULT_DOCUMENTATION_LANGUAGE_CODE:
        return ""

    language_name = _load_language_names().get(code)
    if not language_name:
        logger.warning("Unknown documentation_language code '%s'; no output-language instruction will be added", documentation_language)
        return ""

    return f"The output must be in {language_name} language."


DIAGRAM_PROMPTS_SUBDIR = "diagrams"

# Shared connector snippets substituted into the per-scope diagram prompt files under
# '<prompts_dir>/diagrams/'. 'project' has no 'sequence_project.prompt' — a sequence diagram between whole
# repositories isn't a meaningful thing to ask an LLM for, so that combination is silently a no-op there
# rather than producing a nonsensical instruction.
_FLOWCHART_SYNTAX_NOTE = (
    "Mermaid has no 'component diagram' type — do not invent a diagram keyword like 'componentDiagram' and "
    "do not mix syntax from other diagram types into it (e.g. classDiagram-style ': label' edges or "
    "'note ... end note' blocks do not belong in a flowchart). Use Mermaid's 'flowchart TD' syntax instead: "
    "one node per component, 'subgraph \"Name\" ... end' blocks to group related components, and '-->' "
    "edges labeled with the pipe syntax (e.g. 'A -->|depends on| B') for the relationship between them."
)

_COMPONENT_DIAGRAM_SCOPE_NOTE = (
    "If this contains source code (real classes, modules, services, or packages), the diagram must depict "
    "only those implemented components and how they call, extend, or depend on one another — never mix in "
    "configuration files, Dockerfiles, docker-compose files, CI/CD pipeline stages, Makefiles, IaC templates, "
    "or other build/deployment tooling as nodes alongside the real code, even if they were discussed in the "
    "text above. Never include test files, test suites, mocks, fixtures, or testing frameworks as nodes — the "
    "diagram depicts the software's actual functionality, never how it is verified. Prioritize the codebase's "
    "own hand-written components; a third-party library or framework class should appear as a node only when "
    "it is genuinely central to the functionality being diagrammed (e.g. a base class the application "
    "meaningfully extends, or a runtime/framework the application is fundamentally built around) — otherwise "
    "leave imported library internals out entirely rather than diagram them on equal footing with the real "
    "components. If any of the components are web/UI components assembled from multiple artifacts (e.g. a "
    "template, a stylesheet, and a logic file, as with an Angular, Vue, or React component), collapse each one "
    "into a single node representing that component as a whole — never split it into separate nodes for its "
    "markup, styling, and logic, and never include a purely presentational/styling artifact as its own node. "
    "If there is no source code at all and this is purely configuration, build, or deployment tooling, a "
    "diagram of how those configuration pieces relate to and depend on each other is fine — it just must not "
    "be dressed up as application architecture."
)

_SEQUENCE_DIAGRAM_SCOPE_NOTE = (
    "The 'interaction or workflow' here means runtime behavior — calls, requests, or messages between the "
    "application's own classes/services/modules — never a CI/CD pipeline's stages or a build/deployment "
    "script's steps, never a test's setup or execution, and never a UI's rendering/styling steps. Favor the "
    "application's own hand-written components; only involve a third-party library or framework call in the "
    "sequence when it is genuinely central to the interaction being shown."
)


def _load_diagram_prompt(diagram_type: str, scope: str, repo_path: Optional[str] = None, doctype: Optional[str] = None) -> Optional[str]:
    """Load and render '<diagram_type>_<scope>.prompt', or None if it doesn't exist.

    Resolved against a per-repository override at '<repo_path>/.docgen/prompts/<doctype>/diagrams/' first,
    then the built-in '<prompts_root_dir>/<doctype>/diagrams/'. A missing file (e.g. 'sequence_project.prompt')
    means that diagram type/scope combination is a deliberate no-op rather than an error. 'diagram_type' is
    'component' or 'sequence'; 'scope' is 'repository', 'directory', or 'project'.
    """
    template_path = _resolve_template_path(os.path.join(DIAGRAM_PROMPTS_SUBDIR, f"{diagram_type}_{scope}.prompt"), repo_path, doctype)
    if not os.path.isfile(template_path):
        return None

    template = load_prompt_template(DIAGRAM_PROMPTS_SUBDIR, f"{diagram_type}_{scope}", repo_path=repo_path, doctype=doctype)
    return render_prompt(
        template,
        FLOWCHART_SYNTAX_NOTE=_FLOWCHART_SYNTAX_NOTE,
        COMPONENT_SCOPE_NOTE=_COMPONENT_DIAGRAM_SCOPE_NOTE,
        SEQUENCE_SCOPE_NOTE=_SEQUENCE_DIAGRAM_SCOPE_NOTE,
    )


def build_mermaid_diagram_instruction(diagram_types, scope: str, repo_path: Optional[str] = None, doctype: Optional[str] = None) -> str:
    """Build the '{{MERMAID_DIAGRAM}}' value telling the LLM which Mermaid diagram(s), if any, to include.

    'diagram_types' is the request's 'include_diagrams' list — an empty/None list (the default) produces
    an empty string, leaving the surrounding prompt's own textual-description instructions as the only
    guidance, which is what makes diagrams strictly opt-in. Each of 'COMPONENT'/'SEQUENCE' present in the
    list contributes its own instruction, loaded from '<prompts_root_dir>/<doctype>/diagrams/component_<scope>.prompt'
    or 'sequence_<scope>.prompt' (both can be requested together, in which case both diagrams are asked for),
    or from the repository's own '.docgen/prompts/<doctype>/diagrams/' override when 'repo_path' has one;
    'scope' ('repository', 'directory', or 'project') picks which file to load so the instruction names the
    right thing to diagram. Accepts either 'model.DiagramType' members or plain strings so callers don't
    need to import the enum just to check membership.
    """
    if not diagram_types:
        return ""

    # '.upper()' is inherited straight from 'str' — this works the same whether 'diagram_type' is a plain
    # string or a 'model.DiagramType' member (itself a 'str' subclass), without needing to import the enum.
    requested = {diagram_type.upper() for diagram_type in diagram_types}

    instructions = []
    if "COMPONENT" in requested:
        instruction = _load_diagram_prompt("component", scope, repo_path=repo_path, doctype=doctype)
        if instruction:
            instructions.append(instruction)
    if "SEQUENCE" in requested:
        instruction = _load_diagram_prompt("sequence", scope, repo_path=repo_path, doctype=doctype)
        if instruction:
            instructions.append(instruction)

    return " ".join(instructions)


__all__ = [
    "resolve_doctype",
    "load_prompt_template",
    "load_shared_prompt_template",
    "load_file_type_instructions",
    "build_output_language_instruction",
    "build_mermaid_diagram_instruction",
    "render_prompt",
]
