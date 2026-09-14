# Code Documentation Generator

A FastAPI service that turns Git repository URLs into polished, markdown README-style documentation using an LLM, offering two generation strategies behind a single `/generate-docs` endpoint, selected via the `use_openkb` request flag. A second endpoint, `/generate-multirepo-docs`, documents a list of repositories and, if a project title is given, aggregates their individual documentation into one project-level document.

## What it does

- Clones public or private GitHub and GitLab repositories over HTTPS
- Offers a knowledge-base strategy (`use_openkb: true`): documents each file individually, joins the results, ingests them into an OpenKB knowledge base, and queries that knowledge base for a polished, README-style summary
- Offers a hierarchical clustering strategy (`use_openkb: false`, the default): documents files, then directories, then the whole repository bottom-up, caching per-node results so unchanged files/directories are skipped on repeat runs, and cross-links the generated notes for use as an Obsidian vault
- Both strategies document individual files identically, via the same shared per-file documentation generator

## Architecture overview

- `app.py` — thin FastAPI route layer wiring HTTP endpoints to their implementations in `docgen/`
- `model.py` — the Pydantic request models used by the API: `GenerateDocsRequest` (single repository), and `RepositoryRequest`/`GenerateMultiRepoDocsRequest` (multiple repositories)
- `docgen/` — the documentation-generation package:
  - `config.py` — FastAPI app instance, logging setup, and environment-driven configuration
  - `prompt_loader.py` — loads and renders the `.prompt` template files described below
  - `file_doc.py` — per-file documentation generation shared by both flows below: builds the file-documentation prompt (with its language-specific instructions), calls the LLM, and extracts the trailing `SYMBOLS:` marker line
  - `doc_kb.py` — the knowledge-base strategy (`generate_doc_kb`, used when `use_openkb: true`): clones the repo, documents every selected file via `file_doc.py`, joins the results, ingests them into an OpenKB knowledge base, and queries that knowledge base for a summary
  - `doc_tree.py` — the hierarchical clustering strategy (`generate_doc_hierachical_processing`, the default): builds a directory tree from selected files, recursively documents files (via `file_doc.py`) and directories bottom-up, and persists per-node content hashes to `.docgen_state` so unchanged nodes are reused across runs instead of being re-summarized
  - `doc_multirepo.py` — the multi-repository strategy (`generate_multirepo_docs`, behind `/generate-multirepo-docs`): documents each repository via `doc_kb.py`/`doc_tree.py` (in parallel once there are 2+ repositories), then, only if a project title is given, aggregates the results into one project-level document, reusing `doc_tree.py`'s linking helpers one level up (repositories instead of files/directories)
  - `utils.py` — shared helpers: repository cloning/credential injection, file selection and filtering, LLM calls with retry, and OpenKB knowledge-base management
- `resources/` — non-Python data used by `docgen/`:
  - `prompts/<doctype>/` — the `.prompt` template files, one subfolder per doctype (see [Prompts](#prompts)); `prompts/general/` is the built-in doctype shipped with this service
  - `language_codes.json` — the output-language code → name mapping (see [Output language](#output-language))
- `tests/` — standalone test/exercise scripts (see [Testing](#testing))
- `scripts/` — one-off utility scripts unrelated to the service itself (e.g. `markdown_to_text.py`, a local Documentation.md → plain-text converter)

## Prompts

All LLM prompts used by the clustering flow (`docgen/doc_tree.py`), the knowledge-base flow (`docgen/doc_kb.py`), and shared file documentation (`docgen/file_doc.py`) live as plain text files under `resources/prompts/<doctype>/` rather than being hardcoded in Python, so they can be tuned without touching code. Placeholders use `{{PLACEHOLDER_NAME}}` syntax and are substituted by `docgen.prompt_loader.render_prompt` (whitespace around the name, e.g. `{{ PLACEHOLDER_NAME }}`, is also accepted, but the templates consistently use the no-space form).

### Doctypes

`resources/prompts/` holds one subfolder per **doctype** rather than the prompt files directly — `resources/prompts/general/` is the built-in doctype described below, shipped with this service, containing the general-purpose prompts suitable for most codebases. A deployment can add one or more sibling folders using the same internal layout (e.g. `resources/prompts/company/`, mirroring some or all of `general/`'s `file_documentation.prompt`, `types/`, `diagrams/`, `doc_tree/`, etc.) to override the built-in wording with a customer- or team-specific house style. A doctype only needs to include the specific prompt(s) it wants to change — anything it doesn't ship is inherited from `general` automatically (see below) — so a house style that only tweaks, say, how directories get summarized can be a single-file doctype. Any number of doctypes can coexist in the same deployment side by side.

**Which doctype is used is a per-request choice**, not a fixed server setting: `GenerateDocsRequest`/`RepositoryRequest`/`GenerateMultiRepoDocsRequest` all carry an optional `doctype` field the caller sets to pick one of the doctypes available in the running container (e.g. `{"url": "...", "doctype": "company"}`). A repository being documented can even define doctypes of its own that don't exist server-side at all, under its own `.docgen/prompts/<doctype>/` (see [Repository-specific prompt overrides](#repository-specific-prompt-overrides)) — e.g. a repository shipping `.docgen/prompts/someother/`, selected by passing `"doctype": "someother"` in the request for that repository. When a request omits `doctype` entirely, the server's `DEFAULT_DOCTYPE` environment variable (`"general"` unless overridden) is used.

`docgen.prompt_loader.resolve_doctype(doctype)` centralizes this normalization (a given value trimmed, or `DEFAULT_DOCTYPE` if none was given/blank) so every prompt lookup and cache key agrees on the same resolved doctype. In `docker-compose.yml`, `DEFAULT_DOCTYPE` is read from the environment (`${DEFAULT_DOCTYPE:-general}`), so a deployment can change its server-wide fallback without rebuilding the image, as long as every doctype folder a request might ask for was already copied into the image (or mounted in) alongside `general/`. `PROMPTS_DIR` remains available as an escape hatch that overrides the *root* directory doctypes are resolved under (default `resources/prompts/`), for pointing at a doctypes root anywhere on disk.

Prompts used by only one flow are loaded via `docgen.prompt_loader.load_prompt_template(module, name, repo_path=None, doctype=None)`, which reads `<prompts_root_dir>/<doctype>/<module>/<name>.prompt`. Prompts shared by both flows live directly at each doctype's root and are loaded via `docgen.prompt_loader.load_shared_prompt_template(name, repo_path=None, doctype=None)`, which reads `<prompts_root_dir>/<doctype>/<name>.prompt`.

**Every prompt file can also be overridden per-repository**, on top of whichever doctype the request selected. Whenever `repo_path` is passed (i.e. whenever the prompt is being rendered for an actual clone in progress), both loaders — and the diagram/file-type prompt lookups built on top of them — resolve each prompt through the full chain: the requested doctype's per-repository override, the requested doctype's built-in copy, `DEFAULT_DOCTYPE`'s per-repository override, then `DEFAULT_DOCTYPE`'s built-in copy, in that order, with the first one found on disk winning. So a repository can override, say, the diagram instructions used for its own directories by shipping `.docgen/prompts/general/diagrams/component_directory.prompt`, or restyle its top-level README by shipping `.docgen/prompts/general/repository_documentation.prompt` — the override's relative path always mirrors the one it replaces, nested one level deeper under the doctype it applies to. See [Repository-level configuration](#repository-level-configuration).

The built-in `general` doctype (`resources/prompts/general/`) contains:

- `file_documentation.prompt` *(shared)* — the per-file documentation prompt, used by both flows via `docgen/file_doc.py`. Placeholders: `{{FILE_PATH}}`, `{{FILE_TYPE_INSTRUCTIONS}}`, `{{FILE_CONTENT}}`, `{{LANGUAGE_INSTRUCTION}}`.
- `repository_documentation.prompt` *(shared)* — the polished repository/README-style summary prompt. In the clustering flow this generates the top-level README from the directory tree's synthesized content; in the knowledge-base flow it's the query text sent against the OpenKB knowledge base (with `{{ADDITIONAL_CONTEXT}}` rendered empty, since `query_openkb` appends the knowledge base content itself). Placeholders: `{{ADDITIONAL_CONTEXT}}`, `{{LANGUAGE_INSTRUCTION}}`.
- `project_documentation.prompt` *(shared)* — the project-level counterpart of `repository_documentation.prompt`, used by `docgen/doc_multirepo.py` to synthesize one project document from multiple repositories' documentation, in both aggregation modes (KB query and linked aggregation). Placeholders: `{{ADDITIONAL_CONTEXT}}`, `{{LANGUAGE_INSTRUCTION}}`.
- `doc_tree/` — prompts specific to the hierarchical clustering strategy (`use_openkb: false`):
  - `directory_temp_documentation.prompt` — the intermediate per-directory file-summary prompt. Placeholders: `{{NODE_PATH}}`, `{{FILE_DOCUMENTATION}}`, `{{LANGUAGE_INSTRUCTION}}`.
  - `directory_documentation.prompt` — the final non-root directory documentation prompt. Placeholders: `{{NODE_PATH}}`, `{{ADDITIONAL_CONTEXT}}`, `{{LANGUAGE_INSTRUCTION}}`.
  - `linking_instructions.prompt` — instructs the LLM which Markdown links it may place and how (see the clustering endpoint docs below). Placeholders: `{{LINK_TARGETS}}`, `{{LANGUAGE_INSTRUCTION}}`.
- `types/` — file-type-specific documentation instructions, described below. These do **not** get a `{{LANGUAGE_INSTRUCTION}}` placeholder — they're embedded inside `file_documentation.prompt` via `{{FILE_TYPE_INSTRUCTIONS}}`, which already carries its own `{{LANGUAGE_INSTRUCTION}}`.

**A doctype doesn't need to ship every file above.** Any prompt a doctype doesn't provide is transparently inherited from `DEFAULT_DOCTYPE` (`general` unless overridden) instead — a custom doctype (server-side, like `company/`, or repository-only, like `someother` under `.docgen/prompts/someother/`) can override just the one or two prompts it actually wants to change (e.g. only `doc_tree/directory_documentation.prompt`) and everything else keeps coming from `general`. `docgen.prompt_loader._resolve_template_path` checks, in order: the requested doctype's per-repository override, the requested doctype's built-in copy, `DEFAULT_DOCTYPE`'s per-repository override, then `DEFAULT_DOCTYPE`'s built-in copy — the first one found on disk wins. `FileNotFoundError` is only raised if a prompt is missing everywhere in that whole chain, i.e. `general` itself doesn't have it either. See [Repository-specific prompt overrides](#repository-specific-prompt-overrides).

### Programming-language-specific file documentation

The `{{FILE_TYPE_INSTRUCTIONS}}` placeholder in `file_documentation.prompt` (not to be confused with the unrelated output-language `{{LANGUAGE_INSTRUCTION}}` placeholder described below) is filled dynamically based on the file being documented, so different programming languages can ask the LLM to look for different things (e.g. Spring annotations in Java vs. header/implementation pairing in C++). Resolution order, per file (by extension, case-insensitive, dot stripped — e.g. `.java` → `java`) and the request's resolved `doctype` (`D` below, falling back through `DEFAULT_DOCTYPE` per [Doctypes](#doctypes)):

1. `<cloned-repo-root>/.docgen/prompts/D/types/<ext>.prompt`, then `<prompts_root_dir>/D/types/<ext>.prompt`, then the same two paths under `DEFAULT_DOCTYPE` instead of `D` — the extension-specific prompt for that language, tried across the whole doctype fallback chain before moving on to the generic fallback below. The built-in `general` doctype currently includes `java.prompt`, `py.prompt`, and `ts.prompt` as examples.
2. `<cloned-repo-root>/.docgen/prompts/D/types/default.prompt`, then `<prompts_root_dir>/D/types/default.prompt`, then the same two under `DEFAULT_DOCTYPE` — generic fallback used for any extension without a specific prompt file anywhere above (and for extensionless files like `Dockerfile`).

To add support for another programming language, drop a `<ext>.prompt` file into a doctype's `types/` folder (or into a specific repository's `.docgen/prompts/<doctype>/types/` folder) describing what the documentation for that file type should cover.

The resources directory defaults to `resources/` next to this project and can be overridden with the `RESOURCES_DIR` environment variable. Doctypes are resolved under `resources/prompts/` (inside it) by default; that root can be overridden directly with `PROMPTS_DIR`. Which doctype is used comes from the request's `doctype` field, falling back to `DEFAULT_DOCTYPE` (`"general"` unless overridden) when omitted — see [Doctypes](#doctypes).

### Output language

The `documentation_language` field on `GenerateDocsRequest` (default `"en"`) controls the natural language the LLM writes the generated documentation in, independent of the programming-language-specific instructions above. It's an ISO 639-1 code (e.g. `"de"`, `"fr"`); the mapping from code to language name lives in `resources/language_codes.json`.

Every prompt template outside a doctype's `types/` folder ends with a `{{LANGUAGE_INSTRUCTION}}` placeholder, filled in by `docgen.prompt_loader.build_output_language_instruction(documentation_language)`:

- `"en"` (or an omitted/`null` `documentation_language`) renders to an empty string — no extra instruction needed for the default.
- Any other recognized code renders to `"The output must be in <Language> language."` (e.g. `"The output must be in German language."` for `"de"`).
- An unrecognized code is logged and ignored (treated like `"en"`) rather than failing the request.

To support another output language, add its code/name pair to `resources/language_codes.json`. In the hierarchical clustering strategy, `documentation_language` is also part of each file's cache key in `.docgen_state`, so switching languages between runs regenerates file documentation instead of incorrectly reusing a previous run's cached text in the old language.

### Diagrams

The `include_diagrams` field (default `null`/omitted, on `GenerateDocsRequest` and `GenerateMultiRepoDocsRequest`) is a list of `model.DiagramType` values controlling which Mermaid diagram(s), if any, directory-level, repository-level, and project-level notes include alongside their textual description:

- `null`/omitted/`[]` (default) — only the textual description of how files/directories/repositories relate to each other is produced, no diagram.
- `["COMPONENT"]` — the note includes a Mermaid diagram (a fenced `mermaid` code block) visualizing the important components and their relationships: a UML class diagram when the components are classes, otherwise a component diagram. The LLM is instructed to omit it if the repository/directory doesn't genuinely involve classes or components (e.g. a directory holding only configuration files) — it's requested, not unconditionally forced.
- `["SEQUENCE"]` — the note includes a Mermaid sequence diagram visualizing a key interaction/workflow between the main components. Likewise omitted if there's no genuine code behavior to sequence.
- `["COMPONENT", "SEQUENCE"]` — both diagrams are requested.

This applies to directory notes (hierarchical clustering strategy only) and repository notes; for project notes (multi-repo, aggregated), only `COMPONENT`-style wording applies (a dependency graph of how the repositories relate) — `SEQUENCE` is a no-op at that scope, since a sequence diagram between whole repositories isn't a meaningful thing to ask for.

Every prompt that can produce a diagram ends its relevant section with a `{{MERMAID_DIAGRAM}}` placeholder, filled in by `docgen.prompt_loader.build_mermaid_diagram_instruction(include_diagrams, scope, repo_path=None, doctype=None)`: the instruction text for each requested diagram type (empty string if `include_diagrams` is empty/`null`), loaded from the resolved doctype's `diagrams/` folder. In the hierarchical clustering strategy, both `include_diagrams` and `doctype` are folded into each directory's cache key in `.docgen_state`, so changing either between runs regenerates the affected notes even though the underlying file/directory content hasn't changed.

## File selection

Both strategies (`use_openkb: true` or `false`) select which files to document via `docgen/utils.py::select_key_files`, using the same rules and precedence:

1. **A dot-prefixed file or directory (e.g. `.git`, `.classpath`, `.settings/foo.prefs`) is always excluded first**, even when it sits inside a directory `include_items` whitelists — whitelisting a plain directory selects the real source content beneath it, never its tooling/IDE dotfiles. The one exception is a dot-prefixed path `include_items` names *directly* (e.g. `"/a/.settings"`), which is included like any other explicit whitelist entry.
2. **Otherwise, `include_items` (whitelist), if non-empty, wins outright.** Only files matching an entry in `include_items` are selected — this overrides `.gitignore` and `ignore_items` (but never the dot-prefix exclusion above). Everything not matched by `include_items` is excluded, regardless of any other rule.
3. **Otherwise**, a file is excluded if any of the following apply:
   - it is ignored per the repository's own `.gitignore` (evaluated via `git check-ignore`, so nested `.gitignore` files, negation patterns, etc. behave exactly as they would for a real checkout);
   - it matches an entry in `ignore_items`.

`ignore_items` and `include_items` are both lists of strings using the same pattern syntax, relative to the repository root:

- A pattern starting with `/` denotes a **folder**, anchored at the repo root, and matches that folder plus everything inside it, recursively (e.g. `"/resources"` matches `resources/config.txt`, `resources/prompts/x.prompt`, etc.). A trailing `/*` is an equivalent, more glob-like way to spell the same thing — `"/helloworld"` and `"/helloworld/*"` both match `helloworld/test/...`, `helloworld/resources/...`, and every other file under `helloworld/`, at any depth.
- A pattern without a leading `/` denotes a single **exact file path** from the repo root (e.g. `"app.py"` matches only the top-level `app.py`, not e.g. `src/app.py`).

Example: `{"ignore_items": ["/resources", "app.py"]}` excludes the `resources/` folder and the top-level `app.py` file. Example: `{"include_items": ["/src"]}` (equivalently `{"include_items": ["/src/*"]}`) limits documentation generation to only files under `src/`, ignoring everything else in the repository (including anything `.gitignore` would otherwise allow through).

### Repository-level configuration

A repository being documented can ship its own `.docgen/` folder at its root, containing:

- `.docgen/prompts/<doctype>/` — overrides for any prompt file belonging to `<doctype>`, mirroring that doctype's own layout (see below). A repository can also define an entirely new doctype here that has no server-side counterpart at all.
- `.docgen/config.json` — default `ignore_items`/`include_items` for that repository:
  ```json
  {
    "ignore_items": ["/resources", "app.py"],
    "include_items": []
  }
  ```

Precedence between the request and `.docgen/config.json` is resolved independently per field: if the API request supplies a non-empty `ignore_items` (or `include_items`), it **completely replaces** (not merges with) the repository's own value for that field; an empty/omitted field in the request falls back to the repository's `.docgen/config.json` value, if any.

`include_items` is always a whitelist, from either source: if the repository's `.docgen/config.json` defines a non-empty `include_items`, only those files are considered, even without the request specifying anything. If the request also supplies a non-empty `include_items`, the request's list becomes the sole whitelist instead — it does not merge with the repository's list.

#### Repository-specific prompt overrides

Any prompt file belonging to a doctype can be overridden by a repository being documented, by placing a file at the same relative path under its own `.docgen/prompts/<doctype>/` folder — not just the per-language `types/` prompts. For example, for a request using `"doctype": "general"`:

- `.docgen/prompts/general/types/java.prompt` overrides `resources/prompts/general/types/java.prompt`
- `.docgen/prompts/general/diagrams/component_directory.prompt` overrides `resources/prompts/general/diagrams/component_directory.prompt`
- `.docgen/prompts/general/repository_documentation.prompt` overrides `resources/prompts/general/repository_documentation.prompt`
- `.docgen/prompts/general/doc_tree/linking_instructions.prompt` overrides `resources/prompts/general/doc_tree/linking_instructions.prompt`

Only the files a repository actually ships are overridden; anything not present under `.docgen/prompts/<doctype>/` falls back to that doctype's built-in copy (if it exists server-side), so a repository only needs to include the specific prompt(s) it wants to customize.

A repository can also introduce a doctype that only it knows about — say a request specifies `"doctype": "someother"` for this repository, and there's no `resources/prompts/someother/` built into the server at all. The repository doesn't need to ship a complete set under `.docgen/prompts/someother/`; anything it doesn't provide there is inherited from `DEFAULT_DOCTYPE` the same way a partial server-side doctype would be — only a prompt missing from *both* the repository's `someother/` **and** `general/` raises `FileNotFoundError`.

This override only applies while documenting that particular repository — it has no effect on the project-level aggregation prompt (`project_documentation.prompt`) used by `/generate-multirepo-docs`, since that step isn't tied to any single repository's checkout (its own `doctype`, set on the top-level multi-repo request, only picks a server-side doctype).

## Large-input fallback

A directory with a lot of files/subdirectories, or a repository root aggregating many directory summaries, can produce a generated prompt too large for the configured LLM's context window in one request. Rather than failing outright, `docgen/file_doc.py::summarize_text_with_llm` (the single function every LLM call in the clustering, knowledge-base, and project-aggregation flows goes through) detects that specific failure and falls back automatically:

1. The input is split into as many overlapping chunks as needed — never more than that, sized against the model's actual context window (see `LLM_CONTEXT_SIZE` above) — so no chunk exceeds what one request can hold, with enough overlap that content straddling a chunk boundary isn't lost to just one side.
2. Each chunk is summarized independently.
3. All the chunk summaries are merged into one coherent piece of documentation via a further LLM call, which is told they're overlapping segments of one larger input and instructed to de-duplicate the overlap and reconcile any conflicts.

This only triggers for a context-length rejection specifically (detected by message content, since the exact exception type/code for it varies across OpenAI-compatible backends) — an auth or network failure goes straight to the existing `_Documentation generation failed (...)_ ` marker, since splitting the input wouldn't fix those. The fallback is capped at a few levels of recursive splitting as a safety bound, in case a chunk (or the merge step) is itself still too large.

## LLM request throttling

Documentation generation is parallelized at two levels that multiply together: within one repository, the hierarchical clustering flow documents up to `MAX_FILE_DOC_WORKERS` files at once via a thread pool (`docgen/doc_tree.py::_resolve_file_documentation_batch`); across repositories, `/generate-multirepo-docs` documents every repository in the request concurrently once there are 2 or more (`docgen/doc_multirepo.py::_process_repositories`). Left unchecked, a large multi-repository request could therefore fire far more simultaneous requests at the configured LLM backend than a self-hosted GPU inference server can actually serve at once, causing it to fall over under bursty load.

To prevent that, `docgen/utils.py::call_llm_with_retry` — the function every request against `LLM_BASE_URL` goes through (via `summarize_text_with_llm`, used by file, directory, repository, and project-aggregation summarization alike) — gates its actual network call behind a process-wide semaphore, so **no more than `LLM_MAX_CONCURRENT_REQUESTS` requests are ever in flight to `LLM_BASE_URL` at the same time**, regardless of how many files/directories/repositories are being processed concurrently elsewhere. Callers beyond that limit simply block until a slot frees up rather than all firing at once; the semaphore is only held for the duration of the network call itself, not the exponential-backoff sleep between retries, so a request waiting out a transient failure doesn't sit on a slot other pending work could use.

This throttles requests to `LLM_BASE_URL` (the self-hosted/GPU-backed model used for documentation generation) specifically. It does not apply to `docgen/utils.py::call_openai_gpt`, the separate path `query_openkb` uses for the knowledge-base flow's final summary query against OpenAI's own API — that's a different, externally-hosted backend not subject to the same overload concern.

Tune `LLM_MAX_CONCURRENT_REQUESTS` (default `4`) to whatever your LLM backend can sustain concurrently; lowering `MAX_FILE_DOC_WORKERS` (default `8`) reduces how many requests get queued up behind that limit at once per repository, but does not change the hard cap itself.

## Result caching & persistence

The hierarchical clustering flow (`use_openkb: false`) keeps two kinds of state under `DOC_TREE_STATE_DIR` (default `.docgen_state`), both as JSON, one file per (repository URL, branch) pair (`docgen/doc_tree.py`):

- **Per-node hash cache** (`DocTreeStateStore`) — a content hash for every file and directory in the tree, plus its generated documentation. The tree is stored as one flat JSON dict keyed by each node's repo-relative path (e.g. `src/utils`, `src/utils/helper.py`) rather than nested objects mirroring the directory structure — every node loads/saves in one atomic write, without one file per node. On a later run, a node whose content hash hasn't changed reuses its stored documentation instead of calling the LLM again. Entries are pruned as well as added, so the store tracks the repository as it is now rather than accumulating every file that ever existed in it — see [Deleted and renamed files](#deleted-and-renamed-files).
- **Latest result cache** (`DocResultStore`) — the full response (`documentation`/`tree`/`vault_files`) from the most recent successful run, alongside the commit it was generated from and a hash of the generation-affecting request fields (`ignore_items`, `include_items`, `documentation_language`, `include_diagrams`, `doctype`).

Before cloning anything, a request checks the remote's current commit for the requested branch via `git ls-remote` (no clone needed) and compares it against what's stored:

- If the commit **and** those generation-affecting fields both match what's stored, the stored result is returned immediately — no clone, no LLM calls at all.
- If the commit has moved, or the remote can't be reached for the check, or nothing is stored yet, it clones and generates fresh (falling back further to the existing per-node hash cache, so only the parts of the tree that actually changed get regenerated).
- If `regenerate: true` is set on the request, both stores are wiped for that repository/branch **before** generating — everything for it is thrown away and rebuilt from scratch, ignoring any prior state entirely.

Two branches of the same repository are tracked (and invalidated) completely independently — the cache key is the URL and branch together, never the URL alone.

**Persistence across restarts:** `docker-compose.yml` mounts `DOC_TREE_STATE_DIR` (`/app/.docgen_state` inside the container, matching the built-in default) as its own named volume (`docgen_state`), the same way `/kb` already is for the knowledge-base flow — so this state survives a container restart/recreate, not just a plain process restart inside the same container.

### Deleted and renamed files

A run leaves nothing behind for a file or directory that has disappeared from the repository since the last one:

- **Vanished nodes are pruned.** Before anything is generated, every state entry whose path no longer exists in the fresh clone is dropped. Existence is checked against the clone on disk, not against the tree being documented, so a file that is merely *excluded* from this run — by `ignore_items`/`include_items`, or as a binary/hidden file — keeps its cached documentation and does not have to be regenerated if it is included again later.
- **A rename costs no LLM calls.** Because the cache is keyed by path, a renamed or moved file would otherwise be a cache miss despite having identical content. The pruned entries are indexed by content hash, so such a file inherits the documentation already generated for its old path, and the repository-relative path and filename mentioned in that documentation are rewritten to the new ones. Renaming a whole directory therefore re-documents nothing inside it. Prose that refers to the file without spelling its name out (e.g. "the util module") keeps the old wording until that file's content actually changes.
- **Nothing keeps pointing at a removed note.** The `## Contents` link list at the bottom of each directory note is rebuilt on every run rather than cached, so a directory whose own prose came from cache still lists the tree as it is now. As a final pass, any remaining link to a note that this run did not produce is dissolved into its plain link text, so the vault never contains an unresolvable note link.

None of this needs `regenerate: true`, and none of it changes the response shape: `vault_files` simply stops containing the removed notes. A caller that writes `vault_files` into an existing folder is still responsible for deleting note files that are no longer in it — the scripts in `tests/` clear their output folder before writing for exactly this reason.

State files for a repository or branch that is never requested again are not cleaned up: they are named after a one-way hash of the URL and branch, so they cannot be mapped back to a repository. Delete them from `DOC_TREE_STATE_DIR` by hand if the volume needs reclaiming.

## API endpoints

### `POST /generate-docs`
Generate documentation for a single repository, using one of two strategies selected by the `use_openkb` request flag.

Request body:

```json
{
  "url": "https://github.com/owner/repo.git",
  "token": "optional-token",
  "branch": "develop",
  "regenerate": false,
  "use_openkb": false,
  "documentation_language": "en",
  "ignore_items": ["/resources", "app.py"],
  "include_items": [],
  "include_diagrams": ["COMPONENT"],
  "doctype": "general"
}
```

- `use_openkb` (default `false`) — selects the strategy:
  - `false` (default) — hierarchical clustering (`docgen/doc_tree.py::generate_doc_hierachical_processing`), described below.
  - `true` — knowledge-base flow (`docgen/doc_kb.py::generate_doc_kb`), described below.
- `branch` (default `null`/omitted) — the branch to check out after cloning. Omitted means the repository's own default branch (unchanged from before this field existed).
- `documentation_language` (default `"en"`) — an ISO 639-1 code controlling the natural language of the generated documentation (e.g. `"de"` for German). See [Output language](#output-language) for details.
- `ignore_items` / `include_items` — control which files are selected for documentation, shared by both strategies. See [File selection](#file-selection) for details.
- `include_diagrams` (default `null`/omitted) — a list of `"COMPONENT"`/`"SEQUENCE"` values selecting which Mermaid diagram(s) every directory-level and repository-level note includes alongside its textual description. Empty/omitted means no diagram. See [Diagrams](#diagrams) for details.
- `doctype` (default `null`/omitted) — which doctype's prompts to generate this repository's documentation with (falls back to the server's `DEFAULT_DOCTYPE`, `"general"` unless overridden). Can name a doctype built into the server (e.g. `"company"`) or one this repository defines itself under its own `.docgen/prompts/<doctype>/`. See [Doctypes](#doctypes) for details.

#### Hierarchical clustering (`use_openkb: false`, the default)
Generate documentation using a recursive, directory-based clustering approach: each file is documented individually, directories are summarized bottom-up from their files and child-directory summaries, and the repository root produces a polished top-level README. Per-node content hashes are cached under `.docgen_state` (configurable via `DOC_TREE_STATE_DIR`), so unchanged files/directories are skipped on subsequent runs unless `regenerate` is set.

This flow also keeps the **latest full result** for each (repository URL, branch) pair, persisted alongside the per-node hash cache under the same `DOC_TREE_STATE_DIR` — see [Result caching & persistence](#result-caching--persistence) for how that's checked and invalidated, and for the Docker volume that keeps both across container restarts/redeploys.

Each file and each directory gets its own note, cross-linked using standard Markdown `[shown text](link)` syntax so the result can be dropped straight into an Obsidian vault (Obsidian renders plain Markdown links natively):

- Every documented file gets a note named after the file (e.g. `app.py` → `app.md`), placed at the same path as the source file.
- Every documented directory gets a note named after the directory, placed as a sibling of that directory (e.g. the `utils` directory → `utils.md`). The repository root's note is always `README.md`.
- Link placement is LLM-driven, not a regex/mention-matching pass: each directory's prompt is given the exact note path (and, for files, the key symbols documented) for each of its own files and subdirectories, and is instructed to insert a `[shown text](target)` Markdown link itself wherever a mention is actually relevant — it decides what deserves a link and how to phrase it, rather than every literal occurrence of a name being mechanically substituted.
- Links propagate up the hierarchy: a directory's prompt includes its child directories' already-generated documentation (which may already contain links reaching deeper into the tree, e.g. straight to a specific file several levels down). The LLM is instructed to reuse those exact links directly when it discusses the same underlying file/class/concept, instead of only linking to the immediate subdirectory's note — so a link placed at a leaf can bubble all the way up to the README when relevant.
- The link target always keeps the `.md` extension so it can never be confused with the source file itself — this matters most for extensionless source files (e.g. `Dockerfile`), whose note name would otherwise be textually identical to the source filename. Name collisions between a file and a subdirectory sharing the same name are disambiguated automatically (e.g. `utils-dir.md`).
- File notes never contain links — they are leaf documentation; only directory notes link out to other notes.
- Every directory note ends with a deterministic `## Contents` list linking every one of its own files and subdirectories, as a safety net so navigation never depends entirely on the generated prose happening to mention a name (the root README prompt, in particular, is instructed to stay high-level and avoid listing every file).

Note: authentication is via `token` only (HTTPS token auth); there is no username/password option.

Returns:

```json
{
  "documentation": "# Project Name\n\n## Overview...",
  "tree": { "path": ".", "summary": "...", "files": ["..."], "children": [] },
  "vault_files": {
    "README.md": "# Project Name\n\n...links to [app.py](app.md) and [utils](utils.md)...",
    "app.md": "File: app.py\n...",
    "utils.md": "...mentions [helper_fn](utils/helper.md)...",
    "utils/helper.md": "File: utils/helper.py\n..."
  }
}
```

`vault_files` maps each generated note's vault-relative path to its markdown content — write these out as-is to populate an Obsidian vault.

#### Knowledge base (`use_openkb: true`)
Generate a knowledge-base-backed documentation summary (`docgen/doc_kb.py::generate_doc_kb`): clone the repository, select its files (see [File selection](#file-selection), same selection as the clustering strategy), document each file individually via the shared `docgen/file_doc.py` generator, join all the file documentation into one large document, ingest it into an OpenKB knowledge base, and query that knowledge base for a final polished summary. `regenerate` is accepted but currently unused by this strategy.

Returns:

```json
{
  "summary": "# Project Name\n\n## Overview..."
}
```

### `POST /generate-multirepo-docs`
Generate documentation for a **list** of repositories (`docgen/doc_multirepo.py::generate_multirepo_docs`). Each repository is documented independently, exactly as `/generate-docs` would, then — only if a project `title` is given, since a title is what establishes that the repositories belong to one project — aggregated into one project-level document.

Request body:

```json
{
  "title": "My Project",
  "user_input": "Optional additional context about the project for the LLM.",
  "token": "optional-global-token",
  "use_openkb": false,
  "documentation_language": "en",
  "regenerate": false,
  "include_diagrams": ["COMPONENT"],
  "doctype": "general",
  "repositories": [
    { "url": "https://github.com/owner/repo-a.git", "use_openkb": false, "doctype": "company" },
    { "url": "https://github.com/owner/repo-b.git", "token": "repo-b-token", "branch": "develop", "ignore_items": ["/docs"], "doctype": "someother" }
  ]
}
```

- `title` — the project's title. **Determines whether aggregation happens at all**: if empty/omitted, each repository is simply documented on its own (see "No title" below); if non-empty, the per-repository results are aggregated into one project document.
- `user_input` — free-text additional context about the project (e.g. its purpose, how the repositories relate), passed to the aggregation LLM prompt alongside the repository documentation. Only used when `title` is non-empty.
- `token` — a global token. If provided, it is used to clone **every** repository, overriding each repository's own `token`. If omitted, each repository falls back to its own `token`.
- `use_openkb` — selects how the **aggregation** step combines the repositories' documentation (see below). This is independent of each repository's own `use_openkb`, which selects how that individual repository is documented (same meaning as on `GenerateDocsRequest`).
- `documentation_language` / `regenerate` / `include_diagrams` — apply to every repository and to the aggregation step; unlike `token`, there is no per-repository override for these. See [Diagrams](#diagrams) for what `include_diagrams` does.
- `doctype` (top-level) — doctype used **only** for the project-level aggregation prompt (`project_documentation.prompt`); it has no bearing on how any individual repository is documented. Falls back to `DEFAULT_DOCTYPE` when omitted.
- `repositories[]` — each entry accepts `url`, `branch`, `ignore_items`, `include_items`, `token`, `use_openkb`, and its own `doctype`, with the same meaning as on `GenerateDocsRequest` — each repository can be on its own branch and use its own doctype (e.g. one repository built entirely around a custom `.docgen/prompts/someother/` of its own, unrelated to what any other repository in the same request uses). See [Doctypes](#doctypes).

If 2 or more repositories are given, they are documented in parallel (in separate threads, since git cloning and LLM calls block); a single repository is documented directly.

#### No title
Aggregation is skipped — each repository is documented independently and returned as its own entry, in the same shape `/generate-docs` would return for it (`documentation`/`tree`/`vault_files` or `summary`, depending on that repository's own `use_openkb`), tagged with its `url`:

```json
{
  "repositories": [
    { "url": "https://github.com/owner/repo-a.git", "documentation": "...", "tree": {...}, "vault_files": {...} },
    { "url": "https://github.com/owner/repo-b.git", "summary": "..." }
  ]
}
```

Whenever a title is given, the response always includes both the aggregated project document **and** every individual repository's own result under `repositories` (same shape as the "No title" case above) — regardless of `use_openkb` — so aggregating never costs you access to the individual repository documentation.

#### Title given, knowledge base (`use_openkb: true`)
The project title, `user_input`, and every repository's root documentation (each prefixed with its repository name) are concatenated into one document, ingested into an OpenKB knowledge base (the same mechanism `doc_kb.py` uses for a single repository, applied one level up), and queried for a project-level summary:

```json
{
  "summary": "# My Project\n\n## Overview...",
  "repositories": [
    { "url": "https://github.com/owner/repo-a.git", "documentation": "...", "tree": {...}, "vault_files": {...} },
    { "url": "https://github.com/owner/repo-b.git", "summary": "..." }
  ]
}
```

#### Title given, linked aggregation (`use_openkb: false`, the default)
Reuses the same LLM-driven Markdown-linking approach `doc_tree.py` uses to summarize a directory from its files and subdirectories, applied one level up: the "children" here are repositories rather than files/directories. The LLM is only ever given repository-level link targets (never file/class targets from inside a repository), so the generated project documentation can link out to a repository's own documentation but never into its internals — the project stays a high-level document.

```json
{
  "documentation": "# My Project\n\n...links to [repo-a](repo-a/README.md) and [repo-b](repo-b/README.md)...",
  "tree": { "path": ".", "note_path": "README.md", "summary": "...", "children": [
    { "url": "https://github.com/owner/repo-a.git", "note_path": "repo-a/README.md", "summary": "..." }
  ]},
  "vault_files": {
    "README.md": "# My Project\n\n...",
    "repo-a/README.md": "# repo-a\n\n...",
    "repo-a/app.md": "File: app.py\n...",
    "repo-b/README.md": "# repo-b\n\n..."
  },
  "repositories": [
    { "url": "https://github.com/owner/repo-a.git", "documentation": "...", "tree": {...}, "vault_files": {...} },
    { "url": "https://github.com/owner/repo-b.git", "summary": "..." }
  ]
}
```

`vault_files` merges every repository's own notes under a `<repository-slug>/` prefix (disambiguated if two repositories share the same name), alongside the project's own `README.md` — write these out as-is to populate a single Obsidian vault spanning the whole project.

### `GET /health`
Returns service health, including LLM endpoint connectivity.

### `GET /`
Returns a short service overview and available endpoints.

## Supported repository providers

- GitHub HTTPS repository URLs (including organization/user discovery for multi-repo requests)
- GitLab HTTPS repository URLs
- Private repositories via an HTTPS access token

## Installation

### Local development

1. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the service:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

The service runs on `http://localhost:8000` by default.

## Configuration

The app uses these environment variables:

- `LLM_BASE_URL` — base URL of the LLM endpoint used for documentation generation (default `https://vllm-api.scch.at/v1`)
- `LLM_MODEL` — model name used for repository documentation generation
- `LLM_API_KEY` — API key/token sent to `LLM_BASE_URL` (default `EMPTY`, i.e. no auth — set this if that endpoint sits behind a gateway, e.g. LiteLLM, that requires a virtual key)
- `LLM_CONTEXT_SIZE` — override for the configured model's context window size, in tokens. Used to size the chunk-splitting fallback (see [Large-input fallback](#large-input-fallback)) when a directory/repository/file's generated prompt is too large for one request. If omitted, this is looked up automatically from `LLM_BASE_URL`'s `/model/info` endpoint (present on LiteLLM proxies), falling back to a conservative built-in default if that lookup isn't available.
- `LLM_MAX_CONCURRENT_REQUESTS` — maximum number of requests allowed in flight to `LLM_BASE_URL` at once, across the whole process (default `4`). See [LLM request throttling](#llm-request-throttling).
- `MAX_FILE_DOC_WORKERS` — size of the thread pool used to generate file documentation in parallel within a single repository, in the hierarchical clustering flow (default `8`). See [LLM request throttling](#llm-request-throttling).
- `OPENAI_API_KEY` — API key for OpenAI-based summarization
- `OPENAI_MODEL` — model name used by summarization (default `gpt-4o`)
- `KNOWLEDGE_BASE_ROOT` — folder where persistent OpenKB knowledge-base data is stored (default `/kb`)
- `DOC_TREE_STATE_DIR` — folder where per-node hash state for the clustering flow is persisted (default `.docgen_state` in the working directory)
- `RESOURCES_DIR` — folder containing `prompts/` and `language_codes.json` (default `resources/` next to this project)
- `DEFAULT_DOCTYPE` — which doctype (subfolder of `PROMPTS_DIR`) to use when a request doesn't specify its own `doctype` field (default `general`). See [Doctypes](#doctypes).
- `PROMPTS_DIR` — root folder doctype subfolders are resolved under, as described in [Prompts](#prompts) (default `resources/prompts/` inside `RESOURCES_DIR`)
- `LOG_LEVEL` — logging level (default `INFO`)

Example:

```bash
$env:LLM_BASE_URL="https://your-llm-endpoint/v1"
$env:LLM_MODEL="your-model"
$env:LLM_API_KEY="your-llm-endpoint-key"
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_MODEL="gpt-4o"
$env:KNOWLEDGE_BASE_ROOT="./kb"
$env:DOC_TREE_STATE_DIR="./.docgen_state"
$env:DEFAULT_DOCTYPE="company"
```

## Testing

The repository includes a few lightweight test scripts under `tests/` (run from the repository root so relative output paths like `output/` and `documentation.md` land in the expected place):

- `tests/test.py` — exercises `/generate-docs` against a public repository (note: its `/summarize-document` and `/generate-and-summarize` calls target endpoints that no longer exist as of the current API surface — see below)
- `tests/test_authorized.py` — exercises the local API in batch against a list of repositories, including a GitLab credentialed flow (same note as above for its `/summarize-document` and `/generate-and-summarize` calls)
- `tests/test_raw.py` — **outdated**: sends `"raw": true` to `/generate-docs`, but the `raw` field has been removed from `GenerateDocsRequest` and there is no raw-passthrough mode anymore; Pydantic silently ignores the unrecognized field, so this now just exercises a normal hierarchical-clustering request
- `tests/test_doc_tree.py` — exercises `/generate-docs` with `"use_openkb": false` against a public repository and materializes the returned `vault_files` into a local `vault/` folder that can be opened directly in Obsidian
- `tests/test_doc_multirepo.py` — exercises `/generate-multirepo-docs` against two public repositories with a project `title`, and materializes the returned `vault_files` into a local `vault/` folder like `test_doc_tree.py` does
- `tests/test_helloworld.py` — exercises `/generate-docs` with `regenerate: true` and `include_diagrams: ["COMPONENT"]` against a public repository, materializing `vault_files` into `output/djangohelloworld/` alongside the raw `response.json`
- `tests/test_dumpsuite.py` — same pattern as `test_helloworld.py`, against a different public repository, materializing into `output/dumpsuite/`
- `tests/test_seapath.py` — exercises `/generate-multirepo-docs` against the full set of public SEAPATH repositories with a project `title` and `user_input`, materializing the aggregated `vault_files` into `output/seapath/`
- `tests/test_eknows.py` / `tests/test_siemensrbg.py` — exercise `/generate-docs` against private `github.scch.at` repositories using `include_items` to scope generation to specific subfolders; each requires a GitHub access token in the `SIEMENS_RBG_TOKEN` environment variable (read via `os.getenv`, never hardcoded) before running
- `tests/test_batching.py` — unit tests for `build_directory_batches` and `build_directory_tree`
- `tests/tests_config.py` — shared repository URLs used by the other test scripts

To run the authorized batch test, use:

```bash
python tests/test_authorized.py
```

If you want to skip the first N repositories in the batch run, update the top-level `SEAPATH_SKIP_REPOS` variable in `tests/test_authorized.py` before running it.

## Notes

- The service processes all non-binary files in a repository not excluded by [File selection](#file-selection) (markdown files are excluded from analysis).
- Private repository access works through an HTTPS access token.
- The hierarchical clustering strategy (`/generate-docs` with `use_openkb: false`) persists documentation state per repository URL + branch, so re-running it against an unchanged commit returns the stored result directly, with no clone or LLM calls at all — see [Result caching & persistence](#result-caching--persistence). Pass `regenerate: true` to throw away all stored state for that repository/branch and force full regeneration.
- Summarization depends on valid LLM/OpenAI configuration.
