import asyncio

from fastapi import HTTPException

from model import GenerateDocsRequest, GenerateMultiRepoDocsRequest
from docgen.config import kb_root, logger
from docgen.doc_kb import generate_doc_kb as generate_doc_kb_impl
from docgen.doc_tree import (
    _build_contents_section,
    _build_linking_instructions,
    _strip_link_backticks,
    generate_doc_hierachical_processing as generate_doc_hierachical_processing_impl,
)
from docgen.file_doc import summarize_text_with_llm
from docgen.prompt_loader import build_mermaid_diagram_instruction, build_output_language_instruction, load_shared_prompt_template, render_prompt
from docgen.utils import get_or_create_openkb_knowledge_base, query_openkb


def _repo_display_name(url: str) -> str:
    """Return a short display name for a repository URL: its last path segment, '.git' suffix stripped."""
    name = url.rstrip("/").split("/")[-1]
    if name.lower().endswith(".git"):
        name = name[: -len(".git")]
    return name or "repo"


def _assign_repo_slugs(urls):
    """Assign a unique vault-folder slug per repository URL, disambiguating repos that share a display name."""
    used = set()
    slugs = []
    for url in urls:
        base = _repo_display_name(url)
        slug = base
        suffix = 2
        while slug in used:
            slug = f"{base}-{suffix}"
            suffix += 1
        used.add(slug)
        slugs.append(slug)
    return slugs


def _build_project_context(title, user_input):
    """Build the '{title}\n\n{user_input}' context block shared by both aggregation strategies."""
    parts = []
    if title:
        parts.append(f"Project title: {title}")
    if user_input:
        parts.append(f"User-provided context:\n{user_input}")
    return "\n\n".join(parts)


async def _process_single_repository(repo, multirepo_request) -> dict:
    """Document a single repository by delegating to the existing single-repository pipelines.

    'token'/'documentation_language'/'regenerate'/'include_diagrams' are resolved against the multi-repo
    request (a non-empty top-level token overrides the repository's own token; language/regenerate/
    include_diagrams always come from the multi-repo request, per the multi-repo API contract) while
    'branch'/'ignore_items'/'include_items'/'use_openkb'/'doctype' stay repository-specific, exactly like
    the single-repository '/generate-docs' endpoint — each repository can be on its own branch, and can use
    its own doctype (e.g. one repository shipping a custom '.docgen/prompts/someother/' of its own).
    """
    single_request = GenerateDocsRequest(
        url=repo.url,
        token=multirepo_request.token or repo.token,
        branch=repo.branch,
        regenerate=multirepo_request.regenerate,
        use_openkb=bool(repo.use_openkb),
        documentation_language=multirepo_request.documentation_language,
        ignore_items=repo.ignore_items,
        include_items=repo.include_items,
        include_diagrams=multirepo_request.include_diagrams,
        doctype=repo.doctype,
    )

    if single_request.use_openkb:
        result = await generate_doc_kb_impl(single_request)
        root_documentation = result.get("summary") or ""
    else:
        result = await generate_doc_hierachical_processing_impl(single_request)
        root_documentation = result.get("documentation") or ""

    return {"url": repo.url, "root_documentation": root_documentation, "result": result}


def _process_single_repository_sync(repo, multirepo_request):
    return asyncio.run(_process_single_repository(repo, multirepo_request))


async def _process_repositories(repositories, multirepo_request):
    """Document every repository, in parallel (one OS thread each) once there are 2 or more.

    The single-repository pipelines are 'async def' but contain no internal 'await' — every git clone
    and LLM call inside them blocks synchronously — so awaiting them concurrently via a bare
    'asyncio.gather' would not overlap at all. Running each one inside 'asyncio.to_thread' gives real
    OS-thread concurrency for that blocking I/O instead.
    """
    if len(repositories) >= 2:
        return await asyncio.gather(*[
            asyncio.to_thread(_process_single_repository_sync, repo, multirepo_request)
            for repo in repositories
        ])
    return [await _process_single_repository(repo, multirepo_request) for repo in repositories]


async def generate_multirepo_docs(request: GenerateMultiRepoDocsRequest) -> dict:
    """Document a list of repositories, optionally aggregating them into one project document.

    Each repository is documented independently via the existing single-repository pipelines (see
    '_process_single_repository'). What happens next depends on 'request.title': a project relationship
    between the repositories is only ever assumed once a title is given — an empty/omitted title means
    the repositories are just a bag of repositories to document, with no aggregation step.

    - Empty/omitted title: there is no project to aggregate into, so the per-repository results are
      returned as-is, one per repository (case 3).
    - Non-empty title, 'use_openkb: true': the title, user input, and every repository's root
      documentation are concatenated into one OpenKB knowledge base, which is then queried for a
      project-level summary (case 1) — the same knowledge-base flow 'docgen/doc_kb.py' uses for a
      single repository, applied one level up.
    - Non-empty title, 'use_openkb: false': the same LLM-driven Markdown-linking approach
      'docgen/doc_tree.py' uses to summarize a directory from its files/subdirectories is reused here
      to summarize the project from its repositories (case 2) — via '_build_linking_instructions' and
      '_build_contents_section', called with one entry per repository instead of per file/subdirectory.
      Because the LLM is only ever given repository-level link targets, it cannot link below repository
      granularity.

    Whenever a title is given (cases 1 and 2), the per-repository results are always included in the
    response alongside the aggregated project document, under 'repositories' — regardless of
    'use_openkb' — so callers never lose access to the individual repository documentation once it's
    been aggregated.
    """
    if not request.repositories:
        raise HTTPException(status_code=400, detail="At least one repository must be provided")

    title = (request.title or "").strip()
    logger.info(
        "Received multi-repository documentation request for %d repositor%s%s",
        len(request.repositories),
        "y" if len(request.repositories) == 1 else "ies",
        f", to be aggregated under project title '{title}'" if title else " (no project title, no aggregation)",
    )

    try:
        repo_results = await _process_repositories(request.repositories, request)
        logger.info("Finished documenting all %d requested repositories", len(repo_results))
        repositories_response = [{"url": result["url"], **result["result"]} for result in repo_results]

        if not title:
            return {"repositories": repositories_response}

        repo_slugs = _assign_repo_slugs([result["url"] for result in repo_results])
        project_context = _build_project_context(request.title, request.user_input)
        repo_doc_blocks = [
            f"Repository: {slug}\n{result['root_documentation']}"
            for slug, result in zip(repo_slugs, repo_results)
        ]

        if request.use_openkb:
            logger.info(
                "Aggregating repositories [%s] into project '%s' via knowledge base",
                ", ".join(repo_slugs), title,
            )
            combined_document = "\n\n".join(filter(None, [project_context] + repo_doc_blocks))
            kb_path = get_or_create_openkb_knowledge_base(combined_document, kb_root)
            summary_query = render_prompt(
                load_shared_prompt_template("project_documentation", doctype=request.doctype),
                ADDITIONAL_CONTEXT="",
                LANGUAGE_INSTRUCTION=build_output_language_instruction(request.documentation_language),
                MERMAID_DIAGRAM=build_mermaid_diagram_instruction(request.include_diagrams, "project", doctype=request.doctype),
            )
            logger.info("Querying knowledge base for project '%s' summary (query ~%d chars)", title, len(summary_query))
            summary_text = query_openkb(summary_query, kb_path)
            logger.info("Project '%s' knowledge-base summary ready (%d chars)", title, len(summary_text or ""))
            return {
                "summary": summary_text,
                "repositories": repositories_response,
            }

        logger.info(
            "Aggregating repositories [%s] into project '%s' via linked project documentation",
            ", ".join(repo_slugs), title,
        )
        child_note_paths = {slug: f"{slug}/README.md" for slug in repo_slugs}
        linking_instructions = _build_linking_instructions({}, {}, child_note_paths, request.documentation_language, doctype=request.doctype)
        additional_context = "\n\n".join(filter(None, [
            project_context,
            linking_instructions.strip(),
            "Repository documentation:\n" + "\n\n".join(repo_doc_blocks),
        ]))
        project_prompt = render_prompt(
            load_shared_prompt_template("project_documentation", doctype=request.doctype),
            ADDITIONAL_CONTEXT=additional_context,
            LANGUAGE_INSTRUCTION=build_output_language_instruction(request.documentation_language),
            MERMAID_DIAGRAM=build_mermaid_diagram_instruction(request.include_diagrams, "project", doctype=request.doctype),
        )
        logger.info("Writing project '%s' documentation from %d repositories (prompt ~%d chars)", title, len(repo_slugs), len(project_prompt))
        project_documentation = _strip_link_backticks(summarize_text_with_llm(project_prompt, f"Summarize this project ({title})"))
        logger.info("Project '%s' documentation ready (%d chars)", title, len(project_documentation or ""))

        contents_section = _build_contents_section({}, child_note_paths)
        if contents_section:
            project_documentation = f"{project_documentation}\n\n{contents_section}"

        vault_files = {"README.md": project_documentation}
        children_tree = []
        for slug, result in zip(repo_slugs, repo_results):
            repo_vault = result["result"].get("vault_files") or {"README.md": result["root_documentation"]}
            for rel_path, content in repo_vault.items():
                vault_files[f"{slug}/{rel_path}"] = content
            children_tree.append({
                "url": result["url"],
                "note_path": f"{slug}/README.md",
                "summary": result["root_documentation"],
            })

        logger.info("Multi-repository documentation complete: project '%s', %d repositories, %d vault file(s)", title, len(repo_slugs), len(vault_files))
        return {
            "documentation": project_documentation,
            "tree": {
                "path": ".",
                "note_path": "README.md",
                "summary": project_documentation,
                "children": children_tree,
            },
            "vault_files": vault_files,
            "repositories": repositories_response,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error generating multi-repository documentation")
        raise HTTPException(status_code=500, detail=f"Error generating multi-repository documentation: {str(exc)}")


__all__ = [
    "generate_multirepo_docs",
]
