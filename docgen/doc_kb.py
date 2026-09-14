import os
import tempfile

from fastapi import HTTPException
from git.exc import GitCommandError

from model import GenerateDocsRequest
from docgen.config import kb_root, logger
from docgen.file_doc import generate_file_documentation
from docgen.prompt_loader import build_mermaid_diagram_instruction, build_output_language_instruction, load_shared_prompt_template, render_prompt
from docgen.utils import (
    analyze_repository_structure,
    build_authenticated_clone_url,
    clone_repository_at_branch,
    get_or_create_openkb_knowledge_base,
    query_openkb,
    select_key_files,
)


async def generate_doc_kb(request: GenerateDocsRequest):
    """Generate a knowledge-base-backed documentation summary for a repository.

    1. Clones the repository and selects the files to document (excluding hidden directories, same
       selection as the hierarchical clustering flow).
    2. Documents each file individually, using the same per-file documentation generation as doc_tree.py.
    3. Joins all file documentations into one large document.
    4. Ingests that document into an OpenKB knowledge base.
    5. Queries the knowledge base for a summary, reusing the same shared 'repository_documentation' prompt
       that the hierarchical clustering flow uses to write its polished top-level README.
    """
    logger.info("Received knowledge-base documentation request for %s", request.url)
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_name = request.url.split("/")[-1].replace(".git", "")
            repo_path = os.path.join(temp_dir, repo_name)
            logger.info("Cloning repository %s into %s", request.url, repo_path)

            try:
                clone_url = build_authenticated_clone_url(
                    request.url,
                    token=getattr(request, "token", None),
                )
                clone_repository_at_branch(clone_url, repo_path, branch=getattr(request, "branch", None))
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

            documentation_language = getattr(request, "documentation_language", None)
            doctype = getattr(request, "doctype", None)

            documentation_parts = []
            for file_path, content in selected_files:
                if not isinstance(content, str) or not content.strip():
                    continue
                rel_path = os.path.relpath(file_path, repo_path)
                documentation, _symbols = generate_file_documentation(rel_path, content, repo_path=repo_path, documentation_language=documentation_language, doctype=doctype)
                documentation_parts.append(f"File: {rel_path}\n{documentation}")

            if not documentation_parts:
                raise HTTPException(status_code=400, detail="No file documentation could be generated for the repository")

            combined_documentation = "\n\n".join(documentation_parts)

            kb_path = get_or_create_openkb_knowledge_base(combined_documentation, kb_root)
            summary_query = render_prompt(
                load_shared_prompt_template("repository_documentation", repo_path=repo_path, doctype=doctype),
                ADDITIONAL_CONTEXT="",
                LANGUAGE_INSTRUCTION=build_output_language_instruction(documentation_language),
                MERMAID_DIAGRAM=build_mermaid_diagram_instruction(getattr(request, "include_diagrams", None), "repository", repo_path=repo_path, doctype=doctype),
            )
            summary_text = query_openkb(summary_query, kb_path)

            return {"summary": summary_text}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error generating knowledge-base documentation for %s", request.url)
        raise HTTPException(status_code=500, detail=f"Error generating knowledge-base documentation: {str(exc)}")


__all__ = [
    "generate_doc_kb",
]
