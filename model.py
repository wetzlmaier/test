from enum import Enum
from typing import List, Optional

from pydantic import BaseModel


class DiagramType(str, Enum):
    """Kind of Mermaid diagram a caller can request for repository/directory documentation.

    'COMPONENT' asks for a UML class diagram (when the components are classes) or a component diagram
    (otherwise), visualizing the important components/classes and their relationships. 'SEQUENCE' asks for
    a sequence diagram of a key interaction/workflow. Both only make sense for code-related content — the
    prompt itself is instructed to omit the diagram if the repository/directory doesn't genuinely involve
    it (e.g. a directory holding only configuration files).
    """

    COMPONENT = "COMPONENT"
    SEQUENCE = "SEQUENCE"


class GenerateDocsRequest(BaseModel):
    url: str
    token: Optional[str] = None
    branch: Optional[str] = None
    regenerate: Optional[bool] = False
    use_openkb: Optional[bool] = False
    documentation_language: Optional[str] = "en"
    ignore_items: Optional[List[str]] = None
    include_items: Optional[List[str]] = None
    include_diagrams: Optional[List[DiagramType]] = None
    # Which prompt set to generate documentation with (e.g. 'general', 'company', or a doctype the
    # repository itself ships under '.docgen/prompts/<doctype>/'). Defaults to the server's configured
    # 'DEFAULT_DOCTYPE' ('general' unless overridden) when omitted.
    doctype: Optional[str] = None


class RepositoryRequest(BaseModel):
    url: str
    branch: Optional[str] = None
    ignore_items: Optional[List[str]] = None
    include_items: Optional[List[str]] = None
    token: Optional[str] = None
    use_openkb: Optional[bool] = False
    # Doctype for this repository specifically — repositories in the same multi-repo request can use
    # different doctypes, e.g. one shipping its own custom '.docgen/prompts/someother/'.
    doctype: Optional[str] = None


class GenerateMultiRepoDocsRequest(BaseModel):
    title: Optional[str] = None
    user_input: Optional[str] = None
    token: Optional[str] = None
    use_openkb: Optional[bool] = False
    documentation_language: Optional[str] = "en"
    regenerate: Optional[bool] = False
    include_diagrams: Optional[List[DiagramType]] = None
    # Doctype used for the project-level aggregation prompt only (see 'docgen/doc_multirepo.py'); each
    # repository's own documentation still uses its own 'RepositoryRequest.doctype'.
    doctype: Optional[str] = None
    repositories: List[RepositoryRequest]


__all__ = [
    "DiagramType",
    "GenerateDocsRequest",
    "RepositoryRequest",
    "GenerateMultiRepoDocsRequest",
]
