# Code Documentation Generator

A FastAPI service that turns repository URLs into markdown documentation using an LLM, and can also summarize markdown into README-style output.

## What it does

- Clones public or private GitHub and GitLab repositories over HTTPS
- Generates repository documentation as markdown
- Summarizes markdown documents into concise README-style summaries
- Supports a combined `/generate-and-summarize` flow
- Supports multi-repository processing for a GitHub organization or project URL
- Stores reusable knowledge-base data under a configurable folder using deterministic hashes
- Offers a raw mode that returns the selected source content without LLM processing

## API endpoints

### `POST /generate-docs`
Generate documentation for a single repository.

Request body:

```json
{
  "url": "https://github.com/owner/repo.git",
  "token": "optional-token",
  "username": "optional-username",
  "password": "optional-password",
  "raw": false
}
```

Returns:

```json
{
  "documentation": "# Generated documentation..."
}
```

### `POST /generate-and-summarize`
Run documentation generation and then summarize the result in one request.

### `POST /generate-and-summarize-chunked`
Use a chunked workflow for larger repositories to stay within LLM token limits.

### `POST /generate-multi-repo-docs`
Generate combined documentation for multiple repositories discovered from a project URL or provided explicitly.

Request body:

```json
{
  "project_url": "https://github.com/seapath",
  "repo_urls": ["https://github.com/seapath/repo-one.git"],
  "token": "optional-token"
}
```

### `POST /summarize-document`
Summarize an existing markdown document.

### `GET /health`
Returns a simple health status payload.

### `GET /`
Returns a short service overview and available endpoints.

## Supported repository providers

- GitHub HTTPS repository URLs
- GitLab HTTPS repository URLs
- Private repositories via HTTPS credentials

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

- `LLM_BASE_URL` — base URL of the LLM endpoint used for documentation generation
- `LLM_MODEL` — model name used for repository documentation generation
- `OPENAI_API_KEY` — API key for OpenAI-based summarization
- `OPENAI_MODEL` — model name used by summarization
- `KNOWLEDGE_BASE_ROOT` — folder where persistent knowledge-base data is stored (default `/kb`)
- `LOG_LEVEL` — logging level (default `INFO`)

Example:

```bash
$env:LLM_BASE_URL="https://your-llm-endpoint/v1"
$env:LLM_MODEL="your-model"
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_MODEL="gpt-4o"
$env:KNOWLEDGE_BASE_ROOT="./kb"
```

## Example usage

Generate documentation:

```bash
curl -X POST http://localhost:8000/generate-docs \
  -H "Content-Type: application/json" \
  -d '{"url": "https://github.com/owner/repo.git"}'
```

Generate documentation and summarize it in one call:

```bash
curl -X POST http://localhost:8000/generate-and-summarize \
  -H "Content-Type: application/json" \
  -d '{"url": "https://gitlab.com/group/project.git"}'
```

Summarize an existing markdown document:

```bash
curl -X POST http://localhost:8000/summarize-document \
  -H "Content-Type: application/json" \
  -d '{
    "document": "# Project Docs\n...",
    "overview_min_words": 60,
    "overview_max_words": 120
  }'
```

## Testing

The repository includes a few lightweight test scripts:

- `test.py` — exercises the local API with a basic request
- `test_authorized.py` — exercises the local API and includes a GitLab credentialed flow
- `tests_config.py` — test configuration helpers used by the authorized test flow

To run the authorized batch test, use:

```bash
python test_authorized.py
```

If you want to skip the first N repositories in the Seapath batch run, update the top-level `SEAPATH_SKIP_REPOS` variable in `test_authorized.py` before running it.

## Notes

- The service focuses on key repository files and may not cover every file in very large repositories.
- Private repository access works through HTTPS credentials such as a token or username/password.
- Summarization depends on valid LLM/OpenAI configuration.
