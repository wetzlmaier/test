import requests
import os
import time
import json


from tests_config import REPO_URL, GITLAB_REPO_URL

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
OUTPUT_DIR = "output"
SEAPATH_SKIP_REPOS = 16


def get_repos_to_process(repos, skip_count=0):
    """Return the repository list with the first N repositories skipped."""
    try:
        skip_count = int(skip_count)
    except (TypeError, ValueError) as exc:
        raise ValueError("skip_count must be an integer") from exc

    if skip_count < 0:
        raise ValueError("skip_count cannot be negative")

    return repos[skip_count:]


def test_get_repos_to_process_skips_the_first_repos():
    repos = [{"name": "repo-1"}, {"name": "repo-2"}, {"name": "repo-3"}]
    assert get_repos_to_process(repos, 0) == repos
    assert get_repos_to_process(repos, 1) == [{"name": "repo-2"}, {"name": "repo-3"}]
    assert get_repos_to_process(repos, 5) == []


def test_generate_docs_localhost():
    resp = requests.post(f"{API_BASE}/generate-docs", json={"url": REPO_URL}, timeout=60)
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, dict)
    assert "documentation" in data


def test_summarize_document_localhost():
    # Provide a small dummy document to summarize
    dummy = "# Project\n\nThis is a tiny project used for tests."
    resp = requests.post(f"{API_BASE}/summarize-document", json={"document": dummy}, timeout=60)
    assert resp.status_code == 200
    data = resp.json()
    assert "summary" in data


def test_generate_and_summarize_with_gitlab_creds_localhost():
    # Uses a GitLab HTTPS URL and passes a fake token field. The service must be running locally.
    token = os.getenv("TEST_GITLAB_TOKEN", "fake-token")
    payload = {"url": GITLAB_REPO_URL, "token": token}
    resp = requests.post(f"{API_BASE}/generate-and-summarize", json=payload, timeout=120)
    # Accept either 200 or 400/404 depending on network access; if 200 verify shape
    if resp.status_code == 200:
        data = resp.json()
        assert "summary" in data
    else:
        # If the service cannot reach GitLab or fails to clone, ensure we get a JSON error
        try:
            _ = resp.json()
        except Exception:
            assert False, f"Non-JSON response from service: {resp.status_code}"


def test_generate_docs_for_all_seapath_repos_localhost():
    """Discover all public repos under https://github.com/seapath and invoke generate-docs for each."""
    owner = "seapath"
    headers = {
        "Accept": "application/vnd.github+json"
    }

    repos = []
    page = 1
    while True:
        url = f"https://api.github.com/orgs/{owner}/repos?per_page=100&page={page}"
        response = requests.get(url, headers=headers, timeout=300)
        assert response.status_code == 200, f"GitHub API failed: {response.status_code} {response.text}"
        page_items = response.json()
        if not isinstance(page_items, list):
            raise AssertionError(f"Unexpected GitHub response format: {type(page_items)}")
        if not page_items:
            break
        repos.extend(page_items)
        page += 1

    if not repos:
        # Fallback to user repos if organization lookup returned none
        page = 1
        while True:
            url = f"https://api.github.com/users/{owner}/repos?per_page=100&page={page}"
            response = requests.get(url, headers=headers, timeout=300)
            assert response.status_code == 200, f"GitHub API failed: {response.status_code} {response.text}"
            page_items = response.json()
            if not page_items:
                break
            repos.extend(page_items)
            page += 1

    assert repos, f"No public repositories found for {owner}"

    skip_count = SEAPATH_SKIP_REPOS
    repos_to_process = get_repos_to_process(repos, skip_count=skip_count)
    if skip_count:
        print(f"Skipping first {skip_count} repositories for {owner}.")
    assert repos_to_process, f"No repositories to process after skipping {skip_count} repo(s) for {owner}."

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved_files = []

    for repo in repos_to_process:
        if not isinstance(repo, dict):
            continue
        clone_url = repo.get("clone_url")
        name = repo.get("name")
        if not clone_url or not name:
            continue

        payload = {"url": clone_url}
        resp = requests.post(f"{API_BASE}/generate-docs", json=payload, timeout=10800)
        if resp.status_code != 200:
            # Skip repos that cannot be processed but keep going
            continue

        data = resp.json()
        documentation = data.get("documentation")
        if not documentation or not isinstance(documentation, str):
            continue

        filename = os.path.join(OUTPUT_DIR, f"{name}.md")
        with open(filename, "w", encoding="utf-8") as f:
            f.write(documentation)
        saved_files.append(filename)

    assert saved_files, f"No documentation files were generated for repos under {owner}."


if __name__ == "__main__":
    # Simple runner to execute the tests when the file is run directly
    tests = [
        #test_generate_docs_localhost,
        #test_summarize_document_localhost,
        #test_generate_and_summarize_with_gitlab_creds_localhost,
        test_generate_docs_for_all_seapath_repos_localhost,
    ]

    for t in tests:
        print(f"Running {t.__name__}...")
        try:
            t()
            print(f"{t.__name__}: OK\n")
        except AssertionError as ae:
            print(f"{t.__name__}: FAILED - {ae}")
            raise SystemExit(1)
        except Exception as e:
            print(f"{t.__name__}: ERROR - {e}")
            raise SystemExit(2)

    print("All authorized tests executed successfully.")
