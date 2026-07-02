import requests
import json
import os
import time
import sys
from tests_config import REPO_URL, GITLAB_REPO_URL

# Configuration
API_BASE_URL = "http://localhost:8000"
ENDPOINT = "/generate-docs"
TARGET_REPO_URL = REPO_URL
OUTPUT_FILE = "Documentation_Raw.md"


def invoke_raw_documentation_service():
    """
    Invokes the Code Documentation Generator service in raw mode.
    """
    full_url = f"{API_BASE_URL}{ENDPOINT}"
    payload = {"url": TARGET_REPO_URL, "raw": True}

    print(f"{'='*60}")
    print(f"Invoking Documentation Service (raw mode)")
    print(f"{'='*60}")
    print(f"API Endpoint: {full_url}")
    print(f"Repository:   {TARGET_REPO_URL}")
    print(f"Output File:  {OUTPUT_FILE}")
    print(f"Request payload: {json.dumps(payload)}")
    print("-" * 60)
    print("Request sent. Waiting for response...")
    print("-" * 60)

    start_time = time.time()

    try:
        response = requests.post(full_url, json=payload, timeout=None)
        response.raise_for_status()

        data = response.json()
        documentation = data.get("documentation", "")

        if not documentation:
            print("Warning: No documentation content received.")
            return

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(documentation)

        elapsed_time = time.time() - start_time

        print("\n" + "="*60)
        print("SUCCESS!")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
        print(f"Documentation saved to: {OUTPUT_FILE}")
        print("="*60)
        print("\n--- Preview (First 1000 characters) ---")
        print(documentation[:1000])
        print("--- End of Preview ---\n")

    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Connection Refused.")
        print("Is the server running? (e.g., 'uvicorn app:app --reload')")
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"\n[ERROR] HTTP Error: {e}")
        try:
            print(f"Response Body: {e.response.text}")
        except:
            pass
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    print("Running raw documentation generation test...")
    invoke_raw_documentation_service()
