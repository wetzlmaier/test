import requests
import json
import os
import time
import sys
from tests_config import REPO_URL, GITLAB_REPO_URL

# Configuration
API_BASE_URL = "http://localhost:8000"
ENDPOINT = "/generate-docs"
SUMMARY_ENDPOINT = "/summarize-document"
COMBINED_ENDPOINT = "/generate-and-summarize"
TARGET_REPO_URL = REPO_URL


OUTPUT_FILE = "Documentation_Raw.md"
SUMMARY_OUTPUT_FILE = "Documentation_Short.md"

def invoke_documentation_service():
    """
    Invokes the Code Documentation Generator service.
    """
    full_url = f"{API_BASE_URL}{ENDPOINT}"
    payload = {"url": TARGET_REPO_URL}

    print(f"{'='*60}")
    print(f"Invoking Documentation Service")
    print(f"{'='*60}")
    print(f"API Endpoint: {full_url}")
    print(f"Repository:   {TARGET_REPO_URL}")
    print(f"Output File:  {OUTPUT_FILE}")
    print("-" * 60)
    print("Request sent. Waiting for response (this may take several minutes)...")
    print("-" * 60)

    start_time = time.time()

    try:
        # No timeout set - LLM requests can take the time they need
        response = requests.post(full_url, json=payload, timeout=None)
        
        # Check for HTTP errors
        response.raise_for_status()
        
        # Parse JSON response
        data = response.json()
        
        # Extract documentation
        documentation = data.get("documentation", "")
        
        if not documentation:
            print("Warning: No documentation content received.")
            return

        # Save to file
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(documentation)

        elapsed_time = time.time() - start_time
        
        print("\n" + "="*60)
        print("SUCCESS!")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
        print(f"Documentation saved to: {OUTPUT_FILE}")
        print("="*60)
        
        # Print preview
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


def invoke_summary_service():
    """
    Invokes the new document summarization endpoint using Documentation.md as input.
    """
    full_url = f"{API_BASE_URL}{SUMMARY_ENDPOINT}"

    print(f"{'='*60}")
    print(f"Invoking Summary Service")
    print(f"{'='*60}")
    print(f"API Endpoint: {full_url}")
    print(f"Input File:   {OUTPUT_FILE}")
    print(f"Output File:  {SUMMARY_OUTPUT_FILE}")
    print("-" * 60)

    if not os.path.exists(OUTPUT_FILE):
        print(f"[ERROR] Input documentation file not found: {OUTPUT_FILE}")
        sys.exit(1)

    try:
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            document_text = f.read()

        response = requests.post(full_url, json={"document": document_text}, timeout=None)
        response.raise_for_status()

        data = response.json()
        summary = data.get("summary", "")

        if not summary:
            print("Warning: No summary content received.")
            return

        with open(SUMMARY_OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(summary)

        print("\n" + "="*60)
        print("SUMMARY SUCCESS!")
        print(f"Summary saved to: {SUMMARY_OUTPUT_FILE}")
        print("="*60)
        print("\n--- Preview (First 500 characters) ---")
        print(summary[:500])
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
    # Run documentation, summarization, and combined flows sequentially
    print("Running documentation generation...")
    """
    try:
        invoke_documentation_service()
    except SystemExit:
        pass

    print("Running summarization...")"""
    try:
        invoke_summary_service()
    except SystemExit:
        pass
"""
    print("Running combined generate-and-summarize...")
    try:
        # Combined endpoint will accept same payload as generate-docs
        full_url = f"{API_BASE_URL}{COMBINED_ENDPOINT}"
        payload = {"url": TARGET_REPO_URL}
        response = requests.post(full_url, json=payload, timeout=None)
        if response.ok:
            print("Combined endpoint response:")
            print(response.json())
        else:
            print("Combined endpoint failed:", response.status_code)
            try:
                print(response.text)
            except:
                pass
    except Exception as e:
        print("Combined invocation error:", e)"""