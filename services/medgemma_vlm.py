"""
medgemma_vlm.py

Thin wrapper that launches vLLM's OpenAI-compatible server.

This replaces the previous FastAPI-based implementation.

Usage:
    python medgemma_vlm.py \
        --model google/medgemma-1.5-4b-it \
        --host 0.0.0.0 \
        --port 8080
"""

import argparse
import signal
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Launch vLLM OpenAI-compatible server.")

    parser.add_argument(
        "--model",
        type=str,
        default="google/medgemma-1.5-4b-it",
        help="Model ID (HuggingFace repo or local path).",
    )

    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help='Host for the HTTP server (default: "0.0.0.0")',
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the HTTP server (default: 8080)",
    )

    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass --trust-remote-code to vLLM.",
    )

    args = parser.parse_args()

    cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]

    if args.trust_remote_code:
        cmd.append("--trust-remote-code")

    print("Launching vLLM server:")
    print(" ", " ".join(cmd))
    print()

    # Launch vLLM as a child process
    process = subprocess.Popen(cmd)

    def shutdown_handler(signum, frame):
        print("\nShutting down vLLM...")
        process.terminate()
        process.wait()
        sys.exit(0)

    # Forward termination signals
    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    # Wait for vLLM to exit
    process.wait()


if __name__ == "__main__":
    main()
