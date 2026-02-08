"""
Mock LLM (OpenAI-compatible /responses) service for local testing.

Provides a minimal HTTP server that mimics the MedGemma/LLM responses API.
Accepts POST /v1/responses with image+text input and returns a fixed
"Normal Study" JSON response. Used when the real VLM is not deployed.

Usage:
    python -m nairAI.mock.mock_llm_service --host 0.0.0.0 --port 8001
    # Or from repo root:
    python nairAI/mock/mock_llm_service.py --port 8001
"""

import argparse
from typing import Any, Dict
import uvicorn

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

APP = FastAPI(
    title="Mock LLM Service",
    description="OpenAI-compatible mock for /v1/responses; returns Normal Study.",
    version="0.1.0",
)


@APP.get("/health")
async def health() -> JSONResponse:
    """Health check for orchestration and load balancers."""
    return JSONResponse({"status": "healthy", "service": "mock_llm"})


@APP.post("/v1/responses")
async def create_response(request: Request) -> JSONResponse:
    """Echo back a Normal Study JSON; count images from request."""
    payload: Dict[str, Any] = await request.json()
    input_messages = payload.get("input", [])
    num_images = 0
    for message in input_messages:
        for item in message.get("content", []):
            if item.get("type") == "input_image":
                num_images += 1

    text = (
        "### Reasoning\n"
        "The mock model detected no significant findings.\n"
        "### JSON\n"
        "```json\n"
        "{\n"
        '  "diagnosis": "Normal Study",\n'
        '  "findings": []\n'
        "}\n"
        "```\n"
        f"\n(Mock) Images received: {num_images}"
    )

    response = {
        "output": [
            {
                "content": [
                    {"type": "output_text", "text": text},
                ]
            }
        ],
        "mock": True,
    }
    return JSONResponse(response)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run mock LLM service (OpenAI /v1/responses compatible)."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Bind host (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Bind port (default: 8001)",
    )
    args = parser.parse_args()

    uvicorn.run(APP, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
