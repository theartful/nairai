import argparse
import asyncio
import gc
import json
import os
import traceback
import uuid
from datetime import datetime
from typing import Any, List, Literal, Optional, Tuple, Union

import hashlib
import copy
from collections import deque
from dataclasses import dataclass

from mlx_vlm.utils import prepare_inputs
from mlx_vlm.models import cache as vlm_cache

import mlx.core as mx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from huggingface_hub import scan_cache_dir
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Required, TypeAlias, TypedDict

from mlx_vlm.generate import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_PATH,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    generate,
    stream_generate,
)
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load
from mlx_vlm.version import __version__

import copy
import mlx.core as mx
from mlx_vlm.utils import prepare_inputs
import mlx_vlm.models.cache as vlm_cache

app = FastAPI(
    title="Custom MLX-VLM Inference API",
    description="API for using Vision Language Models (VLMs) and Omni Models (Vision, Audio and Video support) with MLX.",
    version=__version__,
)

def _dprint(*args):
    print("[PROMPT_CACHE]", *args)

class LRUPromptCache:
    @dataclass
    class CacheEntry:
        prompt_cache: list
        count: int

    @dataclass
    class SearchResult:
        model: Any
        exact: list | None
        shorter: list | None
        longer: list | None
        common_prefix: int

    def __init__(self, max_size: int = 32):
        self.max_size = max_size
        self._cache = {}
        self._lru = deque()

    def _search(self, namespace, tokens):
        if namespace not in self._cache:
            return self.SearchResult(namespace, None, None, None, 0)

        current = self._cache[namespace]
        last_cache_index = -1
        index = 0

        while index < len(tokens) and tokens[index] in current:
            current = current[tokens[index]]
            if "cache" in current:
                last_cache_index = index
            index += 1

        # Exact match
        if last_cache_index == len(tokens) - 1:
            return self.SearchResult(namespace, tokens, None, None, 0)

        # Shorter prefix match (last cached token position)
        shorter = tokens[: last_cache_index + 1] if last_cache_index >= 0 else None

        # We explicitly do not support "longer" for VLM
        return self.SearchResult(namespace, None, shorter, None, index)

    def _get(self, namespace, tokens):
        current = self._cache[namespace]
        for tok in tokens:
            current = current[tok]
        return current["cache"]

    def _delete(self, namespace, tokens):
        path = [self._cache[namespace]]
        for tok in tokens:
            path.append(path[-1][tok])
        del path[-1]["cache"]
        for i in reversed(range(len(tokens))):
            d_prev, d, t = path[i], path[i + 1], tokens[i]
            if len(d) > 0:
                break
            del d_prev[t]

    def _extract(self, namespace, tokens):
        cache_entry = self._get(namespace, tokens)
        return self.CacheEntry(copy.deepcopy(cache_entry.prompt_cache), 1)

    def fetch_nearest_cache(self, namespace, tokens, *, allow_shorter: bool = False):
        """
        VLM-safe cache fetch.

        For Gemma3 VLM, you almost always want exact-only because partial prefix caches
        require you to prefill the remainder (which we are NOT doing in the caller).
        """
        result = self._search(namespace, tokens)

        if result.exact is not None:
            _dprint("HIT exact", "len(tokens)=", len(tokens))
            cache_entry = self._extract(result.model, result.exact)
            return cache_entry.prompt_cache, []

        if allow_shorter and result.shorter is not None:
            _dprint(
                "HIT shorter",
                "short_len=", len(result.shorter),
                "full_len=", len(tokens),
                "rest=", len(tokens) - len(result.shorter),
            )
            cache_entry = self._extract(result.model, result.shorter)
            prefix_len = len(result.shorter)
            return cache_entry.prompt_cache, tokens[prefix_len:]

        _dprint("MISS", "len(tokens)=", len(tokens))
        return None, tokens

    def insert_cache(self, namespace, tokens, prompt_cache):
        if namespace not in self._cache:
            self._cache[namespace] = {}

        current = self._cache[namespace]
        for tok in tokens:
            current = current.setdefault(tok, {})

        if "cache" in current:
            # Make sure to update recentness in LRU when cache is reused
            try:
                self._lru.remove((namespace, tokens))
            except ValueError:
                pass
            self._lru.append((namespace, tokens))
            _dprint("INSERT bump", "len(tokens)=", len(tokens), "count=", current["cache"].count)
        else:
            current["cache"] = self.CacheEntry(prompt_cache, 1)
            self._lru.append((namespace, tokens))
            _dprint("INSERT new", "len(tokens)=", len(tokens))

        # Evict LRU
        if len(self._lru) > self.max_size:
            old_ns, old_tokens = self._lru.popleft()
            _dprint("EVICT", "len(tokens)=", len(old_tokens))
            self._delete(old_ns, old_tokens)

        _dprint("LRU size", len(self._lru), "/", self.max_size)

PROMPT_CACHE = LRUPromptCache(max_size=int(os.getenv("PROMPT_CACHE_SIZE", "32")))

def _sig(items: list[str]) -> str:
    h = hashlib.sha1()
    for x in items:
        h.update((x or "").encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()

MAX_IMAGES = 10  # Maximum number of images to process at once

# Loading/unloading utilities

model_cache = {}


class FlexibleBaseModel(BaseModel):
    """Base model that ignores/accepts any unknown OpenAI SDK fields."""

    model_config = ConfigDict(extra="allow")


def load_model_resources(model_path: str, adapter_path: Optional[str]):
    """
    Loads model, processor, and config based on paths.
    Handles potential loading errors.
    """
    try:
        print(f"Loading model from: {model_path}")
        if adapter_path:
            print(f"Loading adapter from: {adapter_path}")
        # Use the load function from utils.py which handles path resolution and loading
        trust_remote_code = (
            os.environ.get("MLX_TRUST_REMOTE_CODE", "false").lower() == "true"
        )
        model, processor = load(
            model_path, adapter_path, trust_remote_code=trust_remote_code
        )
        config = model.config
        print("Model and processor loaded successfully.")
        return model, processor, config
    except Exception as e:
        print(f"Error loading model {model_path}: {e}")
        traceback.print_exc()  # Print detailed traceback for debugging
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


def get_cached_model(model_path: str, adapter_path: Optional[str] = None):
    """
    Factory function to get or load the appropriate model resources from cache or by loading.
    """
    global model_cache

    cache_key = (model_path, adapter_path)

    # Return from cache if already loaded and matches the requested paths
    if model_cache.get("cache_key") == cache_key:
        print(f"Using cached model: {model_path}, Adapter: {adapter_path}")
        return model_cache["model"], model_cache["processor"], model_cache["config"]

    # If cache exists but doesn't match, clear it
    if model_cache:
        print("New model request, clearing existing cache...")
        unload_model_sync()  # Use a synchronous version for internal call

    # Load the model resources
    model, processor, config = load_model_resources(model_path, adapter_path)

    model_cache = {
        "cache_key": cache_key,
        "model_path": model_path,
        "adapter_path": adapter_path,
        "model": model,
        "processor": processor,
        "config": config,
    }

    return model, processor, config


# Synchronous unload function for internal use
def unload_model_sync():
    global model_cache
    if not model_cache:
        return False

    print(
        f"Unloading model: {model_cache.get('model_path')}, Adapter: {model_cache.get('adapter_path')}"
    )
    # Clear references
    model_cache = {}
    # Force garbage collection
    gc.collect()
    mx.clear_cache()
    print("Model unloaded and cache cleared.")
    return True


def cached_stream_generate_vlm(
    *,
    model,
    processor,
    formatted_prompt: str,
    images: list[str] | None,
    audio: list[str] | None,
    model_cache_key: tuple,  # (model_path, adapter_path)
    temperature: float,
    max_tokens: int,
    top_p: float,
    resize_shape=None,
    max_kv_size=None,
    kv_bits=None,
    kv_group_size=64,
    quantized_kv_start=0,
    prefill_step_size=None,
):
    image_token_index = getattr(model.config, "image_token_index", None)

    add_special_tokens = (
        not hasattr(processor, "chat_template")
        if model.config.model_type in ["gemma3", "gemma3n"]
        else True
    )

    # Build full multimodal inputs ONCE
    inputs = prepare_inputs(
        processor,
        images=images,
        audio=audio,
        prompts=formatted_prompt,
        image_token_index=image_token_index,
        resize_shape=resize_shape,
        add_special_tokens=add_special_tokens,
    )

    input_ids = inputs["input_ids"]  # [1, seq]
    pixel_values = inputs.get("pixel_values", None)
    mask = inputs.get("attention_mask", None)
    _dprint("PREP seq_len", int(input_ids.shape[1]))
    _dprint("PREP has pixel_values?", pixel_values is not None)
    _dprint("PREP mask shape", None if mask is None else tuple(mask.shape))

    data_kwargs = {
        k: v
        for k, v in inputs.items()
        if k not in ["input_ids", "pixel_values", "attention_mask"]
    }

    # Namespace includes multimodal identity so we never reuse across different images/audio
    namespace = (model_cache_key, _sig(images or []), _sig(audio or []))

    # We key the cache on the FULL prompt tokens, but the stored cache state is "prefill up to seq-1"
    prompt_tokens = input_ids.reshape(-1).tolist()

    # Try to fetch a PREFILL cache for this exact prompt
    prefill_cache, _ = PROMPT_CACHE.fetch_nearest_cache(namespace, prompt_tokens, allow_shorter=False)

    if prefill_cache is None:
        # Build the prefill cache (all tokens except last)
        prefill_cache = vlm_cache.make_prompt_cache(
            model.language_model,
            max_kv_size=max_kv_size,
        )

        # Need embeddings for the full sequence so we can prefill cleanly
        embedding_output = model.get_input_embeddings(
            input_ids, pixel_values, mask=mask, **data_kwargs
        )
        inputs_embeds = embedding_output.inputs_embeds

        # kwargs for the language model call (cross-attn, etc.)
        lm_kwargs = {
            k: v
            for k, v in embedding_output.to_dict().items()
            if k != "inputs_embeds" and v is not None
        }

        seq_len = inputs_embeds.shape[1]
        if seq_len < 2:
            # Degenerate prompt; just cache as-is
            PROMPT_CACHE.insert_cache(namespace, prompt_tokens, prefill_cache)
        else:
            # Prefill everything except the last token
            # (Chunk if you want to control peak memory)
            step = prefill_step_size or 2048
            to_prefill = seq_len - 1
            start = 0
            while start < to_prefill:
                n = min(step, to_prefill - start)
                model.language_model(
                    input_ids[:, start : start + n],
                    inputs_embeds=inputs_embeds[:, start : start + n],
                    cache=prefill_cache,
                    **lm_kwargs,
                )
                # materialize cache state
                mx.eval([c.state for c in prefill_cache])
                start += n

            # Store the prefill cache for exact prompt reuse
            PROMPT_CACHE.insert_cache(namespace, prompt_tokens, prefill_cache)

    # IMPORTANT:
    # Generation MUTATES cache, so we must use a copy per request.
    # Your LRUPromptCache already deep-copies on _extract sometimes, but to be safe here:
    request_cache = copy.deepcopy(prefill_cache)

    # Now always feed ONLY the last token to start decoding
    last_token_ids = input_ids[:, -1:]  # [1, 1]

    # After multimodal prefill, decoding must be TEXT-ONLY for Gemma3:
    # - no pixel_values
    # - no attention mask for the full prompt
    # - no multimodal data_kwargs
    gen_kwargs = dict(
        input_ids=last_token_ids,          # [1, 1]
        pixel_values=None,                 # IMPORTANT
        mask=None,                         # IMPORTANT
        prompt_cache=request_cache,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        max_kv_size=max_kv_size,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
        quantized_kv_start=quantized_kv_start,
    )

    if prefill_step_size is not None:
        gen_kwargs["prefill_step_size"] = prefill_step_size
    _dprint("GEN input_ids shape", tuple(last_token_ids.shape))
    _dprint("GEN pixel_values is None?", True)
    _dprint("GEN mask is None?", True)
    iterator = stream_generate(
        model=model,
        processor=processor,
        prompt="",     # ignored because input_ids provided
        image=None,
        audio=None,
        **gen_kwargs,
    )

    for chunk in iterator:
        yield chunk
# OpenAI API Models

# Models for /responses endpoint


class ResponseInputTextParam(TypedDict, total=False):
    text: Required[str]
    type: Required[
        Literal["input_text", "text"]
    ]  # The type of the input item. Always `input_text`.


class ResponseInputImageParam(TypedDict, total=False):
    detail: Literal["high", "low", "auto"] = Field(
        "auto", description="The detail level of the image to be sent to the model."
    )
    """The detail level of the image to be sent to the model.

    One of `high`, `low`, or `auto`. Defaults to `auto`.
    """
    type: Required[
        Literal["input_image"]
    ]  # The type of the input item. Always `input_image`.
    image_url: Required[str]
    file_id: Optional[str]
    """The ID of the file to be sent to the model.
     NOTE : wouldn't this help the model if we passed the file_id as well to the vlm models
    """


class InputAudio(TypedDict, total=False):
    data: Required[str]
    format: Required[str]


class ResponseInputAudioParam(TypedDict, total=False):
    type: Required[
        Literal["input_audio"]
    ]  # The type of the input item. Always `input_audio`.
    input_audio: Required[InputAudio]


class ImageUrl(TypedDict, total=False):
    url: Required[str]


class ResponseImageUrlParam(TypedDict, total=False):
    type: Required[
        Literal["image_url"]
    ]  # The type of the input item. Always`image_url`.
    image_url: Required[ImageUrl]


ResponseInputContentParam: TypeAlias = Union[
    ResponseInputTextParam,
    ResponseInputImageParam,
    ResponseImageUrlParam,
    ResponseInputAudioParam,
]

ResponseInputMessageContentListParam: TypeAlias = List[ResponseInputContentParam]


class ResponseOutputText(TypedDict, total=False):
    text: Required[str]
    type: Required[
        Literal["output_text"]
    ]  # The type of the output item. Always `output_text`


ResponseOutputMessageContentList: TypeAlias = List[ResponseOutputText]


class ChatMessage(FlexibleBaseModel):
    role: Literal["user", "assistant", "system", "developer"] = Field(
        ...,
        description="Role of the message sender (e.g., 'system', 'user', 'assistant').",
    )
    content: Union[
        str, ResponseInputMessageContentListParam, ResponseOutputMessageContentList
    ] = Field(..., description="Content of the message.")


class OpenAIRequest(FlexibleBaseModel):
    """
    OpenAI-compatible request structure.
    Using this structure : https://github.com/openai/openai-python/blob/main/src/openai/resources/responses/responses.py
    """

    input: Union[str, List[ChatMessage]] = Field(
        ..., description="Input text or list of chat messages."
    )
    model: str = Field(..., description="The model to use for generation.")
    max_output_tokens: int = Field(
        DEFAULT_MAX_TOKENS, description="Maximum number of tokens to generate."
    )
    temperature: float = Field(
        DEFAULT_TEMPERATURE, description="Temperature for sampling."
    )
    top_p: float = Field(DEFAULT_TOP_P, description="Top-p sampling.")
    stream: bool = Field(
        False, description="Whether to stream the response chunk by chunk."
    )


class OpenAIUsage(BaseModel):
    """Token usage details including input tokens, output tokens, breakdown, and total tokens used."""

    input_tokens: int
    output_tokens: int
    total_tokens: int


class OpenAIErrorObject(BaseModel):
    """Error object returned when the model fails to generate a Response."""

    code: Optional[str] = None
    message: Optional[str] = None
    param: Optional[str] = None
    type: Optional[str] = None


class OpenAIResponse(BaseModel):
    id: str = Field(..., description="Unique identifier for this Response")
    object: Literal["response"] = Field(
        ..., description="The object type of this resource - always set to response"
    )
    created_at: int = Field(
        ..., description="Unix timestamp (in seconds) of when this Response was created"
    )
    status: Literal["completed", "failed", "in_progress", "incomplete"] = Field(
        ..., description="The status of the response generation"
    )
    error: Optional[OpenAIErrorObject] = Field(
        None,
        description="An error object returned when the model fails to generate a Response",
    )
    instructions: Optional[str] = Field(
        None,
        description="Inserts a system (or developer) message as the first item in the model's context",
    )
    max_output_tokens: Optional[int] = Field(
        None,
        description="An upper bound for the number of tokens that can be generated for a response",
    )
    model: str = Field(..., description="Model ID used to generate the response")
    output: List[Union[ChatMessage, Any]] = Field(
        ..., description="An array of content items generated by the model"
    )
    output_text: Optional[str] = Field(
        None,
        description="SDK-only convenience property containing aggregated text output",
    )
    temperature: Optional[float] = Field(
        None, ge=0, le=2, description="Sampling temperature between 0 and 2"
    )
    top_p: Optional[float] = Field(
        None, ge=0, le=1, description="Nucleus sampling probability mass"
    )
    truncation: Union[Literal["auto", "disabled"], str] = Field(
        "disabled", description="The truncation strategy to use"
    )
    usage: OpenAIUsage = Field(
        ..., description="Token usage details"
    )  # we need the model to return stats
    user: Optional[str] = Field(
        None, description="A unique identifier representing your end-user"
    )


class BaseStreamEvent(BaseModel):
    type: str


class ContentPartOutputText(BaseModel):
    type: Literal["output_text"]
    text: str
    annotations: List[str] = []


class MessageItem(BaseModel):
    id: str
    type: Literal["message"]
    status: Literal["in_progress", "completed"]
    role: str
    content: List[ContentPartOutputText] = []


class ResponseCreatedEvent(BaseStreamEvent):
    type: Literal["response.created"]
    response: OpenAIResponse


class ResponseInProgressEvent(BaseStreamEvent):
    type: Literal["response.in_progress"]
    response: OpenAIResponse


class ResponseOutputItemAddedEvent(BaseStreamEvent):
    type: Literal["response.output_item.added"]
    output_index: int
    item: MessageItem


class ResponseContentPartAddedEvent(BaseStreamEvent):
    type: Literal["response.content_part.added"]
    item_id: str
    output_index: int
    content_index: int
    part: ContentPartOutputText


class ResponseOutputTextDeltaEvent(BaseStreamEvent):
    type: Literal["response.output_text.delta"]
    item_id: str
    output_index: int
    content_index: int
    delta: str


class ResponseOutputTextDoneEvent(BaseStreamEvent):
    type: Literal["response.output_text.done"]
    item_id: str
    output_index: int
    content_index: int
    text: str


class ResponseContentPartDoneEvent(BaseStreamEvent):
    type: Literal["response.content_part.done"]
    item_id: str
    output_index: int
    content_index: int
    part: ContentPartOutputText


class ResponseOutputItemDoneEvent(BaseStreamEvent):
    type: Literal["response.output_item.done"]
    output_index: int
    item: MessageItem


class ResponseCompletedEvent(BaseStreamEvent):
    type: Literal["response.completed"]
    response: OpenAIResponse


StreamEvent = Union[
    ResponseCreatedEvent,
    ResponseInProgressEvent,
    ResponseOutputItemAddedEvent,
    ResponseContentPartAddedEvent,
    ResponseOutputTextDeltaEvent,
    ResponseOutputTextDoneEvent,
    ResponseContentPartDoneEvent,
    ResponseOutputItemDoneEvent,
    ResponseCompletedEvent,
]

# Models for /chat/completion endpoint


class VLMRequest(FlexibleBaseModel):
    model: str = Field(
        DEFAULT_MODEL_PATH,
        description="The path to the local model directory or Hugging Face repo.",
    )
    adapter_path: Optional[str] = Field(
        None, description="The path to the adapter weights."
    )
    max_tokens: int = Field(
        DEFAULT_MAX_TOKENS, description="Maximum number of tokens to generate."
    )
    temperature: float = Field(
        DEFAULT_TEMPERATURE, description="Temperature for sampling."
    )
    top_p: float = Field(DEFAULT_TOP_P, description="Top-p sampling.")
    seed: int = Field(DEFAULT_SEED, description="Seed for random generation.")
    resize_shape: Optional[Tuple[int, int]] = Field(
        None,
        description="Resize shape for the image (height, width). Provide two integers.",
    )


class GenerationRequest(VLMRequest):
    """
    Inherits from VLMRequest and adds additional fields for the generation request.
    """

    stream: bool = Field(
        False, description="Whether to stream the response chunk by chunk."
    )


class UsageStats(OpenAIUsage):
    """
    Inherits from OpenAIUsage and adds additional fields for usage statistics.
    """

    prompt_tps: float = Field(..., description="Tokens per second for the prompt.")
    generation_tps: float = Field(
        ..., description="Tokens per second for the generation."
    )
    peak_memory: float = Field(
        ..., description="Peak memory usage during the generation."
    )


class ChatRequest(GenerationRequest):
    messages: List[ChatMessage]


class ChatChoice(BaseModel):
    finish_reason: str
    message: ChatMessage


class ChatResponse(BaseModel):
    model: str
    choices: List[ChatChoice]
    usage: Optional[UsageStats]


class ChatStreamChoice(BaseModel):
    finish_reason: Optional[str] = None
    delta: ChatMessage


class ChatStreamChunk(BaseModel):
    model: str
    choices: List[ChatStreamChoice]
    usage: Optional[UsageStats]


# Models for /models endpoint


class ModelInfo(BaseModel):
    id: str
    object: str
    created: int


class ModelsResponse(BaseModel):
    object: Literal["list"]
    data: List[ModelInfo]


# OpenAI compatile endpoints


@app.post("/responses")
async def responses_endpoint(request: Request):
    """
    OpenAI-compatible endpoint for generating text based on a prompt and optional images.

    Uses KV/prompt caching via cached_stream_generate_vlm(...) to speed up repeat prompts.
    """
    body = await request.json()
    openai_request = OpenAIRequest(**body)

    try:
        # Get model, processor, config - loading if necessary
        model, processor, config = get_cached_model(openai_request.model)

        kwargs = {}

        chat_messages = []
        images = []
        instructions = None

        if openai_request.input:
            if isinstance(openai_request.input, str):
                chat_messages.append({"role": "user", "content": openai_request.input})

            elif isinstance(openai_request.input, list):
                for message in openai_request.input:
                    if not isinstance(message, ChatMessage):
                        raise HTTPException(status_code=400, detail="Invalid input format.")

                    if isinstance(message.content, str):
                        chat_messages.append({"role": message.role, "content": message.content})
                        if message.role == "system":
                            instructions = message.content

                    elif isinstance(message.content, list):
                        chat_content = []
                        for item in message.content:
                            if not isinstance(item, dict) or "type" not in item:
                                raise HTTPException(status_code=400, detail="Missing type in input item.")

                            if item["type"] == "input_text":
                                chat_content.append({"type": "text", "text": item["text"]})
                                if message.role == "system":
                                    instructions = item["text"]

                            elif item["type"] == "input_image":
                                chat_content.append({"type": "image", "image_url": item["image_url"]})
                                images.append(item["image_url"])

                            else:
                                raise HTTPException(
                                    status_code=400,
                                    detail=f"Invalid input item type: {item['type']}",
                                )

                        chat_messages.append({"role": message.role, "content": chat_content})

                    else:
                        raise HTTPException(status_code=400, detail="Invalid message content format.")

            else:
                raise HTTPException(status_code=400, detail="Invalid input format.")
        else:
            raise HTTPException(status_code=400, detail="Missing input.")

        formatted_prompt = apply_chat_template(
            processor, config, chat_messages, num_images=len(images)
        )

        generated_at = datetime.now().timestamp()
        response_id = f"resp_{uuid.uuid4().hex}"
        message_id = f"msg_{uuid.uuid4().hex}"

        # KV cache config from env (same as your current code)
        kv_config = {
            "max_kv_size": os.getenv("MLX_MAX_KV_SIZE"),
            "kv_bits": os.getenv("MLX_KV_BITS"),
            "kv_group_size": int(os.getenv("MLX_KV_GROUP_SIZE", 64)),
            "quantized_kv_start": int(os.getenv("MLX_QUANTIZED_KV_START", 0)),
        }
        max_kv_size = int(kv_config["max_kv_size"]) if kv_config["max_kv_size"] else None
        kv_bits = int(kv_config["kv_bits"]) if kv_config["kv_bits"] else None

        # Namespace key comes from your model_cache
        model_cache_key = model_cache.get("cache_key", (openai_request.model, None))

        if openai_request.stream:
            async def stream_generator():
                try:
                    base_response = OpenAIResponse(
                        id=response_id,
                        object="response",
                        created_at=int(generated_at),
                        status="in_progress",
                        instructions=instructions,
                        max_output_tokens=openai_request.max_output_tokens,
                        model=openai_request.model,
                        output=[],
                        output_text="",
                        temperature=openai_request.temperature,
                        top_p=openai_request.top_p,
                        usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                    )

                    # response.created
                    yield (
                        "event: response.created\n"
                        f"data: {ResponseCreatedEvent(type='response.created', response=base_response).model_dump_json()}\n\n"
                    )

                    # response.in_progress
                    yield (
                        "event: response.in_progress\n"
                        f"data: {ResponseInProgressEvent(type='response.in_progress', response=base_response).model_dump_json()}\n\n"
                    )

                    # output_item.added
                    message_item = MessageItem(
                        id=message_id,
                        type="message",
                        status="in_progress",
                        role="assistant",
                        content=[],
                    )
                    yield (
                        "event: response.output_item.added\n"
                        f"data: {ResponseOutputItemAddedEvent(type='response.output_item.added', output_index=0, item=message_item).model_dump_json()}\n\n"
                    )

                    # content_part.added
                    content_part = ContentPartOutputText(type="output_text", text="", annotations=[])
                    yield (
                        "event: response.content_part.added\n"
                        f"data: {ResponseContentPartAddedEvent(type='response.content_part.added', item_id=message_id, output_index=0, content_index=0, part=content_part).model_dump_json()}\n\n"
                    )

                    # --- Cached generation iterator ---
                    token_iterator = cached_stream_generate_vlm(
                        model=model,
                        processor=processor,
                        formatted_prompt=formatted_prompt,
                        images=images,
                        audio=None,
                        model_cache_key=model_cache_key,
                        temperature=openai_request.temperature,
                        max_tokens=openai_request.max_output_tokens,
                        top_p=openai_request.top_p,
                        resize_shape=kwargs.get("resize_shape"),
                        max_kv_size=max_kv_size,
                        kv_bits=kv_bits,
                        kv_group_size=kv_config["kv_group_size"],
                        quantized_kv_start=kv_config["quantized_kv_start"],
                        prefill_step_size=kwargs.get("prefill_step_size"),
                    )

                    full_text = ""
                    usage_stats = {"input_tokens": 0, "output_tokens": 0}

                    for chunk in token_iterator:
                        if chunk is None or not hasattr(chunk, "text"):
                            continue

                        delta = chunk.text or ""
                        if delta:
                            full_text += delta

                            usage_stats = {
                                "input_tokens": int(chunk.prompt_tokens or 0),
                                "output_tokens": int(chunk.generation_tokens or 0),
                            }

                            yield (
                                "event: response.output_text.delta\n"
                                f"data: {ResponseOutputTextDeltaEvent(type='response.output_text.delta', item_id=message_id, output_index=0, content_index=0, delta=delta).model_dump_json()}\n\n"
                            )
                            await asyncio.sleep(0.01)

                    # output_text.done
                    yield (
                        "event: response.output_text.done\n"
                        f"data: {ResponseOutputTextDoneEvent(type='response.output_text.done', item_id=message_id, output_index=0, content_index=0, text=full_text).model_dump_json()}\n\n"
                    )

                    # content_part.done
                    final_content_part = ContentPartOutputText(type="output_text", text=full_text, annotations=[])
                    yield (
                        "event: response.content_part.done\n"
                        f"data: {ResponseContentPartDoneEvent(type='response.content_part.done', item_id=message_id, output_index=0, content_index=0, part=final_content_part).model_dump_json()}\n\n"
                    )

                    # output_item.done
                    final_message_item = MessageItem(
                        id=message_id,
                        type="message",
                        status="completed",
                        role="assistant",
                        content=[final_content_part],
                    )
                    yield (
                        "event: response.output_item.done\n"
                        f"data: {ResponseOutputItemDoneEvent(type='response.output_item.done', output_index=0, item=final_message_item).model_dump_json()}\n\n"
                    )

                    # response.completed
                    completed_response = base_response.model_copy(
                        update={
                            "status": "completed",
                            "output": [final_message_item],
                            "usage": {
                                "input_tokens": usage_stats["input_tokens"],
                                "output_tokens": usage_stats["output_tokens"],
                                "total_tokens": usage_stats["input_tokens"] + usage_stats["output_tokens"],
                            },
                        }
                    )
                    yield (
                        "event: response.completed\n"
                        f"data: {ResponseCompletedEvent(type='response.completed', response=completed_response).model_dump_json()}\n\n"
                    )

                except Exception as e:
                    print(f"Error during stream generation: {e}")
                    traceback.print_exc()
                    error_data = json.dumps({"error": str(e)})
                    yield f"data: {error_data}\n\n"

                finally:
                    # IMPORTANT: don't aggressively gc/clear on every request if you want best caching speed.
                    # mx.clear_cache()
                    # gc.collect()
                    pass

            return StreamingResponse(stream_generator(), media_type="text/event-stream")

        else:
            # Non-streaming response: run cached stream and aggregate
            try:
                full_text = ""
                last_chunk = None

                for chunk in cached_stream_generate_vlm(
                    model=model,
                    processor=processor,
                    formatted_prompt=formatted_prompt,
                    images=images,
                    audio=None,
                    model_cache_key=model_cache_key,
                    temperature=openai_request.temperature,
                    max_tokens=openai_request.max_output_tokens,
                    top_p=openai_request.top_p,
                    resize_shape=kwargs.get("resize_shape"),
                    max_kv_size=max_kv_size,
                    kv_bits=kv_bits,
                    kv_group_size=kv_config["kv_group_size"],
                    quantized_kv_start=kv_config["quantized_kv_start"],
                    prefill_step_size=kwargs.get("prefill_step_size"),
                ):
                    if chunk is None or not hasattr(chunk, "text"):
                        continue
                    full_text += (chunk.text or "")
                    last_chunk = chunk

                if last_chunk is None:
                    # Very unlikely, but keep it safe
                    prompt_tokens = 0
                    gen_tokens = 0
                else:
                    prompt_tokens = int(last_chunk.prompt_tokens or 0)
                    gen_tokens = int(last_chunk.generation_tokens or 0)

                response = OpenAIResponse(
                    id=response_id,
                    object="response",
                    created_at=int(generated_at),
                    status="completed",
                    instructions=instructions,
                    max_output_tokens=openai_request.max_output_tokens,
                    model=openai_request.model,
                    output=[
                        {
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": full_text}],
                        }
                    ],
                    output_text=full_text,
                    temperature=openai_request.temperature,
                    top_p=openai_request.top_p,
                    usage={
                        "input_tokens": prompt_tokens,
                        "output_tokens": gen_tokens,
                        "total_tokens": prompt_tokens + gen_tokens,
                    },
                )
                return response

            except Exception as e:
                print(f"Error during generation: {e}")
                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        print(f"Unexpected error in /responses endpoint: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


@app.post(
    "/chat/completions", response_model=None
)  # Response model handled dynamically based on stream flag
async def chat_completions_endpoint(request: ChatRequest):
    """
    Generate text based on a prompt and optional images.
    Prompt must be a list of chat messages, including system, user, and assistant messages.
    System message will be ignored if not already in the prompt.
    Can operate in streaming or non-streaming mode.
    """

    try:
        # Get model, processor, config - loading if necessary
        model, processor, config = get_cached_model(request.model, request.adapter_path)

        kwargs = {}

        if request.resize_shape is not None:
            if len(request.resize_shape) not in [1, 2]:
                raise HTTPException(
                    status_code=400,
                    detail="resize_shape must contain exactly two integers (height, width)",
                )
            kwargs["resize_shape"] = (
                (request.resize_shape[0],) * 2
                if len(request.resize_shape) == 1
                else tuple(request.resize_shape)
            )

        chat_messages = request.messages

        images = []
        audio = []
        processed_messages = []
        for message in request.messages:
            if isinstance(message.content, str):
                processed_messages.append(
                    {"role": message.role, "content": message.content}
                )
            elif isinstance(message.content, list):
                text_content = ""
                for item in message.content:
                    if isinstance(item, dict):
                        # Only extract images/audio from user messages
                        if message.role == "user":
                            if item["type"] == "input_image":
                                images.append(item["image_url"])
                            elif item["type"] == "image_url":
                                images.append(item["image_url"]["url"])
                            elif item["type"] == "input_audio":
                                audio.append(item["input_audio"]["data"])
                        if item["type"] in ("text", "input_text"):
                            text_content = item.get("text", "")
                processed_messages.append(
                    {"role": message.role, "content": text_content}
                )

        formatted_prompt = apply_chat_template(
            processor,
            config,
            processed_messages,
            num_images=len(images),
            num_audios=len(audio),
        )

        if request.stream:
            # Streaming response
            async def stream_generator():
                token_iterator = None
                try:
                    # Use stream_generate from utils
                    token_iterator = stream_generate(
                        model=model,
                        processor=processor,
                        prompt=formatted_prompt,
                        image=images,
                        audio=audio,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                        top_p=request.top_p,
                        **kwargs,
                    )

                    for chunk in token_iterator:
                        if chunk is None or not hasattr(chunk, "text"):
                            print("Warning: Received unexpected chunk format:", chunk)
                            continue

                        # Yield chunks in Server-Sent Events (SSE) format
                        usage_stats = {
                            "input_tokens": chunk.prompt_tokens,
                            "output_tokens": chunk.generation_tokens,
                            "total_tokens": chunk.prompt_tokens
                            + chunk.generation_tokens,
                            "prompt_tps": chunk.prompt_tps,
                            "generation_tps": chunk.generation_tps,
                            "peak_memory": chunk.peak_memory,
                        }

                        choices = [
                            ChatStreamChoice(
                                delta=ChatMessage(role="assistant", content=chunk.text)
                            )
                        ]
                        chunk_data = ChatStreamChunk(
                            model=request.model, usage=usage_stats, choices=choices
                        )

                        yield f"data: {chunk_data.model_dump_json()}\n\n"
                        await asyncio.sleep(
                            0.01
                        )  # Small sleep to prevent blocking event loop entirely

                    # Signal stream end
                    choices = [
                        ChatStreamChoice(
                            finish_reason="stop",
                            delta=ChatMessage(role="assistant", content=""),
                        )
                    ]
                    chunk_data = ChatStreamChunk(
                        model=request.model, usage=usage_stats, choices=choices
                    )
                    yield f"data: {chunk_data.model_dump_json()}\n\n"

                except Exception as e:
                    print(f"Error during stream generation: {e}")
                    traceback.print_exc()
                    error_data = json.dumps({"error": str(e)})
                    yield f"data: {error_data}\n\n"

                finally:
                    mx.clear_cache()
                    gc.collect()
                    print("Stream finished, cleared cache.")

            return StreamingResponse(stream_generator(), media_type="text/event-stream")

        else:
            # Non-streaming response
            try:
                # Use generate from generate.py
                gen_result = generate(
                    model=model,
                    processor=processor,
                    prompt=formatted_prompt,
                    image=images,
                    audio=audio,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    top_p=request.top_p,
                    verbose=False,  # Keep API output clean
                    **kwargs,
                )
                # Clean up resources
                mx.clear_cache()
                gc.collect()
                print("Generation finished, cleared cache.")

                usage_stats = UsageStats(
                    input_tokens=gen_result.prompt_tokens,
                    output_tokens=gen_result.generation_tokens,
                    total_tokens=gen_result.total_tokens,
                    prompt_tps=gen_result.prompt_tps,
                    generation_tps=gen_result.generation_tps,
                    peak_memory=gen_result.peak_memory,
                )

                choices = [
                    ChatChoice(
                        finish_reason="stop",
                        message=ChatMessage(role="assistant", content=gen_result.text),
                    )
                ]
                result = ChatResponse(
                    model=request.model, usage=usage_stats, choices=choices
                )

                return result

            except Exception as e:
                print(f"Error during generation: {e}")
                traceback.print_exc()
                mx.clear_cache()
                gc.collect()
                raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    except HTTPException as http_exc:
        # Re-raise HTTP exceptions (like model loading failure)
        raise http_exc
    except Exception as e:
        # Catch unexpected errors
        print(f"Unexpected error in /generate endpoint: {e}")
        traceback.print_exc()
        mx.clear_cache()
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"An unexpected error occurred: {e}"
        )


@app.get("/models", response_model=ModelsResponse)
def models_endpoint():
    """
    Return list of locally downloaded MLX models.
    """

    files = ["config.json", "model.safetensors.index.json", "tokenizer_config.json"]

    def probably_mlx_lm(repo):
        if repo.repo_type != "model":
            return False
        if "main" not in repo.refs:
            return False
        file_names = {f.file_path.name for f in repo.refs["main"].files}
        return all(f in file_names for f in files)

    # Scan the cache directory for downloaded mlx models
    hf_cache_info = scan_cache_dir()
    downloaded_models = [repo for repo in hf_cache_info.repos if probably_mlx_lm(repo)]

    # Create a list of available models
    models = [
        {"id": repo.repo_id, "object": "model", "created": int(repo.last_modified)}
        for repo in downloaded_models
    ]

    response = {"object": "list", "data": models}

    return response


# MLX_VLM API endpoints


@app.get("/health")
async def health_check():
    """
    Check if the server is healthy and what model is loaded.
    """
    return {
        "status": "healthy",
        "loaded_model": model_cache.get("model_path", None),
        "loaded_adapter": model_cache.get("adapter_path", None),
    }


@app.post("/unload")
async def unload_model_endpoint():
    """
    Unload the currently loaded model from memory.
    """
    unloaded_info = {
        "model_name": model_cache.get("model_path", None),
        "adapter_name": model_cache.get("adapter_path", None),
    }

    if not unload_model_sync():  # Use the synchronous unload function
        return {"status": "no_model_loaded", "message": "No model is currently loaded"}

    return {
        "status": "success",
        "message": f"Model unloaded successfully",
        "unloaded": unloaded_info,
    }


def main():
    parser = argparse.ArgumentParser(description="MLX VLM Http Server.")
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host for the HTTP server (default:0.0.0.0)",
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
        help="Trust remote code when loading models from Hugging Face Hub.",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        default=None,
        help="Maximum KV size for the prompt cache.",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        default=None,
        help="Number of bits to quantize the KV cache to.",
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        default=64,
        help="Group size for the KV cache.",
    )
    parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=0,
        help="Start index for the quantized KV cache.",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn reload (development).",
    )
    args = parser.parse_args()
    if args.trust_remote_code:
        os.environ["MLX_TRUST_REMOTE_CODE"] = "true"
    os.environ["MLX_MAX_KV_SIZE"] = str(args.max_kv_size) if args.max_kv_size else ""
    os.environ["MLX_KV_BITS"] = str(args.kv_bits) if args.kv_bits else ""
    os.environ["MLX_KV_GROUP_SIZE"] = str(args.kv_group_size)
    os.environ["MLX_QUANTIZED_KV_START"] = str(args.quantized_kv_start)
    # Run this module's app (nairAI VLM server), not mlx_vlm.server
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()