# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MCP server providing image recognition tools via OpenAI-compatible vision APIs. Single-file Python project (`server.py`) using FastMCP framework.

## Commands

- **Run server**: `uv run mcp-vision` (entry point: `server:main`)
- **Install dependencies**: `uv sync`
- **Run directly**: `uv run python server.py`

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_BASE_URL` | `https://apihub.agnes-ai.com/v1` | Agnes AI API base URL |
| `OPENAI_API_KEY` | `sk-j2k30fmFzwcvQ8t3nJAZbpwnokap6QL0BhhjWbuITXSjE1NM` | Agnes AI API key |
| `OPENAI_MODEL` | `agnes-2.0-flash` | Vision model (agnes-2.0-flash recommended) |

## Architecture

- **Framework**: `mcp.server.fastmcp.FastMCP` — registers tools via `@mcp.tool()` decorators
- **Client**: Lazy-initialized singleton `OpenAI` client (`_get_client()`)
- **Two tools**:
  - `describe_image(image_url, prompt)` — analyzes image from URL
  - `describe_image_from_file(image_path, prompt)` — analyzes local file (reads + base64-encodes)
- **Core logic**: `_analyze_image()` handles both URL and file paths, constructing the OpenAI chat completion request with image content

## Key Design Decisions

- OpenAI client is lazily initialized on first use, not at module load — allows env vars to be set after import
- File images are base64-encoded with MIME type detection via `mimetypes.guess_type()`
- Default prompt is in Chinese (`"请详细描述这张图片的内容"`)
## Model Options

| Model | Provider | Speed | Quality | Notes |
|---|---|---|---|---|
| `agnes-2.0-flash` | Sapiens AI | 4.9s | ⭐⭐⭐⭐⭐ | Default, free tier available |
| `agnes-1.5-flash` | Sapiens AI | ~3s | ⭐⭐⭐⭐ | Faster, less detailed |
| `meta/llama-4-maverick-17b-128e-instruct` | NVIDIA | 2.6s | ⭐⭐⭐ | Fast, basic descriptions |
| `moonshotai/kimi-k2.6` | NVIDIA | - | - | Previous default |

**Switch models via environment variables:**
```bash
# Use NVIDIA Llama 4 Maverick
export OPENAI_BASE_URL="https://integrate.api.nvidia.com/v1"
export OPENAI_API_KEY="nvapi-xxx"
export OPENAI_MODEL="meta/llama-4-maverick-17b-128e-instruct"
```
