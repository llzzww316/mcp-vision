"""Test multiple NVIDIA NIM vision models with the same image."""

import os
import sys
import time
import base64
import mimetypes
from openai import OpenAI

# Fix Windows console encoding
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

API_KEY = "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"
BASE_URL = "https://integrate.api.nvidia.com/v1"

# Test image - picsum (reliable public CDN)
IMAGE_URL = "https://picsum.photos/id/237/800/600.jpg"

MODELS = [
    "nvidia/nemotron-nano-12b-v2-vl",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "meta/llama-3.2-90b-vision-instruct",
    "meta/llama-3.2-11b-vision-instruct",
    "microsoft/phi-4-multimodal-instruct",
    "meta/llama-4-maverick-17b-128e-instruct",
    "moonshotai/kimi-k2.6",
    "google/google-paligemma",
]

PROMPT = "请详细描述这张图片的内容，包括主体、颜色、构图等细节"


def test_model(client: OpenAI, model: str) -> dict:
    """Test a single model and return results."""
    print(f"\n{'='*60}")
    print(f"Testing: {model}")
    print(f"{'='*60}")

    start = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                    ],
                }
            ],
            max_tokens=1024,
            timeout=120,
        )
        elapsed = time.time() - start
        content = resp.choices[0].message.content or ""
        usage = resp.usage

        print(f"✅ 成功 | 耗时: {elapsed:.1f}s")
        print(f"   输入token: {usage.prompt_tokens if usage else 'N/A'}")
        print(f"   输出token: {usage.completion_tokens if usage else 'N/A'}")
        print(f"   回复前200字: {content[:200]}...")

        return {
            "model": model,
            "status": "success",
            "time": elapsed,
            "tokens_in": usage.prompt_tokens if usage else 0,
            "tokens_out": usage.completion_tokens if usage else 0,
            "response_length": len(content),
            "preview": content[:300],
        }
    except Exception as e:
        elapsed = time.time() - start
        err_msg = str(e)[:200]
        print(f"❌ 失败 | 耗时: {elapsed:.1f}s | 错误: {err_msg}")
        return {
            "model": model,
            "status": "failed",
            "time": elapsed,
            "error": err_msg,
        }


def main():
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    print(f"NVIDIA NIM 视觉模型对比测试")
    print(f"测试图片: {IMAGE_URL}")
    print(f"提示词: {PROMPT}")
    print(f"共 {len(MODELS)} 个模型待测试\n")

    results = []
    for model in MODELS:
        result = test_model(client, model)
        results.append(result)

    # Summary
    print(f"\n\n{'='*70}")
    print(f"{'模型测试结果汇总':^60}")
    print(f"{'='*70}")

    success = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "failed"]

    if success:
        success.sort(key=lambda x: x["time"])
        print(f"\n✅ 成功 ({len(success)}/{len(results)}):")
        print(f"{'模型':<50} {'耗时':>6} {'输出token':>8} {'字数':>6}")
        print("-" * 75)
        for r in success:
            print(f"{r['model']:<50} {r['time']:>5.1f}s {r['tokens_out']:>7} {r['response_length']:>5}")

    if failed:
        print(f"\n❌ 失败 ({len(failed)}/{len(results)}):")
        for r in failed:
            print(f"  {r['model']}: {r.get('error', 'unknown')[:100]}")

    # Print full responses for successful models
    print(f"\n\n{'='*70}")
    print(f"{'各模型完整回复':^60}")
    print(f"{'='*70}")
    for r in success:
        print(f"\n--- {r['model']} ({r['time']:.1f}s) ---")
        print(r["preview"])
        print("...")


if __name__ == "__main__":
    main()
