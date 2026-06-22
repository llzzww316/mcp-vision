"""Test vision models with a local image file."""

import sys
import time
import base64
import mimetypes
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

API_KEY = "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"
BASE_URL = "https://integrate.api.nvidia.com/v1"

IMAGE_PATH = r"C:\Users\LZW\Pictures\test.jpg"

MODELS = [
    "nvidia/nemotron-nano-12b-v2-vl",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "meta/llama-3.2-11b-vision-instruct",
    "meta/llama-3.2-90b-vision-instruct",
    "moonshotai/kimi-k2.6",
]

PROMPT = "请详细描述这张图片的内容，包括主体、颜色、构图等细节"


def encode_image(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"


def main():
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    data_url = encode_image(IMAGE_PATH)

    print(f"本地图片测试: {IMAGE_PATH}")
    print(f"图片大小: {len(data_url) * 3 // 4 // 1024} KB")
    print(f"提示词: {PROMPT}\n")

    for model in MODELS:
        print(f"\n{'='*60}")
        print(f"模型: {model}")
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
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                max_tokens=1024,
                timeout=120,
            )
            elapsed = time.time() - start
            content = resp.choices[0].message.content or ""
            usage = resp.usage
            print(f"耗时: {elapsed:.1f}s | 输入token: {usage.prompt_tokens if usage else 'N/A'} | 输出token: {usage.completion_tokens if usage else 'N/A'}")
            print(f"\n{content}")
        except Exception as e:
            elapsed = time.time() - start
            print(f"失败 | 耗时: {elapsed:.1f}s | 错误: {str(e)[:200]}")


if __name__ == "__main__":
    main()
