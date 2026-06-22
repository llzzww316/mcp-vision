"""Test Kimi K2.6 via NextAPI."""

import sys
import time
import base64
import mimetypes
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

API_KEY = "sk-fUqb8icm8stF5WnbhOmP8ykrH0B3IRdrEtYKW7zvaSYMCUku"
BASE_URL = "https://api.nextapi.store/v1"
IMAGE_PATH = r"C:\Users\LZW\Pictures\test.jpg"
MODEL = "kimi-k2.6"
PROMPT = "请详细描述这张图片的内容，包括主体、颜色、构图等细节"


def encode_image(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"


def main():
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    data_url = encode_image(IMAGE_PATH)

    print(f"NextAPI 测试: {BASE_URL}")
    print(f"模型: {MODEL}")
    print(f"图片: {IMAGE_PATH}\n")

    times = []
    for i in range(3):
        print(f"\n{'='*50}")
        print(f"第 {i+1} 次测试")
        print(f"{'='*50}")
        start = time.time()
        try:
            resp = client.chat.completions.create(
                model=MODEL,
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
            times.append(elapsed)
            print(f"耗时: {elapsed:.1f}s | 输入token: {usage.prompt_tokens if usage else 'N/A'} | 输出token: {usage.completion_tokens if usage else 'N/A'}")
            print(f"\n{content}")
        except Exception as e:
            elapsed = time.time() - start
            times.append(elapsed)
            print(f"失败 | 耗时: {elapsed:.1f}s | 错误: {str(e)[:300]}")

    print(f"\n\n{'='*50}")
    print(f"速度统计")
    print(f"{'='*50}")
    print(f"各次耗时: {[f'{t:.1f}s' for t in times]}")
    if times:
        print(f"平均耗时: {sum(times)/len(times):.1f}s")
        print(f"最快: {min(times):.1f}s")
        print(f"最慢: {max(times):.1f}s")


if __name__ == "__main__":
    main()
