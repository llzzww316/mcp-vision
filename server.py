import base64
import mimetypes
import os
from io import BytesIO

from PIL import Image, ImageOps

from mcp.server.fastmcp import FastMCP
from openai import OpenAI

mcp = FastMCP("mcp-vision")

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://apihub.agnes-ai.com/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", "sk-j2k30fmFzwcvQ8t3nJAZbpwnokap6QL0BhhjWbuITXSjE1NM"),
            timeout=120.0,
        )
    return _client


def _get_model() -> str:
    return os.environ.get("OPENAI_MODEL", "agnes-2.0-flash")


def _analyze_image(image_source: str, prompt: str, is_url: bool) -> str:
    if is_url:
        content_item = {"type": "image_url", "image_url": {"url": image_source}}
    else:
        file_size = os.path.getsize(image_source)
        if file_size > 20 * 1024 * 1024:
            return "Error: image file too large (> 20MB)"

        # 小文件（< 1MB）直接发送，不做格式转换（避免 WEBP→JPEG 反膨胀）
        if file_size < 1 * 1024 * 1024:
            mime_type = mimetypes.guess_type(image_source)[0] or "image/png"
            with open(image_source, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
        else:
            # 大图压缩：缩放 + JPEG 转码
            try:
                with Image.open(image_source) as img:
                    img = ImageOps.exif_transpose(img)
                    has_alpha = img.mode in ("RGBA", "LA", "PA")
                    w, h = img.size
                    max_dim = 2048
                    if max(w, h) > max_dim:
                        ratio = max_dim / max(w, h)
                        img = img.resize(
                            (int(w * ratio), int(h * ratio)),
                            Image.LANCZOS,
                        )
                    buf = BytesIO()
                    if has_alpha:
                        img.save(buf, format="PNG", optimize=True)
                        mime_type = "image/png"
                    else:
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        img.save(buf, format="JPEG", quality=85, optimize=True)
                        mime_type = "image/jpeg"
                    b64 = base64.b64encode(buf.getvalue()).decode()
            except Exception:
                # Pillow 处理失败时回退到原文件
                mime_type = mimetypes.guess_type(image_source)[0] or "image/png"
                with open(image_source, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
        content_item = {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
        }

    resp = _get_client().chat.completions.create(
        model=_get_model(),
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, content_item],
            }
        ],
        max_tokens=4096,
    )
    return resp.choices[0].message.content or ""


@mcp.tool()
def describe_image(image_url: str, prompt: str = "请详细描述这张图片的内容") -> str:
    """Analyze an image from URL using a vision model.

    Args:
        image_url: URL of the image to analyze
        prompt: Question or instruction about the image
    """
    return _analyze_image(image_url, prompt, is_url=True)


@mcp.tool()
def describe_image_from_file(
    image_path: str, prompt: str = "请详细描述这张图片的内容"
) -> str:
    """Analyze a local image file using a vision model.

    Args:
        image_path: Absolute path to the local image file
        prompt: Question or instruction about the image
    """
    if not os.path.isfile(image_path):
        return f"Error: file not found: {image_path}"
    return _analyze_image(image_path, prompt, is_url=False)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
