"""
外部 API 图像生成引擎
支持 OpenAI DALL-E / DeepSeek / Grok / 小米MiMo / 智谱 / 自定义API
"""
import os
import time
import json
import base64
import requests
from io import BytesIO
from PIL import Image
from core.local_engine import ThinkingLogger


class APIProvider:
    """API 提供商基类"""
    name = "未知"
    description = ""
    supports_img2img = False
    supports_chat = False  # 是否支持对话式辅助

    def __init__(self, api_key="", base_url=""):
        self.api_key = api_key
        self.base_url = base_url

    def generate(self, prompt, **kwargs):
        raise NotImplementedError

    def chat(self, messages, thinking=None):
        """对话接口 (用于训练辅助)"""
        raise NotImplementedError

    def test_connection(self):
        try:
            return self._test()
        except Exception as e:
            return False, str(e)

    def _test(self):
        return False, "未实现"


def _chat_completions(base_url, api_key, messages, model, max_tokens=4096, temperature=0.7):
    """通用 OpenAI 兼容 chat/completions 请求"""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


class OpenAIProvider(APIProvider):
    """OpenAI DALL-E 接口"""
    name = "OpenAI DALL-E"
    description = "OpenAI 官方图像生成 (DALL-E 3 / DALL-E 2)"
    supports_img2img = False
    supports_chat = True

    MODELS = ["dall-e-3", "dall-e-2"]
    CHAT_MODELS = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"]

    def __init__(self, api_key="", base_url="https://api.openai.com/v1"):
        super().__init__(api_key, base_url)

    def generate(self, prompt, model="dall-e-3", size="1024x1024",
                 quality="standard", style="vivid", n=1, thinking=None):
        if thinking is None:
            thinking = ThinkingLogger()

        thinking.log("准备", f"使用 {model} 生成图像", 10)
        thinking.log("请求", "发送请求到 OpenAI API...", 20)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "prompt": prompt, "n": n, "size": size}
        if model == "dall-e-3":
            payload["quality"] = quality
            payload["style"] = style

        thinking.log("网络", "等待API响应...", 40)
        try:
            resp = requests.post(
                f"{self.base_url}/images/generations",
                headers=headers, json=payload, timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            thinking.log("解析", "解析返回数据...", 70)
            images = []
            for item in data.get("data", []):
                if "b64_json" in item:
                    img = Image.open(BytesIO(base64.b64decode(item["b64_json"])))
                elif "url" in item:
                    thinking.log("下载", "下载生成的图像...", 80)
                    img = Image.open(BytesIO(requests.get(item["url"], timeout=60).content))
                else:
                    continue
                images.append(img)
            thinking.log("完成", f"成功生成 {len(images)} 张图像", 100)
            return images
        except requests.exceptions.HTTPError as e:
            error_msg = str(e)
            try:
                error_msg = resp.json().get("error", {}).get("message", str(e))
            except Exception:
                pass
            thinking.log("错误", f"API请求失败: {error_msg}", 0)
            return None
        except Exception as e:
            thinking.log("错误", f"生成失败: {e}", 0)
            return None

    def chat(self, messages, thinking=None):
        return _chat_completions(self.base_url, self.api_key, messages, "gpt-4o-mini")

    def _test(self):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
        if resp.status_code == 200:
            return True, "连接成功"
        return False, f"HTTP {resp.status_code}"


class DeepSeekProvider(APIProvider):
    """DeepSeek API"""
    name = "DeepSeek"
    description = "DeepSeek AI - 对话+SVG图像生成"
    supports_img2img = True
    supports_chat = True

    def __init__(self, api_key="", base_url="https://api.deepseek.com/v1"):
        super().__init__(api_key, base_url)

    def generate(self, prompt, model="deepseek-chat", thinking=None, **kwargs):
        if thinking is None:
            thinking = ThinkingLogger()
        thinking.log("准备", "构建 DeepSeek 图像生成请求", 10)
        system_prompt = (
            "你是一个专业的产品图像设计师。根据用户的描述，生成详细的SVG图像代码。"
            "请直接输出SVG代码，不要添加额外说明。"
            "SVG图像应该精美、专业，适合产品展示。"
        )
        thinking.log("请求", "发送请求到 DeepSeek API...", 30)
        try:
            content = _chat_completions(
                self.base_url, self.api_key,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"请为以下产品生成一个精美的SVG图像: {prompt}"},
                ],
                model=model,
            )
            thinking.log("解析", "解析SVG内容...", 60)
            svg_start = content.find("<svg")
            svg_end = content.find("</svg>") + 6
            if svg_start >= 0 and svg_end > svg_start:
                svg_code = content[svg_start:svg_end]
                thinking.log("渲染", "将SVG渲染为图像...", 80)
                try:
                    import cairosvg
                    png_data = cairosvg.svg2png(bytestring=svg_code.encode(), output_width=1024, output_height=1024)
                    img = Image.open(BytesIO(png_data))
                    thinking.log("完成", "SVG图像生成成功", 100)
                    return [img]
                except ImportError:
                    thinking.log("提示", "需要安装 cairosvg 渲染SVG，返回文字图像", 90)
            img = _text_to_image(content[:500], 1024, 1024)
            thinking.log("完成", "已生成文字描述图像", 100)
            return [img]
        except Exception as e:
            thinking.log("错误", f"请求失败: {e}", 0)
            return None

    def chat(self, messages, thinking=None):
        return _chat_completions(self.base_url, self.api_key, messages, "deepseek-chat")

    def _test(self):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
        if resp.status_code == 200:
            return True, "连接成功"
        return False, f"HTTP {resp.status_code}"


class GrokProvider(APIProvider):
    """xAI Grok API (OpenAI 兼容)"""
    name = "Grok (xAI)"
    description = "xAI Grok - 高级对话与图像分析"
    supports_img2img = False
    supports_chat = True

    MODELS = ["grok-2", "grok-2-mini"]

    def __init__(self, api_key="", base_url="https://api.x.ai/v1"):
        super().__init__(api_key, base_url)

    def generate(self, prompt, model="grok-2", thinking=None, **kwargs):
        if thinking is None:
            thinking = ThinkingLogger()
        thinking.log("准备", "Grok 通过对话生成SVG图像", 10)
        system_prompt = (
            "你是一位顶尖的产品设计师。根据用户描述，用SVG代码绘制高质量的产品图。"
            "直接输出完整的SVG代码，不要其他解释。"
        )
        thinking.log("请求", "发送请求到 xAI Grok API...", 30)
        try:
            content = _chat_completions(
                self.base_url, self.api_key,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"用SVG绘制产品图: {prompt}"},
                ],
                model=model,
            )
            thinking.log("解析", "解析返回内容...", 60)
            svg_start = content.find("<svg")
            svg_end = content.find("</svg>") + 6
            if svg_start >= 0 and svg_end > svg_start:
                try:
                    import cairosvg
                    png_data = cairosvg.svg2png(bytestring=content[svg_start:svg_end].encode(), output_width=1024, output_height=1024)
                    img = Image.open(BytesIO(png_data))
                    thinking.log("完成", "Grok SVG图像渲染成功", 100)
                    return [img]
                except ImportError:
                    pass
            img = _text_to_image(content[:500], 1024, 1024)
            thinking.log("完成", "已生成文字图像", 100)
            return [img]
        except Exception as e:
            thinking.log("错误", f"Grok请求失败: {e}", 0)
            return None

    def chat(self, messages, thinking=None):
        return _chat_completions(self.base_url, self.api_key, messages, "grok-2-mini")

    def _test(self):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
            return resp.status_code == 200, f"HTTP {resp.status_code}"
        except Exception as e:
            return False, str(e)


class XiaomiMiMoProvider(APIProvider):
    """小米 MiMo API (OpenAI 兼容)"""
    name = "小米 MiMo"
    description = "小米 MiMo AI 对话模型 - 辅助训练与图像描述"
    supports_img2img = False
    supports_chat = True

    def __init__(self, api_key="", base_url="https://api.mimo.xiaomi.com/v1"):
        super().__init__(api_key, base_url)

    def generate(self, prompt, model="mimo-chat", thinking=None, **kwargs):
        if thinking is None:
            thinking = ThinkingLogger()
        thinking.log("准备", "MiMo 通过对话生成SVG图像", 10)
        system_prompt = "你是产品设计专家。根据描述生成产品SVG图像代码。直接输出SVG。"
        thinking.log("请求", "发送请求到小米 MiMo API...", 30)
        try:
            content = _chat_completions(
                self.base_url, self.api_key,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"生成产品SVG: {prompt}"},
                ],
                model=model,
            )
            thinking.log("解析", "解析返回内容...", 60)
            svg_start = content.find("<svg")
            svg_end = content.find("</svg>") + 6
            if svg_start >= 0 and svg_end > svg_start:
                try:
                    import cairosvg
                    png_data = cairosvg.svg2png(bytestring=content[svg_start:svg_end].encode(), output_width=1024, output_height=1024)
                    img = Image.open(BytesIO(png_data))
                    thinking.log("完成", "MiMo SVG渲染成功", 100)
                    return [img]
                except ImportError:
                    pass
            img = _text_to_image(content[:500], 1024, 1024)
            thinking.log("完成", "已生成文字图像", 100)
            return [img]
        except Exception as e:
            thinking.log("错误", f"MiMo请求失败: {e}", 0)
            return None

    def chat(self, messages, thinking=None):
        return _chat_completions(self.base_url, self.api_key, messages, "mimo-chat")

    def _test(self):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
            return resp.status_code == 200, f"HTTP {resp.status_code}"
        except Exception as e:
            return False, str(e)


class ZhipuProvider(APIProvider):
    """智谱AI CogView 接口"""
    name = "智谱AI (CogView)"
    description = "智谱AI CogView 图像生成"
    supports_img2img = False
    supports_chat = True

    def __init__(self, api_key="", base_url="https://open.bigmodel.cn/api/paas/v4"):
        super().__init__(api_key, base_url)

    def generate(self, prompt, model="cogview-3", thinking=None, **kwargs):
        if thinking is None:
            thinking = ThinkingLogger()
        thinking.log("准备", f"使用 {model} 生成图像", 10)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "prompt": prompt}
        thinking.log("请求", "发送请求到智谱AI...", 30)
        try:
            resp = requests.post(
                f"{self.base_url}/images/generations",
                headers=headers, json=payload, timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            images = []
            for item in data.get("data", []):
                if "url" in item:
                    img = Image.open(BytesIO(requests.get(item["url"], timeout=60).content))
                    images.append(img)
            thinking.log("完成", f"生成 {len(images)} 张图像", 100)
            return images
        except Exception as e:
            thinking.log("错误", f"请求失败: {e}", 0)
            return None

    def chat(self, messages, thinking=None):
        return _chat_completions(self.base_url, self.api_key, messages, "glm-4-flash")

    def _test(self):
        return True, "请通过实际生成测试连接"


class CustomAPIProvider(APIProvider):
    """自定义 OpenAI 兼容 API"""
    name = "自定义API"
    description = "兼容 OpenAI 格式的任意 API 端点"
    supports_img2img = False
    supports_chat = True

    def __init__(self, api_key="", base_url=""):
        super().__init__(api_key, base_url)
        self.model_name = ""

    def generate(self, prompt, thinking=None, **kwargs):
        if thinking is None:
            thinking = ThinkingLogger()
        thinking.log("尝试", "尝试调用图像生成接口...", 20)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"prompt": prompt, "n": 1, "size": "1024x1024"}
        if self.model_name:
            payload["model"] = self.model_name
        try:
            resp = requests.post(
                f"{self.base_url}/images/generations",
                headers=headers, json=payload, timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            images = []
            for item in data.get("data", []):
                if "b64_json" in item:
                    img = Image.open(BytesIO(base64.b64decode(item["b64_json"])))
                elif "url" in item:
                    img = Image.open(BytesIO(requests.get(item["url"], timeout=60).content))
                else:
                    continue
                images.append(img)
            thinking.log("完成", "图像生成成功", 100)
            return images
        except Exception as e:
            thinking.log("错误", f"请求失败: {e}", 0)
            return None

    def chat(self, messages, thinking=None):
        model = self.model_name or "gpt-3.5-turbo"
        return _chat_completions(self.base_url, self.api_key, messages, model)

    def _test(self):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
            return resp.status_code == 200, f"HTTP {resp.status_code}"
        except Exception as e:
            return False, str(e)


# 全部支持的提供商 (按显示顺序)
ALL_PROVIDERS = {
    "openai": OpenAIProvider,
    "deepseek": DeepSeekProvider,
    "grok": GrokProvider,
    "xiaomi_mimo": XiaomiMiMoProvider,
    "zhipu": ZhipuProvider,
    "custom": CustomAPIProvider,
}

# 提供商显示名称
PROVIDER_DISPLAY = {
    "openai": "OpenAI (DALL-E / GPT)",
    "deepseek": "DeepSeek",
    "grok": "Grok (xAI)",
    "xiaomi_mimo": "小米 MiMo",
    "zhipu": "智谱AI (CogView)",
    "custom": "自定义API",
}

# 默认URL
PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "grok": "https://api.x.ai/v1",
    "xiaomi_mimo": "https://api.mimo.xiaomi.com/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "custom": "",
}

# 默认模型
PROVIDER_MODELS = {
    "openai": "dall-e-3",
    "deepseek": "deepseek-chat",
    "grok": "grok-2",
    "xiaomi_mimo": "mimo-chat",
    "zhipu": "cogview-3",
    "custom": "",
}


def _text_to_image(text, width=1024, height=1024):
    """将文字渲染为图像"""
    img = Image.new("RGB", (width, height), (30, 30, 40))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    margin = 40
    y = margin
    line_height = 20
    chars_per_line = max(1, (width - 2 * margin) // 10)
    for i in range(0, len(text), chars_per_line):
        line = text[i:i + chars_per_line]
        draw.text((margin, y), line, fill=(220, 220, 220))
        y += line_height
        if y > height - margin:
            break
    return img
