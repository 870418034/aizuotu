"""
本地图像生成引擎 v3.0
支持 Stable Diffusion 本地推理（CPU / GPU）
支持自定义模型下载路径
支持导入用户自己下载的模型文件 (.safetensors / .ckpt / .pt)
"""
import os
import sys
import time
import json
import threading
from pathlib import Path


# ==================== 模型路径管理 ====================
_DEFAULT_MODEL_DIR = os.path.join(os.path.expanduser("~"), "AI_Models")
_CONFIG_FILE = os.path.join(os.path.expanduser("~"), ".ai_image_gen", "config.json")


def get_model_dir():
    """获取用户设置的模型存储目录"""
    try:
        if os.path.exists(_CONFIG_FILE):
            with open(_CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                d = cfg.get("model_dir", "")
                if d and os.path.isdir(d):
                    return d
    except Exception:
        pass
    return _DEFAULT_MODEL_DIR


def set_model_dir(path):
    """设置模型存储目录到配置文件"""
    os.makedirs(os.path.dirname(_CONFIG_FILE), exist_ok=True)
    cfg = {}
    try:
        if os.path.exists(_CONFIG_FILE):
            with open(_CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
    except Exception:
        pass
    cfg["model_dir"] = path
    with open(_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# ==================== 自定义模型管理 ====================
CUSTOM_MODEL_EXT = {".safetensors", ".ckpt", ".pt", ".bin"}


def get_custom_models():
    """获取用户导入的自定义模型列表"""
    try:
        if os.path.exists(_CONFIG_FILE):
            with open(_CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("custom_models", [])
    except Exception:
        pass
    return []


def add_custom_model(name, path, model_type="checkpoint"):
    """添加自定义模型到列表
    model_type: 'checkpoint' (完整模型), 'lora', 'diffusers' (HF目录)
    """
    os.makedirs(os.path.dirname(_CONFIG_FILE), exist_ok=True)
    cfg = {}
    try:
        if os.path.exists(_CONFIG_FILE):
            with open(_CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
    except Exception:
        pass
    models = cfg.get("custom_models", [])
    # 避免重复
    for m in models:
        if m.get("path") == path:
            m["name"] = name
            m["type"] = model_type
            break
    else:
        models.append({
            "name": name,
            "path": path,
            "type": model_type,
        })
    cfg["custom_models"] = models
    with open(_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return True


def remove_custom_model(path):
    """从列表中移除自定义模型"""
    try:
        if os.path.exists(_CONFIG_FILE):
            with open(_CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            models = cfg.get("custom_models", [])
            cfg["custom_models"] = [m for m in models if m.get("path") != path]
            with open(_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            return True
    except Exception:
        pass
    return False


def scan_model_files(directory):
    """扫描目录中的模型文件"""
    found = []
    root = Path(directory)
    if not root.exists():
        return found
    # 扫描单文件模型
    for ext in CUSTOM_MODEL_EXT:
        for p in root.rglob(f"*{ext}"):
            found.append({
                "name": p.stem,
                "path": str(p),
                "type": "checkpoint",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
            })
    # 扫描 diffusers 格式目录 (含 model_index.json)
    for idx_file in root.rglob("model_index.json"):
        model_dir = idx_file.parent
        found.append({
            "name": model_dir.name,
            "path": str(model_dir),
            "type": "diffusers",
            "size_mb": 0,
        })
    return found


# ==================== 模型下载网站列表 ====================
MODEL_DOWNLOAD_SITES = [
    {
        "name": "HuggingFace",
        "url": "https://huggingface.co/models?pipeline_tag=text-to-image",
        "description": "全球最大AI模型仓库，Stable Diffusion官方模型托管",
    },
    {
        "name": "Civitai",
        "url": "https://civitai.com/models",
        "description": "社区驱动的AI模型分享平台，大量风格化模型和LoRA",
    },
    {
        "name": "ModelScope (魔搭)",
        "url": "https://modelscope.cn/models?task=text-to-image-synthesis",
        "description": "阿里达摩院AI模型平台，国内访问速度快",
    },
    {
        "name": "LiblibAI (哩布哩布)",
        "url": "https://www.liblib.art/modelinfo",
        "description": "国内AI绘画模型社区，中文界面友好",
    },
    {
        "name": "Tensor.Art",
        "url": "https://tensor.art/models",
        "description": "AI艺术模型平台，在线试用+下载",
    },
    {
        "name": "AI模型下载站 (国内镜像)",
        "url": "https://hf-mirror.com",
        "description": "HuggingFace国内镜像，下载速度更快",
    },
]


def _set_hf_cache():
    """将 HuggingFace 缓存重定向到用户指定目录"""
    model_dir = get_model_dir()
    hf_cache = os.path.join(model_dir, "hf_cache")
    os.makedirs(hf_cache, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache
    os.environ["DIFFUSERS_CACHE"] = hf_cache
    return hf_cache


class ThinkingLogger:
    """记录AI思考过程的日志器"""

    def __init__(self, callback=None):
        self.logs = []
        self.callback = callback

    def log(self, stage, message, progress=0):
        entry = {
            "time": time.strftime("%H:%M:%S"),
            "stage": stage,
            "message": message,
            "progress": progress,
        }
        self.logs.append(entry)
        if self.callback:
            self.callback(entry)

    def clear(self):
        self.logs.clear()


# ==================== 模型预设 ====================
MODEL_PRESETS = {
    "stable-diffusion-v1.5": {
        "name": "Stable Diffusion v1.5",
        "repo": "runwayml/stable-diffusion-v1-5",
        "min_vram_mb": 4000,
        "description": "经典模型，适合大多数场景，显存需求最低",
    },
    "stable-diffusion-xl": {
        "name": "Stable Diffusion XL",
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "min_vram_mb": 8000,
        "description": "高质量大模型，需要8GB+显存",
    },
    "stable-diffusion-v2.1": {
        "name": "Stable Diffusion v2.1",
        "repo": "stabilityai/stable-diffusion-2-1",
        "min_vram_mb": 6000,
        "description": "改进版模型，更好的细节表现",
    },
}


def download_all_models(thinking=None):
    """预下载全部三个模型到本地缓存"""
    if thinking is None:
        thinking = ThinkingLogger()
    _set_hf_cache()
    model_dir = get_model_dir()
    thinking.log("初始化", f"模型将下载到: {model_dir}", 2)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        thinking.log("错误", "缺少 huggingface_hub, 请运行: pip install huggingface_hub", 0)
        return False

    total = len(MODEL_PRESETS)
    for idx, (key, preset) in enumerate(MODEL_PRESETS.items()):
        if thinking and hasattr(thinking, '_cancel') and thinking._cancel:
            thinking.log("取消", "下载已取消", 0)
            return False
        base_progress = int(idx / total * 100)
        thinking.log("下载", f"[{idx+1}/{total}] 正在下载 {preset['name']}...", base_progress + 5)
        thinking.log("信息", f"仓库: {preset['repo']}", base_progress + 6)
        try:
            snapshot_download(
                preset["repo"],
                cache_dir=os.path.join(model_dir, "hf_cache"),
                ignore_patterns=["*.ckpt", "*.bin", "*.msgpack", "*.h5"],
            )
            thinking.log("完成", f"{preset['name']} 下载完成", base_progress + int(100 / total) - 2)
        except Exception as e:
            thinking.log("警告", f"{preset['name']} 下载失败: {e}", base_progress + 10)

    thinking.log("完成", "全部模型下载完毕!", 100)
    return True


class LocalEngine:
    """本地 Stable Diffusion 生成引擎"""

    MODEL_PRESETS = MODEL_PRESETS

    def __init__(self):
        self.pipe = None
        self.current_model = None
        self.device = "cpu"
        self.thinking = ThinkingLogger()
        self._cancel = False

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def load_model(self, model_key, device="cpu", thinking=None):
        """加载模型到指定设备 (支持预设模型和自定义模型)"""
        if thinking is None:
            thinking = self.thinking
        thinking.clear()

        # 检查是否是自定义模型路径
        custom_path = None
        preset = self.MODEL_PRESETS.get(model_key)
        if not preset:
            # 尝试从自定义模型列表查找
            for cm in get_custom_models():
                if cm.get("path") == model_key or cm.get("name") == model_key:
                    custom_path = cm["path"]
                    break
            if not custom_path:
                # 直接作为路径使用
                if os.path.exists(model_key):
                    custom_path = model_key
                else:
                    thinking.log("错误", f"未知模型: {model_key}")
                    return False

        # 重定向缓存
        hf_cache = _set_hf_cache()
        model_dir = get_model_dir()

        model_name = preset["name"] if preset else Path(custom_path).stem if custom_path else model_key
        thinking.log("初始化", f"准备加载模型: {model_name}", 5)
        thinking.log("路径", f"模型缓存目录: {model_dir}", 7)
        thinking.log("检测", f"目标设备: {device}", 10)

        try:
            import torch
            from diffusers import (
                StableDiffusionPipeline,
                StableDiffusionXLPipeline,
                DPMSolverMultistepScheduler,
            )

            dtype = torch.float16 if "cuda" in device else torch.float32

            if custom_path:
                thinking.log("导入", f"加载自定义模型: {custom_path}", 20)
                pipe = self._load_from_path(custom_path, dtype, hf_cache, thinking)
            else:
                thinking.log("下载", f"从本地缓存/HuggingFace 加载: {preset['repo']}", 20)
                pipe_cls = StableDiffusionXLPipeline if "xl" in model_key else StableDiffusionPipeline
                pipe = pipe_cls.from_pretrained(
                    preset["repo"],
                    torch_dtype=dtype,
                    use_safetensors=True,
                    cache_dir=hf_cache,
                )

            if pipe is None:
                thinking.log("错误", "模型加载失败", 0)
                return False

            thinking.log("调度", "配置 DPM-Solver++ 调度器 (更快更好)", 50)
            try:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            except Exception:
                pass

            thinking.log("加载", f"正在将模型移至 {device}", 60)
            pipe = pipe.to(device)

            if device == "cpu":
                thinking.log("优化", "启用CPU推理优化: attention_slicing + channels_last", 80)
                pipe.enable_attention_slicing()
                try:
                    pipe.unet = pipe.unet.to(memory_format=torch.channels_last)
                except Exception:
                    pass
            else:
                thinking.log("优化", "启用GPU优化: xformers/attention_slicing + vae_slicing", 80)
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                    thinking.log("优化", "xformers 内存高效注意力已启用", 85)
                except Exception:
                    pipe.enable_attention_slicing()
                    thinking.log("优化", "attention_slicing 已启用 (xformers不可用)", 85)
                try:
                    pipe.enable_vae_slicing()
                except Exception:
                    pass

            self.pipe = pipe
            self.device = device
            self.current_model = model_key
            thinking.log("完成", "模型加载成功!", 100)
            return True

        except ImportError as e:
            thinking.log("错误", f"缺少依赖: {e}", 0)
            thinking.log("提示", "请确认已安装: pip install torch diffusers transformers accelerate", 0)
            return False
        except Exception as e:
            thinking.log("错误", f"模型加载失败: {e}", 0)
            return False

    def _load_from_path(self, path, dtype, hf_cache, thinking):
        """从本地路径加载模型文件"""
        import torch
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

        path_obj = Path(path)

        # Diffusers 格式目录
        if path_obj.is_dir():
            thinking.log("导入", "检测到 Diffusers 格式模型目录", 25)
            model_index = path_obj / "model_index.json"
            if model_index.exists():
                import json as _json
                try:
                    with open(model_index, "r") as f:
                        idx = _json.load(f)
                    cls_name = idx.get("_class_name", "")
                    if "XL" in cls_name:
                        return StableDiffusionXLPipeline.from_pretrained(
                            str(path_obj), torch_dtype=dtype, use_safetensors=True
                        )
                except Exception:
                    pass
            # 默认尝试 SD pipeline
            try:
                return StableDiffusionPipeline.from_pretrained(
                    str(path_obj), torch_dtype=dtype, use_safetensors=True
                )
            except Exception:
                return StableDiffusionXLPipeline.from_pretrained(
                    str(path_obj), torch_dtype=dtype, use_safetensors=True
                )

        # 单文件模型 (.safetensors / .ckpt / .pt)
        ext = path_obj.suffix.lower()
        thinking.log("导入", f"加载单文件模型: {path_obj.name} ({ext})", 25)

        if ext == ".safetensors":
            try:
                return StableDiffusionPipeline.from_single_file(
                    str(path_obj), torch_dtype=dtype
                )
            except Exception:
                try:
                    return StableDiffusionXLPipeline.from_single_file(
                        str(path_obj), torch_dtype=dtype
                    )
                except Exception as e:
                    thinking.log("错误", f"单文件加载失败: {e}", 0)
                    return None
        elif ext in (".ckpt", ".pt"):
            try:
                return StableDiffusionPipeline.from_single_file(
                    str(path_obj), torch_dtype=dtype
                )
            except Exception:
                try:
                    return StableDiffusionXLPipeline.from_single_file(
                        str(path_obj), torch_dtype=dtype
                    )
                except Exception as e:
                    thinking.log("错误", f"Checkpoint加载失败: {e}", 0)
                    return None
        else:
            thinking.log("错误", f"不支持的模型格式: {ext}", 0)
            return None

    def generate(self, prompt, negative_prompt="", width=512, height=512,
                 steps=30, guidance_scale=7.5, seed=-1, num_images=1,
                 reference_image=None, reference_strength=0.7, thinking=None):
        """生成图像"""
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        thinking.clear()

        thinking.log("分析", f"解析提示词: {prompt[:80]}...", 5)
        thinking.log("参数", f"尺寸: {width}x{height}, 步数: {steps}, 引导: {guidance_scale}", 10)

        if self.pipe is None:
            thinking.log("错误", "模型未加载，请先加载模型", 0)
            return None

        try:
            import torch
            from PIL import Image

            generator = None
            if seed >= 0:
                generator = torch.Generator(device=self.device).manual_seed(seed)
                thinking.log("种子", f"使用固定种子: {seed}", 15)
            else:
                actual_seed = torch.randint(0, 2**32, (1,)).item()
                generator = torch.Generator(device=self.device).manual_seed(actual_seed)
                thinking.log("种子", f"随机种子: {actual_seed}", 15)

            results = []
            for i in range(num_images):
                if self._cancel:
                    thinking.log("取消", "用户取消了生成", 0)
                    return results if results else None

                base_progress = 20 + (i * 70 // num_images)
                thinking.log("生成", f"正在生成第 {i+1}/{num_images} 张图像...", base_progress)

                # 图生图模式
                if reference_image is not None:
                    thinking.log("参考", "使用参考图像进行引导生成", base_progress + 5)
                    try:
                        from diffusers import StableDiffusionImg2ImgPipeline
                        img2img = StableDiffusionImg2ImgPipeline(**self.pipe.components)
                        if isinstance(reference_image, str):
                            reference_image = Image.open(reference_image).convert("RGB")
                        reference_image = reference_image.resize((width, height))
                        result = img2img(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            image=reference_image,
                            strength=reference_strength,
                            guidance_scale=guidance_scale,
                            generator=generator,
                        )
                    except Exception as e:
                        thinking.log("回退", f"图生图失败，改用文生图: {e}", base_progress + 5)
                        result = self.pipe(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            width=width,
                            height=height,
                            num_inference_steps=steps,
                            guidance_scale=guidance_scale,
                            generator=generator,
                        )
                else:
                    # 文生图模式
                    thinking.log("推理", f"执行去噪推理 ({steps}步)...", base_progress + 10)
                    result = self.pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                    )

                img = result.images[0]
                results.append(img)
                thinking.log("完成", f"第 {i+1} 张图像生成成功", base_progress + 30)

            thinking.log("完成", f"全部 {num_images} 张图像生成完毕!", 100)
            return results

        except Exception as e:
            thinking.log("错误", f"生成失败: {e}", 0)
            return None

    def load_lora(self, lora_path, weight=0.8, thinking=None):
        """加载 LoRA 微调权重"""
        if thinking is None:
            thinking = self.thinking
        thinking.log("LoRA", f"正在加载 LoRA 权重: {lora_path}", 50)
        try:
            self.pipe.load_lora_weights(lora_path)
            self.pipe.fuse_lora(lora_scale=weight)
            thinking.log("完成", f"LoRA 加载成功, 权重: {weight}", 100)
            return True
        except Exception as e:
            thinking.log("错误", f"LoRA 加载失败: {e}", 0)
            return False


class DemoLocalEngine:
    """演示用本地引擎 (无需GPU/模型, 用于UI测试)"""

    MODEL_PRESETS = MODEL_PRESETS

    def __init__(self):
        self.current_model = None
        self.device = "cpu"
        self.thinking = ThinkingLogger()
        self._cancel = False

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def load_model(self, model_key, device="cpu", thinking=None):
        if thinking is None:
            thinking = self.thinking
        thinking.clear()
        preset = self.MODEL_PRESETS.get(model_key)
        # 支持自定义模型
        model_name = model_key
        if preset:
            model_name = preset["name"]
        else:
            for cm in get_custom_models():
                if cm.get("path") == model_key or cm.get("name") == model_key:
                    model_name = cm["name"]
                    break
            else:
                if os.path.exists(model_key):
                    model_name = Path(model_key).stem
        model_dir = get_model_dir()
        steps = [
            ("初始化", f"准备加载模型: {model_name}", 10),
            ("路径", f"模型缓存: {model_dir}", 15),
            ("检测", f"目标设备: {device}", 20),
            ("导入", f"加载模型文件...", 40),
            ("加载", "正在加载模型权重到内存...", 60),
            ("调度", "配置 DPM-Solver++ 调度器", 70),
            ("优化", "应用推理优化策略...", 80),
            ("完成", "模型加载成功!", 100),
        ]
        for stage, msg, prog in steps:
            if self._cancel:
                return False
            thinking.log(stage, msg, prog)
            time.sleep(0.3)
        self.current_model = model_key
        self.device = device
        return True

    def generate(self, prompt, negative_prompt="", width=512, height=512,
                 steps=30, guidance_scale=7.5, seed=-1, num_images=1,
                 reference_image=None, reference_strength=0.7, thinking=None):
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        thinking.clear()

        from PIL import Image, ImageDraw
        import random

        thinking.log("分析", f"解析提示词: {prompt[:80]}", 5)
        thinking.log("参数", f"尺寸: {width}x{height}, 步数: {steps}", 10)
        thinking.log("编码", "CLIP文本编码器: 将提示词编码为77维向量...", 15)
        time.sleep(0.3)
        thinking.log("噪声", "在潜空间生成初始高斯噪声...", 20)
        time.sleep(0.2)

        results = []
        for i in range(num_images):
            if self._cancel:
                return results if results else None
            thinking.log("去噪", f"UNet迭代去噪第 {i+1}/{num_images} 张 ({steps}步)...", 30 + i * 20)
            time.sleep(0.5)
            thinking.log("采样", "DPM-Solver++ 多步采样...", 50 + i * 20)
            time.sleep(0.3)
            thinking.log("解码", "VAE解码器: 潜空间 -> 像素空间...", 70 + i * 20)
            time.sleep(0.2)

            # 生成演示图像
            img = Image.new("RGB", (width, height))
            draw = ImageDraw.Draw(img)
            for y in range(height):
                r = int(40 + (y / height) * 80)
                g = int(60 + (y / height) * 100)
                b = int(120 + (y / height) * 80)
                for x in range(width):
                    rx = int(r + (x / width) * 30)
                    gx = int(g + (x / width) * 20)
                    draw.point((x, y), fill=(rx, gx, b))
            for _ in range(8):
                x1 = random.randint(0, width)
                y1 = random.randint(0, height)
                sz = random.randint(30, 120)
                color = (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255), 128)
                draw.ellipse([x1, y1, x1+sz, y1+sz], outline=color, width=2)
            try:
                draw.text((width//2 - 80, height//2 - 20), "AI 生成预览", fill=(255, 255, 255))
                draw.text((width//2 - 100, height//2 + 10), prompt[:30], fill=(200, 200, 200))
            except Exception:
                pass
            results.append(img)

        thinking.log("完成", f"全部 {num_images} 张图像生成完毕!", 100)
        return results

    def load_lora(self, lora_path, weight=0.8, thinking=None):
        if thinking is None:
            thinking = self.thinking
        thinking.log("LoRA", f"[演示] 加载 LoRA: {lora_path}", 50)
        time.sleep(0.5)
        thinking.log("完成", "LoRA 加载成功 (演示模式)", 100)
        return True
