"""
AI视频生成引擎 v3.0
支持文字生成视频、图片生成视频
支持本地模型和在线API
"""
import os
import time
import json
import threading
from pathlib import Path
from core.local_engine import ThinkingLogger, get_model_dir, _set_hf_cache, get_custom_models


# ==================== 视频模型预设 ====================
VIDEO_MODEL_PRESETS = {
    "animatediff-v2": {
        "name": "AnimateDiff v2",
        "repo": "guoyww/animatediff-motion-adapter-v1-5-2",
        "base_repo": "runwayml/stable-diffusion-v1-5",
        "description": "基于SD1.5的动画生成，适合简单动画",
        "type": "animatediff",
    },
    "animatediff-xl": {
        "name": "AnimateDiff SDXL",
        "repo": "guoyww/animatediff-motion-adapter-sdxl-beta",
        "base_repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "description": "基于SDXL的高质量动画生成",
        "type": "animatediff",
    },
    "modelscope-t2v": {
        "name": "ModelScope 文生视频",
        "repo": "damo-vilab/text-to-video-ms-1.7b",
        "description": "达摩院文字转视频模型",
        "type": "text2video",
    },
}


class VideoConfig:
    """视频生成配置"""

    def __init__(self):
        self.num_frames = 16
        self.fps = 8
        self.width = 512
        self.height = 512
        self.num_inference_steps = 25
        self.guidance_scale = 7.5
        self.seed = -1
        self.output_format = "mp4"  # mp4, gif


class VideoEngine:
    """本地视频生成引擎"""

    VIDEO_PRESETS = VIDEO_MODEL_PRESETS

    def __init__(self):
        self.pipe = None
        self.current_model = None
        self.device = "cpu"
        self.thinking = ThinkingLogger()
        self._cancel = False
        self.config = VideoConfig()

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def load_model(self, model_key, device="cpu", thinking=None):
        """加载视频生成模型"""
        if thinking is None:
            thinking = self.thinking
        thinking.clear()

        preset = self.VIDEO_PRESETS.get(model_key)
        if not preset:
            thinking.log("错误", f"未知视频模型: {model_key}")
            return False

        hf_cache = _set_hf_cache()
        model_dir = get_model_dir()

        thinking.log("初始化", f"准备加载视频模型: {preset['name']}", 5)
        thinking.log("路径", f"模型缓存: {model_dir}", 7)
        thinking.log("检测", f"设备: {device}", 10)

        try:
            import torch

            dtype = torch.float16 if "cuda" in device else torch.float32

            if preset["type"] == "animatediff":
                from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler

                thinking.log("下载", f"加载运动适配器: {preset['repo']}", 20)
                adapter = MotionAdapter.from_pretrained(
                    preset["repo"], torch_dtype=dtype, cache_dir=hf_cache
                )

                thinking.log("下载", f"加载基础模型: {preset['base_repo']}", 40)
                pipe = AnimateDiffPipeline.from_pretrained(
                    preset["base_repo"],
                    motion_adapter=adapter,
                    torch_dtype=dtype,
                    cache_dir=hf_cache,
                )
                pipe.scheduler = DDIMScheduler.from_config(
                    pipe.scheduler.config, beta_schedule="linear"
                )

            elif preset["type"] == "text2video":
                from diffusers import DiffusionPipeline

                thinking.log("下载", f"加载视频模型: {preset['repo']}", 30)
                pipe = DiffusionPipeline.from_pretrained(
                    preset["repo"], torch_dtype=dtype, cache_dir=hf_cache
                )

            else:
                thinking.log("错误", f"不支持的模型类型: {preset['type']}")
                return False

            thinking.log("加载", f"移动到 {device}", 70)
            pipe = pipe.to(device)

            if device == "cpu":
                pipe.enable_attention_slicing()
            else:
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pipe.enable_attention_slicing()
                try:
                    pipe.enable_vae_slicing()
                except Exception:
                    pass

            self.pipe = pipe
            self.device = device
            self.current_model = model_key
            thinking.log("完成", "视频模型加载成功!", 100)
            return True

        except ImportError as e:
            thinking.log("错误", f"缺少依赖: {e}", 0)
            thinking.log("提示", "pip install torch diffusers transformers accelerate", 0)
            return False
        except Exception as e:
            thinking.log("错误", f"视频模型加载失败: {e}", 0)
            return False

    def generate_video(self, prompt, negative_prompt="", reference_image=None,
                       thinking=None):
        """生成视频"""
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        thinking.clear()
        cfg = self.config

        thinking.log("分析", f"解析提示词: {prompt[:80]}", 5)
        thinking.log("参数", f"帧数: {cfg.num_frames}, FPS: {cfg.fps}, 尺寸: {cfg.width}x{cfg.height}", 10)

        if self.pipe is None:
            thinking.log("错误", "视频模型未加载", 0)
            return None

        try:
            import torch

            generator = None
            if cfg.seed >= 0:
                generator = torch.Generator(device=self.device).manual_seed(cfg.seed)
                thinking.log("种子", f"固定种子: {cfg.seed}", 15)
            else:
                actual_seed = torch.randint(0, 2**32, (1,)).item()
                generator = torch.Generator(device=self.device).manual_seed(actual_seed)
                thinking.log("种子", f"随机种子: {actual_seed}", 15)

            thinking.log("生成", f"开始生成 {cfg.num_frames} 帧视频...", 20)

            output = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_frames=cfg.num_frames,
                width=cfg.width,
                height=cfg.height,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                generator=generator,
            )

            thinking.log("处理", "视频帧生成完毕，正在编码...", 80)
            frames = output.frames[0]  # list of PIL Images

            thinking.log("完成", f"视频生成完成! 共 {len(frames)} 帧", 100)
            return frames

        except Exception as e:
            thinking.log("错误", f"视频生成失败: {e}", 0)
            return None

    def save_video(self, frames, output_path, fps=None, thinking=None):
        """将帧序列保存为视频文件"""
        if thinking is None:
            thinking = self.thinking
        if fps is None:
            fps = self.config.fps

        thinking.log("保存", f"正在保存视频: {output_path}", 50)

        try:
            ext = Path(output_path).suffix.lower()
            if ext == ".gif":
                frames[0].save(
                    output_path, save_all=True, append_images=frames[1:],
                    duration=int(1000 / fps), loop=0
                )
            else:
                # MP4 using imageio
                import numpy as np
                try:
                    import imageio
                    writer = imageio.get_writer(output_path, fps=fps)
                    for frame in frames:
                        writer.append_data(np.array(frame))
                    writer.close()
                except ImportError:
                    # Fallback to GIF
                    gif_path = str(Path(output_path).with_suffix(".gif"))
                    frames[0].save(
                        gif_path, save_all=True, append_images=frames[1:],
                        duration=int(1000 / fps), loop=0
                    )
                    thinking.log("警告", f"imageio未安装，已保存为GIF: {gif_path}", 80)
                    return gif_path

            thinking.log("完成", f"视频已保存: {output_path}", 100)
            return output_path

        except Exception as e:
            thinking.log("错误", f"视频保存失败: {e}", 0)
            return None


class DemoVideoEngine:
    """演示用视频引擎 (无需GPU/模型)"""

    VIDEO_PRESETS = VIDEO_MODEL_PRESETS

    def __init__(self):
        self.current_model = None
        self.device = "cpu"
        self.thinking = ThinkingLogger()
        self._cancel = False
        self.config = VideoConfig()

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def load_model(self, model_key, device="cpu", thinking=None):
        if thinking is None:
            thinking = self.thinking
        thinking.clear()
        preset = self.VIDEO_PRESETS.get(model_key)
        if not preset:
            return False
        model_dir = get_model_dir()
        steps = [
            ("初始化", f"准备加载视频模型: {preset['name']}", 10),
            ("路径", f"模型缓存: {model_dir}", 15),
            ("检测", f"设备: {device}", 20),
            ("下载", f"加载模型: {preset['repo']}", 40),
            ("加载", "加载运动模块到内存...", 60),
            ("优化", "配置视频推理优化...", 80),
            ("完成", "视频模型加载成功!", 100),
        ]
        for stage, msg, prog in steps:
            if self._cancel:
                return False
            thinking.log(stage, msg, prog)
            time.sleep(0.3)
        self.current_model = model_key
        self.device = device
        return True

    def generate_video(self, prompt, negative_prompt="", reference_image=None,
                       thinking=None):
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        thinking.clear()
        cfg = self.config

        from PIL import Image, ImageDraw
        import random

        thinking.log("分析", f"解析提示词: {prompt[:80]}", 5)
        thinking.log("参数", f"帧数: {cfg.num_frames}, FPS: {cfg.fps}", 10)
        thinking.log("编码", "CLIP编码 + 运动模块初始化...", 20)
        time.sleep(0.3)
        thinking.log("噪声", "生成时空潜空间噪声...", 30)
        time.sleep(0.2)

        frames = []
        for i in range(cfg.num_frames):
            if self._cancel:
                return frames if frames else None
            prog = 30 + int(i / cfg.num_frames * 50)
            if i % 4 == 0:
                thinking.log("生成", f"渲染帧 {i+1}/{cfg.num_frames}...", prog)
            time.sleep(0.1)

            # 生成渐变动画帧
            img = Image.new("RGB", (cfg.width, cfg.height))
            draw = ImageDraw.Draw(img)
            phase = i / cfg.num_frames
            for y in range(cfg.height):
                r = int(30 + phase * 60 + (y / cfg.height) * 80)
                g = int(50 + (1 - phase) * 40 + (y / cfg.height) * 60)
                b = int(100 + phase * 50 + (y / cfg.height) * 80)
                for x in range(cfg.width):
                    xp = (x / cfg.width + phase) % 1.0
                    rx = int(r + xp * 30) % 256
                    gx = int(g + xp * 20) % 256
                    draw.point((x, y), fill=(rx, gx, b % 256))

            # 动态圆形
            cx = int(cfg.width * (0.3 + 0.4 * phase))
            cy = cfg.height // 2
            sz = 40 + int(20 * phase)
            draw.ellipse([cx - sz, cy - sz, cx + sz, cy + sz],
                         fill=(233, 69, 96, 180), outline=(255, 255, 255))
            try:
                draw.text((10, 10), f"帧 {i+1}/{cfg.num_frames}", fill=(255, 255, 255))
                draw.text((10, 30), prompt[:25], fill=(200, 200, 200))
            except Exception:
                pass
            frames.append(img)

        thinking.log("编码", "视频帧编码完成", 90)
        thinking.log("完成", f"视频生成完毕! 共 {len(frames)} 帧", 100)
        return frames

    def save_video(self, frames, output_path, fps=None, thinking=None):
        if thinking is None:
            thinking = self.thinking
        if fps is None:
            fps = self.config.fps
        thinking.log("保存", f"保存视频: {output_path}", 50)
        try:
            frames[0].save(
                output_path, save_all=True, append_images=frames[1:],
                duration=int(1000 / fps), loop=0
            )
            thinking.log("完成", f"已保存: {output_path}", 100)
            return output_path
        except Exception as e:
            thinking.log("错误", f"保存失败: {e}", 0)
            return None


class VideoTrainingConfig:
    """视频训练配置"""

    def __init__(self):
        self.model_name = "animatediff-v2"
        self.train_data_dir = ""
        self.output_dir = "./video_lora_output"
        self.resolution = 512
        self.num_frames = 16
        self.num_train_epochs = 50
        self.learning_rate = 5e-5
        self.lora_rank = 4
        self.lora_alpha = 4
        self.save_steps = 25
        self.instance_prompt = ""
        self.device = "cpu"


class DemoVideoTrainer:
    """演示用视频训练器"""

    def __init__(self):
        self.config = VideoTrainingConfig()
        self.thinking = ThinkingLogger()
        self.is_training = False
        self._cancel = False
        self.progress = 0

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def start_training(self, thinking=None):
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        self.is_training = True
        thinking.clear()

        config = self.config
        total_epochs = min(config.num_train_epochs, 15)

        steps = [
            ("初始化", "准备视频训练环境...", 5),
            ("加载", f"加载视频模型: {config.model_name}", 10),
            ("配置", f"LoRA Rank={config.lora_rank}, Alpha={config.lora_alpha}", 15),
            ("数据", f"加载训练视频/图片: {config.train_data_dir}", 20),
            ("预处理", f"帧预处理 ({config.resolution}x{config.resolution}, {config.num_frames}帧)", 25),
            ("编码", "编码训练提示词...", 30),
        ]

        for stage, msg, prog in steps:
            if self._cancel:
                self.is_training = False
                return False
            thinking.log(stage, msg, prog)
            time.sleep(0.3)

        import random
        for epoch in range(total_epochs):
            if self._cancel:
                thinking.log("取消", "视频训练已取消", 0)
                self.is_training = False
                return False
            loss = 0.6 * (1 - epoch / total_epochs) + random.uniform(-0.04, 0.04)
            progress = 30 + int((epoch + 1) / total_epochs * 65)
            self.progress = progress
            thinking.log("训练", f"轮次 {epoch+1}/{total_epochs} - 损失: {loss:.4f}", progress)
            time.sleep(0.3)

        thinking.log("保存", f"保存视频LoRA权重: {config.output_dir}", 97)
        time.sleep(0.3)
        os.makedirs(config.output_dir, exist_ok=True)
        thinking.log("完成", "视频训练完成!", 100)
        self.is_training = False
        return True
