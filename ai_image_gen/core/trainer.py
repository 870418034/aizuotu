"""
模型训练/微调模块
支持 LoRA 微调训练，基于产品图进行 AI 学习
- 递归扫描子文件夹中的所有图片
- 支持外部 AI API 辅助训练（自动生成提示词/分析图片）
- 支持自定义模型文件 (.safetensors / .ckpt) 训练
- 支持导入/导出训练数据
"""
import os
import time
import json
import shutil
from pathlib import Path
from core.local_engine import (
    ThinkingLogger, get_model_dir, _set_hf_cache,
    MODEL_PRESETS, get_custom_models, CUSTOM_MODEL_EXT,
)


VALID_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def scan_images_recursive(root_dir):
    """递归扫描目录及所有子文件夹中的图像文件"""
    root = Path(root_dir)
    if not root.exists():
        return []
    images = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXT:
            images.append(path)
    return sorted(images)


def export_training_data(image_dir, output_zip_path, thinking=None):
    """将训练数据集导出为ZIP压缩包 (含图片和captions)"""
    if thinking is None:
        thinking = ThinkingLogger()
    import zipfile
    images = scan_images_recursive(image_dir)
    if not images:
        thinking.log("错误", "没有找到可导出的图像", 0)
        return False
    thinking.log("导出", f"导出 {len(images)} 张图像...", 10)
    try:
        with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for img in images:
                arcname = img.relative_to(image_dir)
                zf.write(str(img), str(arcname))
            # 导出captions
            caption_file = os.path.join(image_dir, "_captions.json")
            if os.path.exists(caption_file):
                zf.write(caption_file, "_captions.json")
        thinking.log("完成", f"训练数据已导出: {output_zip_path}", 100)
        return True
    except Exception as e:
        thinking.log("错误", f"导出失败: {e}", 0)
        return False


def import_training_data(zip_path, target_dir, thinking=None):
    """从ZIP导入训练数据"""
    if thinking is None:
        thinking = ThinkingLogger()
    import zipfile
    thinking.log("导入", f"解压训练数据到: {target_dir}", 10)
    try:
        os.makedirs(target_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        images = scan_images_recursive(target_dir)
        thinking.log("完成", f"已导入 {len(images)} 张图像", 100)
        return True
    except Exception as e:
        thinking.log("错误", f"导入失败: {e}", 0)
        return False


def _resolve_model_for_training(model_name, hf_cache, dtype, thinking):
    """解析模型名称/路径，返回可用的 pipeline 对象。支持预设、自定义文件、自定义目录"""
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    # 1) 预设模型
    preset = MODEL_PRESETS.get(model_name)
    if preset:
        repo = preset["repo"]
        thinking.log("加载", f"从HuggingFace加载基础模型: {repo}", 12)
        is_xl = "xl" in model_name.lower()
        cls = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
        return cls.from_pretrained(repo, torch_dtype=dtype, cache_dir=hf_cache)

    # 2) 自定义模型 - 从配置列表中查找
    custom_path = None
    for cm in get_custom_models():
        if cm.get("path") == model_name or cm.get("name") == model_name:
            custom_path = cm["path"]
            break
    if not custom_path and os.path.exists(model_name):
        custom_path = model_name

    if not custom_path:
        thinking.log("错误", f"找不到模型: {model_name}", 0)
        return None

    path_obj = Path(custom_path)

    # 3) Diffusers 格式目录
    if path_obj.is_dir():
        thinking.log("加载", f"从本地目录加载: {custom_path}", 12)
        try:
            return StableDiffusionPipeline.from_pretrained(
                custom_path, torch_dtype=dtype, use_safetensors=True
            )
        except Exception as e1:
            thinking.log("尝试", f"SD1.x加载失败，尝试SDXL: {e1}", 12)
            try:
                return StableDiffusionXLPipeline.from_pretrained(
                    custom_path, torch_dtype=dtype, use_safetensors=True
                )
            except Exception as e2:
                thinking.log("错误", f"目录模型加载失败: {e2}", 0)
                return None

    # 4) 单文件模型 (.safetensors / .ckpt / .pt)
    ext = path_obj.suffix.lower()
    thinking.log("加载", f"从单文件加载: {path_obj.name} ({ext})", 12)
    if ext in (".safetensors", ".ckpt", ".pt"):
        try:
            return StableDiffusionPipeline.from_single_file(
                custom_path, torch_dtype=dtype
            )
        except Exception:
            try:
                return StableDiffusionXLPipeline.from_single_file(
                    custom_path, torch_dtype=dtype
                )
            except Exception as e:
                thinking.log("错误", f"模型加载失败: {e}", 0)
                return None

    thinking.log("错误", f"不支持的模型格式: {ext}", 0)
    return None


class TrainingConfig:
    """训练配置"""

    def __init__(self):
        self.model_name = "stable-diffusion-v1.5"
        self.train_data_dir = ""
        self.output_dir = "./lora_output"
        self.resolution = 512
        self.train_batch_size = 1
        self.num_train_epochs = 100
        self.learning_rate = 1e-4
        self.lora_rank = 4
        self.lora_alpha = 4
        self.save_steps = 50
        self.instance_prompt = ""
        self.class_prompt = ""
        self.use_8bit_adam = False
        self.gradient_accumulation_steps = 1
        self.mixed_precision = "no"  # "no", "fp16", "bf16"
        self.device = "cpu"
        # 内存优化
        self.gradient_checkpointing = True
        self.cpu_threads = 0          # 0 = 自动
        self.max_grad_norm = 1.0      # 梯度裁剪
        self.xformers = True          # GPU 显存优化
        # 外部AI辅助
        self.use_ai_assist = False
        self.ai_provider_key = ""
        self.ai_api_key = ""
        self.ai_base_url = ""

    def to_dict(self):
        return self.__dict__.copy()

    def from_dict(self, d):
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, v)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.from_dict(json.load(f))


def ai_generate_caption(image_path, provider_instance, thinking=None):
    """使用外部AI为图片生成描述/提示词"""
    if thinking is None:
        thinking = ThinkingLogger()
    try:
        import base64
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        # 缩小图片以减少token消耗
        max_size = 512
        if img.width > max_size or img.height > max_size:
            img.thumbnail((max_size, max_size))

        # 将图片转为base64
        from io import BytesIO
        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buffer.getvalue()).decode()

        # 构建多模态消息 (如果API支持)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是产品图像分析专家。请用英文简短描述图片中的产品特征，"
                    "包括产品类型、颜色、材质、形状、风格等，适合作为Stable Diffusion训练提示词。"
                    "只输出描述，不要其他内容。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请描述这张产品图片:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ]

        thinking.log("AI辅助", f"请求AI分析图片: {Path(image_path).name}", 0)

        try:
            result = provider_instance.chat(messages)
            return result.strip()
        except Exception:
            # 回退：不带图片，仅用文件名推测
            messages_fallback = [
                {"role": "system", "content": "根据产品图片文件名推测产品描述，用英文输出Stable Diffusion提示词。"},
                {"role": "user", "content": f"文件名: {Path(image_path).name}"},
            ]
            result = provider_instance.chat(messages_fallback)
            return result.strip()

    except Exception as e:
        thinking.log("AI辅助", f"图片分析失败: {e}", 0)
        return ""


class Trainer:
    """LoRA 微调训练器"""

    def __init__(self):
        self.config = TrainingConfig()
        self.thinking = ThinkingLogger()
        self.is_training = False
        self._cancel = False
        self.progress = 0

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def prepare_dataset(self, image_dir, prompt, thinking=None, ai_provider=None):
        """准备训练数据集 (递归扫描所有子文件夹)"""
        if thinking is None:
            thinking = self.thinking
        thinking.clear()
        thinking.log("扫描", f"递归扫描目录及子文件夹: {image_dir}", 10)

        all_images = scan_images_recursive(image_dir)

        if not all_images:
            thinking.log("错误", "目录及子文件夹中没有找到任何图像文件", 0)
            return False, []

        # 按子文件夹分组统计
        folder_counts = {}
        for img in all_images:
            folder = str(img.parent)
            folder_counts[folder] = folder_counts.get(folder, 0) + 1

        thinking.log("发现", f"共找到 {len(all_images)} 张图像, 分布在 {len(folder_counts)} 个文件夹", 25)
        for folder, count in folder_counts.items():
            thinking.log("目录", f"  {folder} -> {count} 张", 25)

        # 验证图像
        valid_images = []
        captions = {}  # image_path -> caption
        from PIL import Image
        for i, img_path in enumerate(all_images):
            if self._cancel:
                thinking.log("取消", "数据准备已取消", 0)
                return False, []
            try:
                img = Image.open(img_path)
                img.verify()
                valid_images.append(str(img_path))

                prog = 25 + (i * 50 // len(all_images))

                # 外部AI辅助生成caption
                if ai_provider and self.config.use_ai_assist:
                    caption = ai_generate_caption(str(img_path), ai_provider, thinking)
                    if caption:
                        captions[str(img_path)] = caption
                        thinking.log("AI辅助", f"[{i+1}/{len(all_images)}] {img_path.name} -> {caption[:60]}...", prog)
                    else:
                        captions[str(img_path)] = prompt
                        thinking.log("验证", f"[{i+1}/{len(all_images)}] {img_path.name} (使用默认提示词)", prog)
                else:
                    thinking.log("验证", f"[{i+1}/{len(all_images)}] {img_path.name} - 有效", prog)

            except Exception as e:
                thinking.log("跳过", f"{img_path.name} - 无效: {e}", 25 + (i * 50 // len(all_images)))

        # 保存 caption 文件到训练目录
        if captions:
            caption_file = os.path.join(image_dir, "_captions.json")
            try:
                with open(caption_file, "w", encoding="utf-8") as f:
                    json.dump(captions, f, ensure_ascii=False, indent=2)
                thinking.log("保存", f"AI生成的描述已保存到: {caption_file}", 90)
            except Exception:
                pass

        thinking.log("完成", f"数据集准备完成: {len(valid_images)} 张有效图像", 100)
        return True, valid_images

    def start_training(self, thinking=None, ai_provider=None):
        """开始 LoRA 微调训练"""
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        self.is_training = True
        self.progress = 0
        thinking.clear()

        config = self.config

        # 设置模型缓存路径
        hf_cache = _set_hf_cache()
        model_dir = get_model_dir()

        thinking.log("初始化", "开始 LoRA 微调训练", 0)
        thinking.log("配置", f"模型: {config.model_name}", 2)
        thinking.log("配置", f"模型缓存: {model_dir}", 3)
        thinking.log("配置", f"训练数据: {config.train_data_dir}", 4)
        thinking.log("配置", f"LoRA Rank: {config.lora_rank}, Alpha: {config.lora_alpha}", 5)
        thinking.log("配置", f"学习率: {config.learning_rate}, 轮数: {config.num_train_epochs}", 6)
        thinking.log("配置", f"设备: {config.device}", 7)
        thinking.log("配置", f"梯度检查点: {'开启' if config.gradient_checkpointing else '关闭'}", 7)
        thinking.log("配置", f"梯度累积步数: {config.gradient_accumulation_steps}", 7)
        if config.use_ai_assist:
            thinking.log("AI辅助", f"已启用外部AI辅助: {config.ai_provider_key}", 8)

        try:
            import gc
            import torch
            from peft import LoraConfig, get_peft_model

            # CPU线程限制
            if config.cpu_threads > 0 and "cpu" in config.device:
                torch.set_num_threads(config.cpu_threads)
                thinking.log("优化", f"CPU线程数限制为: {config.cpu_threads}", 9)

            thinking.log("加载", "加载基础模型...", 10)

            # 加载模型时使用float16以节省内存，训练时再转换
            load_dtype = torch.float16 if "cuda" in config.device else torch.float32

            pipe = _resolve_model_for_training(
                config.model_name, hf_cache, load_dtype, thinking
            )
            if pipe is None:
                thinking.log("错误", f"无法加载模型: {config.model_name}", 0)
                self.is_training = False
                return False

            # 训练使用float32以保证梯度稳定性（避免Float/Half不匹配）
            train_dtype = torch.float32

            # 提取需要的组件，然后释放pipeline以节省内存
            thinking.log("优化", "提取训练组件并释放冗余内存...", 15)
            unet = pipe.unet.to(device=config.device, dtype=train_dtype)
            tokenizer = pipe.tokenizer
            text_encoder = pipe.text_encoder.to(device=config.device, dtype=train_dtype)
            text_encoder.eval()

            # 释放pipeline中的其他组件（VAE, safety_checker等）
            if hasattr(pipe, 'vae'):
                del pipe.vae
            if hasattr(pipe, 'safety_checker'):
                del pipe.safety_checker
            if hasattr(pipe, 'feature_extractor'):
                del pipe.feature_extractor
            del pipe
            gc.collect()
            if "cuda" in config.device:
                torch.cuda.empty_cache()
            thinking.log("优化", "已释放不需要的模型组件", 17)

            thinking.log("配置", "配置 LoRA 参数...", 20)
            lora_config = LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                target_modules=["to_q", "to_v", "to_k", "to_out.0"],
                lora_dropout=0.05,
            )
            unet = get_peft_model(unet, lora_config)
            unet.train()

            # 启用梯度检查点以大幅减少内存占用（用时间换空间）
            if config.gradient_checkpointing:
                try:
                    unet.enable_gradient_checkpointing()
                    thinking.log("优化", "梯度检查点已启用 (节省约40%内存)", 22)
                except Exception:
                    thinking.log("警告", "此模型不支持梯度检查点", 22)

            # GPU xformers优化
            if config.xformers and "cuda" in config.device:
                try:
                    unet.enable_xformers_memory_efficient_attention()
                    thinking.log("优化", "xformers 内存高效注意力已启用", 23)
                except Exception:
                    pass

            # 冻结text_encoder参数，节省内存
            for param in text_encoder.parameters():
                param.requires_grad = False
            thinking.log("优化", "text_encoder参数已冻结 (不参与训练)", 24)

            thinking.log("数据", "递归加载训练数据...", 30)
            from PIL import Image
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((config.resolution, config.resolution)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ])

            # 递归扫描
            image_paths = scan_images_recursive(config.train_data_dir)
            if not image_paths:
                thinking.log("错误", "没有找到训练图像", 0)
                self.is_training = False
                return False

            thinking.log("数据", f"加载 {len(image_paths)} 张图像 (含子文件夹)", 32)

            # 加载AI生成的 captions
            captions = {}
            caption_file = os.path.join(config.train_data_dir, "_captions.json")
            if os.path.exists(caption_file):
                try:
                    with open(caption_file, "r", encoding="utf-8") as f:
                        captions = json.load(f)
                    thinking.log("AI辅助", f"加载 {len(captions)} 条AI生成的描述", 33)
                except Exception:
                    pass

            thinking.log("训练", f"开始训练 ({len(image_paths)} 张图像, {config.num_train_epochs} 轮)", 35)

            optimizer = torch.optim.AdamW(unet.parameters(), lr=config.learning_rate)
            accum_steps = max(config.gradient_accumulation_steps, 1)
            grad_norm = config.max_grad_norm if config.max_grad_norm > 0 else 1.0

            # 预编码所有文本以节省训练时重复计算
            thinking.log("编码", "预编码训练提示词...", 36)
            text_embeddings_cache = {}
            with torch.no_grad():
                for img_path in image_paths:
                    img_prompt = captions.get(str(img_path), config.instance_prompt)
                    if not img_prompt:
                        img_prompt = "a product photo"
                    cache_key = img_prompt[:200]  # 用前200字符做key
                    if cache_key not in text_embeddings_cache:
                        text_input = tokenizer(
                            img_prompt, padding="max_length", truncation=True,
                            max_length=tokenizer.model_max_length if hasattr(tokenizer, 'model_max_length') and tokenizer.model_max_length else 77,
                            return_tensors="pt"
                        ).to(config.device)
                        text_emb = text_encoder(text_input.input_ids)[0].to(dtype=train_dtype)
                        text_embeddings_cache[cache_key] = text_emb
            thinking.log("编码", f"预编码完成: {len(text_embeddings_cache)} 条唯一提示词", 37)

            # text_encoder不再需要，释放以节省内存
            del text_encoder
            gc.collect()
            if "cuda" in config.device:
                torch.cuda.empty_cache()
            thinking.log("优化", "已释放text_encoder (预编码完成后不再需要)", 38)

            for epoch in range(config.num_train_epochs):
                if self._cancel:
                    thinking.log("取消", "训练已被用户取消", 0)
                    self.is_training = False
                    return False

                epoch_loss = 0
                step_in_accum = 0
                for img_idx, img_path in enumerate(image_paths):
                    try:
                        img = Image.open(img_path).convert("RGB")
                    except Exception as e:
                        thinking.log("跳过", f"无法读取图片 {Path(img_path).name}: {e}", 0)
                        continue

                    img_tensor = transform(img).unsqueeze(0).to(
                        device=config.device, dtype=train_dtype
                    )
                    # 及时释放PIL对象
                    del img

                    img_prompt = captions.get(str(img_path), config.instance_prompt)
                    if not img_prompt:
                        img_prompt = "a product photo"
                    cache_key = img_prompt[:200]
                    text_emb = text_embeddings_cache[cache_key]

                    noise = torch.randn_like(img_tensor)
                    timesteps = torch.randint(
                        0, 1000, (1,), device=config.device, dtype=torch.long
                    )

                    noise_pred = unet(img_tensor, timesteps, text_emb).sample
                    loss = torch.nn.functional.mse_loss(noise_pred, noise)
                    # 梯度累积：将loss除以累积步数
                    loss = loss / accum_steps

                    loss.backward()
                    epoch_loss += loss.item() * accum_steps
                    step_in_accum += 1

                    # 释放中间张量
                    del img_tensor, noise, noise_pred, loss

                    # 梯度累积达到指定步数后更新权重
                    if step_in_accum >= accum_steps:
                        torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()
                        step_in_accum = 0

                # 处理剩余的累积梯度
                if step_in_accum > 0:
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=grad_norm)
                    optimizer.step()
                    optimizer.zero_grad()

                num_valid = max(len(image_paths), 1)
                avg_loss = epoch_loss / num_valid
                progress = 35 + int((epoch + 1) / config.num_train_epochs * 60)
                self.progress = progress
                thinking.log("训练", f"轮次 {epoch+1}/{config.num_train_epochs} - 损失: {avg_loss:.4f}", progress)

                if (epoch + 1) % config.save_steps == 0:
                    save_path = os.path.join(config.output_dir, f"checkpoint-{epoch+1}")
                    os.makedirs(save_path, exist_ok=True)
                    unet.save_pretrained(save_path)
                    thinking.log("保存", f"检查点已保存: {save_path}", progress)

            # 保存最终模型
            final_path = os.path.join(config.output_dir, "final")
            os.makedirs(final_path, exist_ok=True)
            unet.save_pretrained(final_path)
            thinking.log("完成", f"训练完成! 模型已保存到: {final_path}", 100)
            self.is_training = False
            return True

        except ImportError as e:
            thinking.log("错误", f"缺少依赖: {e}", 0)
            self.is_training = False
            return False
        except Exception as e:
            thinking.log("错误", f"训练失败: {e}", 0)
            self.is_training = False
            return False


class DemoTrainer:
    """演示用训练器"""

    def __init__(self):
        self.config = TrainingConfig()
        self.thinking = ThinkingLogger()
        self.is_training = False
        self._cancel = False
        self.progress = 0

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def cancel(self):
        self._cancel = True

    def prepare_dataset(self, image_dir, prompt, thinking=None, ai_provider=None):
        if thinking is None:
            thinking = self.thinking
        thinking.clear()
        thinking.log("扫描", f"递归扫描目录: {image_dir}", 10)
        time.sleep(0.3)

        all_images = scan_images_recursive(image_dir)
        if not all_images:
            thinking.log("错误", f"目录不存在或无图像: {image_dir}", 0)
            return False, []

        # 统计子文件夹
        folder_counts = {}
        for img in all_images:
            folder = str(img.parent)
            folder_counts[folder] = folder_counts.get(folder, 0) + 1

        thinking.log("发现", f"共 {len(all_images)} 张图像, {len(folder_counts)} 个文件夹", 30)
        for folder, count in folder_counts.items():
            thinking.log("目录", f"  {folder} -> {count} 张", 35)
            time.sleep(0.1)

        # 模拟AI辅助
        if ai_provider and self.config.use_ai_assist:
            for i, img in enumerate(all_images[:5]):  # 演示只处理前5张
                thinking.log("AI辅助", f"[{i+1}] AI分析: {img.name} -> 'product photo, high quality...'", 40 + i * 10)
                time.sleep(0.3)

        valid = [str(f) for f in all_images]
        thinking.log("完成", f"数据集准备完成: {len(valid)} 张有效图像", 100)
        return len(valid) > 0, valid

    def start_training(self, thinking=None, ai_provider=None):
        if thinking is None:
            thinking = self.thinking
        self._cancel = False
        self.is_training = True
        thinking.clear()

        config = self.config
        model_dir = get_model_dir()
        total_epochs = min(config.num_train_epochs, 20)

        steps = [
            ("初始化", "准备训练环境...", 5),
            ("路径", f"模型缓存: {model_dir}", 7),
            ("加载", f"加载基础模型: {config.model_name}", 10),
            ("配置", f"LoRA Rank={config.lora_rank}, Alpha={config.lora_alpha}", 15),
            ("数据", f"递归加载训练数据: {config.train_data_dir}", 20),
            ("预处理", f"图像预处理 ({config.resolution}x{config.resolution})", 25),
            ("编码", "编码训练提示词...", 30),
        ]
        if config.use_ai_assist:
            steps.insert(5, ("AI辅助", f"加载AI辅助描述 ({config.ai_provider_key})", 22))

        for stage, msg, prog in steps:
            if self._cancel:
                self.is_training = False
                return False
            thinking.log(stage, msg, prog)
            time.sleep(0.3)

        import random
        for epoch in range(total_epochs):
            if self._cancel:
                thinking.log("取消", "训练已取消", 0)
                self.is_training = False
                return False
            loss = 0.5 * (1 - epoch / total_epochs) + random.uniform(-0.05, 0.05)
            progress = 30 + int((epoch + 1) / total_epochs * 65)
            self.progress = progress
            thinking.log("训练", f"轮次 {epoch+1}/{total_epochs} - 损失: {loss:.4f}", progress)
            time.sleep(0.3)

        thinking.log("保存", f"保存LoRA权重到: {config.output_dir}", 97)
        time.sleep(0.3)
        os.makedirs(config.output_dir, exist_ok=True)
        thinking.log("完成", "训练完成!", 100)
        self.is_training = False
        return True
