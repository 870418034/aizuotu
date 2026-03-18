"""
AI 智能诊断模块
自动识别错误信息并调用AI API分析原因和修复建议
"""
import time
import traceback
from core.local_engine import ThinkingLogger


class AIDiagnostics:
    """AI驱动的错误诊断器"""

    def __init__(self):
        self.api_provider = None
        self.error_history = []
        self.thinking = ThinkingLogger()
        self.auto_diagnose = True

    def set_thinking_callback(self, callback):
        self.thinking.callback = callback

    def set_api_provider(self, provider):
        """设置用于诊断的AI API提供商实例"""
        self.api_provider = provider

    def has_api(self):
        return self.api_provider is not None

    def record_error(self, error_msg, context=""):
        """记录错误"""
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "error": str(error_msg),
            "context": context,
            "diagnosis": None,
        }
        self.error_history.append(entry)
        return entry

    def diagnose_error(self, error_msg, context="", thinking=None):
        """调用AI API诊断错误并返回分析结果"""
        if thinking is None:
            thinking = self.thinking

        entry = self.record_error(error_msg, context)

        if not self.api_provider:
            result = self._offline_diagnose(error_msg)
            entry["diagnosis"] = result
            return result

        thinking.log("AI诊断", f"正在分析错误: {str(error_msg)[:80]}...", 10)

        system_prompt = (
            "你是一位专业的Python和AI深度学习错误诊断专家。用户正在使用一个基于PySide6的"
            "AI图像生成和训练应用程序(使用Stable Diffusion / diffusers / peft LoRA)。\n"
            "请分析以下错误信息，给出:\n"
            "1. 错误原因（简明扼要）\n"
            "2. 具体修复建议（步骤清晰）\n"
            "3. 如果是内存/显存不足，给出参数调整建议\n"
            "用中文回答，格式清晰。"
        )

        user_msg = f"错误信息:\n{error_msg}\n"
        if context:
            user_msg += f"\n上下文:\n{context}\n"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        try:
            thinking.log("AI诊断", "等待AI分析...", 50)
            result = self.api_provider.chat(messages)
            thinking.log("AI诊断", "诊断完成", 100)
            entry["diagnosis"] = result.strip()
            return entry["diagnosis"]
        except Exception as e:
            thinking.log("AI诊断", f"AI诊断调用失败: {e}", 0)
            # 回退到离线诊断
            result = self._offline_diagnose(error_msg)
            entry["diagnosis"] = result
            return result

    def _offline_diagnose(self, error_msg):
        """离线规则诊断（无需API）"""
        msg = str(error_msg).lower()
        suggestions = []

        if "not enough memory" in msg or "out of memory" in msg or "oom" in msg:
            suggestions.append(
                "【内存/显存不足】\n"
                "建议:\n"
                "1. 降低训练分辨率 (如 512 → 256)\n"
                "2. 开启梯度检查点 (Gradient Checkpointing)\n"
                "3. 增加梯度累积步数 (减少单步内存)\n"
                "4. 降低 LoRA Rank (如 4 → 2)\n"
                "5. 限制CPU线程数 (如设为4)\n"
                "6. 关闭其他占用内存的程序\n"
                "7. 如果使用GPU，确保其他程序未占用显存"
            )

        if "mat1 and mat2" in msg and "dtype" in msg:
            suggestions.append(
                "【数据类型不匹配】\n"
                "训练时模型参数和输入张量的精度(dtype)不一致。\n"
                "建议: 确保训练使用float32精度，不要在训练中混用float16。"
            )

        if "max_position_embeddings" in msg or "sequence length" in msg:
            suggestions.append(
                "【文本序列过长】\n"
                "提示词超过CLIP模型最大长度(77 tokens)。\n"
                "建议: 缩短产品描述文本，或确保tokenizer开启truncation。"
            )

        if "cuda" in msg and ("device" in msg or "expected" in msg):
            suggestions.append(
                "【GPU设备错误】\n"
                "张量在不同设备上(CPU/GPU混用)。\n"
                "建议: 检查所有张量和模型是否在同一设备上。"
            )

        if "no module" in msg or "import" in msg:
            suggestions.append(
                "【缺少依赖包】\n"
                "某些Python包未安装。\n"
                "建议: 运行 pip install -r requirements.txt 安装全部依赖。"
            )

        if "pretrained" in msg and ("not a valid" in msg or "path" in msg):
            suggestions.append(
                "【模型路径无效】\n"
                "模型文件路径不正确或文件损坏。\n"
                "建议: 检查模型文件是否存在，单文件(.safetensors)使用from_single_file加载。"
            )

        if "connection" in msg or "timeout" in msg or "network" in msg:
            suggestions.append(
                "【网络连接错误】\n"
                "建议: 检查网络连接，或使用国内镜像 (hf-mirror.com)。"
            )

        if not suggestions:
            suggestions.append(
                f"【未知错误】\n"
                f"错误: {error_msg}\n"
                f"建议: 配置AI API后可获得智能诊断。\n"
                f"通用排查:\n"
                f"1. 检查模型文件完整性\n"
                f"2. 确认依赖已安装\n"
                f"3. 查看错误堆栈信息\n"
                f"4. 降低分辨率和参数减少资源需求"
            )

        return "\n\n".join(suggestions)

    def get_history(self):
        """获取历史错误和诊断"""
        return self.error_history

    def clear_history(self):
        self.error_history.clear()
