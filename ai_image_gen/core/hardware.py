"""
硬件检测与管理模块
检测本地 CPU / 内存 / GPU 资源并提供选择接口
"""
import platform
import psutil

def get_cpu_info():
    """获取CPU信息"""
    try:
        cpu_name = platform.processor() or "未知CPU"
        cpu_count = psutil.cpu_count(logical=True)
        cpu_freq = psutil.cpu_freq()
        freq_str = f"{cpu_freq.current:.0f}MHz" if cpu_freq else "未知"
        return {
            "name": cpu_name,
            "cores": cpu_count,
            "frequency": freq_str,
            "usage": psutil.cpu_percent(interval=0.5),
        }
    except Exception:
        return {"name": "未知", "cores": 0, "frequency": "未知", "usage": 0}


def get_memory_info():
    """获取内存信息"""
    try:
        mem = psutil.virtual_memory()
        return {
            "total_gb": round(mem.total / (1024**3), 1),
            "available_gb": round(mem.available / (1024**3), 1),
            "used_gb": round(mem.used / (1024**3), 1),
            "percent": mem.percent,
        }
    except Exception:
        return {"total_gb": 0, "available_gb": 0, "used_gb": 0, "percent": 0}


def get_gpu_info():
    """获取GPU信息列表"""
    gpus = []
    # 尝试 NVIDIA GPU
    try:
        import GPUtil
        for g in GPUtil.getGPUs():
            gpus.append({
                "id": g.id,
                "name": g.name,
                "memory_total_mb": g.memoryTotal,
                "memory_used_mb": g.memoryUsed,
                "memory_free_mb": g.memoryFree,
                "load": round(g.load * 100, 1),
                "type": "NVIDIA",
            })
    except Exception:
        pass
    # 尝试 PyTorch CUDA
    if not gpus:
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    total_mb = props.total_mem // (1024 * 1024)
                    gpus.append({
                        "id": i,
                        "name": props.name,
                        "memory_total_mb": total_mb,
                        "memory_used_mb": 0,
                        "memory_free_mb": total_mb,
                        "load": 0,
                        "type": "CUDA",
                    })
        except Exception:
            pass
    return gpus


def get_available_devices():
    """获取所有可用的计算设备"""
    devices = [{"id": "cpu", "name": "CPU (中央处理器)", "type": "CPU"}]
    gpu_list = get_gpu_info()
    for g in gpu_list:
        devices.append({
            "id": f"cuda:{g['id']}",
            "name": f"{g['name']} ({g['memory_total_mb']}MB)",
            "type": "GPU",
        })
    return devices


def get_system_summary():
    """获取系统摘要信息"""
    cpu = get_cpu_info()
    mem = get_memory_info()
    gpus = get_gpu_info()
    lines = [
        f"CPU: {cpu['name']} ({cpu['cores']}核, {cpu['frequency']})",
        f"内存: {mem['used_gb']}/{mem['total_gb']} GB ({mem['percent']}%)",
    ]
    if gpus:
        for g in gpus:
            lines.append(f"GPU {g['id']}: {g['name']} - 显存 {g['memory_used_mb']}/{g['memory_total_mb']}MB")
    else:
        lines.append("GPU: 未检测到独立显卡")
    return "\n".join(lines)
