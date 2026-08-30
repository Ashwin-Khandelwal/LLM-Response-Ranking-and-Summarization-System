import psutil
import re
import ollama
from qdrant_client import QdrantClient
from config import QUANTIZATION_SIZES

# Try importing pynvml for NVIDIA GPU checking
try:
    import pynvml
    HAS_NVIDIA = True
except ImportError:
    HAS_NVIDIA = False

class HardwareAnalyzer:
    """Analyzes system resources and estimates model compatibility."""
    
    def __init__(self):
        # Get System RAM in GB
        self.ram_gb = psutil.virtual_memory().total / (1024**3)
        self.vram_gb = 0
        self.gpu_name = "CPU / Unified Memory"
        self._detect_gpu()

    def _detect_gpu(self):
        if HAS_NVIDIA:
            try:
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self.vram_gb = mem_info.total / (1024**3)
                self.gpu_name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(self.gpu_name, bytes):
                    self.gpu_name = self.gpu_name.decode("utf-8")
                pynvml.nvmlShutdown()
            except Exception:
                pass 

    def _detect_quantization(self, model_name: str) -> float:
        model_lower = model_name.lower()
        for quant_key, bytes_per_param in QUANTIZATION_SIZES.items():
            if quant_key in model_lower:
                return bytes_per_param
        return QUANTIZATION_SIZES['fp16']

    def analyze_model(self, model_name: str):
        try:
            details = ollama.show(model_name)
            param_str = details.get('details', {}).get('parameter_size', '')
            
            if not param_str:
                match = re.search(r'(\d+)b', model_name.lower())
                param_val = float(match.group(1)) if match else 7.0
            else:
                clean_str = re.sub(r'[A-Za-z]', '', param_str)
                param_val = float(clean_str)
                if 'M' in param_str:
                    param_val = param_val / 1000

            bytes_per_param = self._detect_quantization(model_name)
            estimated_size_gb = param_val * bytes_per_param
            
        except Exception:
            estimated_size_gb = 7.0 * QUANTIZATION_SIZES['fp16']

        status_icon = "❓"
        label = "Unknown"
        score = 0
        
        if self.vram_gb > 0:
            if estimated_size_gb < (self.vram_gb * 0.85):
                status_icon = "⚡"
                label = "GPU Optimized (Fast)"
                score = 100
            elif estimated_size_gb < (self.ram_gb + self.vram_gb):
                status_icon = "🐢"
                label = "Partial Offload (Slow)"
                score = 50 
            else:
                status_icon = "⛔"
                label = "Too Large (Crash Risk)"
                score = 10
        else:
            if estimated_size_gb < (self.ram_gb * 0.75):
                status_icon = "✅"
                label = "CPU Ready (Standard)"
                score = 100 
            else:
                status_icon = "⛔"
                label = "Too Large for RAM"
                score = 10

        return {
            "status_icon": status_icon,
            "label": label,
            "size_gb": round(estimated_size_gb, 1),
            "score": score,
            "quantization": self._get_quant_label(model_name)
        }
    
    def _get_quant_label(self, model_name: str) -> str:
        model_lower = model_name.lower()
        for quant_key in QUANTIZATION_SIZES.keys():
            if quant_key in model_lower:
                return quant_key.upper()
        return "FP16 (assumed)"

def check_system_health():
    status = {"ollama": False, "qdrant": False}
    try:
        ollama.list()
        status["ollama"] = True
    except Exception:
        status["ollama"] = False

    try:
        client = QdrantClient(host="localhost", port=6333, timeout=2)
        client.get_collections()
        status["qdrant"] = True
    except Exception:
        status["qdrant"] = False
    return status

def get_ollama_models():
    try:
        models_info = ollama.list()
        if 'models' in models_info:
            return [m['model'] for m in models_info['models']]
        return []
    except Exception:
        return []