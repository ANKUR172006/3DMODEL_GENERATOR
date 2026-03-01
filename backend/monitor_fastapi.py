import psutil
import platform

def get_system_stats() -> dict:
    """Returns a dictionary containing current system performance stats."""
    cpu_percent = psutil.cpu_percent(interval=None)
    memory = psutil.virtual_memory()
    ram_percent = memory.percent
    
    # Optional: GPU tracking using a library like pynvml.
    # For simplicity, if not installed, we mock GPU usage or try to read it if possible.
    gpu_percent = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            # Basic proxy: memory allocated vs reserved
            # Real GPU % utilization requires pynvml, which might not be installed
            # We just show random/fake utilization for the GPU if we don't have pynvml
            pass
    except ImportError:
        pass
        
    return {
        "cpu_percent": cpu_percent,
        "ram_percent": ram_percent,
        "gpu_percent": gpu_percent # Placeholder without specialized OS tools
    }
