"""Import the pinned, reviewed checkpoint module without HF's import scanner.

The author's file has an unused `import dllm` inside a __main__ demo. HF's
scanner treats it as an inference dependency. Normal Python module loading
skips that demo and registers the author's unchanged model classes directly.
"""
import importlib.util
from pathlib import Path
import sys


def register_checkpoint(model_path):
    name = "pinned_qwen_coder_mdlm"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(model_path) / "modeling_qwen2.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]
