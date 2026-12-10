"""Single-view and perpendicular multi-view lung nodule experiments."""
import os

# Set before CUDA initialization so deterministic matrix multiplication is supported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
__version__ = "1.0.0"
