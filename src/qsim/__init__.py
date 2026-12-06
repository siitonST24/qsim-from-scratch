"""A quantum circuit simulator built from scratch with NumPy."""

from .linalg import braket, is_hermitian, is_unitary, ketbra, matrix_function

__all__ = ["braket", "is_hermitian", "is_unitary", "ketbra", "matrix_function"]

__version__ = "0.0.1"
