"""Basic linear algebra utilities for quantum states and operators.

This module provides functions based on Dirac's bra-ket notation, such as
the inner product of state vectors. Vectors may be given as 1-D arrays,
row vectors of shape (1, n), or column vectors of shape (n, 1).
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt


def braket(a: npt.ArrayLike, b: npt.ArrayLike) -> complex:
    """Return the inner product <a|b> of two state vectors.

    The complex conjugate is taken on the first argument ``a`` (the bra),
    following the convention of quantum mechanics:
    ``<a|b> = sum_i conj(a_i) * b_i``.

    Parameters
    ----------
    a : array_like
        The vector on the bra side. A 1-D array, a row vector of shape
        (1, n), or a column vector of shape (n, 1).
    b : array_like
        The vector on the ket side, in the same format as ``a``.

    Returns
    -------
    complex
        The inner product <a|b>. The result is always a Python ``complex``,
        even when both inputs are real.

    Raises
    ------
    TypeError
        If ``a`` or ``b`` contains non-numeric values.
    ValueError
        If ``a`` or ``b`` is not a vector, is empty, or if the two vectors
        have different lengths.

    Examples
    --------
    >>> braket([1, 0], [0, 1])
    0j
    >>> braket([1j, 0], [1, 0])
    -1j
    >>> braket([1, 1j], [1, 1j])
    (2+0j)
    """
    a = _as_vector(a, "a")
    b = _as_vector(b, "b")

    _check_same_length(a, b)

    return complex(np.inner(np.conj(a), b))


def ketbra(a: npt.ArrayLike, b: npt.ArrayLike) -> np.ndarray:
    """Return the outer product |a><b| of two state vectors.

    The complex conjugate is taken on the second argument ``b`` (the bra),
    following the convention of quantum mechanics:
    ``(|a><b|)_ij = a_i * conj(b_j)``.

    Parameters
    ----------
    a : array_like
        The vector on the ket side, of length m. A 1-D array, a row vector
        of shape (1, m), or a column vector of shape (m, 1).
    b : array_like
        The vector on the bra side, of length n, in the same format as ``a``.

    Returns
    -------
    numpy.ndarray
        The outer product |a><b| as an array of shape (m, n) with dtype
        ``complex128``, even when both inputs are real.

    Raises
    ------
    TypeError
        If ``a`` or ``b`` contains non-numeric values.
    ValueError
        If ``a`` or ``b`` is not a vector or is empty.

    Examples
    --------
    >>> ketbra([1, 0], [0, 1])
    array([[0.+0.j, 1.+0.j],
           [0.+0.j, 0.+0.j]])
    >>> ketbra([1, 0], [1j, 0])
    array([[0.-1.j, 0.+0.j],
           [0.+0.j, 0.+0.j]])
    >>> ketbra([1, 0, 0], [1, 0]).shape
    (3, 2)
    """
    a = _as_vector(a, "a")
    b = _as_vector(b, "b")

    a = a.reshape(-1, 1)
    b = b.reshape(1, -1)

    return (a @ np.conj(b)).astype(np.complex128)


def is_hermitian(A: npt.ArrayLike) -> bool:
    """Return whether a square matrix is Hermitian.

    A matrix ``A`` is Hermitian if it equals its conjugate transpose,
    ``A = A^dagger``. The comparison uses ``numpy.allclose`` with its
    default tolerances.

    Parameters
    ----------
    A : array_like
        A square matrix of shape (n, n).

    Returns
    -------
    bool
        True if ``A`` is Hermitian within numerical tolerance.

    Raises
    ------
    TypeError
        If ``A`` contains non-numeric values.
    ValueError
        If ``A`` is empty or is not a square matrix.

    Examples
    --------
    >>> is_hermitian([[0, -1j], [1j, 0]])
    True
    >>> is_hermitian([[1, 0], [0, 1j]])
    False
    """
    A = _as_square_matrix(A, "A")
    return np.allclose(A, np.conj(A).T)


def is_unitary(U: npt.ArrayLike) -> bool:
    """Return whether a square matrix is unitary.

    A matrix ``U`` is unitary if ``U U^dagger = I``. For square matrices,
    this is equivalent to ``U^dagger U = I``. The comparison uses
    ``numpy.allclose`` with its default tolerances.

    Parameters
    ----------
    U : array_like
        A square matrix of shape (n, n).

    Returns
    -------
    bool
        True if ``U`` is unitary within numerical tolerance.

    Raises
    ------
    TypeError
        If ``U`` contains non-numeric values.
    ValueError
        If ``U`` is empty or is not a square matrix.

    Examples
    --------
    >>> is_unitary([[1, 0], [0, 1j]])
    True
    >>> is_unitary([[1, 0], [0, 2]])
    False
    """
    U = _as_square_matrix(U, "U")
    return np.allclose(U @ np.conj(U).T, np.identity(U.shape[0]))


def matrix_function(A: npt.ArrayLike, f: Callable[[np.ndarray], npt.ArrayLike]) -> np.ndarray:
    """Return the matrix function f(A) of a Hermitian matrix.

    The matrix is diagonalized as ``A = V D V^dagger`` with
    ``numpy.linalg.eigh``, where the columns of ``V`` are orthonormal
    eigenvectors and ``D`` holds the real eigenvalues. The function is
    applied to the eigenvalues only:

        f(A) = V diag(f(lambda_1), ..., f(lambda_n)) V^dagger
             = sum_k f(lambda_k) |v_k><v_k|

    This agrees with the power series of ``f`` in ``A`` (e.g. ``A @ A``
    for ``f(x) = x**2``), not with applying ``f`` to each entry.

    Parameters
    ----------
    A : array_like
        A Hermitian matrix of shape (n, n). Hermiticity is checked with
        ``is_hermitian``.
    f : callable
        A function that takes a 1-D array of the real eigenvalues and
        returns an array of the same shape. It may return complex values.

    Returns
    -------
    numpy.ndarray
        The matrix ``f(A)`` of shape (n, n) with dtype complex128.

    Raises
    ------
    TypeError
        If ``A`` contains non-numeric values.
    ValueError
        If ``A`` is empty, is not a square matrix, or is not Hermitian,
        or if ``f`` does not return an array of the same shape as the
        array of eigenvalues.

    Examples
    --------
    >>> X = np.array([[0, 1], [1, 0]])
    >>> theta = 0.3
    >>> U = matrix_function(X, lambda x: np.exp(1j * theta * x))
    >>> np.allclose(U, np.cos(theta) * np.identity(2) + 1j * np.sin(theta) * X)
    True
    >>> np.allclose(matrix_function(X, lambda x: x**2), np.identity(2))
    True
    """
    A = _as_square_matrix(A, "A")

    if not is_hermitian(A):
        raise ValueError("A must be Hermitian")

    vals, vecs = np.linalg.eigh(A)

    f_vals = np.asarray(f(vals), dtype=np.complex128)

    if f_vals.shape != vals.shape:
        raise ValueError(
            f"f must return an array of shape {vals.shape}, got shape {f_vals.shape}"
        )

    D = np.diag(f_vals)

    return vecs @ D @ np.conj(vecs.T)


def _as_square_matrix(A: npt.ArrayLike, name: str) -> np.ndarray:
    """Convert A to a non-empty, numeric, square 2-D array."""
    mat = np.asarray(A)

    if mat.size == 0:
        raise ValueError(f"{name} must not be empty")

    if not np.issubdtype(mat.dtype, np.number):
        raise TypeError(f"{name} must contain numbers, got dtype {mat.dtype}")

    if not (mat.ndim == 2 and mat.shape[0] == mat.shape[1]):
        raise ValueError(f"{name} must be a square matrix, got shape {mat.shape}")

    return mat


def _as_vector(x: npt.ArrayLike, name: str) -> np.ndarray:
    """Convert x to a 1-D numeric array, accepting (n,), (1, n), and (n, 1)."""
    arr = np.asarray(x)

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")

    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must contain numbers, got dtype {arr.dtype}")

    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(
            f"{name} must be a 1-D, row, or column vector, got shape {arr.shape}"
        )

    if arr.ndim == 2 and min(arr.shape) != 1:
        raise ValueError(
            f"{name} must be a row or column vector, got shape {arr.shape}"
        )

    return arr.ravel()


def _check_same_length(a: np.ndarray, b: np.ndarray) -> None:
    """Raise ValueError if the 1-D arrays a and b have different lengths."""
    if a.size != b.size:
        raise ValueError(
            f"a and b must have the same length, got {a.size} and {b.size}"
        )
