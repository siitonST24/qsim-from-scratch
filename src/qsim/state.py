"""Pure quantum states of qubits.

This module provides the State class, which represents a pure state of
n qubits as a normalized vector of 2**n complex amplitudes in the
computational basis. Qubit 0 is the most significant bit of the basis
index.
"""

import re
from typing import Self

import numpy as np
import numpy.typing as npt

from .linalg import _as_vector, braket


_REPR_ATOL = 1e-10
_REPR_MAX_TERMS = 8
_LABEL_MAP_TABLE = {
    "0": [1, 0],
    "1": [0, 1],
    "+": [1, 1],
    "-": [1, -1],
    "+i": [1, 1j],
    "-i": [1, -1j],
}


class State:
    """A pure quantum state of n qubits.

    The state is stored as a normalized vector of 2**n complex amplitudes
    in the computational basis. Qubit 0 is the most significant bit: the
    amplitude of |q0 q1 ... q(n-1)> is at index
    q0 * 2**(n-1) + q1 * 2**(n-2) + ... + q(n-1).
    Note that Qiskit uses the opposite order.

    State objects are immutable. Methods return a new State instead of
    modifying the existing one.

    Parameters
    ----------
    amplitudes : array_like
        The amplitudes, of length 2**n with n >= 1. They may be given as a
        1-D array, a row vector of shape (1, 2**n), or a column vector of
        shape (2**n, 1), and must be normalized. A copy is stored with
        dtype complex128.

    Raises
    ------
    TypeError
        If ``amplitudes`` contains non-numeric values.
    ValueError
        If ``amplitudes`` is empty, is not a vector, does not have length
        2**n with n >= 1, or is not normalized.
    """

    def __init__(self, amplitudes: npt.ArrayLike):
        self._amplitudes = _as_vector(amplitudes, "amplitudes").astype(np.complex128)

        pow2 = 2
        size = self._amplitudes.size
        self._num_qubits = 1
        while True:
            if size < pow2:
                raise ValueError(f"amplitudes must have length 2**n with n >= 1, got length {size}")
            elif pow2 == size:
                break
            pow2 *= 2
            self._num_qubits += 1

        norm = np.sqrt(braket(self._amplitudes, self._amplitudes).real)
        if not np.isclose(norm, 1):
            raise ValueError(f"amplitudes must be normalized, got norm {norm:.6g}")

    @property
    def amplitudes(self) -> np.ndarray:
        """numpy.ndarray: A copy of the amplitudes, of shape (2**n,) and dtype complex128."""
        return self._amplitudes.copy()

    @property
    def num_qubits(self) -> int:
        """int: The number of qubits n."""
        return self._num_qubits

    @classmethod
    def from_basis(cls, bits: int | str, num_qubits: int | None = None) -> Self:
        """Return the computational basis state given by a bit string or an index.

        Parameters
        ----------
        bits : str or int
            The basis state. A str such as ``"10"`` gives the value of each
            qubit from left to right, so the leftmost character is qubit 0.
            An int gives the index of the basis state, where qubit 0 is the
            most significant bit.
        num_qubits : int, optional
            The number of qubits. Required when ``bits`` is an int. When
            ``bits`` is a str, it defaults to ``len(bits)`` and must equal
            ``len(bits)`` if given.

        Returns
        -------
        State
            The state with amplitude 1 at the given index and 0 elsewhere.

        Raises
        ------
        TypeError
            If ``bits`` is not a str or an int (bool is not accepted), or if
            ``num_qubits`` is not an int.
        ValueError
            If ``bits`` is an empty string or contains characters other than
            '0' and '1'; if ``num_qubits`` is not positive or does not match
            ``len(bits)``; if ``bits`` is an int and ``num_qubits`` is not
            given; or if the index is not in the range
            0 <= bits < 2**num_qubits.

        Examples
        --------
        >>> np.allclose(State.from_basis("10").amplitudes, [0, 0, 1, 0])
        True
        >>> state = State.from_basis(2, num_qubits=3)
        >>> np.allclose(state.amplitudes, [0, 0, 1, 0, 0, 0, 0, 0])
        True
        >>> np.allclose(State.from_basis("010").amplitudes, state.amplitudes)
        True
        """
        if isinstance(bits, bool):
            raise TypeError("bits must be str or int, not bool")
        if (isinstance(num_qubits, bool)
            or (num_qubits is not None
                and not isinstance(num_qubits, int)
                and not isinstance(num_qubits, np.integer))):
            raise TypeError(f"num_qubits must be an int, got {type(num_qubits).__name__}")
        if num_qubits is not None and num_qubits <= 0:
            raise ValueError(f"num_qubits must be positive, got {num_qubits}")

        if isinstance(bits, str):
            if bits == "":
                raise ValueError("bits must not be empty")
            if not re.fullmatch(r"[01]+", bits):
                raise ValueError(f"bits must contain only '0' and '1', got {bits!r}")
            if num_qubits is not None and num_qubits != len(bits):
                raise ValueError(f"num_qubits must equal len(bits) = {len(bits)}, got {num_qubits}")
            num_qubits = len(bits)
            bits = int(bits, 2)

        if isinstance(bits, int) or isinstance(bits, np.integer):
            if bits < 0:
                raise ValueError(f"bits must be non-negative, got {bits}")
            if num_qubits is not None:
                size = pow(2, num_qubits)
                if size <= bits:
                    raise ValueError(f"bits must be less than 2**num_qubits = {size}, got {bits}")
            else:
                raise ValueError("num_qubits is required when bits is an int")
            amplitudes = np.zeros(size)
            amplitudes[bits] = 1
            return cls(amplitudes)
        else:
            raise TypeError(f"bits must be str or int, got {type(bits).__name__}")

    @classmethod
    def from_label(cls, label: str) -> Self:
        """Return the single-qubit state given by a label.

        The labels are the eigenstates of the Pauli matrices:

        - ``"0"``, ``"1"``: |0>, |1> (Z basis)
        - ``"+"``, ``"-"``: (|0> + |1>) / sqrt(2), (|0> - |1>) / sqrt(2) (X basis)
        - ``"+i"``, ``"-i"``: (|0> + i|1>) / sqrt(2), (|0> - i|1>) / sqrt(2)
          (Y basis)

        Parameters
        ----------
        label : str
            One of ``"0"``, ``"1"``, ``"+"``, ``"-"``, ``"+i"`` and ``"-i"``.

        Returns
        -------
        State
            The single-qubit state given by ``label``.

        Raises
        ------
        TypeError
            If ``label`` is not a str.
        ValueError
            If ``label`` is not one of the labels above.

        Examples
        --------
        >>> State.from_label("+")
        State(0.7071|0> + 0.7071|1>)
        >>> State.from_label("-i")
        State(0.7071|0> - 0.7071j|1>)
        """
        if not isinstance(label, str):
            raise TypeError(f"label must be str, got {type(label).__name__}")
        if label not in _LABEL_MAP_TABLE:
            raise ValueError(f"label must be one of {list(_LABEL_MAP_TABLE)}, got {label!r}")

        return cls.superposition(_LABEL_MAP_TABLE[label])

    @classmethod
    def superposition(cls, amplitudes: npt.ArrayLike) -> Self:
        """Return the state obtained by normalizing the given amplitudes.

        Unlike the constructor, the amplitudes do not need to be normalized.
        For example, ``State.superposition([1, 1])`` gives the state
        (|0> + |1>) / sqrt(2).

        Parameters
        ----------
        amplitudes : array_like
            The amplitudes before normalization, of length 2**n with n >= 1.
            They may be given as a 1-D array, a row vector, or a column
            vector. At least one of them must be nonzero.

        Returns
        -------
        State
            The state whose amplitudes are ``amplitudes`` divided by their
            norm.

        Raises
        ------
        TypeError
            If ``amplitudes`` contains non-numeric values.
        ValueError
            If ``amplitudes`` is empty, is not a vector, does not have length
            2**n with n >= 1, or is all zero.

        Examples
        --------
        >>> np.allclose(State.superposition([1, 1]).amplitudes, [1, 1] / np.sqrt(2))
        True
        >>> np.allclose(State.superposition([3, 4j]).amplitudes, [0.6, 0.8j])
        True
        """
        amplitudes = _as_vector(amplitudes, "amplitudes").astype(np.complex128)
        norm = np.sqrt(braket(amplitudes, amplitudes).real)
        if norm == 0:
            raise ValueError("amplitudes must not be all zero")
        amplitudes = amplitudes / norm
        return cls(amplitudes)

    def equiv(self, other: Self, *, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        """Return whether the two states are equal up to a global phase.

        The global phase e^{i alpha} is taken as the phase of <self|other>,
        which minimizes ||other - e^{i alpha} self||. The amplitudes of
        e^{i alpha} self and other are then compared with ``numpy.allclose``.
        States that are orthogonal or nearly orthogonal are not equivalent.

        Parameters
        ----------
        other : State
            A state with the same number of qubits.
        rtol, atol : float, optional
            The relative and absolute tolerances passed to ``numpy.allclose``.
            The defaults are 1e-5 and 1e-8.

        Returns
        -------
        bool
            True if other equals e^{i alpha} self for some real alpha.

        Raises
        ------
        TypeError
            If ``other`` is not a State.
        ValueError
            If ``other`` has a different number of qubits.

        Examples
        --------
        >>> plus = State.from_label("+")
        >>> plus.equiv(State(-plus.amplitudes))
        True
        >>> plus.equiv(State.from_label("-"))
        False
        """
        if not isinstance(other, State):
            raise TypeError(f"other must be a State, got {type(other).__name__}")
        if self._num_qubits != other._num_qubits:
            raise ValueError(("other must have the same number of qubits as self "
                              f"({self._num_qubits}), got {other._num_qubits}"))

        product = self.inner(other)
        if np.isclose(product, 0, rtol=rtol, atol=atol):
            return False
        phase_factor = product / abs(product)
        return np.allclose(self._amplitudes * phase_factor, other._amplitudes, rtol=rtol, atol=atol)

    def inner(self, other: Self) -> complex:
        """Return the inner product <self|other>.

        The complex conjugate is taken on ``self``, so
        ``a.inner(b) == b.inner(a).conjugate()``.

        Parameters
        ----------
        other : State
            A state with the same number of qubits.

        Returns
        -------
        complex
            The inner product <self|other>.

        Raises
        ------
        TypeError
            If ``other`` is not a State.
        ValueError
            If ``other`` has a different number of qubits.

        Examples
        --------
        >>> zero = State.from_basis("0")
        >>> plus = State.superposition([1, 1])
        >>> np.allclose(zero.inner(plus), 1 / np.sqrt(2))
        True
        >>> np.allclose(zero.inner(State.from_basis("1")), 0)
        True
        """
        if not isinstance(other, State):
            raise TypeError(f"other must be a State, got {type(other).__name__}")
        if self._num_qubits != other._num_qubits:
            raise ValueError(("other must have the same number of qubits as self "
                              f"({self._num_qubits}), got {other._num_qubits}"))
        return braket(self._amplitudes, other._amplitudes)

    def __repr__(self) -> str:
        """Return a string showing the state in ket notation.

        Amplitudes with absolute value below 1e-10 are omitted, and the
        coefficients are shown with 4 significant digits. If more than 8 terms
        remain, only the first 8 are shown, followed by "...".

        Examples
        --------
        >>> State.superposition([1, 1])
        State(0.7071|0> + 0.7071|1>)
        >>> State.superposition([1, 0, 0, -1])
        State(0.7071|00> - 0.7071|11>)
        >>> State.superposition([1, 1j])
        State(0.7071|0> + 0.7071j|1>)
        """
        terms = ""
        isstart = True
        count = 0
        for i, amplitude in enumerate(self._amplitudes):
            if not np.isclose(amplitude, 0, atol=_REPR_ATOL):
                count += 1
                if count > _REPR_MAX_TERMS:
                    terms += " + ..."
                    break

                if np.isclose(amplitude.imag, 0, atol=_REPR_ATOL):
                    if isstart:
                        value = f"{amplitude.real:.4g}"
                    else:
                        value = f"{abs(amplitude.real):.4g}"
                        if amplitude.real > 0:
                            terms += " + "
                        else:
                            terms += " - "
                elif np.isclose(amplitude.real, 0, atol=_REPR_ATOL):
                    if isstart:
                        value = f"{amplitude.imag:.4g}j"
                    else:
                        value = f"{abs(amplitude.imag):.4g}j"
                        if amplitude.imag > 0:
                            terms += " + "
                        else:
                            terms += " - "
                else:
                    value = f"({amplitude:.4g})"
                    if not isstart:
                        terms += " + "

                terms += value + f"|{i:0{self._num_qubits}b}>"
                isstart = False

        return "State(" + terms + ")"
