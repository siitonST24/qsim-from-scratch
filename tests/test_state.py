import numpy as np
import pytest

import qsim

SQRT2 = np.sqrt(2)
SQRT3 = np.sqrt(3)


def random_state(rng: np.random.Generator, num_qubits: int) -> qsim.State:
    size = 2**num_qubits
    realpart = rng.uniform(-1, 1, size)
    imagpart = rng.uniform(-1, 1, size)
    return qsim.State.superposition(realpart + 1j * imagpart)


# ---------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------


def test_state_is_exported():
    assert qsim.State is qsim.state.State
    assert "State" in qsim.__all__


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "amplitudes",
    [
        [1, 0],
        [0, 1],
        [0.6, 0.8],
        [1 / SQRT2, 1j / SQRT2],
        [0.5, 0.5, 0.5, 0.5],
    ],
    ids=["zero", "one", "real", "complex", "two_qubits"],
)
def test_init_accepts_normalized_vector(amplitudes):
    state = qsim.State(amplitudes)

    assert np.allclose(state.amplitudes, amplitudes)


@pytest.mark.parametrize("shape", [(1, 2), (2, 1)], ids=["row", "column"])
def test_init_accepts_row_and_column_vectors(shape):
    vec = np.array([0.6, 0.8]).reshape(shape)

    state = qsim.State(vec)

    assert state.amplitudes.shape == (2,)
    assert np.allclose(state.amplitudes, [0.6, 0.8])


@pytest.mark.parametrize(
    "amplitudes",
    [[1, 0], [0.6, 0.8], np.array([1, 0], dtype=np.int64)],
    ids=["int_list", "float_list", "int_array"],
)
def test_init_stores_complex128(amplitudes):
    state = qsim.State(amplitudes)

    assert state.amplitudes.dtype == np.complex128


def test_init_copies_input():
    vec = np.array([0.6, 0.8], dtype=np.complex128)

    state = qsim.State(vec)
    vec[0] = 100

    assert np.allclose(state.amplitudes, [0.6, 0.8])


@pytest.mark.parametrize(
    ("length", "expected_num_qubits"),
    [(2, 1), (4, 2), (8, 3), (16, 4)],
)
def test_init_sets_num_qubits(length, expected_num_qubits):
    amplitudes = np.zeros(length)
    amplitudes[0] = 1

    state = qsim.State(amplitudes)

    assert state.num_qubits == expected_num_qubits


@pytest.mark.parametrize("length", [3, 5, 6, 7, 12])
def test_init_rejects_length_not_power_of_two(length):
    amplitudes = np.zeros(length)
    amplitudes[0] = 1

    with pytest.raises(ValueError, match="must have length"):
        qsim.State(amplitudes)


def test_init_rejects_length_one():
    with pytest.raises(ValueError, match="must have length"):
        qsim.State([1])


@pytest.mark.parametrize(
    "amplitudes",
    [[1, 1], [0, 0], [0.5, 0.5], [1, 0, 0, 1]],
    ids=["too_long", "zero", "too_short", "two_qubits"],
)
def test_init_rejects_unnormalized(amplitudes):
    with pytest.raises(ValueError, match="normalized"):
        qsim.State(amplitudes)


def test_init_rejects_unnormalized_with_norm_in_message():
    with pytest.raises(ValueError, match=r"got norm 1\.41421$"):
        qsim.State([1, 1])


def test_init_tolerates_small_numerical_error():
    state = qsim.State([1 / SQRT2 + 1e-12, 1 / SQRT2])

    assert state.num_qubits == 1


def test_init_rejects_invalid_input():
    with pytest.raises(ValueError):
        qsim.State([])
    with pytest.raises(ValueError):
        qsim.State([[1, 0], [0, 1]])
    with pytest.raises(TypeError):
        qsim.State(["a", "b"])


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


def test_amplitudes_returns_copy():
    state = qsim.State([0.6, 0.8])

    amplitudes = state.amplitudes
    amplitudes[0] = 100

    assert np.allclose(state.amplitudes, [0.6, 0.8])


def test_amplitudes_cannot_be_assigned():
    state = qsim.State([1, 0])

    with pytest.raises(AttributeError):
        state.amplitudes = [0, 1]


def test_num_qubits_cannot_be_assigned():
    state = qsim.State([1, 0])

    with pytest.raises(AttributeError):
        state.num_qubits = 2


def test_num_qubits_is_int():
    state = qsim.State([1, 0, 0, 0])

    assert type(state.num_qubits) is int


# ---------------------------------------------------------------------------
# from_basis
# ---------------------------------------------------------------------------


def test_from_basis_single_qubit():
    assert np.allclose(qsim.State.from_basis("0").amplitudes, [1, 0])
    assert np.allclose(qsim.State.from_basis("1").amplitudes, [0, 1])


def test_from_basis_uses_q0_as_msb():
    state_10 = qsim.State.from_basis("10")
    state_001 = qsim.State.from_basis("001")

    assert np.allclose(state_10.amplitudes, [0, 0, 1, 0])
    assert np.allclose(state_001.amplitudes, [0, 1, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    ("bits", "expected_num_qubits"),
    [("0", 1), ("00", 2), ("001", 3), ("0000", 4)],
)
def test_from_basis_keeps_leading_zeros(bits, expected_num_qubits):
    state = qsim.State.from_basis(bits)

    assert state.num_qubits == expected_num_qubits


@pytest.mark.parametrize(
    ("bits", "index", "num_qubits"),
    [
        ("0", 0, 1),
        ("1", 1, 1),
        ("10", 2, 2),
        ("010", 2, 3),
        ("000", 0, 3),
        ("111", 7, 3),
        ("1011", 11, 4),
    ],
)
def test_from_basis_int_matches_bit_string(bits, index, num_qubits):
    from_str = qsim.State.from_basis(bits)
    from_int = qsim.State.from_basis(index, num_qubits=num_qubits)

    assert from_int.num_qubits == from_str.num_qubits
    assert np.allclose(from_int.amplitudes, from_str.amplitudes)


def test_from_basis_accepts_numpy_integer():
    expected = qsim.State.from_basis("10")

    state = qsim.State.from_basis(np.int64(2), num_qubits=np.int64(2))

    assert state.num_qubits == 2
    assert np.allclose(state.amplitudes, expected.amplitudes)


def test_from_basis_accepts_matching_num_qubits():
    state = qsim.State.from_basis("10", num_qubits=2)

    assert np.allclose(state.amplitudes, [0, 0, 1, 0])


@pytest.mark.parametrize(
    ("bits", "num_qubits", "message"),
    [
        ("", None, "must not be empty"),
        ("012", None, "only '0' and '1'"),
        ("0b10", None, "only '0' and '1'"),
        ("1_0", None, "only '0' and '1'"),
        ("+10", None, "only '0' and '1'"),
        (" 10", None, "only '0' and '1'"),
        ("10\n", None, "only '0' and '1'"),
        ("\uff11\uff10", None, "only '0' and '1'"),
        ("10", 3, "must equal len"),
        ("10", 1, "must equal len"),
        (4, 2, "must be less than"),
        (5, 2, "must be less than"),
        (-1, 2, "must be non-negative"),
        (2, None, "is required"),
        (1, 0, "must be positive"),
        (1, -1, "must be positive"),
        ("1", 0, "must be positive"),
    ],
    ids=[
        "empty",
        "digit_2",
        "prefix_0b",
        "underscore",
        "plus_sign",
        "leading_space",
        "trailing_newline",
        "fullwidth_digits",
        "length_mismatch_longer",
        "length_mismatch_shorter",
        "index_at_upper_bound",
        "index_above_upper_bound",
        "negative_index",
        "missing_num_qubits",
        "zero_num_qubits",
        "negative_num_qubits",
        "str_with_zero_num_qubits",
    ],
)
def test_from_basis_rejects_invalid_value(bits, num_qubits, message):
    with pytest.raises(ValueError, match=message):
        qsim.State.from_basis(bits, num_qubits=num_qubits)


@pytest.mark.parametrize(
    ("bits", "num_qubits"),
    [
        (True, None),
        (False, 1),
        (1.0, 1),
        ([1, 0], None),
        (None, None),
        (1, True),
        (1, 2.0),
        (1, "2"),
        ("1", 1.0),
    ],
    ids=[
        "bits_true",
        "bits_false",
        "bits_float",
        "bits_list",
        "bits_none",
        "num_qubits_bool",
        "num_qubits_float",
        "num_qubits_str",
        "str_with_float_num_qubits",
    ],
)
def test_from_basis_rejects_invalid_type(bits, num_qubits):
    with pytest.raises(TypeError):
        qsim.State.from_basis(bits, num_qubits=num_qubits)


# ---------------------------------------------------------------------------
# from_label
# ---------------------------------------------------------------------------

LABELS = ["0", "1", "+", "-", "+i", "-i"]
BASES = [("0", "1"), ("+", "-"), ("+i", "-i")]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("0", [1, 0]),
        ("1", [0, 1]),
        ("+", [1 / SQRT2, 1 / SQRT2]),
        ("-", [1 / SQRT2, -1 / SQRT2]),
        ("+i", [1 / SQRT2, 1j / SQRT2]),
        ("-i", [1 / SQRT2, -1j / SQRT2]),
    ],
)
def test_from_label_states(label, expected):
    state = qsim.State.from_label(label)

    assert state.num_qubits == 1
    assert np.allclose(state.amplitudes, expected)


@pytest.mark.parametrize("label", ["0", "1"])
def test_from_label_matches_from_basis(label):
    from_label = qsim.State.from_label(label)
    from_basis = qsim.State.from_basis(label)

    assert np.allclose(from_label.amplitudes, from_basis.amplitudes)


@pytest.mark.parametrize("basis", BASES, ids=["z", "x", "y"])
def test_from_label_bases_are_orthonormal(basis):
    a = qsim.State.from_label(basis[0])
    b = qsim.State.from_label(basis[1])

    assert np.isclose(a.inner(a), 1)
    assert np.isclose(b.inner(b), 1)
    assert np.isclose(a.inner(b), 0)


def test_from_label_bases_are_mutually_unbiased():
    for i, basis_a in enumerate(BASES):
        for basis_b in BASES[i + 1:]:
            for label_a in basis_a:
                for label_b in basis_b:
                    a = qsim.State.from_label(label_a)
                    b = qsim.State.from_label(label_b)
                    assert np.isclose(abs(a.inner(b)) ** 2, 0.5)


@pytest.mark.parametrize(
    "label",
    ["x", "++", "", " +", "+ ", "+I", "i", "00", "+-", "-1"],
)
def test_from_label_rejects_unknown_label(label):
    with pytest.raises(ValueError, match="must be one of"):
        qsim.State.from_label(label)


@pytest.mark.parametrize(
    "label",
    [None, 0, True, ["+"], b"+"],
    ids=["none", "int", "bool", "list", "bytes"],
)
def test_from_label_rejects_non_str(label):
    with pytest.raises(TypeError, match="must be str"):
        qsim.State.from_label(label)


# ---------------------------------------------------------------------------
# superposition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("amplitudes", "expected"),
    [
        ([1, 1], [1 / SQRT2, 1 / SQRT2]),
        ([1, -1], [1 / SQRT2, -1 / SQRT2]),
        ([1, 1j], [1 / SQRT2, 1j / SQRT2]),
        ([3, 4j], [0.6, 0.8j]),
        ([1, 0, 0, 1], [1 / SQRT2, 0, 0, 1 / SQRT2]),
    ],
    ids=["plus", "minus", "plus_i", "complex", "bell"],
)
def test_superposition_normalizes(amplitudes, expected):
    state = qsim.State.superposition(amplitudes)

    assert np.allclose(state.amplitudes, expected)


def test_superposition_keeps_normalized_input():
    state = qsim.State.superposition([0.6, 0.8])

    assert np.allclose(state.amplitudes, [0.6, 0.8])


def test_superposition_matches_from_basis():
    state = qsim.State.superposition([2, 0])
    expected = qsim.State.from_basis("0")

    assert np.allclose(state.amplitudes, expected.amplitudes)


def test_superposition_accepts_column_vector():
    state = qsim.State.superposition([[3], [4]])

    assert state.amplitudes.shape == (2,)
    assert np.allclose(state.amplitudes, [0.6, 0.8])


def test_superposition_does_not_modify_input():
    vec = np.array([3.0, 4.0])

    qsim.State.superposition(vec)

    assert np.allclose(vec, [3.0, 4.0])


@pytest.mark.parametrize(
    "amplitudes",
    [[0, 0], [0, 0, 0, 0], [0j, 0j]],
    ids=["one_qubit", "two_qubits", "complex"],
)
def test_superposition_rejects_all_zero(amplitudes):
    with pytest.raises(ValueError, match="all zero"):
        qsim.State.superposition(amplitudes)


def test_superposition_rejects_invalid_length():
    with pytest.raises(ValueError, match="must have length"):
        qsim.State.superposition([1, 1, 1])


# ---------------------------------------------------------------------------
# inner
# ---------------------------------------------------------------------------


def test_inner_orthogonal_basis_states():
    zero = qsim.State.from_basis("0")
    one = qsim.State.from_basis("1")

    assert np.isclose(zero.inner(one), 0)
    assert np.isclose(one.inner(zero), 0)

    for i in range(4):
        for j in range(4):
            a = qsim.State.from_basis(i, num_qubits=2)
            b = qsim.State.from_basis(j, num_qubits=2)
            assert np.isclose(a.inner(b), 1 if i == j else 0)


@pytest.mark.parametrize("num_qubits", [1, 2, 3])
def test_inner_with_itself_is_one(num_qubits):
    rng = np.random.default_rng(seed=42)
    state = random_state(rng, num_qubits)

    assert np.isclose(state.inner(state), 1)


def test_inner_plus_minus_orthogonal():
    plus = qsim.State.superposition([1, 1])
    minus = qsim.State.superposition([1, -1])

    assert np.isclose(plus.inner(minus), 0)


def test_inner_known_value():
    zero = qsim.State.from_basis("0")
    plus = qsim.State.superposition([1, 1])

    assert np.isclose(zero.inner(plus), 1 / SQRT2)


def test_inner_conjugates_self():
    plus_i = qsim.State.superposition([1, 1j])
    one = qsim.State.from_basis("1")

    assert np.isclose(plus_i.inner(one), -1j / SQRT2)
    assert np.isclose(one.inner(plus_i), 1j / SQRT2)


@pytest.mark.parametrize("num_qubits", [1, 2, 3])
def test_inner_is_conjugate_symmetric(num_qubits):
    rng = np.random.default_rng(seed=42)
    a = random_state(rng, num_qubits)
    b = random_state(rng, num_qubits)

    assert np.isclose(a.inner(b), np.conj(b.inner(a)))


def test_inner_returns_complex():
    zero = qsim.State.from_basis("0")

    assert type(zero.inner(zero)) is complex


def test_inner_rejects_different_num_qubits():
    one_qubit = qsim.State.from_basis("0")
    two_qubits = qsim.State.from_basis("00")

    with pytest.raises(ValueError, match="same number of qubits"):
        one_qubit.inner(two_qubits)


@pytest.mark.parametrize(
    "other",
    [[1, 0], np.array([1, 0]), None],
    ids=["list", "array", "none"],
)
def test_inner_rejects_non_state(other):
    zero = qsim.State.from_basis("0")

    with pytest.raises(TypeError, match="must be a State"):
        zero.inner(other)


# ---------------------------------------------------------------------------
# equiv
# ---------------------------------------------------------------------------


def test_equiv_with_itself():
    rng = np.random.default_rng(seed=42)
    state = random_state(rng, 2)

    assert state.equiv(state)


@pytest.mark.parametrize(
    "alpha",
    [0, 0.3, np.pi / 2, np.pi, -1.0, 2 * np.pi - 0.1],
)
def test_equiv_ignores_global_phase(alpha):
    rng = np.random.default_rng(seed=42)
    state = random_state(rng, 2)
    shifted = qsim.State(np.exp(1j * alpha) * state.amplitudes)

    assert state.equiv(shifted)
    assert shifted.equiv(state)


def test_equiv_minus_sign_is_global_phase():
    one = qsim.State.from_basis("1")
    minus_one = qsim.State([0, -1])

    assert one.equiv(minus_one)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([1, 1], [1, -1]),
        ([1, 1], [1, 1j]),
        ([1, 1j], [1, -1j]),
        ([1, 0, 0, 1], [1, 0, 0, -1]),
        ([1, 1, 1, 1], [1, 1, 1, -1]),
    ],
    ids=["plus_minus", "plus_plus_i", "plus_i_minus_i", "bell", "two_qubits"],
)
def test_equiv_distinguishes_relative_phase(a, b):
    state_a = qsim.State.superposition(a)
    state_b = qsim.State.superposition(b)

    assert not state_a.equiv(state_b)
    assert not state_b.equiv(state_a)


def test_equiv_distinguishes_orthogonal_states():
    zero = qsim.State.from_basis("0")
    one = qsim.State.from_basis("1")

    assert not zero.equiv(one)


def test_equiv_distinguishes_non_orthogonal_states():
    zero = qsim.State.from_label("0")
    plus = qsim.State.from_label("+")

    assert not zero.equiv(plus)


@pytest.mark.parametrize("num_qubits", [1, 2, 3])
def test_equiv_is_symmetric(num_qubits):
    rng = np.random.default_rng(seed=42)
    a = random_state(rng, num_qubits)
    b = random_state(rng, num_qubits)
    shifted = qsim.State(np.exp(0.7j) * a.amplitudes)

    assert a.equiv(b) == b.equiv(a)
    assert a.equiv(shifted) == shifted.equiv(a)


def test_equiv_returns_bool():
    zero = qsim.State.from_basis("0")
    one = qsim.State.from_basis("1")
    plus = qsim.State.from_label("+")

    assert type(zero.equiv(zero)) is bool
    assert type(zero.equiv(one)) is bool
    assert type(zero.equiv(plus)) is bool


def test_equiv_uses_tolerances():
    plus = qsim.State.from_label("+")
    perturbed = qsim.State.superposition(plus.amplitudes + np.array([0, 1e-6]))

    assert plus.equiv(perturbed)
    assert not plus.equiv(perturbed, rtol=0, atol=1e-8)
    assert plus.equiv(perturbed, rtol=0, atol=1e-5)


def test_equiv_rejects_different_num_qubits():
    one_qubit = qsim.State.from_basis("0")
    two_qubits = qsim.State.from_basis("00")

    with pytest.raises(ValueError, match="same number of qubits"):
        one_qubit.equiv(two_qubits)


@pytest.mark.parametrize(
    "other",
    [[1, 0], np.array([1, 0]), None],
    ids=["list", "array", "none"],
)
def test_equiv_rejects_non_state(other):
    zero = qsim.State.from_basis("0")

    with pytest.raises(TypeError, match="must be a State"):
        zero.equiv(other)


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("amplitudes", "expected"),
    [
        ([1, 0], "State(1|0>)"),
        ([0, 0, 1, 0], "State(1|10>)"),
        ([1 / SQRT2, 1 / SQRT2], "State(0.7071|0> + 0.7071|1>)"),
        ([1 / SQRT2, -1 / SQRT2], "State(0.7071|0> - 0.7071|1>)"),
        ([1 / SQRT2, 1j / SQRT2], "State(0.7071|0> + 0.7071j|1>)"),
        ([1 / SQRT2, -1j / SQRT2], "State(0.7071|0> - 0.7071j|1>)"),
        ([0, -1], "State(-1|1>)"),
        ([1j, 0], "State(1j|0>)"),
        ([0, -1j], "State(-1j|1>)"),
        ([-1 / SQRT2, 1j / SQRT2], "State(-0.7071|0> + 0.7071j|1>)"),
        ([np.exp(1j * np.pi / 4), 0], "State((0.7071+0.7071j)|0>)"),
        (
            [1 / SQRT3, (1 + 1j) / SQRT3],
            "State(0.5774|0> + (0.5774+0.5774j)|1>)",
        ),
        (
            [1 / SQRT3, (-1 + 1j) / SQRT3],
            "State(0.5774|0> + (-0.5774+0.5774j)|1>)",
        ),
        (
            [1 / SQRT2, 0, 0, 1 / SQRT2],
            "State(0.7071|00> + 0.7071|11>)",
        ),
        (
            [0, 1 / SQRT2, -1 / SQRT2, 0],
            "State(0.7071|01> - 0.7071|10>)",
        ),
        (
            [1 / SQRT2, 1e-17 - 1j / SQRT2],
            "State(0.7071|0> - 0.7071j|1>)",
        ),
    ],
    ids=[
        "zero",
        "basis_10",
        "plus",
        "minus",
        "plus_i",
        "minus_i",
        "negative_first_term",
        "imaginary_first_term",
        "negative_imaginary_first_term",
        "negative_real_then_imaginary",
        "complex_coefficient",
        "complex_second_term",
        "complex_with_negative_real_part",
        "bell_phi_plus",
        "bell_psi_minus",
        "imaginary_with_numerical_error",
    ],
)
def test_repr_formats_terms(amplitudes, expected):
    state = qsim.State(amplitudes)

    assert repr(state) == expected


def test_repr_shows_small_amplitude():
    state = qsim.State.superposition([1, 1e-9])

    assert repr(state) == "State(1|0> + 1e-09|1>)"


def test_repr_omits_tiny_amplitude():
    state = qsim.State.superposition([1, 1e-11])

    assert repr(state) == "State(1|0>)"


def test_repr_shows_all_terms_up_to_limit():
    state = qsim.State.superposition(np.ones(8))

    text = repr(state)

    assert "..." not in text
    assert text.count("|") == 8
    assert text.startswith("State(0.3536|000> + 0.3536|001>")
    assert text.endswith(" + 0.3536|111>)")


def test_repr_truncates_after_limit():
    state = qsim.State.superposition(np.ones(16))

    text = repr(state)

    assert text.count("|") == 8
    assert text.endswith(" + 0.25|0111> + ...)")


def test_str_matches_repr():
    state = qsim.State.superposition([1, -1j])

    assert str(state) == repr(state)
