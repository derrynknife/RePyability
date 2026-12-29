"""Arrays of numbers with twice the digits: 32, where a float has 16.

A sum whose terms all but cancel has as many digits fewer than its terms as
it is smaller than they are. Where that leaves too few of 16, the same sum is
worked out with these: each number is a float and the rounding that it left
out, which is a float too (T. J. Dekker, *A floating-point technique for
extending the available precision*, Numerische Mathematik 18, 1971, 224-242).
``Twice`` is an array of real ones and ``Complex`` of complex ones, with the
operators that numpy's arrays have, so that one text of a formula does for
both.

A product of matrices takes its factors apart into slices of so few bits that
numpy's own product of any two is exact (K. Ozaki, T. Ogita, S. Oishi and S.
M. Rump, *Error-free transformations of matrix multiplication by using fast
routines of matrix multiplication and its applications*, Numerical Algorithms
59, 2012, 95-118).
"""

import functools
import math
from typing import Tuple

import numpy as np

#: How many slices a factor is taken into: of 20 bits or so each.
_SLICES = 4


def _sum(a, b):
    """``a + b``, and what rounding left out."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _halves(a):
    c = 134217729.0 * a  # 2 ** 27 + 1
    high = c - (c - a)
    return high, a - high


def _product(a, b):
    """``a * b``, and what rounding left out."""
    p = a * b
    a1, a2 = _halves(a)
    b1, b2 = _halves(b)
    return p, ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


class Twice:
    """Real numbers: each ``high + low``, the second what is left out of the
    first."""

    __array_ufunc__ = None
    __slots__ = ("high", "low")

    def __init__(self, high, low=None):
        self.high = np.asarray(high, dtype=float)
        self.low = np.zeros_like(self.high) if low is None else low

    @staticmethod
    def _made(high, low) -> "Twice":
        s = high + low
        return Twice(s, low - (s - high))

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.high.shape

    def __getitem__(self, at) -> "Twice":
        return Twice(self.high[at], self.low[at])

    def __setitem__(self, at, value: "Twice") -> None:
        self.high[at], self.low[at] = value.high, value.low

    def ravel(self) -> "Twice":
        return Twice(self.high.ravel(), self.low.ravel())

    def __neg__(self) -> "Twice":
        return Twice(-self.high, -self.low)

    def __add__(self, other) -> "Twice":
        if not isinstance(other, Twice):
            s, left = _sum(self.high, other)
            return self._made(s, left + self.low)
        s, left = _sum(self.high, other.high)
        return self._made(s, left + (self.low + other.low))

    __radd__ = __add__

    def __sub__(self, other) -> "Twice":
        return self + (-other)

    def __rsub__(self, other) -> "Twice":
        return (-self) + other

    def __mul__(self, other) -> "Twice":
        if not isinstance(other, Twice):
            p, left = _product(self.high, other)
            return self._made(p, left + self.low * other)
        p, left = _product(self.high, other.high)
        return self._made(
            p, left + (self.high * other.low + self.low * other.high)
        )

    __rmul__ = __mul__

    def __truediv__(self, other) -> "Twice":
        by = other if isinstance(other, Twice) else Twice(other)
        first = self.high / by.high
        rest = self - by * first
        second = rest.high / by.high
        rest = rest - by * second
        return self._made(first, second) + rest.high / by.high

    def __matmul__(self, other):
        if isinstance(other, Complex):
            return Complex(self @ other.real, self @ other.imag)
        left, right = self._slices(1), other._slices(0)
        out = Twice(np.zeros((self.shape[0], other.shape[1])))
        for both in range(_SLICES):
            for i in range(both + 1):
                out = out + left[i] @ right[both - i]
        return out

    def _slices(self, axis: int) -> list:
        """It as a sum, each term of so few bits, below the largest number
        along ``axis``, that the products of two are exact."""
        many = max(self.shape[axis], 2)
        spare = math.ceil((53 + math.log2(many)) / 2)
        out, rest = [], self
        for _ in range(_SLICES):
            largest = np.abs(rest.high).max(axis=axis, keepdims=True)
            _, power = np.frexp(largest)
            over = np.ldexp(1.0, power + spare)
            part = (rest.high + over) - over
            out.append(part)
            rest = rest + -part
        return out

    def sum(self, axis: int = 0) -> "Twice":
        """The sum along the first axis."""
        x = self
        while len(x.high) > 1:
            half = len(x.high) // 2
            both = x[:half] + x[half : 2 * half]
            if len(x.high) % 2:
                both[:1] = both[:1] + x[-1:]
            x = both
        return x[0]

    def rounded(self) -> np.ndarray:
        """As floats."""
        return self.high + self.low


class Complex:
    """Complex numbers: the ``real`` and ``imag`` parts, each ``Twice``."""

    __array_ufunc__ = None
    __slots__ = ("real", "imag")

    def __init__(self, real: Twice, imag: Twice):
        self.real, self.imag = real, imag

    @staticmethod
    def of(z) -> "Complex":
        """Those that are floats already."""
        z = np.asarray(z, dtype=complex)
        return Complex(Twice(z.real.copy()), Twice(z.imag.copy()))

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.real.shape

    def conj(self) -> "Complex":
        return Complex(self.real, -self.imag)

    def __getitem__(self, at) -> "Complex":
        return Complex(self.real[at], self.imag[at])

    def __setitem__(self, at, value: "Complex") -> None:
        self.real[at], self.imag[at] = value.real, value.imag

    def __add__(self, other) -> "Complex":
        if not isinstance(other, Complex):
            other = np.asarray(other)
        return Complex(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def ravel(self) -> "Complex":
        return Complex(self.real.ravel(), self.imag.ravel())

    def __neg__(self) -> "Complex":
        return Complex(-self.real, -self.imag)

    def __sub__(self, other) -> "Complex":
        return self + (-other)

    def __rsub__(self, other) -> "Complex":
        return (-self) + other

    def __mul__(self, other) -> "Complex":
        if not isinstance(other, Complex):
            other = np.asarray(other)
            if not np.iscomplexobj(other):
                return Complex(self.real * other, self.imag * other)
        a, b = other.real, other.imag
        return Complex(
            self.real * a - self.imag * b, self.real * b + self.imag * a
        )

    __rmul__ = __mul__

    def __truediv__(self, other) -> "Complex":
        if not isinstance(other, Complex):
            other = Complex.of(other)
        size = other.real * other.real + other.imag * other.imag
        up = self * other.conj()
        return Complex(up.real / size, up.imag / size)

    def __rtruediv__(self, other) -> "Complex":
        return Complex.of(other) / self

    def __matmul__(self, other: "Complex") -> "Complex":
        a, b, c, d = self.real, self.imag, other.real, other.imag
        return Complex(a @ c - b @ d, a @ d + b @ c)

    def sum(self, axis: int = 0) -> "Complex":
        """The sum along the first axis."""
        return Complex(self.real.sum(), self.imag.sum())


def rows(parts: list, along: bool = False):
    """The ``parts`` as the rows of one array; or, ``along``, those that are
    rows already."""
    first = parts[0]
    if isinstance(first, Complex):
        return Complex(
            rows([part.real for part in parts], along),
            rows([part.imag for part in parts], along),
        )
    if isinstance(first, Twice):
        return Twice(
            rows([part.high for part in parts], along),
            rows([part.low for part in parts], along),
        )
    return np.concatenate(parts) if along else np.stack(parts)


@functools.lru_cache(maxsize=16)
def roots(many: int) -> Complex:
    """The ``many`` roots of 1, ``exp(2 pi i m / many)`` in order."""
    # Whole numbers of 2 ** -160: the first root by its series, and each from
    # the one before.
    one = 1 << 160
    turn = 2 * _pi(one) // many
    real, imag, term, n = 0, 0, one, 0
    while term:
        if n % 2:
            imag += term if n % 4 == 1 else -term
        else:
            real += term if n % 4 == 0 else -term
        n += 1
        term = term * turn // (n * one)
    x, y, out = one, 0, []
    for _ in range(many):
        out.append([x, y])
        x, y = (x * real - y * imag) // one, (x * imag + y * real) // one
    high = np.array([[value / one for value in z] for z in out])
    low = np.array(
        [
            [(value - int(h * one)) / one for value, h in zip(z, row)]
            for z, row in zip(out, high.tolist())
        ]
    )
    return Complex(Twice(high[:, 0], low[:, 0]), Twice(high[:, 1], low[:, 1]))


def _pi(one: int) -> int:
    """Pi, in units of ``1 / one`` (Machin's formula)."""

    def arctan(by: int) -> int:
        out = term = one // by
        n = 1
        while term:
            term //= -(by**2)
            n += 2
            out += term // n
        return out

    return 4 * (4 * arctan(5) - arctan(239))
