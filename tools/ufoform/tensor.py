"""
# tensor.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
UFO tensor strings, expanded exactly.

A UFO writes Lorentz and color structures as Python expressions over tensor
"objects" with integer arguments,

    'Gamma(3,2,-1)*ProjM(-1,1) - 2*Gamma(3,2,-1)*ProjP(-1,1)'
    'f(-1,1,2)*f(3,4,-1)'

where a positive argument refers to a leg of the vertex and a negative one is
a dummy summed within the structure. This module expands such a string into
a sum of terms, each an exact complex-rational coefficient times a product
of objects. It assigns no meaning to the objects; the Lorentz and color
translators do.

Coefficients are kept exact: a float literal such as ``2.`` or ``0.5`` is
read through its decimal representation into a Fraction, and the only
non-rational coefficient accepted is the imaginary unit ``complex(0,1)``.
Anything else (a square root, a parameter) is refused rather than
approximated, since an approximated coefficient would survive into an exact
result unnoticed.
"""

import ast
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Tuple


class TensorSyntaxError(ValueError):
    """A structure uses something this expansion does not support."""


@dataclass(frozen=True)
class Coefficient:
    """An exact complex rational, re + i*im."""
    re: Fraction = Fraction(0)
    im: Fraction = Fraction(0)

    def __mul__(self, other: "Coefficient") -> "Coefficient":
        return Coefficient(self.re * other.re - self.im * other.im,
                           self.re * other.im + self.im * other.re)

    def __neg__(self) -> "Coefficient":
        return Coefficient(-self.re, -self.im)

    def conjugate(self) -> "Coefficient":
        return Coefficient(self.re, -self.im)

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def to_form(self) -> str:
        """FORM spelling, parenthesised so it can multiply anything."""
        if self.im == 0:
            return f"({self.re})"
        if self.re == 0:
            return f"({self.im}*i_)"
        return f"({self.re}{'+' if self.im > 0 else '-'}{abs(self.im)}*i_)"


ONE = Coefficient(Fraction(1))
I_UNIT = Coefficient(Fraction(0), Fraction(1))


@dataclass(frozen=True)
class Factor:
    """One tensor object, e.g. Gamma(3,2,-1)."""
    name: str
    args: Tuple[int, ...]


@dataclass(frozen=True)
class TensorTerm:
    coeff: Coefficient
    factors: Tuple[Factor, ...]


def _number(node: ast.AST) -> Coefficient:
    """A numeric subexpression as an exact Coefficient."""
    terms = _expand(node)
    if len(terms) != 1 or terms[0].factors:
        raise TensorSyntaxError("expected a number")
    return terms[0].coeff


def _expand(node: ast.AST) -> List[TensorTerm]:
    if isinstance(node, ast.Expression):
        return _expand(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        # repr() of a float literal is its shortest round-trip decimal, so
        # 0.5 -> 1/2 and 2. -> 2 exactly.
        return [TensorTerm(Coefficient(Fraction(repr(node.value))), ())]

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _expand(node.operand)
        if isinstance(node.op, ast.UAdd):
            return inner
        return [TensorTerm(-t.coeff, t.factors) for t in inner]

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = _expand(node.left), _expand(node.right)
            if isinstance(node.op, ast.Sub):
                right = [TensorTerm(-t.coeff, t.factors) for t in right]
            return left + right
        if isinstance(node.op, ast.Mult):
            return [TensorTerm(a.coeff * b.coeff, a.factors + b.factors)
                    for a in _expand(node.left) for b in _expand(node.right)]
        if isinstance(node.op, ast.Div):
            d = _number(node.right)
            if d.is_zero():
                raise TensorSyntaxError("division by zero")
            norm = d.re * d.re + d.im * d.im
            inv = Coefficient(d.re / norm, -d.im / norm)
            return [TensorTerm(t.coeff * inv, t.factors) for t in _expand(node.left)]
        if isinstance(node.op, ast.Pow):
            base, exp = _number(node.left), _number(node.right)
            if exp.im != 0 or exp.re.denominator != 1 or exp.re < 0:
                raise TensorSyntaxError("only non-negative integer powers of numbers")
            out = ONE
            for _ in range(int(exp.re)):
                out = out * base
            return [TensorTerm(out, ())]

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name == "complex":
            if len(node.args) != 2:
                raise TensorSyntaxError("complex() takes two arguments")
            re_, im_ = _number(node.args[0]), _number(node.args[1])
            if re_.im or im_.im:
                raise TensorSyntaxError("complex() arguments must be real")
            return [TensorTerm(Coefficient(re_.re, im_.re), ())]
        args = []
        for a in node.args:
            value = _number(a)
            if value.im or value.re.denominator != 1:
                raise TensorSyntaxError(f"{name}() takes integer indices")
            args.append(int(value.re))
        return [TensorTerm(ONE, (Factor(name, tuple(args)),))]

    raise TensorSyntaxError(
        f"unsupported construct {ast.dump(node)[:80]}"
    )


def parse_tensor(text: str) -> List[TensorTerm]:
    """Expand a UFO tensor string into terms.

    Terms are returned as written, not collected: two terms with the same
    factors stay two terms. Zero-coefficient terms are dropped.

    Raises:
        TensorSyntaxError: naming the string and what was not understood.
    """
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise TensorSyntaxError(f"cannot parse {text!r}: {exc.msg}") from exc
    try:
        terms = _expand(tree)
    except TensorSyntaxError as exc:
        raise TensorSyntaxError(f"in {text!r}: {exc}") from exc
    return [t for t in terms if not t.coeff.is_zero()]
