# Sharp Spectral Phase Transitions, Two-by-Two Monotonicity, and Determinant Log-Convexity for the Heinz Singular-Value Function

Author: **Lluis Eriksson**

Companion verification repository for *Sharp Spectral Phase Transitions, Two-by-Two Monotonicity, and Determinant Log-Convexity for the Heinz Singular-Value Function* (addressing Xingzhi Zhan's Heinz singular-value problem, ICCM 2007, Problem 28).

## Five-Layer Verification Architecture

1. **Exact rational certification (`verify/verify_zero_float.py`)**: Pure Python `fractions.Fraction` arithmetic with self-audited AST `(0, 0, 0)` (zero floating-point literals, zero floating-point/scientific library imports, zero `float`/`complex` calls). Certifies witnesses W1 through W4, W5a, W5b, W3 compound curvature, and W6, and emits `verify/constants.json`.
2. **High-precision cross-check (`verify/hp_check.py`)**: Independent `mpmath` verification at 100-digit working precision (`HP_ALL_PASS`), confirming agreement within $10^{-11}$ against the 12-decimal constants in `verify/constants.json` ($10^{-8}$ for the 9-decimal compound curvature of W3).
3. **Adversarial regression suite (`tests/test_zhan28.py`)**: `pytest -W error` suite with negative controls across real and complex Hermitian matrices and direct-sum lifts $n = 4, 5, 6$.
4. **Lean 4.36.0 formalization (`lean/Zhan28.lean`, `lean/AuditAxioms.lean`)**: `Init`-only (zero Mathlib), built with `-DwarningAsError=true`, zero `sorry`/`admit`/`native_decide`, certifying witnesses W1 through W4 and selected algebraic and root-separation skeletons with standard axioms subset of `{propext, Quot.sound}`.
5. **Paper build and consistency check (`verify/check_paper_consistency.py`, `paper/main.tex`)**: Compiles `paper/main.pdf` with zero warnings, zero overfull/underfull boxes, and digit-for-digit constant parity against `verify/constants.json`.

## Reproducing All Checks

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -W error -v tests/test_zhan28.py
(cd lean && lake build && lake env lean AuditAxioms.lean)
python verify/check_paper_consistency.py
```
