"""
Pure math for vortex-math unit-circle mapping.

Vortex math (popularized by Marko Rodin / Tesla-inspired numerology) focuses on:
  - Digital roots (repeated digit sum → single digit 1–9)
  - The doubling circuit: 1 → 2 → 4 → 8 → 7 → 5 → 1  (never hits 3, 6, 9)
  - The 3-6-9 "axis" / control numbers (Trinity)

This module maps positions on the unit circle obtained by stepping
arc length ``step_radians`` (default ``9/π``) to those concepts.
Because ``9/π`` is an irrational multiple of ``2π`` (in the usual sense of
dense rotations on the circle), long orbits fill the circumference densely.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Literal, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Classic vortex doubling circuit (digital roots of powers of 2).
VORTEX_CYCLE: tuple[int, ...] = (1, 2, 4, 8, 7, 5)

# 3-6-9 "control" / Trinity digits — outside the doubling circuit.
TRINITY_DIGITS: frozenset[int] = frozenset({3, 6, 9})

# Explicit axis cycle: digital roots of 3, 6, 9, 12, … (not the ×3 residue orbit).
TRINITY_CYCLE: tuple[int, ...] = (3, 6, 9)

# Default arc step: 9/π radians per hop on the unit circle.
# (9 related to digital-root base; π ties the circle's geometry.)
DEFAULT_STEP_RADIANS: float = 9.0 / np.pi

# Labeling modulus (independent of geometric step size by default).
# Step stays 9/π unless step_mode couples geometry to m (m/π).
DEFAULT_LABEL_MODULUS: int = 9

# High-signal moduli for sweeps (digit sum, R_3 factor, prime mover, CRT product).
CORE_MODULI: tuple[int, ...] = (9, 37, 111, 333)
SUGGESTED_MODULI: tuple[int, ...] = CORE_MODULI  # alias for backward compatibility

# Extra candidates: 142857 (7), small primes, 3^3, repunit-related 41.
EXTENDED_MODULI: tuple[int, ...] = (7, 13, 27, 41)

# 37-family: repunit prime, prime-mover composite, CRT product with 9.
FAMILY_37: tuple[int, ...] = (37, 111, 333)

# 111 / prime-mover motif: factors, powers of 3, and composites around 111.
FAMILY_111: tuple[int, ...] = (3, 9, 27, 37, 111, 333)

# Primes for the Pisano comparison. Both Wall classes (5 a square mod p, or not).
# 37: π(p) longer than the ×2 orbit. 29: ×2 orbit longer than π(p).
# 2 and 5 stay out of the default rank set (odd period; discriminant prime).
PISANO_PRIMES: tuple[int, ...] = (3, 7, 11, 13, 19, 29, 31, 37, 41)

# Classic vortex modulus, then the Pisano primes except 3.
# ×4 mod 3 is a fixed point, which the progression score treats as perfectly ordered.
SHORT_CYCLE_MODULI: tuple[int, ...] = (9, 7, 11, 13, 19, 29, 31, 37, 41)

# Full circle
TWO_PI: float = 2.0 * np.pi

StepMode = Literal["nine_over_pi", "m_over_pi"]

MappingMethod = Literal[
    "step_index",
    "angle_bin",
    "sin_dr",
    "cos_dr",
    "doubling_cycle",
    "mod",
    "paired",
    "pisano",
    "digital_root",
    "times3",
    "times4",
    "trinity",
]


# ---------------------------------------------------------------------------
# Digital root & sequences
# ---------------------------------------------------------------------------


def digital_root(n: int) -> int:
    """Return the single-digit digital root of ``n`` (result in 1–9, or 0 for 0).

    Digital root is the iterative sum of decimal digits until a single digit
    remains. Equivalently for positive integers: ``n % 9``, with multiples of
    9 mapping to 9 (not 0), except ``n == 0`` which maps to 0.

    Parameters
    ----------
    n :
        Integer (negative values use ``abs(n)`` for the digit process).

    Returns
    -------
    int
        Digital root in ``{0, 1, …, 9}``.

    Examples
    --------
    >>> digital_root(1)
    1
    >>> digital_root(18)
    9
    >>> digital_root(247)
    4
    """
    if not isinstance(n, (int, np.integer)):
        raise TypeError(f"digital_root expects int, got {type(n).__name__}")
    n = int(abs(n))
    if n == 0:
        return 0
    r = n % 9
    return 9 if r == 0 else r


def vortex_doubling_sequence(length: int = 100) -> list[int]:
    """Generate the repeating vortex doubling cycle ``1-2-4-8-7-5``.

    This is the sequence of digital roots of successive powers of 2:
    ``dr(2^0)=1, dr(2^1)=2, dr(2^2)=4, …``. Digits 3, 6, 9 never appear
    in pure doubling; they form the complementary "axis" of vortex math.

    Parameters
    ----------
    length :
        Number of terms to return (non-negative).

    Returns
    -------
    list[int]
        Sequence of length ``length`` cycling through :data:`VORTEX_CYCLE`.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return []
    cycle = list(VORTEX_CYCLE)
    return [cycle[i % len(cycle)] for i in range(length)]


def modular_label(k: int, modulus: int = DEFAULT_LABEL_MODULUS) -> int:
    """Plain modular residue of ``k`` — the flexible labeling primitive.

    Returns ``k % modulus`` in ``{0, 1, …, modulus - 1}``. This is the
    natural label when the digit-sum story of mod 9 no longer applies.

    Parameters
    ----------
    k :
        Integer to reduce (step index, scaled value, …).
    modulus :
        Positive modulus ``m``.

    Returns
    -------
    int
        Residue in ``0 .. m-1``.
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    if not isinstance(k, (int, np.integer)):
        raise TypeError(f"modular_label expects int, got {type(k).__name__}")
    return int(k) % int(modulus)


def doubling_orbit(
    start: int = 1,
    modulus: int = DEFAULT_LABEL_MODULUS,
    max_steps: int | None = None,
) -> tuple[list[int], int]:
    """Generalized vortex doubling circuit: ``x → 2x (mod m)``.

    Walks from ``start`` until a residue repeats (cycle detected) or
    ``max_steps`` is hit. Classic vortex is ``modulus=9, start=1`` →
    ``[1, 2, 4, 8, 7, 5]`` with cycle length 6. For ``modulus=37`` and
    start 1, 2 is a primitive root so the orbit has length 36.

    Parameters
    ----------
    start :
        Initial residue.
    modulus :
        Positive modulus ``m``.
    max_steps :
        Optional hard cap (default ``m + 1``, enough to detect any cycle).

    Returns
    -------
    orbit, cycle_length :
        List of distinct residues until first repeat, and ``len(orbit)``
        when a cycle closes (or the truncated length if capped).
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    if max_steps is None:
        max_steps = int(modulus) + 1
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")

    seen: dict[int, int] = {}
    steps: list[int] = []
    x = modular_label(start, modulus)
    for i in range(max_steps):
        if x in seen:
            break
        seen[x] = i
        steps.append(x)
        x = (2 * x) % modulus
    return steps, len(steps)


@lru_cache(maxsize=512)
def multiplicative_orbit(
    base: int,
    start: int = 1,
    modulus: int = DEFAULT_LABEL_MODULUS,
) -> tuple[int, ...]:
    """Walk ``x → base·x (mod m)`` from ``start`` until a residue repeats.

    The path is what the ``times3`` / ``times4`` labelings tile by step index.
    ``base=2`` matches :func:`doubling_orbit` at the default step cap.

    When ``base`` shares a factor with ``m``, the path can be a tail into a
    shorter loop. ``×3 mod 9`` from 1 is ``(1, 3, 0)`` and then stays at 0.
    That is a different object from the explicit ``3-6-9`` axis.

    Parameters
    ----------
    base :
        Multiplier. ``2``, ``3``, and ``4`` are the vortex small-base powers.
    start :
        Initial residue.
    modulus :
        Positive modulus ``m``.
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    m = int(modulus)
    b = int(base)
    x = modular_label(start, m)
    seen: dict[int, int] = {}
    steps: list[int] = []
    for _ in range(m + 1):
        if x in seen:
            break
        seen[x] = len(steps)
        steps.append(x)
        x = (b * x) % m
    return tuple(steps)


def orbit_loop_length(orbit: Sequence[int], base: int, modulus: int) -> int:
    """Length of the repeating loop at the end of a multiplicative path.

    A pure cycle has loop length equal to ``len(orbit)``. A tail into a
    fixed point is shorter: ``(1, 3, 0)`` under ``×3 mod 9`` has loop length 1.
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    if len(orbit) == 0:
        return 0
    nxt = (int(base) * int(orbit[-1])) % int(modulus)
    try:
        idx = list(orbit).index(nxt)
    except ValueError:
        return len(orbit)
    return len(orbit) - idx


def doubling_cycle_structure(modulus: int = DEFAULT_LABEL_MODULUS) -> dict:
    """Full cycle decomposition of multiplication-by-2 on ``Z/mZ``.

    Useful when sweeping moduli: reports every orbit, its length, and
    whether residue 0 is a fixed point (always ``0 → 0``).

    Parameters
    ----------
    modulus :
        Positive modulus ``m``.

    Returns
    -------
    dict
        Keys: ``modulus``, ``cycles`` (list of residue lists, each a
        full cycle), ``cycle_lengths``, ``num_cycles``, ``orbit_from_1``
        (transient+cycle walk from 1), ``length_from_1``.
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")

    visited: set[int] = set()
    cycles: list[list[int]] = []

    for seed in range(modulus):
        if seed in visited:
            continue
        # Follow until we hit a known residue or close a loop.
        path: list[int] = []
        path_index: dict[int, int] = {}
        x = seed
        while x not in visited and x not in path_index:
            path_index[x] = len(path)
            path.append(x)
            x = (2 * x) % modulus

        if x in path_index:
            # New cycle starts at first repeat within this path.
            cyc = path[path_index[x] :]
            cycles.append(cyc)
            visited.update(path)
        else:
            # Merged into a previously visited component (tail into known cycle).
            visited.update(path)

    orbit_1, len_1 = doubling_orbit(1, modulus)
    lengths = [len(c) for c in cycles]
    return {
        "modulus": int(modulus),
        "cycles": cycles,
        "cycle_lengths": lengths,
        "num_cycles": len(cycles),
        "orbit_from_1": orbit_1,
        "length_from_1": len_1,
    }


def _is_prime(n: int) -> bool:
    """Trial division. Enough for the small moduli this framework sweeps."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


@lru_cache(maxsize=256)
def pisano_cycle(modulus: int) -> tuple[int, ...]:
    """One Pisano period of Fibonacci residues modulo ``m``.

    Returns ``(F_0, F_1, …, F_{π(m)−1})`` with ``F_0 = 0``, ``F_1 = 1``,
    and ``F_{n+1} = F_n + F_{n−1} (mod m)``. The cycle closes when the
    state ``(F_n, F_{n+1})`` returns to ``(0, 1)``.

    ``π(1) = 1`` (every residue is 0, so the classical return to ``(0, 1)``
    is vacuous). For ``m > 1`` the period is at most ``m²`` by the pigeonhole
    principle on pairs.

    Parameters
    ----------
    modulus :
        Positive integer ``m``.
    """
    m = int(modulus)
    if m <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    if m == 1:
        return (0,)

    a, b = 0, 1  # (F_0, F_1)
    residues = [0]
    # Number of distinct pairs in (Z/mZ)^2 is m^2.
    for _ in range(m * m + 1):
        a, b = b, (a + b) % m
        if a == 0 and b == 1:
            return tuple(residues)
        residues.append(a)
    raise RuntimeError(f"Pisano cycle did not close for modulus {m}")


def _pisano_entry_point(cycle: tuple[int, ...]) -> int:
    """Rank of appearance: smallest ``k > 0`` with ``F_k ≡ 0``.

    If the only zero in the open cycle is index 0, the return of the state
    is the first zero and the entry point equals the period.
    """
    for k in range(1, len(cycle)):
        if cycle[k] == 0:
            return k
    return len(cycle)


def pisano_structure(modulus: int = DEFAULT_LABEL_MODULUS) -> dict:
    """Pisano period and, for odd primes other than 5, Wall's divisor law.

    Wall (1960), for an odd prime ``p ≠ 5``:

    - ``(5/p) = +1`` (``p ≡ ±1 (mod 5)``) → ``π(p)`` divides ``p − 1``
    - ``(5/p) = −1`` (``p ≡ ±2 (mod 5)``) → ``π(p)`` divides ``2(p + 1)``

    For those primes ``π(p)`` is even and ``π(p) / Z(p) ∈ {1, 2, 4}``,
    where ``Z(p)`` is the entry point. ``p = 2`` (``π = 3``, odd) and
    ``p = 5`` (discriminant prime, ``π = 20``) are computed; ``wall_applies``
    is false for both, and for every composite.

    Returns
    -------
    dict
        ``modulus``, ``period``, ``cycle``, ``even``, ``entry_point``,
        ``period_over_entry``, ``n_distinct``, ``is_prime``, ``legendre_5``,
        ``wall_bound``, ``divides_wall_bound``, ``wall_applies``.
    """
    cycle = pisano_cycle(modulus)
    period = len(cycle)
    entry = _pisano_entry_point(cycle)
    if period % entry == 0:
        ratio: int | float = period // entry
    else:
        ratio = period / entry

    p = int(modulus)
    prime = _is_prime(p)
    wall_applies = prime and p not in (2, 5)
    legendre: int | None = None
    bound: int | None = None
    divides: bool | None = None
    if wall_applies:
        leg_raw = pow(5, (p - 1) // 2, p)
        legendre = 1 if leg_raw == 1 else -1
        bound = (p - 1) if legendre == 1 else 2 * (p + 1)
        divides = bound % period == 0

    return {
        "modulus": p,
        "period": period,
        "cycle": list(cycle),
        "even": period % 2 == 0,
        "entry_point": entry,
        "period_over_entry": ratio,
        "n_distinct": len(set(cycle)),
        "is_prime": prime,
        "legendre_5": legendre,
        "wall_bound": bound,
        "divides_wall_bound": divides,
        "wall_applies": wall_applies,
    }


def trinity_related_sequence(length: int = 100) -> list[int]:
    """Optional companion sequence highlighting 3-6-9 via multiples of 3.

    Digital roots of successive multiples of 3 cycle as ``3-6-9-3-6-9-…``.
    Useful for marking the Trinity axis beside the doubling circuit.

    Parameters
    ----------
    length :
        Number of terms.

    Returns
    -------
    list[int]
        Sequence of digital roots of ``3, 6, 9, 12, …``.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    return [TRINITY_CYCLE[i % len(TRINITY_CYCLE)] for i in range(length)]


def modulus_sweep_report(
    moduli: Sequence[int] | None = None,
) -> list[dict]:
    """Summarize doubling structure for a list of moduli (default suggested set).

    Returns one :func:`doubling_cycle_structure` dict per modulus, sorted
    by the given order (default :data:`SUGGESTED_MODULI`).
    """
    if moduli is None:
        moduli = SUGGESTED_MODULI
    return [doubling_cycle_structure(int(m)) for m in moduli]


def resolve_moduli(
    extended: bool = False,
    moduli: Sequence[int] | None = None,
    family: str | None = None,
) -> tuple[int, ...]:
    """Choose modulus list for sweeps.

    Parameters
    ----------
    extended :
        If True and ``moduli`` is None, include :data:`EXTENDED_MODULI`
        (7, 13, 27, 41) after the core set.
    moduli :
        Explicit list overrides ``extended`` / ``family``.
    family :
        Named family: ``"37"`` / ``"family_37"`` → :data:`FAMILY_37`;
        ``"111"`` / ``"family_111"`` → :data:`FAMILY_111`.
    """
    if moduli is not None:
        return tuple(int(m) for m in moduli)
    if family is not None:
        key = str(family).strip().lower().replace("-", "_")
        if key in {"37", "family_37", "m37"}:
            return tuple(FAMILY_37)
        if key in {"111", "family_111", "m111", "prime_mover"}:
            return tuple(FAMILY_111)
        raise ValueError(
            f"Unknown family {family!r}. Use '37', '111', or pass explicit moduli."
        )
    if extended:
        # Preserve order; de-dupe if lists ever overlap.
        seen: set[int] = set()
        out: list[int] = []
        for m in (*CORE_MODULI, *EXTENDED_MODULI):
            if m not in seen:
                seen.add(m)
                out.append(m)
        return tuple(out)
    return tuple(CORE_MODULI)


# ---------------------------------------------------------------------------
# Quantitative orbit analysis
# ---------------------------------------------------------------------------


def geometric_return_stats(
    step_radians: float,
    num_steps: int = 500,
) -> dict:
    """How close the pure geometric orbit returns toward the start angle.

    For step ``Δθ``, after ``k`` hops the fractional turn is
    ``{k · Δθ / 2π}``. Distance to a full-turn return is
    ``min(f, 1-f)``. Irrational rotations never hit exactly 0; smaller
    best distance ⇒ stronger near-return / quasi-period.

    Returns
    -------
    dict
        ``best_return_k``, ``best_return_dist`` (in [0, 0.5] of a turn),
        ``best_return_angle_err`` (radians), ``mean_return_dist``,
        ``rotation_number`` (= Δθ / 2π).
    """
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    k = np.arange(1, num_steps + 1, dtype=float)
    fracs = np.mod(k * float(step_radians) / TWO_PI, 1.0)
    dist = np.minimum(fracs, 1.0 - fracs)
    best_i = int(np.argmin(dist))
    best_dist = float(dist[best_i])
    return {
        "best_return_k": best_i + 1,
        "best_return_dist": best_dist,
        "best_return_angle_err": best_dist * TWO_PI,
        "mean_return_dist": float(np.mean(dist)),
        "rotation_number": float(step_radians) / TWO_PI,
        "num_steps": int(num_steps),
    }


def angular_sector_stats(
    angles: np.ndarray,
    n_bins: int = 36,
) -> dict:
    """Uniformity of an angle sample on the circle.

    Metrics
    -------
    chi2_uniform :
        χ² vs equal bin counts (lower ⇒ flatter fill).
    entropy_ratio :
        Shannon entropy of the histogram / log(n_bins) ∈ [0, 1]
        (1 ⇒ perfectly flat occupancy among used bins scale).
    max_min_ratio :
        max(bin) / max(min(bin), 1) — large ⇒ clumpy.
    resultant_length :
        Rayleigh ``R = |mean e^{iθ}|`` ∈ [0, 1] (0 ⇒ more uniform).
    empty_bins :
        Number of bins with zero visits.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    ang = np.asarray(angles, dtype=float)
    if ang.size == 0:
        raise ValueError("angles must be non-empty")
    hist, _ = np.histogram(ang, bins=n_bins, range=(0.0, TWO_PI))
    n = float(ang.size)
    expected = n / float(n_bins)
    chi2 = float(np.sum((hist.astype(float) - expected) ** 2 / expected))
    p = hist.astype(float) / n
    p_nz = p[p > 0]
    entropy = float(-np.sum(p_nz * np.log(p_nz)))
    max_h = float(np.log(n_bins))
    entropy_ratio = entropy / max_h if max_h > 0 else 0.0
    hmin = int(hist.min())
    hmax = int(hist.max())
    max_min_ratio = float(hmax) / float(max(hmin, 1))
    # Circular mean resultant length
    c = float(np.mean(np.cos(ang)))
    s = float(np.mean(np.sin(ang)))
    resultant = float(np.hypot(c, s))
    return {
        "n_bins": int(n_bins),
        "chi2_uniform": chi2,
        "entropy_ratio": entropy_ratio,
        "max_min_ratio": max_min_ratio,
        "resultant_length": resultant,
        "empty_bins": int(np.sum(hist == 0)),
        "bin_counts": hist.tolist(),
    }


def _contingency_mi_nmi(
    inv: np.ndarray,
    angle_bins: np.ndarray,
    n_lab: int,
    n_angle_bins: int,
) -> tuple[float, float, float, float]:
    """MI, NMI, Cramér's V, chi² from label-index + angle-bin vectors."""
    table = np.zeros((n_lab, n_angle_bins), dtype=float)
    for i, b in zip(inv, angle_bins):
        table[int(i), int(b)] += 1.0

    n = float(inv.size)
    if n <= 0:
        return 0.0, 0.0, 0.0, 0.0

    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    mi = 0.0
    for i in range(n_lab):
        for j in range(n_angle_bins):
            if table[i, j] <= 0:
                continue
            p_ij = table[i, j] / n
            p_i = row[i, 0] / n
            p_j = col[0, j] / n
            if p_i > 0 and p_j > 0:
                mi += p_ij * float(np.log(p_ij / (p_i * p_j)))

    p_row = row.ravel() / n
    p_row = p_row[p_row > 0]
    h_lab = float(-np.sum(p_row * np.log(p_row))) if p_row.size else 0.0
    p_col = col.ravel() / n
    p_col = p_col[p_col > 0]
    h_ang = float(-np.sum(p_col * np.log(p_col))) if p_col.size else 0.0
    denom = max(h_lab, h_ang, 1e-15)
    nmi = float(mi / denom)

    expected = row @ col / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(
            (table - expected) ** 2 / np.where(expected > 0, expected, np.nan)
        )
    k = min(n_lab, n_angle_bins)
    cramer_v = float(np.sqrt(chi2 / (n * max(k - 1, 1)))) if n > 0 else 0.0
    chi2_f = float(chi2) if np.isfinite(chi2) else 0.0
    return float(mi), nmi, cramer_v, chi2_f


def label_angle_alignment(
    labels: np.ndarray,
    angles: np.ndarray,
    n_angle_bins: int = 18,
    n_permutations: int = 40,
    rng: np.random.Generator | None = None,
) -> dict:
    """Association between discrete labels and angular sectors.

    Builds a contingency table (label × angle-bin) and reports:
    - normalized mutual information (NMI) in [0, 1]
    - Cramér's V association in [0, 1]
    - **null-permutation baseline** for fair cross-modulus comparison

    Raw NMI tends to inflate with more distinct labels (e.g. m=333 vs m=9).
    ``nmi_excess = nmi - nmi_null_mean`` subtracts the shuffle baseline so
    larger moduli are not automatically "more resonant."

    Higher excess / lock score ⇒ stronger true label–geometry lock.
    """
    labs = np.asarray(labels)
    ang = np.asarray(angles, dtype=float)
    if labs.size != ang.size or labs.size == 0:
        raise ValueError("labels and angles must be same non-zero length")

    uniq, inv = np.unique(labs, return_inverse=True)
    n_lab = int(uniq.size)
    angle_bins = np.floor(np.mod(ang, TWO_PI) / TWO_PI * n_angle_bins).astype(int)
    angle_bins = np.clip(angle_bins, 0, n_angle_bins - 1)

    mi, nmi, cramer_v, chi2_f = _contingency_mi_nmi(
        inv, angle_bins, n_lab, n_angle_bins
    )

    # Permutation null: shuffle labels, keep angles fixed
    null_nmis: list[float] = []
    null_vs: list[float] = []
    if n_permutations > 0:
        gen = rng if rng is not None else np.random.default_rng(0)
        inv_work = inv.copy()
        for _ in range(int(n_permutations)):
            gen.shuffle(inv_work)
            _mi, nmi_n, v_n, _c = _contingency_mi_nmi(
                inv_work, angle_bins, n_lab, n_angle_bins
            )
            null_nmis.append(nmi_n)
            null_vs.append(v_n)

    nmi_null_mean = float(np.mean(null_nmis)) if null_nmis else 0.0
    nmi_null_std = float(np.std(null_nmis)) if null_nmis else 0.0
    v_null_mean = float(np.mean(null_vs)) if null_vs else 0.0
    nmi_excess = float(nmi - nmi_null_mean)
    v_excess = float(cramer_v - v_null_mean)
    # z-score vs null (how many σ above chance)
    nmi_z = (
        float((nmi - nmi_null_mean) / nmi_null_std) if nmi_null_std > 1e-12 else 0.0
    )
    # Fraction of nulls strictly below observed (empirical one-sided p complement)
    if null_nmis:
        nmi_p_ge = float(np.mean(np.asarray(null_nmis) >= nmi - 1e-15))
    else:
        nmi_p_ge = 1.0

    return {
        "n_labels": n_lab,
        "n_angle_bins": int(n_angle_bins),
        "mutual_information": float(mi),
        "nmi": nmi,
        "cramers_v": cramer_v,
        "chi2_independence": chi2_f,
        "nmi_null_mean": nmi_null_mean,
        "nmi_null_std": nmi_null_std,
        "nmi_excess": nmi_excess,
        "nmi_z": nmi_z,
        "nmi_p_ge_null": nmi_p_ge,
        "v_null_mean": v_null_mean,
        "v_excess": v_excess,
        "n_permutations": int(max(n_permutations, 0)),
    }


def orbit_stats(
    modulus: int = DEFAULT_LABEL_MODULUS,
    step_mode: StepMode | str = "nine_over_pi",
    num_steps: int = 500,
    n_bins: int = 36,
    method: str = "step_index",
    explicit_step: float | None = None,
) -> dict:
    """Quantitative report for one (modulus, step_mode) experiment.

    Combines:
    - algebraic ×2 structure on ``Z/mZ``
    - geometric near-return of the irrational (or rational) rotation
    - angular fill uniformity
    - label–angle alignment (resonance proxy)

    Parameters
    ----------
    modulus :
        Labeling modulus (and m for ``m_over_pi`` step).
    step_mode :
        ``nine_over_pi`` or ``m_over_pi``.
    num_steps :
        Orbit length for geometric / label statistics.
    n_bins :
        Angular histogram bins for uniformity.
    method :
        Label mapping method (same as plots).
    explicit_step :
        Optional override for arc step (radians).
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")

    step = step_radians_for(modulus, step_mode=step_mode, explicit=explicit_step)
    structure = doubling_cycle_structure(modulus)
    angles = circle_angles(num_steps, step)
    labels = labels_for_orbit(
        num_steps, step_radians=step, method=method, modulus=modulus
    )
    geo = geometric_return_stats(step, num_steps=num_steps)
    sector = angular_sector_stats(angles, n_bins=n_bins)
    align = label_angle_alignment(
        labels,
        angles,
        n_angle_bins=max(9, n_bins // 2),
        n_permutations=48,
    )

    # Label visit balance (how evenly residues appear)
    lab_unique, lab_counts = np.unique(labels, return_counts=True)
    lab_p = lab_counts.astype(float) / float(num_steps)
    lab_entropy = float(-np.sum(lab_p * np.log(lab_p))) if lab_p.size else 0.0
    lab_max_ent = float(np.log(max(lab_unique.size, 1)))
    label_entropy_ratio = lab_entropy / lab_max_ent if lab_max_ent > 0 else 0.0

    # Practical symmetry suite (lazy import avoids core↔analysis cycle at load)
    from .analysis import compute_all_metrics

    metrics = compute_all_metrics(
        angles,
        labels,
        modulus=modulus,
        n_sectors=max(12, n_bins // 3),
        step_mode=str(step_mode),
        method=method,
        num_steps=num_steps,
    )

    return {
        "modulus": int(modulus),
        "step_mode": str(step_mode),
        "step_radians": float(step),
        "num_steps": int(num_steps),
        "method": method,
        # Algebraic
        "length_from_1": structure["length_from_1"],
        "num_cycles": structure["num_cycles"],
        "cycle_lengths": structure["cycle_lengths"],
        # Geometry
        "rotation_number": geo["rotation_number"],
        "best_return_k": geo["best_return_k"],
        "best_return_dist": geo["best_return_dist"],
        "best_return_angle_err": geo["best_return_angle_err"],
        "mean_return_dist": geo["mean_return_dist"],
        # Fill
        "chi2_uniform": sector["chi2_uniform"],
        "entropy_ratio": sector["entropy_ratio"],
        "max_min_ratio": sector["max_min_ratio"],
        "resultant_length": sector["resultant_length"],
        "empty_bins": sector["empty_bins"],
        # Resonance / co-structure (raw + null-adjusted)
        "label_angle_nmi": align["nmi"],
        "label_angle_cramers_v": align["cramers_v"],
        "nmi_null_mean": align["nmi_null_mean"],
        "nmi_excess": align["nmi_excess"],
        "nmi_z": align["nmi_z"],
        "nmi_p_ge_null": align["nmi_p_ge_null"],
        "v_excess": align["v_excess"],
        "label_entropy_ratio": label_entropy_ratio,
        "n_distinct_labels": int(lab_unique.size),
        # Practical symmetry metrics (src.analysis)
        "angular_uniformity": metrics["angular_uniformity"],
        "label_progression": metrics["label_progression"],
        "sector_purity": metrics["sector_purity"],
        "sector_label_entropy": metrics["sector_label_entropy"],
        "symmetry_score": metrics["symmetry_score"],
    }


def family_orbit_report(
    family: Sequence[int] | str = "37",
    step_modes: Sequence[str] = ("nine_over_pi", "m_over_pi"),
    num_steps: int = 500,
    n_bins: int = 36,
    method: str = "step_index",
) -> list[dict]:
    """``orbit_stats`` for each modulus × step_mode (default: 37-family)."""
    if isinstance(family, str):
        moduli = resolve_moduli(family=family)
    else:
        moduli = tuple(int(m) for m in family)
    rows: list[dict] = []
    for mode in step_modes:
        for m in moduli:
            rows.append(
                orbit_stats(
                    modulus=m,
                    step_mode=mode,
                    num_steps=num_steps,
                    n_bins=n_bins,
                    method=method,
                )
            )
    return rows


def resonance_scan(
    moduli: Sequence[int] | None = None,
    num_steps: int = 800,
    n_bins: int = 36,
    method: str = "step_index",
) -> list[dict]:
    """Compare label–angle co-structure for 111-related (or given) moduli.

    Prefer ranking by ``nmi_excess`` (observed NMI − permutation-null mean)
    under ``m_over_pi`` — fairer across moduli than raw NMI (which inflates
    with label cardinality).

    Also annotates:
    - ``nmi_delta_vs_fixed`` — raw NMI(m/π) − NMI(9/π)
    - ``nmi_excess_delta_vs_fixed`` — excess(m/π) − excess(9/π)

    Default moduli: :data:`FAMILY_111`.
    """
    if moduli is None:
        moduli = FAMILY_111
    rows = family_orbit_report(
        family=tuple(int(m) for m in moduli),
        step_modes=("nine_over_pi", "m_over_pi"),
        num_steps=num_steps,
        n_bins=n_bins,
        method=method,
    )
    by_key: dict[tuple[int, str], dict] = {
        (r["modulus"], r["step_mode"]): r for r in rows
    }
    for m in moduli:
        m_i = int(m)
        fixed = by_key.get((m_i, "nine_over_pi"))
        coupled = by_key.get((m_i, "m_over_pi"))
        if fixed and coupled:
            coupled["nmi_delta_vs_fixed"] = float(
                coupled["label_angle_nmi"] - fixed["label_angle_nmi"]
            )
            fixed["nmi_delta_vs_fixed"] = 0.0
            coupled["nmi_excess_delta_vs_fixed"] = float(
                coupled.get("nmi_excess", 0.0) - fixed.get("nmi_excess", 0.0)
            )
            fixed["nmi_excess_delta_vs_fixed"] = 0.0
    return rows


# Row method, mapping passed to labels_for_orbit, label modulus (None → the prime).
_PISANO_RANK_LABELS: tuple[tuple[str, str, int | None], ...] = (
    ("pisano", "pisano", None),
    ("doubling_cycle", "doubling_cycle", None),
    ("vortex_cycle", "doubling_cycle", 9),
    ("digital_root", "digital_root", 9),
)


def pisano_resonance_rank(
    primes: Sequence[int] | None = None,
    num_steps: int = 600,
    n_permutations: int = 40,
    n_sectors: int = 12,
) -> list[dict]:
    """Rank Pisano labels against doubling and digital root on shared orbits.

    For each prime, build one geometric orbit per step mode (``9/π`` and
    ``p/π``) and score four labelings of those same angles:

    - ``pisano`` — ``F_k mod p``
    - ``doubling_cycle`` — ``×2`` orbit from 1 on ``Z/pZ``
    - ``vortex_cycle`` — classic ``1-2-4-8-7-5`` (doubling at modulus 9)
    - ``digital_root`` — digital root of the step index (step 0 → 9)

    ``m/π`` uses the prime as the geometric modulus for every labeling,
    including the two modulus-9 rows. Rank within each ``(prime, step_mode)``
    is by ``nmi_excess`` descending, then ``label_progression``.

    Angular uniformity is a property of the angles alone, so it matches
    across the four methods of one orbit.

    Parameters
    ----------
    primes :
        Moduli to score. Default :data:`PISANO_PRIMES`. Composites are
        accepted; Wall fields are then false.
    num_steps :
        Orbit length. Must be at least 2.
    n_permutations :
        Shuffle-null draws inside :func:`analysis.compute_all_metrics`.
    n_sectors :
        Sectors for uniformity and progression's composite score.
    """
    if primes is None:
        primes = PISANO_PRIMES
    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")
    if n_permutations < 0:
        raise ValueError("n_permutations must be non-negative")
    if n_sectors < 2:
        raise ValueError("n_sectors must be >= 2")

    # Lazy import: analysis imports this module at load.
    from .analysis import compute_all_metrics

    rows: list[dict] = []
    for raw in primes:
        p = int(raw)
        if p <= 0:
            raise ValueError(f"modulus must be positive, got {raw}")
        structure = pisano_structure(p)
        doubling_len = int(doubling_cycle_structure(p)["length_from_1"])
        by_mode: dict[str, list[dict]] = {}

        for mode in ("nine_over_pi", "m_over_pi"):
            step = step_radians_for(p, step_mode=mode)
            angles = circle_angles(num_steps, step)
            block: list[dict] = []
            for method, call_method, fixed_mod in _PISANO_RANK_LABELS:
                label_mod = p if fixed_mod is None else int(fixed_mod)
                labels = labels_for_orbit(
                    num_steps,
                    step_radians=step,
                    method=call_method,
                    modulus=label_mod,
                )
                metrics = compute_all_metrics(
                    angles,
                    labels,
                    modulus=p,
                    n_sectors=n_sectors,
                    step_mode=mode,
                    method=method,
                    num_steps=num_steps,
                    n_permutations=n_permutations,
                )
                if method == "pisano":
                    period = int(structure["period"])
                elif method == "doubling_cycle":
                    period = doubling_len
                elif method == "vortex_cycle":
                    period = len(VORTEX_CYCLE)
                else:
                    period = 9

                row: dict = {
                    "modulus": p,
                    "step_mode": mode,
                    "method": method,
                    "label_modulus": label_mod,
                    "period": period,
                    "doubling_length_from_1": doubling_len,
                    "step_radians": float(step),
                    "num_steps": int(num_steps),
                    "angular_uniformity": metrics["angular_uniformity"],
                    "label_progression": metrics["label_progression"],
                    "symmetry_score": metrics["symmetry_score"],
                    "nmi": metrics["nmi"],
                    "label_angle_nmi": metrics["nmi"],
                    "nmi_null_mean": metrics["nmi_null_mean"],
                    "nmi_excess": metrics["nmi_excess"],
                    "nmi_z": metrics["nmi_z"],
                    "entry_point": None,
                    "period_over_entry": None,
                    "wall_bound": None,
                    "divides_wall_bound": None,
                    "legendre_5": None,
                    "wall_applies": False,
                }
                if method == "pisano":
                    row["entry_point"] = structure["entry_point"]
                    row["period_over_entry"] = structure["period_over_entry"]
                    row["wall_bound"] = structure["wall_bound"]
                    row["divides_wall_bound"] = structure["divides_wall_bound"]
                    row["legendre_5"] = structure["legendre_5"]
                    row["wall_applies"] = structure["wall_applies"]
                block.append(row)
            by_mode[mode] = block

        for method, _call, _fixed in _PISANO_RANK_LABELS:
            fixed = next(r for r in by_mode["nine_over_pi"] if r["method"] == method)
            coupled = next(r for r in by_mode["m_over_pi"] if r["method"] == method)
            coupled["nmi_excess_delta_vs_fixed"] = float(
                coupled["nmi_excess"] - fixed["nmi_excess"]
            )
            fixed["nmi_excess_delta_vs_fixed"] = 0.0

        for block in by_mode.values():
            ordered = sorted(
                block,
                key=lambda r: (r["nmi_excess"], r["label_progression"]),
                reverse=True,
            )
            for rank, r in enumerate(ordered, 1):
                r["rank_exNMI"] = rank
            rows.extend(block)
    return rows


# Row method, mapping passed to labels_for_orbit, label modulus (None → the orbit modulus).
_SHORT_CYCLE_LABELS: tuple[tuple[str, str, int | None], ...] = (
    ("vortex_cycle", "doubling_cycle", 9),
    ("times3", "times3", None),
    ("times4", "times4", None),
    ("trinity", "trinity", 9),
)


def short_cycle_resonance_rank(
    moduli: Sequence[int] | None = None,
    num_steps: int = 600,
    n_permutations: int = 40,
    n_sectors: int = 12,
) -> list[dict]:
    """Rank ×3, ×4, and the 3-6-9 axis against the 1-2-4-8-7-5 circuit.

    For each modulus, build one geometric orbit per step mode (``9/π`` and
    ``m/π``) and score four labelings of those same angles:

    - ``vortex_cycle`` — classic ``1-2-4-8-7-5`` (×2 at modulus 9)
    - ``times3`` — ``x → 3x (mod m)`` from 1
    - ``times4`` — ``x → 4x (mod m)`` from 1
    - ``trinity`` — explicit ``3-6-9`` axis, independent of ``m``

    ``m/π`` uses the modulus as the geometric step for every labeling,
    including the two modulus-9 rows. At ``m = 9`` the two step modes
    coincide. Rank within each orbit is by ``nmi_excess``, and separately
    by ``label_progression``.

    Angular uniformity matches across the four methods of one orbit.
    """
    if moduli is None:
        moduli = SHORT_CYCLE_MODULI
    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")
    if n_permutations < 0:
        raise ValueError("n_permutations must be non-negative")
    if n_sectors < 2:
        raise ValueError("n_sectors must be >= 2")

    from .analysis import compute_all_metrics

    rows: list[dict] = []
    for raw in moduli:
        m = int(raw)
        if m <= 0:
            raise ValueError(f"modulus must be positive, got {raw}")
        orbit3 = multiplicative_orbit(3, 1, m)
        orbit4 = multiplicative_orbit(4, 1, m)
        by_mode: dict[str, list[dict]] = {}

        for mode in ("nine_over_pi", "m_over_pi"):
            step = step_radians_for(m, step_mode=mode)
            angles = circle_angles(num_steps, step)
            block: list[dict] = []
            for method, call_method, fixed_mod in _SHORT_CYCLE_LABELS:
                label_mod = m if fixed_mod is None else int(fixed_mod)
                labels = labels_for_orbit(
                    num_steps,
                    step_radians=step,
                    method=call_method,
                    modulus=label_mod,
                )
                metrics = compute_all_metrics(
                    angles,
                    labels,
                    modulus=m,
                    n_sectors=n_sectors,
                    step_mode=mode,
                    method=method,
                    num_steps=num_steps,
                    n_permutations=n_permutations,
                )
                if method == "times3":
                    period = len(orbit3)
                    loop = orbit_loop_length(orbit3, 3, m)
                elif method == "times4":
                    period = len(orbit4)
                    loop = orbit_loop_length(orbit4, 4, m)
                elif method == "trinity":
                    period = len(TRINITY_CYCLE)
                    loop = period
                else:
                    period = len(VORTEX_CYCLE)
                    loop = period

                block.append(
                    {
                        "modulus": m,
                        "step_mode": mode,
                        "method": method,
                        "label_modulus": label_mod,
                        "period": period,
                        "loop_length": loop,
                        "step_radians": float(step),
                        "num_steps": int(num_steps),
                        "angular_uniformity": metrics["angular_uniformity"],
                        "label_progression": metrics["label_progression"],
                        "symmetry_score": metrics["symmetry_score"],
                        "nmi": metrics["nmi"],
                        "label_angle_nmi": metrics["nmi"],
                        "nmi_null_mean": metrics["nmi_null_mean"],
                        "nmi_excess": metrics["nmi_excess"],
                        "nmi_z": metrics["nmi_z"],
                    }
                )
            by_mode[mode] = block

        for method, _call, _fixed in _SHORT_CYCLE_LABELS:
            fixed = next(r for r in by_mode["nine_over_pi"] if r["method"] == method)
            coupled = next(r for r in by_mode["m_over_pi"] if r["method"] == method)
            coupled["nmi_excess_delta_vs_fixed"] = float(
                coupled["nmi_excess"] - fixed["nmi_excess"]
            )
            fixed["nmi_excess_delta_vs_fixed"] = 0.0

        for block in by_mode.values():
            by_excess = sorted(
                block,
                key=lambda r: (r["nmi_excess"], r["label_progression"]),
                reverse=True,
            )
            for rank, r in enumerate(by_excess, 1):
                r["rank_exNMI"] = rank
            by_prog = sorted(
                block,
                key=lambda r: (r["label_progression"], r["nmi_excess"]),
                reverse=True,
            )
            for rank, r in enumerate(by_prog, 1):
                r["rank_progression"] = rank
            rows.extend(block)
    return rows


def step_radians_for(
    modulus: int = DEFAULT_LABEL_MODULUS,
    step_mode: StepMode | str = "nine_over_pi",
    explicit: float | None = None,
) -> float:
    """Resolve geometric arc step from a step mode.

    Parameters
    ----------
    modulus :
        Used when ``step_mode == "m_over_pi"`` → ``m/π``.
    step_mode :
        - ``"nine_over_pi"`` (default): classic ``9/π`` (geometry decoupled from m).
        - ``"m_over_pi"``: couple winding rate to the modulus → ``m/π``.
    explicit :
        If set, overrides the mode and returns this value (radians).

    Returns
    -------
    float
        Arc step in radians.
    """
    if explicit is not None:
        return float(explicit)
    mode = str(step_mode).strip().lower().replace("-", "_")
    # Accept CLI aliases
    aliases = {
        "nine_over_pi": "nine_over_pi",
        "9_over_pi": "nine_over_pi",
        "default": "nine_over_pi",
        "m_over_pi": "m_over_pi",
        "mod_over_pi": "m_over_pi",
    }
    mode = aliases.get(mode, mode)
    if mode == "nine_over_pi":
        return float(DEFAULT_STEP_RADIANS)
    if mode == "m_over_pi":
        if modulus <= 0:
            raise ValueError(f"modulus must be positive for m/π step, got {modulus}")
        return float(modulus) / float(np.pi)
    raise ValueError(
        f"Unknown step_mode {step_mode!r}. Use 'nine_over_pi' or 'm_over_pi'."
    )


def paired_label(
    k: int,
    modulus: int = 37,
) -> tuple[int, int, int]:
    """CRT-style paired label: classic digital root + residue mod ``m``.

    Returns ``(digital_root, k % m, packed)`` where packed encodes both for
    a single colormap channel::

        packed = (dr - 1) * m + r    # dr ∈ 1..9, r ∈ 0..m-1
        # → packed ∈ 0 .. 9m - 1

    Step 0 uses digital root 9 (completion / center convention).

    Parameters
    ----------
    k :
        Step index (or other integer).
    modulus :
        Second component modulus (default 37 — your repunit prime).

    Returns
    -------
    dr, residue, packed : tuple[int, int, int]
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    kk = int(k)
    if kk == 0:
        dr = 9
    else:
        dr = digital_root(kk)
        if dr == 0:
            dr = 9
    residue = modular_label(kk, modulus)
    packed = (dr - 1) * int(modulus) + residue
    return dr, residue, packed


def unpack_paired_label(
    packed: int,
    modulus: int = 37,
) -> tuple[int, int]:
    """Inverse of :func:`paired_label` packing → ``(digital_root, residue)``."""
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    p = int(packed)
    dr = (p // int(modulus)) + 1
    residue = p % int(modulus)
    return dr, residue


# ---------------------------------------------------------------------------
# Unit-circle positions
# ---------------------------------------------------------------------------


def circle_positions(
    num_steps: int,
    step_radians: float = DEFAULT_STEP_RADIANS,
    start_angle: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x, y)`` on the unit circle after successive arc steps.

    Position ``k`` is at angle ``start_angle + k * step_radians`` (mod ``2π``):

        x_k = cos(θ_k),  y_k = sin(θ_k)

    With the default ``step_radians = 9/π``, the rotation number relative to
    ``2π`` is irrational, so the orbit is dense on the circle as
    ``num_steps → ∞``.

    Parameters
    ----------
    num_steps :
        Number of points (including the starting point as step 0).
    step_radians :
        Arc length advanced between consecutive points.
    start_angle :
        Initial angle in radians (default 0 = positive x-axis).

    Returns
    -------
    x, y : np.ndarray
        Shape ``(num_steps,)`` coordinates on the unit circle.
    """
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")
    if num_steps == 0:
        return np.array([]), np.array([])

    k = np.arange(num_steps, dtype=float)
    theta = np.mod(start_angle + k * step_radians, TWO_PI)
    return np.cos(theta), np.sin(theta)


def circle_angles(
    num_steps: int,
    step_radians: float = DEFAULT_STEP_RADIANS,
    start_angle: float = 0.0,
) -> np.ndarray:
    """Return angles (mod ``2π``) for each step. Same convention as :func:`circle_positions`."""
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")
    if num_steps == 0:
        return np.array([])
    k = np.arange(num_steps, dtype=float)
    return np.mod(start_angle + k * step_radians, TWO_PI)


# ---------------------------------------------------------------------------
# Angle / index → vortex digit mapping
# ---------------------------------------------------------------------------


def _map_step_index(
    theta: float,
    step_index: int | None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Label by step index.

    For ``modulus == 9`` (classic vortex): digital root, with step 0 → 9.
    For other moduli: plain ``step_index % modulus``.
    """
    if step_index is None:
        raise ValueError("step_index required for method 'step_index'")
    if modulus == 9:
        # Step 0 → digit 9 (completion / center); else digital root.
        if step_index == 0:
            return 9
        return digital_root(step_index)
    return modular_label(step_index, modulus)


def _map_angle_bin(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Partition the circle into ``modulus`` equal sectors.

    Classic vortex (``modulus == 9``): labels 1–9.
    General ``m``: labels 0 … m-1.
    """
    t = float(np.mod(theta, TWO_PI))
    bin_idx = int(np.floor(t / TWO_PI * float(modulus))) % modulus
    if modulus == 9:
        return bin_idx + 1  # 1..9
    return bin_idx  # 0..m-1


def _map_sin_dr(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Map scaled |sin(θ)| via digital root (m=9) or modular residue."""
    s = abs(np.sin(theta))
    n = max(1, int(round(s * 999)))
    if modulus == 9:
        return digital_root(n)
    return modular_label(n, modulus)


def _map_cos_dr(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Map scaled |cos(θ)| via digital root (m=9) or modular residue."""
    c = abs(np.cos(theta))
    n = max(1, int(round(c * 999)))
    if modulus == 9:
        return digital_root(n)
    return modular_label(n, modulus)


def _map_doubling_cycle(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Assign label from the ×2 orbit starting at 1, by step index."""
    if step_index is None:
        raise ValueError("step_index required for method 'doubling_cycle'")
    if modulus == 9:
        return VORTEX_CYCLE[step_index % len(VORTEX_CYCLE)]
    orbit, _ = doubling_orbit(1, modulus)
    if not orbit:
        return 0
    return orbit[step_index % len(orbit)]


def _map_mod(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Always plain modular label of the step index (ignores digital-root special case)."""
    if step_index is None:
        raise ValueError("step_index required for method 'mod'")
    return modular_label(step_index, modulus)


def _map_paired(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Packed (digital_root, k % m) for dual-structure colormaps."""
    if step_index is None:
        raise ValueError("step_index required for method 'paired'")
    _dr, _r, packed = paired_label(step_index, modulus)
    return packed


def _map_pisano(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Fibonacci residue ``F_k mod m``. Step 0 is ``F_0 = 0``."""
    if step_index is None:
        raise ValueError("step_index required for method 'pisano'")
    cycle = pisano_cycle(modulus)
    return cycle[int(step_index) % len(cycle)]


def _map_times_base(
    base: int,
    step_index: int | None,
    modulus: int,
    method: str,
) -> int:
    """Tile the ``×base`` orbit from 1 by step index."""
    if step_index is None:
        raise ValueError(f"step_index required for method {method!r}")
    orbit = multiplicative_orbit(base, 1, modulus)
    if not orbit:
        return 0
    return orbit[int(step_index) % len(orbit)]


def _map_times3(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Label by the ``×3`` orbit from 1. Modulo 9 this is ``1, 3, 0``."""
    return _map_times_base(3, step_index, modulus, "times3")


def _map_times4(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Label by the ``×4`` orbit from 1. Modulo 9 this is ``1, 4, 7``."""
    return _map_times_base(4, step_index, modulus, "times4")


def _map_trinity(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Explicit ``3-6-9`` axis. Ignores ``modulus``.

    This is the digital-root cycle of multiples of 3, not multiplication
    by 3 on residues. Step 0 is 3.
    """
    if step_index is None:
        raise ValueError("step_index required for method 'trinity'")
    return TRINITY_CYCLE[int(step_index) % len(TRINITY_CYCLE)]


def _map_digital_root(
    theta: float,
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
    **_kwargs: object,
) -> int:
    """Classic digital root of the step index, ignoring ``modulus``.

    Step 0 → 9. Same labels as ``step_index`` at modulus 9, available on
    an orbit whose geometric or labeling modulus is something else.
    """
    if step_index is None:
        raise ValueError("step_index required for method 'digital_root'")
    return _map_step_index(theta, step_index=step_index, modulus=9)


_MAPPING_REGISTRY: dict[str, Callable[..., int]] = {
    "step_index": _map_step_index,
    "angle_bin": _map_angle_bin,
    "sin_dr": _map_sin_dr,
    "cos_dr": _map_cos_dr,
    "doubling_cycle": _map_doubling_cycle,
    "mod": _map_mod,
    "paired": _map_paired,
    "pisano": _map_pisano,
    "digital_root": _map_digital_root,
    "times3": _map_times3,
    "times4": _map_times4,
    "trinity": _map_trinity,
}


def register_mapping(name: str, fn: Callable[..., int]) -> None:
    """Register a custom angle→label mapping for :func:`position_to_label`."""
    _MAPPING_REGISTRY[name] = fn


def position_to_label(
    theta: float,
    method: str = "step_index",
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
) -> int:
    """Map an angle (and optional step index) to a modular / vortex label.

    Geometric orbit is independent of ``modulus`` — only the discrete label
    changes. Default geometric step remains ``9/π``; labeling modulus is the
    free parameter for mechanism discovery (9, 37, 111, 333, …).

    Parameters
    ----------
    theta :
        Angle in radians.
    method :
        Mapping strategy:

        - ``"step_index"`` (default): digital root when ``modulus==9``
          (step 0 → 9); else ``step_index % modulus``.
        - ``"mod"``: always ``step_index % modulus`` (no digital-root case).
        - ``"paired"``: packed ``(digital_root(k), k % m)`` CRT-style dual label.
        - ``"angle_bin"``: ``modulus`` equal arcs (1–9 when m=9, else 0..m-1).
        - ``"sin_dr"`` / ``"cos_dr"``: digital root or modular map of scaled trig.
        - ``"doubling_cycle"``: walk the ×2 orbit mod ``m`` by step index.
        - ``"pisano"``: Fibonacci residue ``F_k mod m`` (step 0 is 0).
        - ``"digital_root"``: digital root of the step index at any modulus
          (step 0 → 9). ``step_index`` still does this only when ``m == 9``.
        - ``"times3"`` / ``"times4"``: ``×3`` or ``×4`` orbit from 1, tiled
          by step index.
        - ``"trinity"``: explicit ``3-6-9`` axis (step 0 → 3), ignoring ``m``.

        Custom methods may be added via :func:`register_mapping`.
    step_index :
        Discrete step number along the orbit (required for some methods).
    modulus :
        Labeling modulus. Geometric step is chosen separately via
        :func:`step_radians_for` (default still ``9/π``).

    Returns
    -------
    int
        Label: classic vortex digit in 1–9 when ``modulus==9`` and method is
        digital-root based; residue in ``0 .. modulus-1``; or packed paired
        code for ``"paired"``.
    """
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    if method not in _MAPPING_REGISTRY:
        known = ", ".join(sorted(_MAPPING_REGISTRY))
        raise ValueError(f"Unknown method {method!r}. Known: {known}")
    label = _MAPPING_REGISTRY[method](
        theta, step_index=step_index, modulus=int(modulus)
    )
    return int(label)


def position_to_vortex_digit(
    theta: float,
    method: str = "step_index",
    step_index: int | None = None,
    modulus: int = DEFAULT_LABEL_MODULUS,
) -> int:
    """Map an angle to a label (alias of :func:`position_to_label`).

    When ``modulus == 9`` and method is a classic vortex map, the result is a
    digit in 1–9. For other moduli, returns the modular label (no 1–9 clamp).
    """
    return position_to_label(
        theta, method=method, step_index=step_index, modulus=modulus
    )


def labels_for_orbit(
    num_steps: int,
    step_radians: float = DEFAULT_STEP_RADIANS,
    method: str = "step_index",
    start_angle: float = 0.0,
    modulus: int = DEFAULT_LABEL_MODULUS,
) -> np.ndarray:
    """Vector of modular / vortex labels for each point of an orbit.

    Geometry uses ``step_radians`` (default ``9/π``). Labeling uses
    ``modulus`` independently.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(num_steps,)``.
    """
    angles = circle_angles(num_steps, step_radians, start_angle)
    return np.array(
        [
            position_to_label(
                float(th), method=method, step_index=i, modulus=modulus
            )
            for i, th in enumerate(angles)
        ],
        dtype=int,
    )


def digits_for_orbit(
    num_steps: int,
    step_radians: float = DEFAULT_STEP_RADIANS,
    method: str = "step_index",
    start_angle: float = 0.0,
    modulus: int = DEFAULT_LABEL_MODULUS,
) -> np.ndarray:
    """Alias of :func:`labels_for_orbit` (historical name for vortex digits)."""
    return labels_for_orbit(
        num_steps,
        step_radians=step_radians,
        method=method,
        start_angle=start_angle,
        modulus=modulus,
    )


def vortex_digit_angle(digit: int) -> float:
    """Rim angle of one vortex digit, in radians.

    Digit 1 sits at ``π/2`` (top). Digits proceed clockwise by ``40°``
    (``2π/9``), the same placement as :func:`vortex_number_circle_coords`.
    Digits 3, 6, and 9 are three stations apart, so their angles differ
    by ``2π/3``. Those three phases are the poloidal control of the
    Rodin coil: every other strand is the same helix plus a fixed offset
    from this frame.
    """
    d = int(digit)
    if isinstance(digit, bool) or not isinstance(digit, (int, np.integer)):
        raise TypeError(f"vortex digit expects int, got {type(digit).__name__}")
    if d < 1 or d > 9:
        raise ValueError(f"vortex digit must be in 1..9, got {digit}")
    return float(np.pi / 2.0 - (d - 1) * (40.0 * np.pi / 180.0))


def vortex_number_circle_coords(
    radius: float = 1.0,
    include_center_nine: bool = True,
) -> dict[int, tuple[float, float]]:
    """Coordinates for the classic 1–9 vortex number layout.

    Digits 1–8 are placed at equal 45° (π/4) spacing starting with 1 at
    the top (standard "clock-like" vortex diagram variants often use
    40° for 1–9 around the rim; here we use equal spacing of the eight
    circuit-adjacent positions and put 9 at the origin when requested).

    A common pedagogical layout places numbers 1–9 equally around the circle
    at 40° intervals. We support that via ``equal_nine=True`` in callers;
    this function returns the equal-40° rim placement for 1–9, with optional
    duplicate center marker for 9.

    Parameters
    ----------
    radius :
        Circle radius for rim digits.
    include_center_nine :
        If True, digit 9 is also available at the origin (callers choose).

    Returns
    -------
    dict[int, tuple[float, float]]
        Mapping digit → (x, y). Digits 1–9 on the rim at 40° steps,
        starting with 1 at angle 90° (top) going clockwise or
        counter-clockwise. Convention: counter-clockwise from +x would be
        standard math; for a readable "number circle" we place 1 at top
        and proceed clockwise (matching many vortex diagrams).
    """
    # Place 1 at top (π/2), then every 40° clockwise for digits 1..9.
    coords: dict[int, tuple[float, float]] = {}
    for digit in range(1, 10):
        angle = vortex_digit_angle(digit)
        coords[digit] = (radius * float(np.cos(angle)), radius * float(np.sin(angle)))
    if include_center_nine:
        # Callers may draw 9 both on rim and as a center special marker.
        pass
    return coords


def doubling_edges() -> list[tuple[int, int]]:
    """Edges of the vortex doubling star: 1→2→4→8→7→5→1."""
    cycle = list(VORTEX_CYCLE)
    return [(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))]


def rodin_coil_windings(
    num_steps: int,
    step_radians: float = DEFAULT_STEP_RADIANS,
    *,
    phi_scale: float = 3.0,
    method: str = "doubling_cycle",
    modulus: int = DEFAULT_LABEL_MODULUS,
    start_angle: float = 0.0,
    strand_digits: Sequence[int] | None = None,
) -> dict:
    """Sample a multi-strand Rodin coil on the existing orbit.

    The toroidal angle is the unwrapped orbit parameter
    ``θ_k = start_angle + k · step_radians`` (the same ``θ`` the single
    torus winding uses). Strand ``d`` sits at poloidal angle

        φ_{d,k} = station(d) + phi_scale · θ_k

    where ``station(d)`` is :func:`vortex_digit_angle`. Default strands
    are the nine rim digits. Stations of 3, 6, and 9 differ by ``2π/3``,
    and every other strand is that control helix plus a fixed poloidal
    offset, so the 3-6-9 axis is the poloidal frame of the bundle.

    Point labels are :func:`labels_for_orbit` for ``method``. They depend
    on the step index, not on which strand the point rides, so at one
    ``k`` all strands share a label and differ only in poloidal phase.

    Parameters
    ----------
    num_steps :
        Orbit samples. Each strand is sampled at these steps.
    step_radians :
        Toroidal arc step. Default ``9/π``.
    phi_scale :
        Poloidal turns per toroidal radian. ``3`` matches the single-winding
        torus plot. ``0`` freezes every strand on its station.
    method, modulus, start_angle :
        Passed through to :func:`labels_for_orbit`.
    strand_digits :
        Digits in ``1..9`` to wind. Default is ``1..9``.

    Returns
    -------
    dict
        ``theta`` shape ``(n,)``, ``phi`` shape ``(n_strands, n)``,
        ``strand_digits``, ``labels``, ``control_digits`` ``(3, 6, 9)``,
        and the scalar inputs.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, (int, np.integer)):
        raise TypeError(f"num_steps expects int, got {type(num_steps).__name__}")
    n = int(num_steps)
    if n < 1:
        raise ValueError("num_steps must be >= 1")
    pitch = float(phi_scale)
    if not np.isfinite(pitch):
        raise ValueError("phi_scale must be finite")

    if strand_digits is None:
        digits = tuple(range(1, 10))
    else:
        digits = tuple(int(d) for d in strand_digits)
    if not digits:
        raise ValueError("strand_digits must be non-empty")
    stations = np.array([vortex_digit_angle(d) for d in digits], dtype=float)

    k = np.arange(n, dtype=float)
    theta = float(start_angle) + k * float(step_radians)
    phi = stations[:, None] + pitch * theta[None, :]
    labels = labels_for_orbit(
        n,
        step_radians=float(step_radians),
        method=method,
        start_angle=float(start_angle),
        modulus=int(modulus),
    )
    return {
        "theta": theta,
        "phi": phi,
        "strand_digits": digits,
        "labels": labels,
        "control_digits": TRINITY_CYCLE,
        "phi_scale": pitch,
        "step_radians": float(step_radians),
        "num_steps": n,
        "method": str(method),
        "modulus": int(modulus),
        "start_angle": float(start_angle),
    }


def default_config() -> dict:
    """Small config dict for step size and mapping (easy to extend)."""
    return {
        "step_radians": DEFAULT_STEP_RADIANS,  # geometry: 9/π unless step_mode changes it
        "step_mode": "nine_over_pi",  # or "m_over_pi" to couple step to modulus
        "label_modulus": DEFAULT_LABEL_MODULUS,
        "mapping_method": "step_index",
        "start_angle": 0.0,
        "style": "dark",  # or "light"
    }
