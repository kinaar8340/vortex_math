"""Unit tests for vortex_math pure math (src.core)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Project root on path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core import (
    CORE_MODULI,
    DEFAULT_LABEL_MODULUS,
    DEFAULT_STEP_RADIANS,
    EXTENDED_MODULI,
    FAMILY_37,
    FAMILY_111,
    PISANO_PRIMES,
    SHORT_CYCLE_MODULI,
    SUGGESTED_MODULI,
    TRINITY_CYCLE,
    TRINITY_DIGITS,
    TWO_PI,
    VORTEX_CYCLE,
    angular_sector_stats,
    circle_angles,
    circle_positions,
    digital_root,
    digits_for_orbit,
    doubling_cycle_structure,
    doubling_edges,
    doubling_orbit,
    family_orbit_report,
    geometric_return_stats,
    label_angle_alignment,
    labels_for_orbit,
    modular_label,
    modulus_sweep_report,
    multiplicative_orbit,
    orbit_loop_length,
    orbit_stats,
    paired_label,
    pisano_cycle,
    pisano_resonance_rank,
    pisano_structure,
    position_to_label,
    position_to_vortex_digit,
    register_mapping,
    resolve_moduli,
    resonance_scan,
    short_cycle_resonance_rank,
    step_radians_for,
    rodin_coil_windings,
    trinity_related_sequence,
    unpack_paired_label,
    vortex_digit_angle,
    vortex_doubling_sequence,
    vortex_number_circle_coords,
)


class TestDigitalRoot:
    def test_single_digits(self):
        for d in range(1, 10):
            assert digital_root(d) == d
        assert digital_root(0) == 0

    def test_multiples_of_nine(self):
        assert digital_root(9) == 9
        assert digital_root(18) == 9
        assert digital_root(99) == 9
        assert digital_root(999) == 9

    def test_known_values(self):
        assert digital_root(10) == 1
        assert digital_root(247) == 4  # 2+4+7=13 → 1+3=4
        assert digital_root(38) == 2

    def test_negative_uses_abs(self):
        assert digital_root(-18) == 9
        assert digital_root(-7) == 7

    def test_type_error(self):
        with pytest.raises(TypeError):
            digital_root(3.5)  # type: ignore[arg-type]


class TestVortexSequences:
    def test_doubling_cycle_prefix(self):
        seq = vortex_doubling_sequence(12)
        assert seq[:6] == list(VORTEX_CYCLE)
        assert seq[6:12] == list(VORTEX_CYCLE)

    def test_doubling_never_hits_trinity(self):
        seq = vortex_doubling_sequence(200)
        assert all(d not in TRINITY_DIGITS for d in seq)
        assert set(seq) == set(VORTEX_CYCLE)

    def test_empty_and_errors(self):
        assert vortex_doubling_sequence(0) == []
        with pytest.raises(ValueError):
            vortex_doubling_sequence(-1)

    def test_trinity_sequence(self):
        seq = trinity_related_sequence(6)
        assert seq == [3, 6, 9, 3, 6, 9]


class TestModularDoubling:
    def test_modular_label(self):
        assert modular_label(10, 9) == 1
        assert modular_label(37, 37) == 0
        assert modular_label(111, 111) == 0
        assert modular_label(-1, 9) == 8  # Python % for negatives
        with pytest.raises(ValueError):
            modular_label(1, 0)

    def test_doubling_orbit_mod9_classic(self):
        orbit, length = doubling_orbit(1, 9)
        assert orbit == [1, 2, 4, 8, 7, 5]
        assert length == 6

    def test_doubling_orbit_mod37_primitive(self):
        # 2 is a primitive root mod 37 → single 36-cycle through nonzero residues
        orbit, length = doubling_orbit(1, 37)
        assert length == 36
        assert len(set(orbit)) == 36
        assert 0 not in orbit

    def test_doubling_orbit_mod111(self):
        orbit, length = doubling_orbit(1, 111)
        assert length == 36
        assert orbit[0] == 1

    def test_cycle_structure_mod9(self):
        info = doubling_cycle_structure(9)
        assert info["modulus"] == 9
        assert info["length_from_1"] == 6
        assert info["num_cycles"] >= 1
        # 0 is always a fixed point under ×2
        assert any(c == [0] for c in info["cycles"])

    def test_sweep_suggested(self):
        rows = modulus_sweep_report()
        assert [r["modulus"] for r in rows] == list(SUGGESTED_MODULI)
        by_m = {r["modulus"]: r for r in rows}
        assert by_m[9]["length_from_1"] == 6
        assert by_m[37]["length_from_1"] == 36
        assert by_m[111]["length_from_1"] == 36


class TestCirclePositions:
    def test_shapes_and_unit_norm(self):
        x, y = circle_positions(50)
        assert x.shape == (50,)
        assert y.shape == (50,)
        norms = np.hypot(x, y)
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)

    def test_start_at_one_zero(self):
        x, y = circle_positions(1)
        np.testing.assert_allclose(x[0], 1.0, atol=1e-12)
        np.testing.assert_allclose(y[0], 0.0, atol=1e-12)

    def test_step_advances(self):
        step = DEFAULT_STEP_RADIANS
        x, y = circle_positions(2, step_radians=step)
        expected_angle = step % TWO_PI
        np.testing.assert_allclose(x[1], np.cos(expected_angle), atol=1e-12)
        np.testing.assert_allclose(y[1], np.sin(expected_angle), atol=1e-12)

    def test_empty(self):
        x, y = circle_positions(0)
        assert len(x) == 0 and len(y) == 0

    def test_angles_match_positions(self):
        n = 30
        angles = circle_angles(n)
        x, y = circle_positions(n)
        np.testing.assert_allclose(x, np.cos(angles))
        np.testing.assert_allclose(y, np.sin(angles))

    def test_default_step_is_nine_over_pi(self):
        assert math.isclose(DEFAULT_STEP_RADIANS, 9.0 / math.pi, rel_tol=0, abs_tol=1e-15)


class TestPositionToVortexDigit:
    def test_step_index_default(self):
        # step 0 → 9; step 1 → 1; step 9 → 9; step 10 → 1
        assert position_to_vortex_digit(0.0, method="step_index", step_index=0) == 9
        assert position_to_vortex_digit(0.0, method="step_index", step_index=1) == 1
        assert position_to_vortex_digit(0.0, method="step_index", step_index=9) == 9
        assert position_to_vortex_digit(0.0, method="step_index", step_index=10) == 1

    def test_angle_bin(self):
        # θ=0 → bin 1; near 2π-ε still high bin
        assert position_to_vortex_digit(0.0, method="angle_bin") == 1
        assert position_to_vortex_digit(TWO_PI / 9 * 0.5, method="angle_bin") == 1
        assert position_to_vortex_digit(TWO_PI / 9 * 1.5, method="angle_bin") == 2
        d = position_to_vortex_digit(TWO_PI * 0.99, method="angle_bin")
        assert d == 9

    def test_doubling_cycle_method(self):
        for i, expected in enumerate(VORTEX_CYCLE):
            assert (
                position_to_vortex_digit(0.0, method="doubling_cycle", step_index=i)
                == expected
            )

    def test_digits_for_orbit_range(self):
        digs = digits_for_orbit(100)
        assert digs.shape == (100,)
        assert digs.min() >= 1 and digs.max() <= 9

    def test_unknown_method(self):
        with pytest.raises(ValueError):
            position_to_vortex_digit(0.0, method="nope")

    def test_custom_mapping(self):
        register_mapping("always_three", lambda theta, step_index=None, **kw: 3)
        assert position_to_vortex_digit(1.0, method="always_three") == 3


class TestLabelModulus:
    """Labeling modulus is independent of geometric step (default 9/π)."""

    def test_default_modulus_is_nine(self):
        assert DEFAULT_LABEL_MODULUS == 9

    def test_mod37_step_index_is_plain_residue(self):
        # step_index method with m≠9 uses k % m (not digital root)
        assert position_to_label(0.0, method="step_index", step_index=37, modulus=37) == 0
        assert position_to_label(0.0, method="step_index", step_index=38, modulus=37) == 1
        assert position_to_label(0.0, method="mod", step_index=10, modulus=9) == 1

    def test_angle_bin_mod37(self):
        # 37 equal sectors, labels 0..36
        d0 = position_to_label(0.0, method="angle_bin", modulus=37)
        assert d0 == 0
        d = position_to_label(TWO_PI * 0.5, method="angle_bin", modulus=37)
        assert 0 <= d < 37

    def test_labels_for_orbit_mod37_range(self):
        labs = labels_for_orbit(50, method="mod", modulus=37)
        assert labs.shape == (50,)
        assert labs.min() >= 0 and labs.max() < 37

    def test_geometry_independent_of_modulus(self):
        # Same default step → same positions; only labels change with m
        x9, y9 = circle_positions(20)
        x37, y37 = circle_positions(20)
        np.testing.assert_allclose(x9, x37)
        np.testing.assert_allclose(y9, y37)
        l9 = labels_for_orbit(20, modulus=9)
        l37 = labels_for_orbit(20, modulus=37, method="mod")
        assert l9.shape == l37.shape == (20,)
        assert l37.min() >= 0 and l37.max() < 37
        # Classic m=9 digital roots are in 1..9; mod labels are not the same map
        assert set(l9).issubset(set(range(1, 10)))

    def test_doubling_cycle_method_mod37(self):
        orbit, _ = doubling_orbit(1, 37)
        for i in range(10):
            assert (
                position_to_label(0.0, method="doubling_cycle", step_index=i, modulus=37)
                == orbit[i % len(orbit)]
            )


class TestStepModesAndPaired:
    def test_step_nine_over_pi(self):
        assert math.isclose(
            step_radians_for(37, "nine_over_pi"), DEFAULT_STEP_RADIANS, rel_tol=0, abs_tol=1e-15
        )

    def test_step_m_over_pi(self):
        s = step_radians_for(37, "m_over_pi")
        assert math.isclose(s, 37.0 / math.pi, rel_tol=0, abs_tol=1e-12)
        s111 = step_radians_for(111, "m_over_pi")
        assert s111 > s

    def test_explicit_overrides_mode(self):
        assert step_radians_for(37, "m_over_pi", explicit=1.5) == 1.5

    def test_paired_label_roundtrip(self):
        dr, r, packed = paired_label(111, 37)
        assert r == 111 % 37
        assert digital_root(111) == dr
        dr2, r2 = unpack_paired_label(packed, 37)
        assert (dr2, r2) == (dr, r)

    def test_paired_method(self):
        packed = position_to_label(0.0, method="paired", step_index=10, modulus=37)
        assert packed == paired_label(10, 37)[2]
        assert 0 <= packed < 9 * 37

    def test_resolve_moduli(self):
        assert resolve_moduli() == CORE_MODULI
        ext = resolve_moduli(extended=True)
        assert 7 in ext and 41 in ext and 37 in ext
        assert set(CORE_MODULI).issubset(set(ext))
        assert set(EXTENDED_MODULI).issubset(set(ext))

    def test_geometry_changes_with_m_over_pi(self):
        x9, y9 = circle_positions(5, step_radians_for(9, "m_over_pi"))
        x37, y37 = circle_positions(5, step_radians_for(37, "m_over_pi"))
        assert not np.allclose(x9, x37)


class TestOrbitStats:
    def test_geometric_return_bounds(self):
        stats = geometric_return_stats(DEFAULT_STEP_RADIANS, num_steps=200)
        assert 1 <= stats["best_return_k"] <= 200
        assert 0.0 <= stats["best_return_dist"] <= 0.5
        assert stats["rotation_number"] > 0

    def test_angular_sector_stats_shape(self):
        ang = circle_angles(100)
        s = angular_sector_stats(ang, n_bins=18)
        assert s["n_bins"] == 18
        assert 0.0 <= s["entropy_ratio"] <= 1.0 + 1e-9
        assert 0.0 <= s["resultant_length"] <= 1.0 + 1e-9
        assert len(s["bin_counts"]) == 18

    def test_label_angle_alignment_range(self):
        ang = circle_angles(120)
        labs = labels_for_orbit(120, modulus=9)
        a = label_angle_alignment(labs, ang, n_angle_bins=12, n_permutations=20)
        assert 0.0 <= a["nmi"] <= 1.0 + 1e-6
        assert 0.0 <= a["cramers_v"] <= 1.0 + 1e-6
        assert "nmi_excess" in a
        assert "nmi_null_mean" in a

    def test_orbit_stats_mod37(self):
        r = orbit_stats(37, "m_over_pi", num_steps=200)
        assert r["modulus"] == 37
        assert r["length_from_1"] == 36
        assert r["num_cycles"] == 2
        assert "label_angle_nmi" in r
        assert r["step_radians"] == step_radians_for(37, "m_over_pi")

    def test_family_37_report(self):
        rows = family_orbit_report(family="37", num_steps=150)
        assert len(rows) == len(FAMILY_37) * 2
        mods = {r["modulus"] for r in rows}
        assert mods == set(FAMILY_37)

    def test_resonance_scan_111(self):
        rows = resonance_scan(num_steps=200)
        assert len(rows) == len(FAMILY_111) * 2
        coupled = [r for r in rows if r["step_mode"] == "m_over_pi"]
        assert all("nmi_delta_vs_fixed" in r for r in coupled)

    def test_resolve_family(self):
        assert resolve_moduli(family="37") == FAMILY_37
        assert resolve_moduli(family="111") == FAMILY_111


class TestVortexLayout:
    def test_nine_rim_coords(self):
        coords = vortex_number_circle_coords(radius=1.0)
        assert set(coords.keys()) == set(range(1, 10))
        for d, (x, y) in coords.items():
            assert math.isclose(math.hypot(x, y), 1.0, abs_tol=1e-9)

    def test_doubling_edges_cycle(self):
        edges = doubling_edges()
        assert len(edges) == 6
        assert edges[0] == (1, 2)
        assert edges[-1] == (5, 1)

    def test_digit_angle_matches_rim(self):
        coords = vortex_number_circle_coords(radius=1.0)
        assert vortex_digit_angle(1) == pytest.approx(math.pi / 2)
        for digit, (x, y) in coords.items():
            angle = vortex_digit_angle(digit)
            assert math.cos(angle) == pytest.approx(x)
            assert math.sin(angle) == pytest.approx(y)

    def test_trinity_stations_are_a_third_turn_apart(self):
        def circ_dist(a: float, b: float) -> float:
            d = (a - b) % TWO_PI
            return min(d, TWO_PI - d)

        for left, right in ((3, 6), (6, 9), (9, 3)):
            assert circ_dist(vortex_digit_angle(left), vortex_digit_angle(right)) == pytest.approx(
                TWO_PI / 3
            )
        control = {round(vortex_digit_angle(d) % TWO_PI, 8) for d in TRINITY_CYCLE}
        for digit in VORTEX_CYCLE:
            assert round(vortex_digit_angle(digit) % TWO_PI, 8) not in control

    def test_digit_angle_rejects_non_rim(self):
        with pytest.raises(ValueError):
            vortex_digit_angle(0)
        with pytest.raises(ValueError):
            vortex_digit_angle(10)


class TestRodinCoil:
    def test_strands_share_the_orbit_and_the_control_frame(self):
        step = 0.5
        frame = rodin_coil_windings(
            6,
            step_radians=step,
            phi_scale=3.0,
            method="doubling_cycle",
            modulus=9,
        )
        assert frame["strand_digits"] == tuple(range(1, 10))
        assert frame["control_digits"] == TRINITY_CYCLE
        assert frame["theta"].shape == (6,)
        assert frame["phi"].shape == (9, 6)
        assert np.allclose(frame["theta"], np.arange(6) * step)
        # Unwrapped: three steps of 9/π already pass 2π, so the coil
        # parameter is not the wrapped circle angle.
        long = rodin_coil_windings(4, step_radians=DEFAULT_STEP_RADIANS)
        assert long["theta"][3] == pytest.approx(3 * DEFAULT_STEP_RADIANS)
        assert long["theta"][3] > TWO_PI

        labels = labels_for_orbit(6, step, method="doubling_cycle", modulus=9)
        assert np.array_equal(frame["labels"], labels)

        index = {d: i for i, d in enumerate(frame["strand_digits"])}
        base = frame["phi"][index[3]]
        for digit in frame["strand_digits"]:
            delta = vortex_digit_angle(digit) - vortex_digit_angle(3)
            assert np.allclose(frame["phi"][index[digit]] - base, delta)
            assert np.allclose(
                frame["phi"][index[digit]],
                vortex_digit_angle(digit) + 3.0 * frame["theta"],
            )

    def test_zero_pitch_freezes_the_poloidal_station(self):
        frame = rodin_coil_windings(5, step_radians=1.0, phi_scale=0.0, strand_digits=(3, 6, 9))
        assert frame["strand_digits"] == (3, 6, 9)
        for row, digit in enumerate(frame["strand_digits"]):
            assert np.allclose(frame["phi"][row], vortex_digit_angle(digit))

    def test_rejects_empty_coil(self):
        with pytest.raises(ValueError):
            rodin_coil_windings(0)
        with pytest.raises(ValueError):
            rodin_coil_windings(4, strand_digits=())
        with pytest.raises(ValueError):
            rodin_coil_windings(4, strand_digits=(0,))


# Periods, entry points, and ×2 lengths locked against the known table.
_PISANO_ANCHORS = {
    3: {"period": 8, "entry": 4, "ratio": 2, "doubling": 2, "bound": 8},
    7: {"period": 16, "entry": 8, "ratio": 2, "doubling": 3, "bound": 16},
    11: {"period": 10, "entry": 10, "ratio": 1, "doubling": 10, "bound": 10},
    13: {"period": 28, "entry": 7, "ratio": 4, "doubling": 12, "bound": 28},
    37: {"period": 76, "entry": 19, "ratio": 4, "doubling": 36, "bound": 76},
    41: {"period": 40, "entry": 20, "ratio": 2, "doubling": 20, "bound": 40},
}


class TestPisano:
    def test_period_one(self):
        assert pisano_cycle(1) == (0,)
        info = pisano_structure(1)
        assert info["period"] == 1
        assert info["wall_applies"] is False

    def test_modulus_must_be_positive(self):
        with pytest.raises(ValueError):
            pisano_cycle(0)
        with pytest.raises(ValueError):
            pisano_structure(-3)

    def test_two_and_five_are_outside_wall(self):
        two = pisano_structure(2)
        assert two["period"] == 3
        assert two["even"] is False
        assert two["wall_applies"] is False
        assert two["is_prime"] is True
        five = pisano_structure(5)
        assert five["period"] == 20
        assert five["even"] is True
        assert five["wall_applies"] is False

    def test_composite_has_no_wall_claim(self):
        info = pisano_structure(9)
        assert info["period"] == 24
        assert info["is_prime"] is False
        assert info["wall_applies"] is False
        assert info["wall_bound"] is None

    def test_known_anchors(self):
        for p, expect in _PISANO_ANCHORS.items():
            info = pisano_structure(p)
            assert info["period"] == expect["period"]
            assert info["entry_point"] == expect["entry"]
            assert info["period_over_entry"] == expect["ratio"]
            assert info["wall_bound"] == expect["bound"]
            assert info["divides_wall_bound"] is True
            _orbit, length = doubling_orbit(1, p)
            assert length == expect["doubling"]

    def test_wall_law_on_default_family(self):
        for p in PISANO_PRIMES:
            info = pisano_structure(p)
            assert info["wall_applies"] is True
            assert info["even"] is True
            assert info["divides_wall_bound"] is True
            assert info["period_over_entry"] in {1, 2, 4}
            assert info["wall_bound"] % info["period"] == 0

    def test_thirty_seven_longer_than_doubling_twenty_nine_shorter(self):
        # The two directions the rank set is built to show.
        assert pisano_structure(37)["period"] > doubling_orbit(1, 37)[1]
        assert pisano_structure(29)["period"] < doubling_orbit(1, 29)[1]
        assert pisano_structure(29)["period"] == 14

    def test_pisano_labels_mod7(self):
        labels = [
            position_to_label(0.0, method="pisano", step_index=i, modulus=7)
            for i in range(7)
        ]
        # F_6 = 8 ≡ 1 (mod 7)
        assert labels == [0, 1, 1, 2, 3, 5, 1]

    def test_digital_root_ignores_modulus(self):
        assert position_to_label(0.0, method="digital_root", step_index=0, modulus=37) == 9
        assert position_to_label(0.0, method="digital_root", step_index=10, modulus=37) == 1
        assert position_to_label(0.0, method="step_index", step_index=0, modulus=9) == 9
        assert position_to_label(0.0, method="step_index", step_index=10, modulus=9) == 1
        # step_index at a prime stays a plain residue
        assert position_to_label(0.0, method="step_index", step_index=37, modulus=37) == 0

    def test_pisano_requires_step_index(self):
        with pytest.raises(ValueError):
            position_to_label(0.0, method="pisano", modulus=7)


class TestPisanoRank:
    def test_shape_uniformity_and_steps(self):
        primes = (3, 7, 37)
        rows = pisano_resonance_rank(primes, num_steps=80, n_permutations=8)
        assert len(rows) == len(primes) * 2 * 4
        methods = {"pisano", "doubling_cycle", "vortex_cycle", "digital_root"}
        for p in primes:
            for mode in ("nine_over_pi", "m_over_pi"):
                block = [r for r in rows if r["modulus"] == p and r["step_mode"] == mode]
                assert {r["method"] for r in block} == methods
                assert {r["rank_exNMI"] for r in block} == {1, 2, 3, 4}
                unif = {r["angular_uniformity"] for r in block}
                assert len(unif) == 1
                top = min(block, key=lambda r: r["rank_exNMI"])
                assert top["nmi_excess"] == max(r["nmi_excess"] for r in block)
            nine = [
                r for r in rows
                if r["modulus"] == p and r["step_mode"] == "nine_over_pi"
            ]
            coupled = [
                r for r in rows
                if r["modulus"] == p and r["step_mode"] == "m_over_pi"
            ]
            assert nine[0]["step_radians"] == pytest.approx(DEFAULT_STEP_RADIANS)
            assert coupled[0]["step_radians"] == pytest.approx(p / math.pi)
        # Fixed 9/π geometry does not depend on the prime.
        nine_steps = {
            r["step_radians"]
            for r in rows
            if r["step_mode"] == "nine_over_pi"
        }
        assert len(nine_steps) == 1

    def test_label_periods_on_seven(self):
        rows = pisano_resonance_rank((7,), num_steps=30, n_permutations=4)
        by = {(r["method"], r["step_mode"]): r for r in rows}
        pisano = by[("pisano", "nine_over_pi")]
        assert pisano["period"] == 16
        assert pisano["label_modulus"] == 7
        assert pisano["entry_point"] == 8
        assert pisano["wall_applies"] is True
        doubling = by[("doubling_cycle", "nine_over_pi")]
        assert doubling["period"] == 3
        assert doubling["label_modulus"] == 7
        assert doubling["entry_point"] is None
        vortex = by[("vortex_cycle", "nine_over_pi")]
        assert vortex["period"] == 6
        assert vortex["label_modulus"] == 9
        root = by[("digital_root", "nine_over_pi")]
        assert root["period"] == 9
        assert root["label_modulus"] == 9
        assert by[("pisano", "m_over_pi")]["nmi_excess_delta_vs_fixed"] == pytest.approx(
            by[("pisano", "m_over_pi")]["nmi_excess"] - pisano["nmi_excess"]
        )
        assert pisano["nmi_excess_delta_vs_fixed"] == 0.0

    def test_angle_bin_control_beats_pisano(self):
        n = 300
        step = step_radians_for(7, "nine_over_pi")
        angles = circle_angles(n, step)
        pisano = labels_for_orbit(n, step, method="pisano", modulus=7)
        bins = labels_for_orbit(n, step, method="angle_bin", modulus=7)
        a_p = label_angle_alignment(pisano, angles, n_permutations=24)
        a_b = label_angle_alignment(bins, angles, n_permutations=24)
        assert a_b["nmi_excess"] > a_p["nmi_excess"]
        assert a_p["nmi_excess"] < 0.25


class TestShortCycles:
    def test_doubling_matches_times_two(self):
        for m in (9, 37, 111):
            orbit, length = doubling_orbit(1, m)
            assert multiplicative_orbit(2, 1, m) == tuple(orbit)
            assert length == len(orbit)

    def test_classic_short_cycles_mod9(self):
        assert multiplicative_orbit(4, 1, 9) == (1, 4, 7)
        assert orbit_loop_length((1, 4, 7), 4, 9) == 3
        # ×3 mod 9 collapses. It is not the 3-6-9 axis.
        assert multiplicative_orbit(3, 1, 9) == (1, 3, 0)
        assert orbit_loop_length((1, 3, 0), 3, 9) == 1
        assert TRINITY_CYCLE == (3, 6, 9)

    def test_known_lengths(self):
        assert multiplicative_orbit(3, 1, 13) == (1, 3, 9)
        assert len(multiplicative_orbit(3, 1, 31)) == 30
        assert len(multiplicative_orbit(4, 1, 31)) == 5
        assert len(multiplicative_orbit(4, 1, 7)) == 3
        assert orbit_loop_length(multiplicative_orbit(4, 1, 31), 4, 31) == 5

    def test_labels(self):
        times4 = [
            position_to_label(0.0, method="times4", step_index=i, modulus=9)
            for i in range(4)
        ]
        assert times4 == [1, 4, 7, 1]
        trinity = [
            position_to_label(0.0, method="trinity", step_index=i, modulus=37)
            for i in range(4)
        ]
        assert trinity == [3, 6, 9, 3]
        with pytest.raises(ValueError):
            position_to_label(0.0, method="times3", modulus=9)

    def test_modulus_must_be_positive(self):
        with pytest.raises(ValueError):
            multiplicative_orbit(3, 1, 0)


class TestShortCycleRank:
    def test_shape_and_shared_uniformity(self):
        moduli = (9, 13, 31)
        rows = short_cycle_resonance_rank(moduli, num_steps=60, n_permutations=6)
        assert len(rows) == len(moduli) * 2 * 4
        methods = {"vortex_cycle", "times3", "times4", "trinity"}
        for m in moduli:
            for mode in ("nine_over_pi", "m_over_pi"):
                block = [r for r in rows if r["modulus"] == m and r["step_mode"] == mode]
                assert {r["method"] for r in block} == methods
                assert {r["rank_exNMI"] for r in block} == {1, 2, 3, 4}
                assert {r["rank_progression"] for r in block} == {1, 2, 3, 4}
                assert len({r["angular_uniformity"] for r in block}) == 1
                top = min(block, key=lambda r: r["rank_progression"])
                assert top["label_progression"] == max(r["label_progression"] for r in block)
        # At m=9 the two step modes are the same arc.
        for method in methods:
            fixed = next(
                r for r in rows
                if r["modulus"] == 9 and r["method"] == method and r["step_mode"] == "nine_over_pi"
            )
            coupled = next(
                r for r in rows
                if r["modulus"] == 9 and r["method"] == method and r["step_mode"] == "m_over_pi"
            )
            assert fixed["step_radians"] == pytest.approx(coupled["step_radians"])
            assert fixed["nmi_excess"] == pytest.approx(coupled["nmi_excess"])
            assert fixed["label_progression"] == pytest.approx(coupled["label_progression"])
            assert fixed["nmi_excess_delta_vs_fixed"] == 0.0

    def test_periods_on_anchors(self):
        rows = short_cycle_resonance_rank((9, 13, 31), num_steps=24, n_permutations=4)
        by = {(r["modulus"], r["method"]): r for r in rows if r["step_mode"] == "nine_over_pi"}
        assert by[(9, "vortex_cycle")]["period"] == 6
        assert by[(9, "trinity")]["period"] == 3
        assert by[(9, "times3")]["period"] == 3
        assert by[(9, "times3")]["loop_length"] == 1
        assert by[(9, "times4")]["period"] == 3
        assert by[(9, "times4")]["loop_length"] == 3
        assert by[(13, "times3")]["period"] == 3
        assert by[(31, "times3")]["period"] == 30
        assert by[(31, "times4")]["period"] == 5
        assert 9 in SHORT_CYCLE_MODULI
        assert 3 not in SHORT_CYCLE_MODULI

    def test_angle_bin_control_beats_short_cycles(self):
        n = 300
        step = step_radians_for(13, "nine_over_pi")
        angles = circle_angles(n, step)
        bins = labels_for_orbit(n, step, method="angle_bin", modulus=13)
        a_b = label_angle_alignment(bins, angles, n_permutations=24)
        for method, mod in (("times3", 13), ("times4", 13), ("trinity", 9), ("doubling_cycle", 9)):
            labels = labels_for_orbit(n, step, method=method, modulus=mod)
            a = label_angle_alignment(labels, angles, n_permutations=24)
            assert a_b["nmi_excess"] > a["nmi_excess"]
            assert a["nmi_excess"] < 0.25
