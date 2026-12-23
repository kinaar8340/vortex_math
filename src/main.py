#!/usr/bin/env python3
"""
CLI entry point for vortex math unit-circle visualizations.

Examples
--------
    python src/main.py --plot-steps --num-steps 100
    python src/main.py --plot-steps -m 37 --step-mode m_over_pi
    python src/main.py --plot-steps -m 37 --method paired
    python src/main.py --sweep-moduli --step-mode m_over_pi --sweep-views circle,density,torus
    python src/main.py --sweep-moduli --extended
    python src/main.py --torus --steps 300
    python src/main.py --demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python src/main.py` without installing the package.
_SRC = Path(__file__).resolve().parent
_ROOT = _SRC.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

# Non-interactive backend when saving; switch if user wants to show windows.
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.analysis import format_metrics_table, metrics_sweep
from src.core import (
    CORE_MODULI,
    DEFAULT_LABEL_MODULUS,
    DEFAULT_STEP_RADIANS,
    FAMILY_37,
    FAMILY_111,
    PISANO_PRIMES,
    SHORT_CYCLE_MODULI,
    SUGGESTED_MODULI,
    digital_root,
    doubling_orbit,
    family_orbit_report,
    modulus_sweep_report,
    orbit_stats,
    pisano_resonance_rank,
    resonance_scan,
    short_cycle_resonance_rank,
    resolve_moduli,
    step_radians_for,
    vortex_doubling_sequence,
)
from src.visualize import (
    DEFAULT_ASSETS_DIR,
    animate_circle_steps,
    animate_torus_projection,
    generate_default_assets,
    plot_density_heatmap,
    plot_density_modulus_comparison,
    plot_family_comparison,
    plot_interactive_plotly,
    plot_modulus_comparison,
    plot_method_comparison_bars,
    plot_orbit_stats_bars,
    plot_paired_label_orbit,
    plot_rodin_coil,
    plot_shared_orbit_labels,
    plot_torus_modulus_comparison,
    plot_torus_projection,
    plot_unit_circle_with_steps,
    plot_vortex_flow_on_circle,
)


def _parse_explicit_step(value: str | None) -> float | None:
    """Parse --step if given; None means 'use step_mode'."""
    if value is None:
        return None
    v = value.strip().lower().replace(" ", "")
    if v in {"9/pi", "9/π", "default"}:
        return DEFAULT_STEP_RADIANS
    if v in {"m/pi", "m/π"}:
        return None  # signal: use m_over_pi via step_mode
    return float(value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Vortex math · unit circle stepped by 9/π radians",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--plot-steps",
        action="store_true",
        help="Scatter plot of stepped unit-circle points colored by vortex digit",
    )
    p.add_argument(
        "--vortex-flow",
        action="store_true",
        help="Side-by-side vortex star and stepped orbit",
    )
    p.add_argument(
        "--density",
        action="store_true",
        help="Angular / plane density of a long orbit",
    )
    p.add_argument(
        "--torus",
        action="store_true",
        help="3D toroidal projection of the stepped points",
    )
    p.add_argument(
        "--rodin-coil",
        action="store_true",
        help=(
            "Rodin-coil multi-winding on the torus. "
            "3-6-9 stations set the poloidal phases; point colors follow --method"
        ),
    )
    p.add_argument(
        "--animate-torus",
        action="store_true",
        help="Animate torus construction (point-by-point 9/π winding; default 1080p MP4)",
    )
    p.add_argument(
        "--animate",
        action="store_true",
        help="Animate progressive drawing of circle steps",
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help="Build Plotly interactive HTML (saved to assets/)",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Generate the key static visualizations into assets/",
    )
    p.add_argument("--num-steps", "--steps", type=int, default=100, dest="num_steps")
    p.add_argument(
        "--step",
        type=str,
        default=None,
        help="Explicit step in radians (float or '9/pi'). Overrides step-mode when set.",
    )
    p.add_argument(
        "--step-mode",
        type=str,
        default="nine_over_pi",
        choices=["nine_over_pi", "m_over_pi", "9_over_pi"],
        help=(
            "Geometric step policy: nine_over_pi (default, decoupled) or "
            "m_over_pi (couple winding rate to --modulus)"
        ),
    )
    p.add_argument(
        "--method",
        type=str,
        default="step_index",
        choices=[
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
        ],
        help="Angle/index → label mapping (paired = CRT digital_root × k%%m)",
    )
    p.add_argument(
        "--modulus",
        "-m",
        type=int,
        default=DEFAULT_LABEL_MODULUS,
        help=(
            "Labeling modulus (and m/π step when --step-mode m_over_pi). "
            "Try 7, 9, 13, 27, 37, 41, 111, 333."
        ),
    )
    p.add_argument(
        "--sweep-moduli",
        action="store_true",
        help=(
            "Print doubling-cycle structure and comparison plots for moduli "
            f"{list(SUGGESTED_MODULI)} (see --extended, --sweep-views)"
        ),
    )
    p.add_argument(
        "--extended",
        action="store_true",
        help="With --sweep-moduli: also include 7, 13, 27, 41",
    )
    p.add_argument(
        "--sweep-views",
        type=str,
        default="circle",
        help=(
            "Comma list of sweep figures: circle, density, torus, all. "
            "Example: circle,density,torus"
        ),
    )
    p.add_argument(
        "--paired-panel",
        action="store_true",
        help="Save dual-panel CRT plot (digital root | k%%m | packed) for --modulus",
    )
    p.add_argument(
        "--orbit-stats",
        action="store_true",
        help=(
            "Print quantitative orbit_stats for --modulus (and both step modes "
            "if --step-mode not forcing a single run). Use with --family-37 / "
            "--resonance-scan for tables."
        ),
    )
    p.add_argument(
        "--family-37",
        action="store_true",
        help=(
            "Dedicated 37-family analysis (37, 111, 333): stats under both step "
            "modes + circle and torus comparison figures"
        ),
    )
    p.add_argument(
        "--resonance-scan",
        action="store_true",
        help=(
            "Scan 111-related moduli (3,9,27,37,111,333) for label–angle "
            "alignment under both step modes; print NMI table and bar chart"
        ),
    )
    p.add_argument(
        "--pisano-scan",
        action="store_true",
        help=(
            "Rank Fibonacci residues mod primes against doubling and digital-root "
            f"labels on the same orbits ({list(PISANO_PRIMES)}). "
            "Scores exNMI, uniformity, and progression under 9/π and p/π."
        ),
    )
    p.add_argument(
        "--short-cycle-scan",
        action="store_true",
        help=(
            "Rank ×3, ×4, and the 3-6-9 axis against the 1-2-4-8-7-5 circuit "
            f"on shared 9/π and m/π orbits ({list(SHORT_CYCLE_MODULI)}). "
            "Scores exNMI and label progression."
        ),
    )
    p.add_argument(
        "--metrics-sweep",
        action="store_true",
        help=(
            "Print angular uniformity / label progression / symmetry_score "
            "table for core moduli (or --extended / --family-37 family). "
            "Primary comparable scores across m."
        ),
    )
    p.add_argument(
        "--n-sectors",
        type=int,
        default=12,
        help="Angular sectors for uniformity / purity metrics (default 12)",
    )
    p.add_argument(
        "--style",
        type=str,
        default="dark",
        choices=["dark", "light"],
    )
    p.add_argument("--save-gif", action="store_true", help="Save animation as GIF")
    p.add_argument("--save-mp4", action="store_true", help="Save animation as MP4")
    p.add_argument(
        "--interval",
        type=int,
        default=40,
        help="Animation frame interval in ms (circle anim; torus prefers --fps)",
    )
    p.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for torus / video export",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Animation frames (default: num_steps+hold for construct, 180 for spin)",
    )
    p.add_argument(
        "--resolution",
        type=str,
        default="1080p",
        help="Video resolution: 720p, 1080p (default), 1440p, 4k, 8k, or WIDTHxHEIGHT",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="construct",
        choices=["construct", "spin"],
        help="Torus anim: construct (build path) or spin (rotate finished orbit)",
    )
    p.add_argument(
        "--4k",
        dest="uhd_4k",
        action="store_true",
        help="Shorthand for --resolution 4k --save-mp4 (NVENC when available)",
    )
    p.add_argument(
        "--8k",
        dest="uhd_8k",
        action="store_true",
        help="Shorthand for --resolution 8k --save-mp4 (heavy; NVENC recommended)",
    )
    p.add_argument(
        "--encoder",
        type=str,
        default="auto",
        help="Video encoder: auto (prefer NVENC), h264_nvenc, hevc_nvenc, av1_nvenc, libx264",
    )
    p.add_argument(
        "--cq",
        type=int,
        default=18,
        help="NVENC CQ / x264 CRF quality (lower = better; 15–20 is excellent)",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path for a single figure/animation",
    )
    p.add_argument(
        "--assets-dir",
        type=str,
        default=str(DEFAULT_ASSETS_DIR),
        help="Directory for generated assets",
    )
    p.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively (needs GUI backend)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    assets = Path(args.assets_dir)
    assets.mkdir(parents=True, exist_ok=True)

    # If no action flags, run demo
    actions = any(
        [
            args.plot_steps,
            args.vortex_flow,
            args.density,
            args.torus,
            args.rodin_coil,
            args.animate_torus,
            args.animate,
            args.interactive,
            args.demo,
            args.sweep_moduli,
            args.paired_panel,
            args.orbit_stats,
            args.family_37,
            args.resonance_scan,
            args.metrics_sweep,
            args.pisano_scan,
            args.short_cycle_scan,
        ]
    )
    if not actions:
        args.demo = True

    modulus = int(args.modulus)
    if modulus <= 0:
        print("error: --modulus must be positive", file=sys.stderr)
        return 2

    # Normalize step mode aliases
    step_mode = args.step_mode.replace("-", "_")
    if step_mode == "9_over_pi":
        step_mode = "nine_over_pi"

    explicit = _parse_explicit_step(args.step)
    if args.step is not None and args.step.strip().lower().replace(" ", "") in {
        "m/pi",
        "m/π",
    }:
        step_mode = "m_over_pi"
        explicit = None

    step = step_radians_for(
        modulus=modulus,
        step_mode=step_mode,
        explicit=explicit,
    )

    print("Vortex Math Unit Circle")
    print(f"  step_mode = {step_mode}")
    print(f"  step = {step:.8f} rad  (9/π ≈ {DEFAULT_STEP_RADIANS:.8f})")
    print(f"  label modulus m = {modulus}")
    if step_mode == "nine_over_pi" and explicit is None:
        print("  note: geometry decoupled from m (labels only)")
    elif step_mode == "m_over_pi":
        print(f"  note: geometry coupled — Δθ = m/π = {modulus}/π")
    print(f"  method = {args.method}")
    print(f"  doubling cycle sample (m=9): {vortex_doubling_sequence(12)}")
    orbit_m, len_m = doubling_orbit(1, modulus)
    print(f"  ×2 orbit from 1 mod {modulus}: len={len_m}  prefix={orbit_m[:12]}")
    print(f"  digital_root(247) = {digital_root(247)}")
    print(f"  assets → {assets.resolve()}")

    if args.sweep_moduli:
        moduli = resolve_moduli(extended=args.extended)
        print("\n[sweep-moduli] Doubling structure (×2 on Z/mZ):")
        print(f"  moduli = {list(moduli)}")
        print(f"  step_mode = {step_mode}")
        print(f"  {'m':>6}  {'len_from_1':>10}  {'num_cycles':>10}  {'cycle_lengths'}")
        for row in modulus_sweep_report(moduli):
            print(
                f"  {row['modulus']:>6}  {row['length_from_1']:>10}  "
                f"{row['num_cycles']:>10}  {row['cycle_lengths']}"
            )

        views_raw = args.sweep_views.strip().lower()
        if views_raw == "all":
            views = {"circle", "density", "torus"}
        else:
            views = {v.strip() for v in views_raw.split(",") if v.strip()}

        tag = "m_over_pi" if step_mode == "m_over_pi" else "fixed9"
        if args.extended:
            tag += "_ext"

        if "circle" in views:
            out = (
                Path(args.out)
                if args.out and len(views) == 1
                else assets / f"modulus_comparison_{tag}.png"
            )
            fig = plot_modulus_comparison(
                moduli=moduli,
                num_steps=max(args.num_steps, 100),
                step=step if step_mode == "nine_over_pi" else None,
                step_mode=step_mode,
                method=args.method,
                style=args.style,
                save_path=out,
            )
            print(f"[sweep-moduli] circle comparison → {out}")
            if args.show:
                plt.show()
            else:
                plt.close(fig)

        if "density" in views:
            out_d = assets / f"modulus_density_{tag}.png"
            fig_d = plot_density_modulus_comparison(
                moduli=moduli,
                num_steps=max(args.num_steps, 1500),
                step_mode=step_mode,
                style=args.style,
                save_path=out_d,
            )
            print(f"[sweep-moduli] density comparison → {out_d}")
            if args.show:
                plt.show()
            else:
                plt.close(fig_d)

        if "torus" in views:
            out_t = assets / f"modulus_torus_{tag}.png"
            fig_t = plot_torus_modulus_comparison(
                moduli=moduli,
                num_steps=max(args.num_steps, 150),
                step_mode=step_mode,
                method=args.method,
                style=args.style,
                save_path=out_t,
            )
            print(f"[sweep-moduli] torus comparison → {out_t}")
            if args.show:
                plt.show()
            else:
                plt.close(fig_t)

    if args.paired_panel:
        out_p = Path(args.out) if args.out else assets / f"paired_labels_m{modulus}.png"
        fig_p = plot_paired_label_orbit(
            num_steps=max(args.num_steps, 120),
            step=step,
            modulus=modulus,
            style=args.style,
            save_path=out_p,
        )
        print(f"[paired-panel] saved → {out_p}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_p)

    def _print_orbit_table(rows: list[dict], heading: str) -> None:
        print(f"\n[{heading}]")
        hdr = (
            f"  {'m':>5}  {'mode':>12}  {'len×2':>6}  {'cyc':>4}  "
            f"{'unif':>5}  {'prog':>5}  {'sym':>5}  "
            f"{'NMI':>6}  {'exNMI':>6}  {'z':>5}  {'Δex':>6}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in rows:
            dex = r.get("nmi_excess_delta_vs_fixed", float("nan"))
            dex_s = f"{dex:6.3f}" if dex == dex else f"{'—':>6}"
            print(
                f"  {r['modulus']:>5}  {r['step_mode']:>12}  "
                f"{r['length_from_1']:>6}  {r['num_cycles']:>4}  "
                f"{r.get('angular_uniformity', float('nan')):>5.3f}  "
                f"{r.get('label_progression', float('nan')):>5.3f}  "
                f"{r.get('symmetry_score', float('nan')):>5.3f}  "
                f"{r['label_angle_nmi']:>6.3f}  "
                f"{r.get('nmi_excess', float('nan')):>6.3f}  "
                f"{r.get('nmi_z', float('nan')):>5.1f}  "
                f"{dex_s}"
            )
        print(
            "  legend: unif/prog/sym=geometry+label order; "
            "NMI=raw label–angle MI; exNMI=NMI−shuffle-null (fair lock); "
            "z=σ above null; Δex=exNMI(m/π)−exNMI(fixed)"
        )

    def _print_pisano_table(rows: list[dict]) -> None:
        print(
            "\n[pisano-scan] Fibonacci residues vs doubling and digital root "
            f"on shared orbits  n={rows[0]['num_steps'] if rows else '—'}"
        )
        hdr = (
            f"  {'p':>4}  {'mode':>12}  {'method':>15}  {'lab':>4}  "
            f"{'period':>6}  {'unif':>5}  {'prog':>5}  "
            f"{'exNMI':>7}  {'z':>6}  {'Δex':>7}  {'rk':>3}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in rows:
            dex = r.get("nmi_excess_delta_vs_fixed", float("nan"))
            print(
                f"  {r['modulus']:>4}  {r['step_mode']:>12}  {r['method']:>15}  "
                f"{r['label_modulus']:>4}  {r['period']:>6}  "
                f"{r['angular_uniformity']:>5.3f}  {r['label_progression']:>5.3f}  "
                f"{r['nmi_excess']:>+7.4f}  {r['nmi_z']:>6.2f}  "
                f"{dex:>+7.4f}  {r['rank_exNMI']:>3}"
            )
        print(
            "  legend: lab=label modulus; period=length of that labeling "
            "(π(p), ×2 from 1, 6, or 9); unif=angular uniformity (same across "
            "methods of one orbit); prog=label progression; "
            "exNMI=NMI−shuffle null; z=σ above null; "
            "Δex=exNMI(p/π)−exNMI(9/π); rk=rank by exNMI within the orbit"
        )

        print("\n[pisano-scan] rank by exNMI within each orbit (1 = strongest lock):")
        seen: list[tuple[int, str]] = []
        for r in rows:
            key = (int(r["modulus"]), str(r["step_mode"]))
            if key not in seen:
                seen.append(key)
        for p, mode in seen:
            block = [r for r in rows if r["modulus"] == p and r["step_mode"] == mode]
            block.sort(key=lambda r: r["rank_exNMI"])
            print(f"  p={p}  {mode}")
            for r in block:
                print(
                    f"    {r['rank_exNMI']}. {r['method']:<15}  "
                    f"exNMI={r['nmi_excess']:+.4f}  "
                    f"prog={r['label_progression']:.3f}  "
                    f"period={r['period']}"
                )

        coupled = [
            r for r in rows
            if r["step_mode"] == "m_over_pi" and r["method"] == "pisano"
        ]
        coupled.sort(key=lambda r: r["nmi_excess"], reverse=True)
        print("\n[pisano-scan] Pisano-only rank by exNMI under p/π:")
        for i, r in enumerate(coupled, 1):
            wall = r.get("wall_bound")
            wall_s = f"{wall}" if wall is not None else "—"
            print(
                f"  {i}. p={r['modulus']:>3}  π={r['period']:>3}  "
                f"Z={r['entry_point']}  π/Z={r['period_over_entry']}  "
                f"Wall={wall_s}  ×2len={r['doubling_length_from_1']}  "
                f"exNMI={r['nmi_excess']:+.4f}  z={r['nmi_z']:.2f}  "
                f"Δex={r['nmi_excess_delta_vs_fixed']:+.4f}  "
                f"prog={r['label_progression']:.3f}"
            )

    def _print_short_cycle_table(rows: list[dict]) -> None:
        print(
            "\n[short-cycle-scan] ×3, ×4, and 3-6-9 against 1-2-4-8-7-5 "
            f"on shared orbits  n={rows[0]['num_steps'] if rows else '—'}"
        )
        hdr = (
            f"  {'m':>4}  {'mode':>12}  {'method':>13}  {'period':>6}  "
            f"{'loop':>4}  {'unif':>5}  {'prog':>5}  "
            f"{'exNMI':>7}  {'z':>6}  {'Δex':>7}  {'rk':>3}  {'rp':>3}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in rows:
            dex = r.get("nmi_excess_delta_vs_fixed", float("nan"))
            print(
                f"  {r['modulus']:>4}  {r['step_mode']:>12}  {r['method']:>13}  "
                f"{r['period']:>6}  {r['loop_length']:>4}  "
                f"{r['angular_uniformity']:>5.3f}  {r['label_progression']:>5.3f}  "
                f"{r['nmi_excess']:>+7.4f}  {r['nmi_z']:>6.2f}  "
                f"{dex:>+7.4f}  {r['rank_exNMI']:>3}  {r['rank_progression']:>3}"
            )
        print(
            "  legend: period=tiled path length; loop=repeating tail "
            "(shorter when ×b collapses); unif shared across methods of one orbit; "
            "prog=label progression; exNMI=NMI−shuffle null; "
            "rk=rank by exNMI; rp=rank by progression"
        )

        print("\n[short-cycle-scan] rank by progression within each orbit (1 = most orderly):")
        seen: list[tuple[int, str]] = []
        for r in rows:
            key = (int(r["modulus"]), str(r["step_mode"]))
            if key not in seen:
                seen.append(key)
        for m, mode in seen:
            block = [r for r in rows if r["modulus"] == m and r["step_mode"] == mode]
            block.sort(key=lambda r: r["rank_progression"])
            print(f"  m={m}  {mode}")
            for r in block:
                print(
                    f"    {r['rank_progression']}. {r['method']:<13}  "
                    f"prog={r['label_progression']:.3f}  "
                    f"exNMI={r['nmi_excess']:+.4f}  "
                    f"period={r['period']}  loop={r['loop_length']}"
                )

        print("\n[short-cycle-scan] rank by exNMI within each m/π orbit:")
        for m, mode in seen:
            if mode != "m_over_pi":
                continue
            block = [r for r in rows if r["modulus"] == m and r["step_mode"] == mode]
            block.sort(key=lambda r: r["rank_exNMI"])
            print(f"  m={m}  {mode}")
            for r in block:
                print(
                    f"    {r['rank_exNMI']}. {r['method']:<13}  "
                    f"exNMI={r['nmi_excess']:+.4f}  z={r['nmi_z']:.2f}  "
                    f"prog={r['label_progression']:.3f}  period={r['period']}"
                )

    if args.orbit_stats and not (args.family_37 or args.resonance_scan):
        # Single-modulus both modes for a fair comparison
        rows = family_orbit_report(
            family=(modulus,),
            step_modes=("nine_over_pi", "m_over_pi"),
            num_steps=max(args.num_steps, 400),
            method=args.method,
        )
        # attach deltas
        by_mode = {r["step_mode"]: r for r in rows}
        if "nine_over_pi" in by_mode and "m_over_pi" in by_mode:
            by_mode["m_over_pi"]["nmi_delta_vs_fixed"] = (
                by_mode["m_over_pi"]["label_angle_nmi"]
                - by_mode["nine_over_pi"]["label_angle_nmi"]
            )
            by_mode["nine_over_pi"]["nmi_delta_vs_fixed"] = 0.0
            by_mode["m_over_pi"]["nmi_excess_delta_vs_fixed"] = (
                by_mode["m_over_pi"].get("nmi_excess", 0.0)
                - by_mode["nine_over_pi"].get("nmi_excess", 0.0)
            )
            by_mode["nine_over_pi"]["nmi_excess_delta_vs_fixed"] = 0.0
        _print_orbit_table(rows, f"orbit-stats m={modulus}")
        out_bar = assets / f"orbit_stats_m{modulus}_nmi.png"
        fig_b = plot_orbit_stats_bars(
            rows,
            metric="label_angle_nmi",
            style=args.style,
            save_path=out_bar,
            title=f"Raw label–angle NMI · m={modulus}",
        )
        print(f"[orbit-stats] raw NMI chart → {out_bar}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_b)

        out_ex = assets / f"orbit_stats_m{modulus}_nmi_excess.png"
        fig_e = plot_orbit_stats_bars(
            rows,
            metric="nmi_excess",
            style=args.style,
            save_path=out_ex,
            title=f"NMI excess (vs shuffle null) · m={modulus}",
        )
        print(f"[orbit-stats] NMI-excess chart → {out_ex}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_e)

        out_sym = assets / f"orbit_stats_m{modulus}_symmetry.png"
        fig_s = plot_orbit_stats_bars(
            rows,
            metric="symmetry_score",
            style=args.style,
            save_path=out_sym,
            title=f"Symmetry score · m={modulus}",
        )
        print(f"[orbit-stats] symmetry chart → {out_sym}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_s)

    if args.metrics_sweep:
        if args.family_37:
            moduli = FAMILY_37
            tag = "family37"
        elif args.extended:
            moduli = resolve_moduli(extended=True)
            tag = "extended"
        else:
            moduli = CORE_MODULI
            tag = "core"
        # Include method so angle_bin controls don't overwrite step_index charts
        tag = f"{tag}_{args.method}"
        n_steps = max(args.num_steps, 400)
        rows_m = metrics_sweep(
            moduli=moduli,
            step_modes=("nine_over_pi", "m_over_pi"),
            num_steps=n_steps,
            method=args.method,
            n_sectors=max(2, int(args.n_sectors)),
        )
        print(f"\n[metrics-sweep] moduli={list(moduli)}  n={n_steps}  method={args.method}")
        print(format_metrics_table(rows_m))

        # Rank by fair lock (nmi_excess) then by symmetry under m/π
        coupled = [r for r in rows_m if r["step_mode"] == "m_over_pi"]
        by_excess = sorted(
            coupled, key=lambda r: r.get("nmi_excess", 0.0), reverse=True
        )
        print("\n[metrics-sweep] rank by nmi_excess under m/π (fair label–geometry lock):")
        for i, r in enumerate(by_excess, 1):
            print(
                f"  {i}. m={r['modulus']:>4}  exNMI={r.get('nmi_excess', float('nan')):+.4f}  "
                f"NMI={r.get('nmi', float('nan')):.4f}  null={r.get('nmi_null_mean', float('nan')):.4f}  "
                f"z={r.get('nmi_z', float('nan')):.1f}  "
                f"sym={r['symmetry_score']:.4f}  prog={r['label_progression']:.4f}"
            )
        by_sym = sorted(coupled, key=lambda r: r["symmetry_score"], reverse=True)
        print("\n[metrics-sweep] rank by symmetry_score under m/π:")
        for i, r in enumerate(by_sym, 1):
            print(
                f"  {i}. m={r['modulus']:>4}  sym={r['symmetry_score']:.4f}  "
                f"unif={r['angular_uniformity']:.4f}  "
                f"prog={r['label_progression']:.4f}  "
                f"exNMI={r.get('nmi_excess', float('nan')):+.4f}"
            )

        out_sym = assets / f"metrics_symmetry_{tag}.png"
        fig_s = plot_orbit_stats_bars(
            rows_m,
            metric="symmetry_score",
            style=args.style,
            save_path=out_sym,
            title=f"Symmetry score · {tag} · method={args.method}",
        )
        print(f"[metrics-sweep] symmetry chart → {out_sym}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_s)

        out_u = assets / f"metrics_uniformity_{tag}.png"
        fig_u = plot_orbit_stats_bars(
            rows_m,
            metric="angular_uniformity",
            style=args.style,
            save_path=out_u,
            title=f"Angular uniformity · {tag}",
        )
        print(f"[metrics-sweep] uniformity chart → {out_u}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_u)

        out_p = assets / f"metrics_progression_{tag}.png"
        fig_p = plot_orbit_stats_bars(
            rows_m,
            metric="label_progression",
            style=args.style,
            save_path=out_p,
            title=f"Label progression · {tag}",
        )
        print(f"[metrics-sweep] progression chart → {out_p}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_p)

        out_ex = assets / f"metrics_nmi_excess_{tag}.png"
        fig_ex = plot_orbit_stats_bars(
            rows_m,
            metric="nmi_excess",
            style=args.style,
            save_path=out_ex,
            title=f"NMI excess vs shuffle null · {tag}",
        )
        print(f"[metrics-sweep] NMI-excess chart → {out_ex}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_ex)

    if args.family_37:
        n_stats = max(args.num_steps, 400)
        rows = family_orbit_report(
            family="37",
            step_modes=("nine_over_pi", "m_over_pi"),
            num_steps=n_stats,
            method=args.method,
        )
        by_key = {(r["modulus"], r["step_mode"]): r for r in rows}
        for m in FAMILY_37:
            fixed = by_key.get((m, "nine_over_pi"))
            coupled = by_key.get((m, "m_over_pi"))
            if fixed and coupled:
                coupled["nmi_delta_vs_fixed"] = (
                    coupled["label_angle_nmi"] - fixed["label_angle_nmi"]
                )
                fixed["nmi_delta_vs_fixed"] = 0.0
                coupled["nmi_excess_delta_vs_fixed"] = (
                    coupled.get("nmi_excess", 0.0) - fixed.get("nmi_excess", 0.0)
                )
                fixed["nmi_excess_delta_vs_fixed"] = 0.0
        _print_orbit_table(rows, "family-37 orbit stats")

        out_c = assets / "family_37_circle.png"
        fig_c = plot_family_comparison(
            family=FAMILY_37,
            num_steps=max(args.num_steps, 120),
            method=args.method,
            style=args.style,
            view="circle",
            save_path=out_c,
        )
        print(f"[family-37] circle comparison → {out_c}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_c)

        out_t = assets / "family_37_torus.png"
        fig_t = plot_family_comparison(
            family=FAMILY_37,
            num_steps=max(args.num_steps, 150),
            method=args.method,
            style=args.style,
            view="torus",
            save_path=out_t,
        )
        print(f"[family-37] torus comparison → {out_t}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_t)

        out_bar = assets / "family_37_nmi.png"
        fig_b = plot_orbit_stats_bars(
            rows,
            metric="label_angle_nmi",
            style=args.style,
            save_path=out_bar,
            title="37-family · raw NMI (fixed 9/π vs m/π)",
        )
        print(f"[family-37] raw NMI bars → {out_bar}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_b)

        out_ex = assets / "family_37_nmi_excess.png"
        fig_ex = plot_orbit_stats_bars(
            rows,
            metric="nmi_excess",
            style=args.style,
            save_path=out_ex,
            title="37-family · NMI excess vs shuffle null (fair lock)",
        )
        print(f"[family-37] NMI-excess bars → {out_ex}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_ex)

        out_sym = assets / "family_37_symmetry.png"
        fig_s = plot_orbit_stats_bars(
            rows,
            metric="symmetry_score",
            style=args.style,
            save_path=out_sym,
            title="37-family · symmetry score (0.6·unif + 0.4·prog)",
        )
        print(f"[family-37] symmetry bars → {out_sym}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_s)

        out_len = assets / "family_37_return.png"
        fig_r = plot_orbit_stats_bars(
            rows,
            metric="best_return_dist",
            style=args.style,
            save_path=out_len,
            title="37-family · best geometric near-return distance (lower ⇒ closer)",
        )
        print(f"[family-37] return-distance bars → {out_len}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_r)

        # Also print focused metrics table for the family
        print("\n[family-37] practical metrics (uniformity / progression / symmetry):")
        print(
            format_metrics_table(
                [
                    {
                        "modulus": r["modulus"],
                        "step_mode": r["step_mode"],
                        "angular_uniformity": r["angular_uniformity"],
                        "label_progression": r["label_progression"],
                        "sector_purity": r["sector_purity"],
                        "symmetry_score": r["symmetry_score"],
                    }
                    for r in rows
                ]
            )
        )

    if args.resonance_scan:
        n_stats = max(args.num_steps, 600)
        rows = resonance_scan(
            moduli=FAMILY_111,
            num_steps=n_stats,
            method=args.method,
        )
        _print_orbit_table(rows, "resonance-scan (FAMILY_111)")

        # Rank by fair lock (nmi_excess), then show raw NMI for comparison
        coupled = [r for r in rows if r["step_mode"] == "m_over_pi"]
        by_excess = sorted(
            coupled, key=lambda r: r.get("nmi_excess", 0.0), reverse=True
        )
        print(
            "\n[resonance-scan] rank by nmi_excess under m/π "
            "(fair label–geometry lock; higher ⇒ stronger than chance):"
        )
        for i, r in enumerate(by_excess, 1):
            print(
                f"  {i}. m={r['modulus']:>4}  exNMI={r.get('nmi_excess', float('nan')):+.4f}  "
                f"NMI={r['label_angle_nmi']:.4f}  null={r.get('nmi_null_mean', float('nan')):.4f}  "
                f"z={r.get('nmi_z', float('nan')):.1f}  "
                f"Δex={r.get('nmi_excess_delta_vs_fixed', float('nan')):+.4f}  "
                f"prog={r.get('label_progression', float('nan')):.3f}  "
                f"×2len={r['length_from_1']}"
            )
        by_raw = sorted(coupled, key=lambda r: r["label_angle_nmi"], reverse=True)
        print("\n[resonance-scan] rank by raw NMI under m/π (cardinality-biased):")
        for i, r in enumerate(by_raw, 1):
            print(
                f"  {i}. m={r['modulus']:>4}  NMI={r['label_angle_nmi']:.4f}  "
                f"exNMI={r.get('nmi_excess', float('nan')):+.4f}"
            )

        method_tag = args.method
        out_bar = assets / f"resonance_scan_111_nmi_{method_tag}.png"
        fig_b = plot_orbit_stats_bars(
            rows,
            metric="label_angle_nmi",
            style=args.style,
            save_path=out_bar,
            title=f"111-family · raw NMI · method={method_tag}",
        )
        print(f"[resonance-scan] raw NMI chart → {out_bar}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_b)

        out_ex = assets / f"resonance_scan_111_nmi_excess_{method_tag}.png"
        fig_ex = plot_orbit_stats_bars(
            rows,
            metric="nmi_excess",
            style=args.style,
            save_path=out_ex,
            title=f"111-family · NMI excess · method={method_tag}",
        )
        print(f"[resonance-scan] NMI-excess chart → {out_ex}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_ex)

        out_c = assets / f"resonance_scan_111_circle_{method_tag}.png"
        fig_c = plot_family_comparison(
            family=FAMILY_111,
            num_steps=max(args.num_steps, 100),
            method=args.method,
            style=args.style,
            view="circle",
            save_path=out_c,
        )
        print(f"[resonance-scan] family circle → {out_c}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_c)

    if args.pisano_scan:
        n_stats = max(args.num_steps, 600)
        rows = pisano_resonance_rank(PISANO_PRIMES, num_steps=n_stats)
        _print_pisano_table(rows)

        out_ex = assets / "pisano_scan_nmi_excess.png"
        fig_ex = plot_method_comparison_bars(
            rows,
            metric="nmi_excess",
            style=args.style,
            save_path=out_ex,
            title="Pisano scan · exNMI by label method",
        )
        print(f"[pisano-scan] exNMI chart → {out_ex}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_ex)

        out_orbit = assets / "pisano_scan_37_shared_orbit.png"
        fig_o = plot_shared_orbit_labels(
            prime=37,
            num_steps=min(n_stats, 180),
            style=args.style,
            save_path=out_orbit,
        )
        print(f"[pisano-scan] shared orbit p=37 → {out_orbit}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_o)

    if args.short_cycle_scan:
        n_stats = max(args.num_steps, 600)
        rows = short_cycle_resonance_rank(SHORT_CYCLE_MODULI, num_steps=n_stats)
        _print_short_cycle_table(rows)

        out_ex = assets / "short_cycle_scan_nmi_excess.png"
        fig_ex = plot_method_comparison_bars(
            rows,
            metric="nmi_excess",
            style=args.style,
            save_path=out_ex,
            title="Short cycles · exNMI by label method",
            x_label="modulus m",
            coupled_title="m/π coupled",
        )
        print(f"[short-cycle-scan] exNMI chart → {out_ex}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_ex)

        out_prog = assets / "short_cycle_scan_progression.png"
        fig_p = plot_method_comparison_bars(
            rows,
            metric="label_progression",
            style=args.style,
            save_path=out_prog,
            title="Short cycles · label progression",
            x_label="modulus m",
            coupled_title="m/π coupled",
        )
        print(f"[short-cycle-scan] progression chart → {out_prog}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_p)

        out_orbit = assets / "short_cycle_scan_13_shared_orbit.png"
        fig_o = plot_shared_orbit_labels(
            prime=13,
            num_steps=min(n_stats, 180),
            style=args.style,
            save_path=out_orbit,
            panels=(
                ("doubling_cycle", 9, "1-2-4-8-7-5"),
                ("times3", 13, "×3 mod 13"),
                ("times4", 13, "×4 mod 13"),
                ("trinity", 9, "3-6-9"),
            ),
            suptitle="Shared orbit at m=13 · ×3 is the short cycle 1-3-9",
        )
        print(f"[short-cycle-scan] shared orbit m=13 → {out_orbit}")
        if args.show:
            plt.show()
        else:
            plt.close(fig_o)

    if args.demo:
        print("\n[demo] Generating default assets…")
        paths = generate_default_assets(assets)
        for name, path in paths.items():
            print(f"  {name}: {path}")

    if args.plot_steps:
        if args.out:
            out = Path(args.out)
        else:
            parts = [f"m{modulus}"]
            if step_mode == "m_over_pi":
                parts.append("step_m_over_pi")
            if args.method != "step_index":
                parts.append(args.method)
            if modulus == DEFAULT_LABEL_MODULUS and step_mode == "nine_over_pi" and args.method == "step_index":
                out = assets / "unit_circle_steps.png"
            else:
                out = assets / f"unit_circle_steps_{'_'.join(parts)}.png"
        fig = plot_unit_circle_with_steps(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            style=args.style,
            save_path=out,
        )
        print(f"[plot-steps] saved → {out}")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    if args.vortex_flow:
        out = Path(args.out) if args.out else assets / "vortex_flow.png"
        fig = plot_vortex_flow_on_circle(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            style=args.style,
            save_path=out,
        )
        print(f"[vortex-flow] saved → {out}")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    if args.density:
        out = Path(args.out) if args.out else assets / "density_heatmap.png"
        fig = plot_density_heatmap(
            num_steps=max(args.num_steps, 500),
            step=step,
            style=args.style,
            save_path=out,
        )
        print(f"[density] saved → {out}")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    if args.torus:
        out = Path(args.out) if args.out else assets / f"torus_projection_m{modulus}.png"
        if args.out is None and modulus == DEFAULT_LABEL_MODULUS:
            out = assets / "torus_projection.png"
        fig = plot_torus_projection(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            style=args.style,
            save_path=out,
        )
        print(f"[torus] saved → {out}")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    if args.rodin_coil:
        out = Path(args.out) if args.out else assets / "rodin_coil_torus.png"
        fig = plot_rodin_coil(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            style=args.style,
            save_path=out,
        )
        print(f"[rodin-coil] saved → {out}")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    if args.animate_torus:
        resolution = args.resolution
        if args.uhd_8k:
            resolution = "8k"
        elif args.uhd_4k:
            resolution = "4k"

        # Default is 1080p MP4; GIF only when explicitly requested
        want_mp4 = not args.save_gif or args.save_mp4 or args.uhd_4k or args.uhd_8k
        if args.save_gif and not (args.uhd_4k or args.uhd_8k or args.save_mp4):
            want_mp4 = False

        if args.out:
            out = Path(args.out)
        elif want_mp4:
            tag = resolution or "1080p"
            out = assets / f"torus_{tag}.mp4"
        else:
            out = assets / "torus_construct.gif"

        print(
            f"[animate-torus] mode={args.mode} steps={args.num_steps} "
            f"fps={args.fps} resolution={resolution} encoder={args.encoder} m={modulus}"
        )
        print(
            "  sequence: (1) construct all steps → "
            "(2) short hold → (3) accelerate-rotate 10s"
        )
        anim = animate_torus_projection(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            style=args.style,
            frames=args.frames,
            fps=args.fps,
            resolution=resolution,
            encoder=args.encoder,
            cq=args.cq,
            mode=args.mode,
            rotate_seconds=10.0,
            save_path=out,
        )
        print(f"[animate-torus] saved → {out}")
        if args.show:
            plt.show()
        else:
            plt.close(anim._fig)  # type: ignore[attr-defined]

    if args.animate:
        # Keep a reference so the animation is not GC'd before save
        anim = animate_circle_steps(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            interval=args.interval,
            style=args.style,
            save_gif=args.save_gif or not args.save_mp4,
            save_mp4=args.save_mp4,
            save_path=Path(args.out) if args.out else None,
            assets_dir=assets,
        )
        print("[animate] done")
        if args.show:
            plt.show()
        else:
            plt.close(anim._fig)  # type: ignore[attr-defined]

    if args.interactive:
        out = Path(args.out) if args.out else assets / "interactive_circle.html"
        plot_interactive_plotly(
            num_steps=args.num_steps,
            step=step,
            method=args.method,
            modulus=modulus,
            save_html=out,
        )
        print(f"[interactive] open in browser → {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
