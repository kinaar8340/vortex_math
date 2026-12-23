# Research note: Short cycles on the same orbits

**Project:** [`vortex_math`](https://github.com/kinaar8340/vortex_math)
**Status:** Scan complete at `n = 600`; the two nonnegative `m/π` cells were rechecked at `n = 2000` and `n = 5000`
**Companions:** [`RESEARCH_NOTE_pisano.md`](RESEARCH_NOTE_pisano.md), [`RESEARCH_NOTE_moduli.md`](RESEARCH_NOTE_moduli.md)

---

## Question

Do the short modular orbits `×3` and `×4`, and the explicit `3-6-9` axis, wind more orderly or lock angles more strongly than the `1-2-4-8-7-5` circuit on the same geometric orbit?

The Pisano scan already showed the long even periods mixing, while the short `×2` orbits kept the higher progression. This note ranks the other small-base powers on that same pair of metrics.

Locking means excess normalized mutual information (exNMI): observed label–angle NMI minus the mean NMI of a label shuffle with the same marginals. Progression is the fraction of successive label steps, after sorting by angle, that share the dominant sign. Uniformity is a property of the angles alone.

---

## Setup

| Piece | Choice |
|-------|--------|
| Moduli | `9, 7, 11, 13, 19, 29, 31, 37, 41` |
| Left out | `m = 3`. `×4 mod 3` is a fixed point, and a constant label scores progression `1` |
| Geometry | `θ_k = k · Δθ mod 2π`, `Δθ = 9/π` or `Δθ = m/π` |
| Circuit | `1-2-4-8-7-5`, the `×2` orbit at modulus 9, drawn on every orbit |
| `×3` / `×4` | orbit of `1` under `x → b x (mod m)`, tiled by step index |
| `3-6-9` axis | `(3, 6, 9)`, step 0 → 3, independent of `m` |
| Sample | `n = 600`, 40 label shuffles, 12 angular sectors (18 angle bins inside the NMI) |

One orbit is built per `(m, step mode)`. The four labelings are scored on those same angles. Uniformity therefore matches across a row. At `m = 9` the two step modes are the same arc `9/π`, so the two rows match.

`×3 mod 9` is the path `(1, 3, 0)`. Residue `9` is `0`. The multiplicative loop is the fixed point at `0` (loop length 1). The coloring tiles that path, so the label sequence still has period 3: `1, 3, 0, 1, 3, 0, …`. The `3-6-9` axis is a separate labeling. It is not multiplication by 3.

Reproduce:

```bash
python src/main.py --short-cycle-scan --num-steps 600
```

---

## Algebra

Path length is the walk from 1 until a residue repeats. Loop length is the repeating tail. A pure cycle has loop length equal to the path. The collapsed `×3` path at `m = 9` is the exception in this set.

| m | ×2 length | ×3 from 1 | ×3 len (loop) | ×4 from 1 | ×4 len (loop) |
|---|-----------|-----------|---------------|-----------|---------------|
| 9 | 6 | `(1, 3, 0)` | 3 (1) | `(1, 4, 7)` | 3 (3) |
| 7 | 3 | `(1, 3, 2, 6, 4, 5)` | 6 (6) | `(1, 4, 2)` | 3 (3) |
| 11 | 10 | `(1, 3, 9, 5, 4)` | 5 (5) | `(1, 4, 5, 9, 3)` | 5 (5) |
| 13 | 12 | `(1, 3, 9)` | 3 (3) | `(1, 4, 3, 12, 9, 10)` | 6 (6) |
| 19 | 18 | full units group | 18 (18) | `(1, 4, 16, 7, 9, 17, 11, 6, 5)` | 9 (9) |
| 29 | 28 | full units group | 28 (28) | order of 4 | 14 (14) |
| 31 | 5 | full units group | 30 (30) | `(1, 4, 16, 2, 8)` | 5 (5) |
| 37 | 36 | order of 3 | 18 (18) | order of 4 | 18 (18) |
| 41 | 20 | order of 3 | 8 (8) | order of 4 | 10 (10) |

The axis is `(3, 6, 9)` on every row, period 3, loop 3. `m = 13` is the short-cycle showcase: `×3` is `(1, 3, 9)` and `×4` has the same length as the circuit. `m = 31` runs the other way: `×3` has length 30 and `×4` has length 5.

---

## exNMI and progression at n = 600

Under fixed `9/π` the angles do not depend on `m`, and a step-index coloring of period `T` partitions the steps as `k mod T`. NMI is invariant to renaming those classes, so two labelings with the same tiled period share exNMI. The circuit and the axis are themselves constant across the family:

| Label | Period | exNMI | z | Progression |
|-------|--------|-------|---|-------------|
| `3-6-9` axis | 3 | −0.0089 | −3.2 | 0.667 |
| `1-2-4-8-7-5` | 6 | −0.0238 | −6.5 | 0.500 |

Every other period-3 coloring lands on the axis row, including the collapsed path `(1, 3, 0)` once it is tiled. Every other period-6 coloring lands on the circuit row (`×3` at `m = 7`, `×4` at `m = 13`).

`×3` and `×4` move with the modulus:

| m | ×3 period | ×3 prog | ×3 exNMI | ×4 period | ×4 prog | ×4 exNMI |
|---|-----------|---------|----------|-----------|---------|----------|
| 9 | 3 | 0.667 | −0.0089 | 3 | 0.667 | −0.0089 |
| 7 | 6 | 0.500 | −0.0238 | 3 | 0.667 | −0.0089 |
| 11 | 5 | 0.600 | −0.0194 | 5 | 0.600 | −0.0194 |
| 13 | 3 | 0.667 | −0.0089 | 6 | 0.500 | −0.0238 |
| 19 | 18 | 0.502 | −0.0718 | 9 | 0.556 | −0.0227 |
| 29 | 28 | 0.500 | −0.0915 | 14 | 0.502 | −0.0595 |
| 31 | 30 | 0.505 | −0.0439 | 5 | 0.523 | −0.0194 |
| 37 | 18 | 0.503 | −0.0718 | 18 | 0.502 | −0.0718 |
| 41 | 8 | 0.500 | −0.0339 | 10 | 0.500 | −0.0455 |

Progression follows the period, with one split inside a period. Period 3 is 0.667. Period 5 is 0.600 for both orbits at `m = 11`, and 0.523 for `×4 mod 31` (`1, 4, 16, 2, 8`). Those three period-5 rows still share exNMI `−0.0194`. Period 9 (`×4 mod 19`) is 0.556. Periods 6, 8, 10, 14, 18, 28, and 30 sit in 0.500–0.505, the same band as the circuit. The numeric sequence can move progression inside a period. It does not move exNMI.

The long rows are the mixed ones. `×3` at `m = 29` (period 28) is the most negative cell under `9/π`, `−0.0915` (`z = −12.3`). Both period-18 orbits (`×3` at 19 and 37, `×4` at 37) sit at `−0.0718` (`z = −10.4`). A long deterministic coloring of an irrational rotation fills angle bins more evenly than a shuffle of the same labels, so the excess goes down. Raw NMI does the opposite. None of the `9/π` cells are positive.

Angular uniformity under `9/π` is `0.984` on every row.

Under coupled `m/π` the angles change with `m`, so the same label sequence can score differently:

| m | unif | axis prog | axis exNMI | ×3 exNMI | ×4 exNMI | circuit exNMI |
|---|------|-----------|------------|----------|----------|---------------|
| 9 | 0.984 | 0.667 | −0.0089 | −0.0089 | −0.0089 | −0.0238 |
| 7 | 0.980 | 0.656 | −0.0070 | −0.0201 | −0.0070 | −0.0201 |
| 11 | 0.979 | 0.667 | −0.0093 | −0.0195 | −0.0195 | −0.0238 |
| 13 | 0.962 | 0.667 | −0.0088 | −0.0088 | −0.0231 | −0.0231 |
| 19 | 0.975 | 0.667 | −0.0084 | −0.0196 | **+0.0247** | −0.0235 |
| 29 | 0.984 | 0.667 | **+0.0017** | −0.1144 | −0.0626 | −0.0130 |
| 31 | 0.986 | 0.665 | −0.0097 | −0.0659 | −0.0179 | −0.0191 |
| 37 | 0.918 | 0.574 | −0.0097 | −0.0726 | −0.0726 | −0.0126 |
| 41 | 0.967 | 0.667 | −0.0098 | −0.0329 | −0.0418 | −0.0226 |

The axis leads progression on every modulus. At `m = 13`, `×3 = (1, 3, 9)` ties it at 0.667 under both steps, and `×4` (length 6) ties the circuit at 0.500. At `m = 37` the axis lead shrinks to 0.574. Uniformity there is 0.918 in every column. The shared-orbit figure at `m = 13` shows the same kind of gap structure in the lower row, identical across the four labels: the gaps are the step `m/π`.

Two cells are nonnegative. `×4` at `m = 19` under `19/π` is `+0.0247` (`z = 4.14`) on a period-9 coloring whose progression is only 0.528. The axis at `m = 29` under `29/π` is `+0.0017` (`z = 0.61`), inside the noise of the shuffle null. The deepest negative cell in the whole scan is `×3` at `m = 29` under `29/π`, `−0.1144` (`z = −17.1`), period 28.

### The nonnegative cells at longer n

The same two orbits, rescored with `label_angle_alignment` (18 angle bins, 40 shuffles, seed 0). The `n = 600` column matches the scan.

| Orbit | label | n = 600 | n = 2000 | n = 5000 |
|-------|-------|---------|----------|----------|
| `m = 19`, `19/π` | ×4 | +0.0247 | −0.0064 | −0.0043 |
| `m = 29`, `29/π` | 3-6-9 | +0.0017 | −0.0027 | −0.0011 |

The `m = 19` excess changes sign by `n = 2000` (`z = −4.7`) and is still negative at `n = 5000` (`z = −8.1`). The same `×4` coloring under `9/π` is negative at all three lengths (`−0.0227`, `−0.0041`, `−0.0045`). The period-3 excess under `9/π` and the circuit excess under `9/π` stay negative and move toward zero (`−0.0089 → −0.0012`, and `−0.0238 → −0.0030`). The positive cell is a finite-sample alignment of a short label period with `m/π`. It closes once the orbit has wrapped. The same signature showed up in the Pisano `p/π` spikes.

---

## Takeaway

> Under `9/π` the tiled period organizes both scores. Every period-3 coloring in this scan — the `3-6-9` axis, `×4` where the order of 4 is 3, and `×3` where the order of 3 is 3, including the collapsed path `(1, 3, 0)` tiled as period 3 — sits at progression 0.667 and exNMI −0.0089. The length-6 circuit sits at progression 0.500 and exNMI −0.0238, and the other period-6 orbits land on those same two numbers.
>
> Orbits of period 8 and longer stay near progression 0.50, except `×4 mod 19` (period 9) at 0.556. The most negative cell is the largest label set: `×3 mod 29` (period 28) is −0.0915 under `9/π` and −0.1144 under `29/π`. Equal periods share exNMI. Progression can still split inside a period (`×4 mod 31` is 0.523 against 0.600 for the period-5 orbits at `m = 11`), and it stays above the circuit whenever the tiled period is shorter than 6.
>
> None of these labelings lock the circle. The one clearly positive cell, `×4 mod 19` under `19/π` at +0.0247 (`z = 4.14`, `n = 600`), is −0.0064 at `n = 2000` and −0.0043 at `n = 5000`. The axis excess of +0.0017 at `m = 29` is inside the shuffle noise and is negative at both longer lengths.
>
> Under `m/π` the `3-6-9` axis still leads progression on every modulus in the set. At `m = 37` that lead shrinks to 0.574, on the orbit whose uniformity drops to 0.918. The gaps are the step `37/π`, shared by every label on the row.
>
> `angle_bin` remains the labeling that locks. `×3`, `×4`, and the `3-6-9` axis join the circuit on the step-index side of the three-layer split.

---

## Figures

- `assets/short_cycle_scan_nmi_excess.png` — exNMI by modulus and label, `9/π` beside `m/π`
- `assets/short_cycle_scan_progression.png` — label progression on the same rows
- `assets/short_cycle_scan_13_shared_orbit.png` — one orbit at `m = 13`, circuit / `×3` / `×4` / `3-6-9`, both steps. `×3` there is the short cycle `1-3-9`

![exNMI by label method](../assets/short_cycle_scan_nmi_excess.png)

![Label progression](../assets/short_cycle_scan_progression.png)

![Shared orbit at m=13](../assets/short_cycle_scan_13_shared_orbit.png)

---

## Implementation map

| Path | Role |
|------|------|
| `src/core.py` | `multiplicative_orbit`, `TRINITY_CYCLE`, mappings `times3`, `times4`, `trinity`, `short_cycle_resonance_rank` |
| `src/main.py` | `--short-cycle-scan` |
| `src/visualize.py` | `plot_method_comparison_bars`, `plot_shared_orbit_labels` |
| `tests/test_core.py` | Path and loop algebra, shared-orbit rank shape, `angle_bin` control above the short-cycle labels |

The progression rank is computed and printed. Tests do not hard-code which short cycle wins it. `orbit_stats`, `resonance_scan`, and `pisano_resonance_rank` are unchanged. This scan is a sibling.

---

## What this note is not

- Not a claim that a short cycle locks labels to angles.
- Not a claim that the `3-6-9` axis is the orbit of multiplication by 3. At modulus 9 that orbit is `(1, 3, 0)`.
- Not a change to the `angle_bin` control, the sector count, the score weights, or the shuffle null.

Educational / exploratory use. See repo `LICENSE`.
