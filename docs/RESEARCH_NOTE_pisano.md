# Research note: Pisano residues on the same orbits

**Project:** [`vortex_math`](https://github.com/kinaar8340/vortex_math)
**Status:** Scan complete at `n = 600`; the three positive cells were rechecked at `n = 2000` and `n = 5000`
**Companion:** [`RESEARCH_NOTE_moduli.md`](RESEARCH_NOTE_moduli.md)

---

## Question

Do the even Pisano periods `π(p)`, and the Wall divisor law those periods obey, produce stronger or weaker angle–label locking than the doubling labels and the digital-root labels on the same geometric orbit?

Locking here means excess normalized mutual information (exNMI): observed label–angle NMI minus the mean NMI of a label shuffle with the same marginals. Progression is the separate question of whether labels wind in order once points are sorted by angle. Uniformity is a property of the angles alone.

---

## Setup

| Piece | Choice |
|-------|--------|
| Primes | `3, 7, 11, 13, 19, 29, 31, 37, 41` (both Wall classes; `2` and `5` are computed and kept out of the rank set) |
| Geometry | `θ_k = k · Δθ mod 2π`, `Δθ = 9/π` or `Δθ = p/π` |
| Pisano label | `F_k mod p`, `F_0 = 0`, `F_1 = 1` |
| Doubling label | `×2` orbit from 1 on `ℤ/pℤ` |
| Classic circuit | `1-2-4-8-7-5`, the `×2` orbit at modulus 9, drawn on the same angles |
| Digital root | digital root of the step index, step 0 → 9, also on those angles |
| Sample | `n = 600`, 40 label shuffles, 12 angular sectors |

One orbit is built per `(p, step mode)`. The four labelings are scored on those same angles. Uniformity therefore matches across a row; only progression and exNMI can differ.

Reproduce:

```bash
python src/main.py --pisano-scan --num-steps 600
```

---

## Algebra

For an odd prime `p ≠ 5`, Wall’s law says `π(p)` divides `p − 1` when `(5/p) = +1` (`p ≡ ±1 mod 5`), and divides `2(p + 1)` when `(5/p) = −1`. On this set the period is even and `π(p) / Z(p) ∈ {1, 2, 4}`, where `Z(p)` is the entry point (first positive index with `F_k ≡ 0`).

| p | (5/p) | Wall bound | π(p) | Z(p) | π/Z | ×2 length from 1 |
|---|-------|------------|------|------|-----|------------------|
| 3 | −1 | 8 | 8 | 4 | 2 | 2 |
| 7 | −1 | 16 | 16 | 8 | 2 | 3 |
| 11 | +1 | 10 | 10 | 10 | 1 | 10 |
| 13 | −1 | 28 | 28 | 7 | 4 | 12 |
| 19 | +1 | 18 | 18 | 18 | 1 | 18 |
| 29 | +1 | 28 | 14 | 14 | 1 | 28 |
| 31 | +1 | 30 | 30 | 30 | 1 | 5 |
| 37 | −1 | 76 | 76 | 19 | 4 | 36 |
| 41 | +1 | 40 | 40 | 20 | 2 | 20 |

`37` is the long Pisano period: `π(37) = 76` fills the Wall bound, while the doubling orbit from 1 has length 36. `29` runs the other way: `π(29) = 14` and the doubling orbit has length 28. `11` and `19` have equal lengths. The even period and the divisor law hold on every row. They do not line up with the doubling length.

`π(2) = 3` is odd. `π(5) = 20` is the discriminant prime. Wall’s split is not applied to either, or to composites (`π(9) = 24` is computed the same way).

---

## exNMI at n = 600

Under fixed `9/π` the modulus-9 labels do not depend on `p`, and the angles do not either. They are constant across the family:

| Label | exNMI | z |
|-------|-------|---|
| `1-2-4-8-7-5` | −0.024 | −6.5 |
| digital root | −0.023 | −4.6 |

Pisano and the `×2` orbit at `p` move with the prime:

| p | π(p) | ×2 len | Pisano exNMI | ×2 exNMI |
|---|------|--------|--------------|----------|
| 3 | 8 | 2 | −0.010 | −0.005 |
| 7 | 16 | 3 | −0.028 | −0.009 |
| 11 | 10 | 10 | −0.030 | −0.046 |
| 13 | 28 | 12 | −0.030 | −0.056 |
| 19 | 18 | 18 | −0.045 | −0.072 |
| 29 | 14 | 28 | −0.040 | −0.092 |
| 31 | 30 | 5 | −0.032 | −0.019 |
| 37 | 76 | 36 | +0.006 | −0.097 |
| 41 | 40 | 20 | −0.064 | −0.088 |

The single nonnegative Pisano cell is `p = 37` at `+0.006` (`z = 0.9`). That is inside the noise of the shuffle null. Every other Pisano cell under `9/π` is negative, and on seven of the nine primes it sits below the classic circuit’s `−0.024`. The longest residue sequences (doubling at 29 and 37, Pisano at 41) are the most negative: a long deterministic coloring of an irrational rotation fills angle bins more evenly than a shuffle, so exNMI goes down as the label set grows. Raw NMI does the opposite. At `p = 37` under `9/π` the Pisano NMI is about `0.15` against a null mean of about `0.14`; the excess is the `+0.006` above. The raw number is cardinality, the same bias the 37 / 111 note already flags.

Under coupled `p/π` all four labels move:

| p | Pisano | ×2 mod p | 1-2-4-8-7-5 | digital root |
|---|--------|----------|-------------|--------------|
| 3 | −0.010 | −0.005 | −0.024 | −0.040 |
| 7 | −0.019 | −0.007 | −0.020 | −0.036 |
| 11 | **+0.035** | **+0.056** | −0.024 | −0.037 |
| 13 | −0.025 | −0.047 | −0.023 | −0.039 |
| 19 | −0.016 | −0.020 | −0.023 | **+0.025** |
| 29 | −0.042 | −0.114 | −0.013 | **+0.165** |
| 31 | −0.040 | −0.018 | −0.019 | −0.039 |
| 37 | −0.086 | −0.047 | −0.013 | −0.037 |
| 41 | −0.040 | −0.076 | −0.023 | −0.039 |

Three cells are positive at this sample length. Two of them are at `p = 11`, where `π(11) = 10` equals the doubling length, and the doubling excess (`+0.056`, `z ≈ 11`) is higher than the Pisano excess (`+0.035`, `z ≈ 9`). The largest cell is the digital root at `p = 29` (`+0.165`, `z ≈ 24`), on an orbit whose Pisano excess is negative. The even period is not the thing that went positive.

`p = 37` under `p/π` is the other end: Pisano exNMI `−0.086` (`z ≈ −13`) is the weakest of the four labels, and the classic 6-cycle is the least negative (`−0.013`). The long Wall period does not lock the circle. It mixes.

### The positive cells at longer n

The same three orbits, rescored with `label_angle_alignment` (18 angle bins, 30 shuffles):

| Orbit | label | n = 600 | n = 2000 | n = 5000 |
|-------|-------|---------|----------|----------|
| `p = 11`, `11/π` | Pisano | +0.035 | −0.006 | −0.003 |
| `p = 11`, `11/π` | ×2 | +0.056 | −0.008 | −0.004 |
| `p = 29`, `29/π` | digital root | +0.166 | +0.099 | −0.004 |

The `p = 29` digital-root excess is still large at `n = 2000` (`z ≈ 78`) and is gone by `n = 5000`. These are finite-sample alignments of a short label period with `p/π`, and they close once the orbit has wrapped. The Pisano column is already negative at `n = 2000` in both checked cases. The `p = 37` Pisano excess of `+0.006` under `9/π` is `−0.029` at `n = 2000` and `−0.012` at `n = 5000`.

---

## Uniformity and progression

Angular uniformity under `9/π` is `0.984` for every prime and every labeling. It is one orbit. Under `p/π` it stays in `0.96–0.99` except at `p = 37`, where it falls to `0.918`. The shared-orbit figure shows that drop as gaps in the lower row, identical in all three columns. The gaps are the step `37/π`, not the Fibonacci coloring.

Label progression for Pisano stays near one half (`0.50–0.53` under `9/π`, up to `0.61` at `p = 29` under `p/π`). The higher progression scores belong to the short doubling orbits: `0.76` for `×2` modulo 31 (length 5) and `0.67` modulo 7 (length 3), both under `9/π`. A long even Pisano period does not wind more orderly than the 6-cycle.

---

## Takeaway

> The even period and the Wall divisor law are real, and they are a different algebraic object from the doubling cycle. On this prime set `π(p)` is sometimes longer than the `×2` orbit (`37`: 76 against 36), sometimes shorter (`29`: 14 against 28), sometimes the same (`11`, `19`).
>
> That arithmetic does not produce stronger angle–label locking than the `1-2-4-8-7-5` circuit. Under `9/π` at `n = 600`, Pisano exNMI is negative on eight of the nine primes and sits below the classic circuit on seven of them. The one nonnegative cell (`p = 37`, `+0.006`) is inside the shuffle noise and is negative again at `n = 2000`.
>
> Under `p/π` the three positive cells are a short-period, finite-sample effect. The largest is the digital root at `p = 29`, not a Pisano labeling, and all three are negative by `n = 5000`. At `p = 37`, the prime where Pisano fills the whole Wall bound, the Pisano coloring is the weakest of the four labels.
>
> Progression does not award the long period either. The orderly windings in this scan are the short `×2` cycles. Uniformity awards the geometry, and it is shared by every label on a row.
>
> The three-layer split from the modulus note still holds: period arithmetic, orderly flow, and positional lock are different columns. `angle_bin` remains the labeling that locks. Pisano residues join doubling and digital root on the step-index side of that split.

---

## Figures

- `assets/pisano_scan_nmi_excess.png` — exNMI by prime and label, `9/π` beside `p/π`
- `assets/pisano_scan_37_shared_orbit.png` — one orbit at `p = 37`, Pisano / `×2` / digital root, both steps

![exNMI by label method](../assets/pisano_scan_nmi_excess.png)

![Shared orbit at p=37](../assets/pisano_scan_37_shared_orbit.png)

---

## Implementation map

| Path | Role |
|------|------|
| `src/core.py` | `pisano_cycle`, `pisano_structure`, mappings `pisano` and `digital_root`, `pisano_resonance_rank` |
| `src/main.py` | `--pisano-scan` |
| `src/visualize.py` | `plot_method_comparison_bars`, `plot_shared_orbit_labels` |
| `tests/test_core.py` | Periods, Wall law, shared-orbit rank shape, `angle_bin` control above Pisano |

`orbit_stats` and `resonance_scan` still report `×2` structure for the 37 / 111 family. This scan is a sibling.

---

## See also

`×3`, `×4`, and the explicit `3-6-9` axis, ranked on these orbits against the same circuit: [`RESEARCH_NOTE_short_cycles.md`](RESEARCH_NOTE_short_cycles.md). Under `9/π` the tiled period organizes progression and exNMI. The period-3 colorings sit closer to the null than the long orbits, and they do not lock.

---

## What this note is not

- Not a claim that a Pisano period locks labels to angles.
- Not a claim that `π(37) = 76` inherits the algebraic reputation of the doubling orbit at 37.
- Not a change to the `angle_bin` control: that labeling is still the one with a large positive excess.

Educational / exploratory use. See repo `LICENSE`.
