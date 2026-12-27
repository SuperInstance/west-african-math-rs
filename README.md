# west-african-math

Computational models inspired by West African mathematical traditions —
griot memory, Adinkra glyphs, palaver consensus, Ishango tally marks,
Yoruba base-20 numeration, Mande measurement units, the Oware board game,
and Ethiopian multiplication — implemented as small, dependency-free Rust
data structures and algorithms. Read the Limitations section before citing
anything here as history: several modules are modern constructions wearing
traditional names, and the crate says so itself.

## Limitations

These are computational models inspired by West African mathematical
traditions, not ethnographic or historical authority on them; the Griot,
Adinkra and Palaver modules are modern constructions wearing those names.
Sizes are fixed-capacity (for example `WAM_MAX_DIM = 16`,
`WAM_MAX_STORIES = 1024`, `WAM_MAX_PARTICIPANTS = 64`), so inputs beyond the
caps are truncated or rejected rather than scaled.

## Install

```toml
[dependencies]
west-african-math = "0.1"
```

```rust
use west_african_math::{EthiopianMultiplication, YorubaNumeration};

fn main() {
    assert_eq!(EthiopianMultiplication::multiply(37, 41), 37 * 41);
    let digits = YorubaNumeration::to_base20(2026);
    assert_eq!(YorubaNumeration::from_base20(&digits), 2026);
}
```

Digits are least-significant first: `2026 = 6 + 1*20 + 5*400`, so
`to_base20(2026) == vec![6, 1, 5]`.

## The classical algorithms

These modules implement well-defined arithmetic; the mathematics below is
exact, and the historical framing is the crate's inspiration, not a claim
the code can support.

### Ethiopian (peasant) multiplication

Multiply `a * b` using only halving, doubling, and addition. Write the
binary expansion `a = sum of distinct powers of two`; then
`a*b = sum over set bits i of (2^i * b)`. The algorithm generates the pairs
`(a, b), (a/2, 2b), (a/4, 4b), ...` with integer halving, and adds the
second component exactly when the first is odd — which is precisely when
that power of two appears in `a`. Example, `37 * 41`:

```text
a    b     a odd?  keep b?
37   41    yes     41
18   82    no      -
9    164   yes     164
4    328   no      -
2    656   no      -
1    1312  yes     1312
total = 41 + 164 + 1312 = 1517 = 37 * 41
```

`multiply_steps` returns the table; `multiply_safe` returns `None` instead
of overflowing `u64` (plain `multiply` wraps in release arithmetic, like
ordinary `*`). Cost is `O(log a)` additions.

### Yoruba base-20 numeration

A vigesimal (base-20) positional system: digits `0..19`, place values
`1, 20, 400, 8000, ...`. `to_base20`/`from_base20` convert to and from
least-significant-first digit vectors; `base20_add` adds digit-wise with
carry (a column sum of 20 carries 1, exactly as 10 does in decimal);
`base20_mul` converts through `u64`, so it inherits `u64` overflow.
`yoruba_string` renders a name from a built-in digit/place table — a
simplified additive rendering, not a full account of Yoruba numeral
formation, which famously uses subtraction for numbers like 15–19
("five from twenty"); the digit names for those values encode that
structure, but the composition logic here is additive place-value only.

### Ishango tally marks

The Ishango bone (found near Lake Edward, in present-day DR Congo) bears
grouped tally marks whose interpretation is debated. This module does not
settle that debate; it implements a tally *encoding*: `tally_encode(n)`
fills groups of sizes `[3, 6, 4, 8, 10, 5, 5, 7]` in order until `n` is
exhausted (any remainder becomes a final group), and `tally_decode` sums
the groups back. So `tally_encode(20) == vec![3, 6, 4, 7, 0, 0, 0, 0]` and
decoding is exact. `prime_factorize` (trial division, `O(sqrt n)`) and
`is_prime` are included alongside; they are generic number theory, included
because prime groupings are one proposed reading of the artifact.

### Mande measurement conversions

Linear unit conversions with fixed factors chosen by the crate:
`kusu = 0.5 m`, `jan = 1.8 m`, `kille = 0.5 L`, `sere = 15 L`,
`gandal = 5 kg`, `seme = 30 kg`, each with its inverse. These are
approximate, unsourced constants in the source — body- and container-based
measures vary by place and era — so treat results as order-of-magnitude
illustrations, not metrology.

### Oware board

Twelve pits in a ring, four seeds each, two players owning six pits each.
`sow(pit)` picks up the seeds in one of the current player's pits and drops
them one per pit proceeding around the ring; if the last seed lands in an
opponent pit bringing it to exactly 2 or 3, those seeds are captured (and,
in this implementation, the opposite pit too if it also holds 2 or 3).
When either side empties, remaining seeds are scored to their side's owner
and the game ends; `winner` compares scores. This is a simplified rule set,
not standard Abapa/Oware tournament rules: there is no backward capture
chain, no grand-slam rule, no obligation to feed an opponent whose side is
empty, and no skipping of the starting pit on a full lap. Pit counts are
`u8`, so custom boards via `from_pits` with extreme counts can overflow on
sowing.

### Fibonacci and geometric patterns

`FibonacciSequence` provides `nth` (iterative), `nth_fast` (fast doubling,
using `F(2k) = F(k)(2F(k+1) - F(k))` and `F(2k+1) = F(k+1)^2 + F(k)^2`),
`first_n`, `is_fibonacci`, and `golden_ratio_approx`. Results are `u64`,
so `nth(94)` and beyond overflow. `GeometricConcept` generates 2-D point
sets for named pattern families (mudcloth, kente, ndebele, circular,
spiral, diamond grid, chevron, interlace) with scale/rotation/complexity/
symmetry parameters — parametric drawings inspired by textile geometry,
not reproductions of specific traditional designs.

## The modern constructions

These three modules are contemporary algorithms named for traditions of
memory, symbol, and deliberation. The names are metaphors; the code is
vector-space machinery, described here in its own terms.

### Griot memory: decaying embeddings with H0 persistence

Stories are points in `R^d` (`d ≤ 16`) with a timestamp, teller, parent
pointer (lineage), and a weight that decays exponentially,
`w = exp(-decay_rate * age)`. `recall(query, dim, k)` is k-nearest-neighbour
search by Euclidean distance among stories whose weight is at least 0.01 —
faded stories stop being recalled. `praise_names(threshold)` greedily
clusters stories within a distance threshold and returns one representative
per cluster. `persistence()` computes the 0-dimensional persistence of the
active stories: sort all pairwise distances, union components in that
order (single-linkage clustering / Kruskal), and record each component's
death distance — the scale at which it merges into another. All births are
0 and one component lives forever (`death = ∞`), which is exactly the H0
barcode of a point cloud. Capacity is 1024 stories; `tell` returns 0 when
full.

### Adinkra glyphs: lossy symbolic encoding

`AdinkraSpace::encode` maps a concept vector to a glyph of up to 8 symbols
drawn from geometric primitives (circle, line, spiral, ...), optionally
weighted by a context vector; `decode` maps back approximately.
`cultural_recoverability` and `shannon_compression` score the encoding
with heuristic formulas (a context-weight boost; a byte-size ratio). This
is a toy lossy codec with symbolic decoration — it does not encode, decode,
or interpret actual Adinkra symbols or their proverb meanings.

### Palaver session: consensus as centroid dynamics

Participants hold positions in `R^d` with a weight and a stubbornness in
`[0, 1]`. One `deliberate()` step computes the centroid weighted by
`weight * (1 - stubbornness)` and moves each participant halfway toward it,
scaled by their own flexibility `1 - stubbornness`; convergence is declared
when the largest single-coordinate shift falls below the tolerance.
`consensus()` is the plain weight-weighted centroid of current positions.
`coalition(threshold)` clusters participants by pairwise distance, and
`h0_dimension(threshold)` counts connected components of the
within-threshold graph — the same H0 idea as in Griot memory, applied to
opinions: 1 means one connected conversation, more means factions.
Stubbornness 1 participants never move, so a session with two immovable,
disagreeing participants does not converge, and `converge()` returns
`false` after `max_iterations` rather than pretending otherwise.

## API summary

| Type | Operations |
|---|---|
| `GriotMemory` | `new(vr_epsilon)`, `tell`, `tell_derived`, `recall`, `decay`, `genealogy`, `praise_names`, `persistence` |
| `AdinkraSpace` | `encode`, `decode`, `cultural_recoverability`, `shannon_compression`, `symbol_from_primitive` |
| `PalaverSession` | `new(topic, dim, tol, max_iter)`, `propose`, `deliberate`, `converge`, `consensus`, `coalition`, `quality`, `h0_dimension` |
| `IshangoBone` | `tally_encode`, `tally_decode`, `tally_count`, `prime_factorize`, `is_prime` |
| `YorubaNumeration` | `to_base20`, `from_base20`, `yoruba_string`, `base20_add`, `base20_mul` |
| `MandeMeasurement` | `kusu/jan ↔ meters`, `kille/sere ↔ liters`, `gandal/seme ↔ kg` |
| `OwareBoard` | `new`, `from_pits`, `sow`, `legal_moves`, `simulate_move`, `total_seeds`, `winner` |
| `EthiopianMultiplication` | `multiply`, `multiply_steps`, `would_overflow`, `multiply_safe` |
| `FibonacciSequence` | `nth`, `nth_fast`, `first_n`, `is_fibonacci`, `golden_ratio_approx` |
| `GeometricConcept` | `new(pattern)`, `with_scale/rotation/complexity/symmetry`, `generate_coordinates`, `feature_count` |

Capacity constants: `WAM_MAX_DIM = 16`, `WAM_MAX_STORIES = 1024`,
`WAM_MAX_PARTICIPANTS = 64`, `WAM_MAX_CHILDREN = 32`,
`WAM_MAX_SYMBOLS = 8`, `WAM_MAX_GLYPHS = 256`. Dimensions above 16 are
truncated to 16 in embedding/position handling.

## Complexity

Recall and clustering are `O(s^2 d)` in stored stories `s` for the pairwise
work (`persistence` sorts `O(s^2)` edges); deliberation is `O(p d)` per
step for `p` participants; base-20 conversion is `O(log_20 n)` digits;
Ethiopian multiplication is `O(log a)`; trial division is `O(sqrt n)`.
Everything is fixed-capacity and allocation-light by design.

## Examples and measured numbers

```bash
cargo run --release --example proving_ground
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

The proving-ground example runs measured scale checks with deterministic
inputs; recorded results are in the repository docs.

## References

- Zaslavsky, C. *Africa Counts: Number and Pattern in African Culture*
  (3rd ed., 1999) — the standard accessible source on the traditions named
  here, and the right place to check any historical claim this crate
  gestures at.
- Edelsbrunner, H. & Harer, J. *Computational Topology* (AMS, 2010),
  chapter VII — H0 persistence as single-linkage merging.
- de Voogt, A. "Mancala: Games That Count" — Oware/Abapa rules in full,
  against which this crate's simplifications are listed above.

## Related crates

- [ternary-tensor](https://crates.io/crates/ternary-tensor) — Tensor operations for ternary multi-dimensional arrays
- [flux-algebra](https://crates.io/crates/flux-algebra) — Algebraic structures for music theory: HarmonicRing, PLR group, Tropical semiring, TuningField

## License

MIT
