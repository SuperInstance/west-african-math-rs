# west-african-math-rs

**west-african-math-rs** — 
A crate in the SuperInstance [fleet](https://github.com/SuperInstance).

Part of the SuperInstance ecosystem of agent infrastructure, GPU computing, 
and ternary mathematics.

## Quick Start

```toml
[dependencies]
west-african-math = "0.1.2"
```

```
use west_african_math::{EthiopianMultiplication, YorubaNumeration};

fn main() {
    assert_eq!(EthiopianMultiplication::multiply(37, 41), 37 * 41);
    let digits = YorubaNumeration::to_base20(2026);
    assert_eq!(YorubaNumeration::from_base20(&digits), 2026);
}
```

## Limitations

These are computational models inspired by West African mathematical
traditions, not ethnographic or historical authority on them; the Griot,
Adinkra and Palaver modules are modern constructions wearing those names.
Sizes are fixed-capacity (for example `WAM_MAX_DIM = 16`,
`WAM_MAX_STORIES = 1024`, `WAM_MAX_PARTICIPANTS = 64`), so inputs beyond the
caps are truncated or rejected rather than scaled.

## Ecosystem

- [SuperInstance Org](https://github.com/SuperInstance)

## Related crates

- [ternary-tensor](https://crates.io/crates/ternary-tensor) — Tensor operations for ternary multi-dimensional arrays
- [flux-algebra](https://crates.io/crates/flux-algebra) — Algebraic structures for music theory: HarmonicRing, PLR group, Tropical semiring, TuningField

## License

MIT

Run the proving-ground example (measured scale checks, deterministic inputs):

```bash
cargo run --release --example proving_ground
```
