# west-african-math-rs

**west-african-math-rs** — 
A crate in the SuperInstance [fleet](https://github.com/SuperInstance).

Part of the SuperInstance ecosystem of agent infrastructure, GPU computing, 
and ternary mathematics.

## Quick Start

```toml
[dependencies]
west-african-math = "0.1.1"
```

```
use west_african_math::{EthiopianMultiplication, YorubaNumeration};

fn main() {
    assert_eq!(EthiopianMultiplication::multiply(37, 41), 37 * 41);
    let digits = YorubaNumeration::to_base20(2026);
    assert_eq!(YorubaNumeration::from_base20(&digits), 2026);
}
```

## Ecosystem

- [SuperInstance Org](https://github.com/SuperInstance)

## License

MIT

Run the proving-ground example (measured scale checks, deterministic inputs):

```bash
cargo run --release --example proving_ground
```
