# west-african-math-rs

**west-african-math-rs** — 
A crate in the SuperInstance [fleet](https://github.com/SuperInstance).

Part of the SuperInstance ecosystem of agent infrastructure, GPU computing, 
and ternary mathematics.

It is published as `west-african-math`. Inside are an Oware (Abapa) board,
base-20 digits (no Yoruba number words), a story store with decay, a
hash-derived glyph (the vector cannot be recovered from it), weighted-average
consensus, tally and prime helpers, Ethiopian multiplication, Fibonacci numbers,
geometric point patterns, and unit conversions with approximate, unsourced values.

## Quick Start

```toml
[dependencies]
west-african-math = "0.2"
```

```rust
use west_african_math::{EthiopianMultiplication, OwareBoard};

let mut board = OwareBoard::new();
assert_eq!(board.sow(2), Some(6));
assert_eq!(EthiopianMultiplication::multiply(17, 34), Some(578));
```

## Ecosystem

- [SuperInstance Org](https://github.com/SuperInstance)

## License

MIT
