# Proving ground — west-african-math

Measured 2026-12-26 on two devices with seed-identical inputs
(`cargo run --release --example proving_ground`). Deterministic
counts/checksums match bit-for-bit across devices; only rates move.
Rates are single-run wall-clock on shared machines — indicative, not
benchmarks. Invariants/counts are exact.

These figures were measured with 0.1.1. The example has since been ported to
the 0.2.0 interface.

## Jetson AGX Thor (ARM64)

```
ethiopian_checked=16000 checksum=141835047000 ops_per_sec=147314729
base20_roundtrip=1000000 failures=0 ops_per_sec=26607369
tally_roundtrip=100000 failures=0 primes_below_100k=9592
fib_crosscheck=90 failures=0 golden_ratio_approx_50=1.618033988749895
oware_openings=6 seed_violations=0
```

## ProArt WSL (x86_64, RTX 4050 host)

```
ethiopian_checked=16000 checksum=141835047000 ops_per_sec=224892825
base20_roundtrip=1000000 failures=0 ops_per_sec=57569841
tally_roundtrip=100000 failures=0 primes_below_100k=9592
fib_crosscheck=90 failures=0 golden_ratio_approx_50=1.618033988749895
oware_openings=6 seed_violations=0
```

## Reproduce

```bash
cargo test --release
cargo run --release --example proving_ground
```
