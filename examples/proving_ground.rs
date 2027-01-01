//! Proving ground: deterministic scale checks for west-african-math.
//! Inputs are seed-identical on every machine; counts/checksums must match
//! bit-for-bit, only wall-clock rates move.
use std::time::Instant;
use west_african_math::*;

fn main() {
    // Ethiopian multiplication vs native, exhaustive-ish sweep.
    let t = Instant::now();
    let mut checked = 0u64;
    let mut checksum = 0u64;
    for a in 0..2000u64 {
        for b in [0u64, 1, 7, 37, 255, 1023, 4095, 65535] {
            let got = EthiopianMultiplication::multiply(a, b);
            assert_eq!(got, Some(a * b));
            checksum = checksum.wrapping_add(a * b);
            checked += 1;
        }
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "ethiopian_checked={checked} checksum={checksum} secs={dt:.3} ops_per_sec={:.0}",
        checked as f64 / dt
    );

    // Yoruba base-20 round-trip, 0..1_000_000.
    let t = Instant::now();
    let mut bad = 0u64;
    for n in 0..1_000_000u64 {
        let d = YorubaNumeration::to_base20(n);
        if YorubaNumeration::from_base20(&d) != Some(n) {
            bad += 1;
        }
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "base20_roundtrip=1000000 failures={bad} secs={dt:.3} ops_per_sec={:.0}",
        1e6 / dt
    );

    // Ishango tally round-trip + primality sieve cross-check.
    let mut tally_bad = 0u64;
    for n in 0..100_000u64 {
        if IshangoBone::tally_decode(&IshangoBone::tally_encode(n)) != Some(n) {
            tally_bad += 1;
        }
    }
    let primes = (0..100_000u64)
        .filter(|&n| IshangoBone::is_prime(n))
        .count();
    println!("tally_roundtrip=100000 failures={tally_bad} primes_below_100k={primes}");

    // Fibonacci: nth_fast vs nth, golden-ratio convergence.
    let mut fib_bad = 0u64;
    for n in 0..90usize {
        if FibonacciSequence::nth(n) != FibonacciSequence::nth_fast(n) {
            fib_bad += 1;
        }
    }
    println!(
        "fib_crosscheck=90 failures={fib_bad} golden_ratio_approx_50={:.15}",
        FibonacciSequence::golden_ratio_approx(50)
    );

    // Oware: sow from every legal opening move, seed conservation.
    let mut games = 0u64;
    let mut seed_violations = 0u64;
    for pit in 0..12usize {
        let mut board = OwareBoard::new();
        if board.sow(pit).is_some() {
            games += 1;
            if board.total_seeds() > 48 {
                seed_violations += 1;
            }
        }
    }
    println!("oware_openings={games} seed_violations={seed_violations}");
}
