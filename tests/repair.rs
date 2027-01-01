use west_african_math::*;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Abapa rules written out step by step, without the game end.
fn play(pits: &[u8; 12], pit: usize) -> ([u8; 12], u32) {
    let me = pit / 6;
    // The twelve pits in sowing order after `pit`, leaving `pit` out.
    let ring: Vec<usize> = (1..12).map(|k| (pit + k) % 12).collect();
    let mut b = *pits;
    let n = b[pit] as usize;
    b[pit] = 0;
    for k in 0..n {
        b[ring[k % 11]] += 1;
    }
    let last = ring[(n - 1) % 11];
    let mut run = Vec::new();
    for i in (0..12).rev().filter(|&i| i <= last) {
        if i / 6 == me || !(b[i] == 2 || b[i] == 3) {
            break;
        }
        run.push(i);
    }
    let left: u32 = (0..12)
        .filter(|i| i / 6 != me && !run.contains(i))
        .map(|i| u32::from(b[i]))
        .sum();
    if left == 0 {
        return (b, 0);
    }
    let taken = run.iter().map(|&i| u32::from(b[i])).sum();
    for i in run {
        b[i] = 0;
    }
    (b, taken)
}

#[test]
fn oware_follows_the_rules_in_random_games() {
    let mut r = Rng(21);
    for _ in 0..500 {
        let mut g = OwareBoard::new();
        for _ in 0..200 {
            let me = g.turn;
            let moves = g.legal_moves();
            if moves.is_empty() {
                break;
            }
            let them_empty = (0..12).all(|i| i / 6 == me || g.pits[i] == 0);
            let want: Vec<usize> = (me * 6..me * 6 + 6)
                .filter(|&p| g.pits[p] > 0)
                .filter(|&p| {
                    !them_empty || (0..12).any(|i| i / 6 != me && play(&g.pits, p).0[i] > 0)
                })
                .collect();
            assert_eq!(moves, want);
            let p = moves[r.below(moves.len() as u64) as usize];
            let (pits, taken) = play(&g.pits, p);
            let score = g.score[me];
            g.sow(p).unwrap();
            if !g.game_over {
                assert_eq!((g.pits, g.score[me]), (pits, score + taken));
            }
            assert_eq!(g.total_seeds() + g.score[0] + g.score[1], 48);
        }
    }
}

#[test]
fn stubborn_disagreement_is_not_consensus() {
    let mut s = PalaverSession::new(&[0.0], 1, 0.01, usize::MAX);
    s.propose(&[0.0], 1, 1.0, 1.0);
    s.propose(&[9.0], 1, 1.0, 1.0);
    assert!(!s.converge());
}

#[test]
fn a_story_cannot_be_its_own_parent() {
    let mut m = GriotMemory::new(1.0);
    assert_eq!(m.tell(&[0.0], 1, 0.0, 1, 0.1, 1), 0);
    assert!(m.stories.is_empty());
}

#[test]
fn large_inputs_do_not_panic() {
    let mut space = AdinkraSpace::new();
    let glyph = space.encode(&[0.5; 16], 16, None, 0).unwrap();
    assert_eq!(space.decode(&glyph, usize::MAX).len(), 16);
    assert!(!FibonacciSequence::is_fibonacci(2_000_000_000));
    assert!(FibonacciSequence::is_fibonacci(12_200_160_415_121_876_738));
    assert_eq!(FibonacciSequence::nth_fast(93), FibonacciSequence::nth(93));
    assert_eq!(FibonacciSequence::nth(94), None);
    assert_eq!(EthiopianMultiplication::multiply(1, 1 << 63), Some(1 << 63));
    assert_eq!(EthiopianMultiplication::multiply(3, 1 << 63), None);
    assert!(IshangoBone::is_prime(4_294_967_291));
    let huge = GeometricConcept::new(GeometricPattern::Kente).with_complexity(usize::MAX);
    assert!(huge.generate_coordinates().is_none());
}

#[test]
fn huge_weights_and_positions_do_not_fake_agreement() {
    use west_african_math::PalaverSession;
    let mut s = PalaverSession::new(&[0.0], 1, 0.1, 100);
    s.propose(&[0.0], 1, 1e308, 0.0);
    s.propose(&[10.0], 1, 1e308, 0.0);
    let (converged, consensus) = s.converge_with_consensus();
    assert!(converged);
    assert!((consensus[0] - 5.0).abs() < 0.1, "{consensus:?}");

    let mut s = PalaverSession::new(&[0.0], 1, 0.1, 1000);
    s.propose(&[1e308], 1, 2.0, 0.0);
    s.propose(&[-1e308], 1, 2.0, 0.0);
    let (converged, consensus) = s.converge_with_consensus();
    let positions: Vec<f64> = s.participants.iter().map(|p| p.position[0]).collect();
    assert!(positions.iter().all(|x| x.is_finite()), "{positions:?}");
    assert!(consensus.iter().all(|x| x.is_finite()), "{consensus:?}");
    assert_eq!(converged, (positions[0] - positions[1]).abs() <= 0.1);
}
