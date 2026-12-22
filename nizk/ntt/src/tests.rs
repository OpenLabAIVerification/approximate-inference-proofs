//! `⟨g_s, f⟩ = Enc(f)[s]`; encode then unique decoding recovers the
//! message with up to `(N − D)/2` errors; the basis polynomials behave as the spec says.

use super::*;

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn k(&mut self) -> K {
        K(((self.u64() as u128) << 64) | self.u64() as u128)
    }
}

#[test]
fn subspace_polynomials_are_normalized_and_vanish() {
    let tw = Twiddles::new(10);
    for i in 0..10 {
        assert_eq!(tw.what_at(i, 1 << i), K::ONE, "Ŵ_{i}(v_{i}) = 1");
        for s in 0..(1u64 << i) {
            assert_eq!(tw.what_at(i, s), K::ZERO, "Ŵ_{i} vanishes on span(v_0..v_{{i-1}})");
        }
    }
}

#[test]
fn generator_rows_give_the_codeword() {
    let mut rng = Rng(1);
    for k in 0..=8 {
        for r in [1usize, 2, 3] {
            let tw = Twiddles::new(k + r);
            let f: Vec<K> = (0..1 << k).map(|_| rng.k()).collect();
            let c = encode(&tw, &f, r);
            assert_eq!(c.len(), 1 << (k + r));
            for _ in 0..16 {
                let s = rng.u64() % (1 << (k + r));
                let g = tw.generator_row(k, s);
                let ip = g.iter().zip(&f).fold(K::ZERO, |a, (x, y)| a + *x * *y);
                assert_eq!(ip, c[s as usize], "k {k} r {r} s {s}");
            }
        }
    }
}

#[test]
fn row_batched_encoding_equals_column_encoding() {
    let mut rng = Rng(2);
    let (k, w, r) = (6, 5, 2);
    let tw = Twiddles::new(k + r);
    let msg: Vec<K> = (0..w << k).map(|_| rng.k()).collect();
    let rows = encode_rows(&tw, &msg, k, w, r);
    for col in 0..w {
        let f: Vec<K> = (0..1 << k).map(|y| msg[y * w + col]).collect();
        let c = encode(&tw, &f, r);
        for s in 0..1 << (k + r) {
            assert_eq!(rows[s * w + col], c[s]);
        }
    }
}

#[test]
fn the_blocked_encoding_is_the_reference_one() {
    // Small task sizes give many passes, pieces cut short by `lo`, and one-layer passes.
    let mut rng = Rng(5);
    let mut shapes = 0;
    for k in 0..=9 {
        for w in [1usize, 3, 4, 5, 16] {
            for r in 0..=2 {
                let tw = Twiddles::new(k + r);
                let msg: Vec<K> = (0..w << k).map(|_| rng.k()).collect();
                let want = encode_rows_reference(&tw, &msg, k, w, r);
                for task in [1usize, 2, 4, 8, 16, 64, 300, 1 << 14] {
                    let got = encode_rows_blocked(&tw, &msg, k, w, r, task);
                    assert_eq!(got, want, "k {k}, width {w}, rate 2^-{r}, task {task}: {:?}", plan(k, w, task));
                    shapes += 1;
                }
                assert_eq!(encode_rows(&tw, &msg, k, w, r), want);
            }
        }
    }
    assert_eq!(shapes, 10 * 5 * 3 * 8);
    // The production plan at the commit's shape (2^22 rows of 16) has three passes, and every
    // pass but the last gathers pieces of 1 KB.
    assert_eq!(plan(22, 16, TASK_ELEMS), vec![(18, 22, 2), (10, 18, 2), (0, 10, 0)]);
}

#[test]
fn one_coset_at_a_time_is_the_whole_encoding() {
    // Each coset on its own (one buffer reused, any range of cosets, any task size)
    // equals its rows of the reference encoding.
    let mut rng = Rng(6);
    let mut buf = Vec::new();
    let mut checked = 0;
    for k in 0..=9 {
        for w in [1usize, 3, 4, 16] {
            for r in 0..=3 {
                let tw = Twiddles::new(k + r);
                let msg: Vec<K> = (0..w << k).map(|_| rng.k()).collect();
                let want = encode_rows_reference(&tw, &msg, k, w, r);
                let coset = w << k;
                for c in 0..1usize << r {
                    encode_rows_coset_into(&tw, &msg, k, w, r, c, &mut buf);
                    assert_eq!(buf[..], want[c * coset..(c + 1) * coset], "k {k}, width {w}, rate 2^-{r}, coset {c}");
                    checked += 1;
                }
                // Ranges of cosets, with small tasks (many passes).
                for task in [1usize, 8, 300] {
                    for first in 0..1usize << r {
                        let n = ((1usize << r) - first).min(2);
                        encode_cosets_blocked(&tw, &msg, k, w, r, first, n, task, &mut buf);
                        assert_eq!(buf[..], want[first * coset..(first + n) * coset], "k {k}, width {w}, cosets {first}..{}, task {task}", first + n);
                    }
                }
            }
        }
    }
    assert_eq!(checked, 10 * 4 * (1 + 2 + 4 + 8));
    // The commit's shape: every coset of a 2^10 × 16 message at rate 1/4, against `encode_rows`.
    let (k, w, r) = (10, 16, 2);
    let tw = Twiddles::new(k + r);
    let msg: Vec<K> = (0..w << k).map(|_| rng.k()).collect();
    let whole = encode_rows(&tw, &msg, k, w, r);
    for c in 0..4 {
        encode_rows_coset_into(&tw, &msg, k, w, r, c, &mut buf);
        assert_eq!(buf[..], whole[c * (w << k)..(c + 1) * (w << k)]);
    }
}

#[test]
fn encoding_is_reed_solomon_and_uniquely_decodable() {
    let mut rng = Rng(3);
    for k in 1..=4 {
        let r = 2; // rate 1/4, the protocol's
        let tw = Twiddles::new(k + r);
        let (n, d) = (1usize << (k + r), 1usize << k);
        for trial in 0..4 {
            let f: Vec<K> = (0..d).map(|_| rng.k()).collect();
            let mut y = encode(&tw, &f, r);
            // Exactly (N − D)/2 errors at distinct random positions (fewer on the first trial).
            let errors = if trial == 0 { 1 } else { (n - d) / 2 };
            let mut pos: Vec<usize> = (0..n).collect();
            for i in 0..errors {
                let j = i + (rng.u64() as usize) % (n - i);
                pos.swap(i, j);
                let mut delta = rng.k();
                if delta == K::ZERO {
                    delta = K::ONE;
                }
                y[pos[i]] += delta;
            }
            assert_eq!(decode_unique(&tw, &y, k), Some(f), "k {k}, {errors} errors");
        }
    }
}

#[test]
fn encoding_is_linear() {
    let mut rng = Rng(4);
    let (k, r) = (7, 2);
    let tw = Twiddles::new(k + r);
    let f: Vec<K> = (0..1 << k).map(|_| rng.k()).collect();
    let g: Vec<K> = (0..1 << k).map(|_| rng.k()).collect();
    let a = rng.k();
    let h: Vec<K> = f.iter().zip(&g).map(|(x, y)| *x + a * *y).collect();
    let (cf, cg, ch) = (encode(&tw, &f, r), encode(&tw, &g, r), encode(&tw, &h, r));
    for s in 0..1 << (k + r) {
        assert_eq!(ch[s], cf[s] + a * cg[s]);
    }
}
