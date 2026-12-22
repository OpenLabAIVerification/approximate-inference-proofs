//! Throughput of the binary-field foundations, at the sizes the sub-protocols use. One JSON line.

use std::hint::black_box;
use std::time::Instant;

use bitz::sumcheck;
use bitz::util::{dot, dot_reduced};
use rayon::prelude::*;
use serde_json::json;
use gf128::Gf128 as K;
use merkle::MerkleTree;
use ntt::{Twiddles, encode_rows};
use transcript::Transcript;

fn rng_vec(n: usize, seed: u64) -> Vec<K> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            K((z as u128) << 64 | (z ^ (z >> 31)) as u128)
        })
        .collect()
}

/// Writes from several threads to disjoint indices of one table.
#[derive(Clone, Copy)]
struct SharedPtr(*mut K);
// SAFETY: each index is written by one task only (see `write_bench`).
unsafe impl Send for SharedPtr {}
unsafe impl Sync for SharedPtr {}
impl SharedPtr {
    /// # Safety
    /// `m` is within the allocation and written by no other thread.
    unsafe fn write(self, m: usize, v: K) {
        unsafe { self.0.add(m).write(v) }
    }
}

/// What `bound`'s output costs. A `2^26`-element table (1 GiB, as at seq-32) written at
/// `m = run + runs·c` (`runs = 2^12`, `ℓ₂ = 2^14`, `gkr::runs::bound_tables`' order: each task one
/// run, or `rb` adjacent runs, over every column), against the same writes in index order
/// (`m = c + ℓ₂·run`). On fresh memory, with and without `madvise(MADV_HUGEPAGE)`, and on memory
/// written once already. Wall ns per element, all threads, median of 3.
fn write_bench() -> serde_json::Value {
    let (runs, l2) = (1usize << 12, 1usize << 14);
    let len = runs * l2;
    let fill = |t: &mut Vec<K>, strided: bool, rb: usize| -> f64 {
        let p = SharedPtr(t.as_mut_ptr());
        let start = Instant::now();
        (0..runs / rb).into_par_iter().for_each(|ch| {
            for c in 0..l2 {
                for r in ch * rb..(ch + 1) * rb {
                    let m = if strided { r + runs * c } else { c + l2 * r };
                    // SAFETY: m < len ≤ capacity; (r, c) belongs to this task only.
                    unsafe { p.write(m, K(m as u128)) }
                }
            }
        });
        let s = start.elapsed().as_secs_f64();
        // SAFETY: every index below len was written.
        unsafe { t.set_len(len) };
        s * 1e9 / len as f64
    };
    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let fresh = |huge: bool, strided: bool, rb: usize| -> f64 {
        median((0..3).map(|_| {
            let mut t: Vec<K> = if huge { bitz::util::vec_huge(len) } else { Vec::with_capacity(len) };
            let ns = fill(&mut t, strided, rb);
            black_box(t[len - 1]);
            ns
        }).collect())
    };
    let touched = |strided: bool, rb: usize| -> f64 {
        let mut t: Vec<K> = bitz::util::vec_huge(len);
        fill(&mut t, false, 1);
        median((0..3).map(|_| {
            t.clear();
            fill(&mut t, strided, rb)
        }).collect())
    };
    json!({"elements": len, "threads": rayon::current_num_threads(),
           "strided_1_run_per_task": {"fresh_huge": fresh(true, true, 1), "fresh_4k": fresh(false, true, 1), "touched": touched(true, 1)},
           "strided_4_runs_per_task": {"fresh_huge": fresh(true, true, 4), "fresh_4k": fresh(false, true, 4), "touched": touched(true, 4)},
           "in_order": {"fresh_huge": fresh(true, false, 1), "fresh_4k": fresh(false, false, 1), "touched": touched(false, 1)}})
}

/// `util::eq_table` the simple way: two products per new entry, the new half collected
/// into a fresh vector and appended single-threaded.
fn eq_table_before_b4(point: &[K]) -> Vec<K> {
    let mut t = Vec::with_capacity(1 << point.len());
    t.push(K::ONE);
    for &x in point {
        let len = t.len();
        let one_x = K::ONE + x;
        if len >= 1 << 14 {
            let hi: Vec<K> = t.par_iter().map(|e| *e * x).collect();
            t.par_iter_mut().for_each(|e| *e *= one_x);
            t.extend(hi);
        } else {
            for j in 0..len {
                let e = t[j];
                t.push(e * x);
                t[j] = e * one_x;
            }
        }
    }
    t
}

/// `util::eq_table` (in place, one product per entry, huge pages unless `BITZ_HUGE=0`)
/// against the simple construction, on fresh tables. Wall ms, median of 5, all threads.
fn eq_bench() -> serde_json::Value {
    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let time = |f: &dyn Fn(&[K]) -> Vec<K>, pt: &[K]| -> f64 {
        median((0..5).map(|_| {
            let t = Instant::now();
            let v = f(pt);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            black_box(v[v.len() - 1]);
            ms
        }).collect())
    };
    let mut out = serde_json::Map::new();
    for n in [14usize, 18, 22, 24, 26] {
        let pt = rng_vec(n, 40 + n as u64);
        assert_eq!(bitz::util::eq_table(&pt), eq_table_before_b4(&pt));
        out.insert(format!("2^{n}"), json!({"before_b4_ms": time(&eq_table_before_b4, &pt), "now_ms": time(&bitz::util::eq_table, &pt)}));
    }
    json!({"huge_pages": bitz::util::huge_pages(), "threads": rayon::current_num_threads(), "eq_table": out})
}

/// GKR's materialized rounds on row-major tables (`sumcheck::prove_row_rounds_from`, rows of
/// `w = 2^12`, then the column rounds) against the same rounds in variable order
/// (`prove_rounds_from` alone). Three tables of `2^21`, degree 3. Wall ms, median of 5.
fn rows_bench() -> serde_json::Value {
    let (n, wb) = (21usize, 12usize);
    let tables: Vec<Vec<K>> = (0..3).map(|i| rng_vec_par(1 << n, 50 + i)).collect();
    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let run = |rows: bool| -> f64 {
        median((0..5).map(|_| {
            let mut t = tables.clone();
            let mut tr = Transcript::new(b"rows", &[0; 32]);
            let s = Instant::now();
            if rows {
                sumcheck::prove_row_rounds_from(&mut t, 1 << wb, n - wb, &mut tr, "sc", 0);
                sumcheck::prove_rounds_from(&mut t, wb, 0, &mut tr, "sc", n - wb);
            } else {
                sumcheck::prove_rounds_from(&mut t, n, 0, &mut tr, "sc", 0);
            }
            black_box(t[0][0]);
            s.elapsed().as_secs_f64() * 1e3
        }).collect())
    };
    json!({"deg3_2^21_rows_then_columns_ms": run(true), "deg3_2^21_variable_order_ms": run(false)})
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("rows") {
        println!("{}", rows_bench());
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("writes") {
        println!("{}", json!({"bound_writes_ns_per_element": write_bench()}));
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("eq") {
        println!("{}", eq_bench());
        return;
    }
    // Field multiplication.
    let v = rng_vec(1 << 20, 1);
    let t = Instant::now();
    let mut acc = K::ONE;
    for _ in 0..16 {
        for x in &v {
            acc = acc * *x + *x;
        }
    }
    let mul_ns = t.elapsed().as_secs_f64() * 1e9 / (16.0 * v.len() as f64);
    let (mul_tput, lookups) = (mul_throughput(), lookup_bench());

    // Encoding a 2^k × w message at rate 1/4, then the Merkle tree over its rows.
    let (k, w) = (16usize, 64usize);
    let tw = Twiddles::new(k + 2);
    let msg = rng_vec(w << k, 2);
    let t = Instant::now();
    let code = encode_rows(&tw, &msg, k, w, 2);
    let encode_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let tree = MerkleTree::from_rows(&code, w);
    let merkle_s = t.elapsed().as_secs_f64();

    // A degree-3 product sum-check over 2^20 entries (the GKR shape).
    let n = 20;
    let tables: Vec<Vec<K>> = (0..3).map(|i| rng_vec(1 << n, 10 + i)).collect();
    let t = Instant::now();
    let out = sumcheck::prove(tables, &mut Transcript::new(b"bench", &[0; 32]), "sc");
    let sumcheck_s = t.elapsed().as_secs_f64();

    println!(
        "{}",
        json!({
            "gf128_mul_ns": mul_ns,
            "gf128_mul_ns_note": "latency: a dependent chain acc = acc·x + x",
            "gf128_mul_throughput": mul_tput,
            "lookups": lookups,
            format!("encode_2^{k}x{w}_rate_1/4_s"): encode_s,
            "encode_elements_per_s": (w << (k + 2)) as f64 / encode_s,
            format!("merkle_2^{}_rows_of_{w}_s", k + 2): merkle_s,
            format!("sumcheck_deg3_2^{n}_s"): sumcheck_s,
            "checksum": format!("{:x}{:x}{}", acc.0 & 0xff, tree.root()[0], out.finals[0].0 & 1),
        })
    );
}

/// Independent products (`util::dot`, whose sum is a chain of XORs only): one thread on two `2^20`
/// vectors, and every thread at once on its own `2^14`-element slices (512 KB, in its L2).
/// `by_working_set` separates the multiply from memory.
fn mul_throughput() -> serde_json::Value {
    let (a, b) = (rng_vec(1 << 20, 3), rng_vec(1 << 20, 4));
    let reps = 16;
    let t = Instant::now();
    let mut d = K::ZERO;
    for _ in 0..reps {
        d += dot(black_box(&a), black_box(&b));
    }
    let one = t.elapsed().as_secs_f64() * 1e9 / (reps * a.len()) as f64;
    let threads = rayon::current_num_threads();
    let (len, reps) = (1usize << 14, 1024);
    let t = Instant::now();
    let d2 = (0..threads)
        .into_par_iter()
        .map(|i| {
            let s = (i % 64) * len;
            let (x, y) = (&a[s..s + len], &b[s..s + len]);
            (0..reps).fold(K::ZERO, |acc, _| acc + dot(black_box(x), black_box(y)))
        })
        .reduce(|| K::ZERO, |p, q| p + q);
    let secs = t.elapsed().as_secs_f64();
    let n = (threads * reps * len) as f64;
    black_box((d, d2));
    json!({"ns_per_product_1_thread": one, "threads": threads,
           "ns_per_product_all_threads_wall": secs * 1e9 / n,
           "ns_per_product_per_thread": secs * 1e9 * threads as f64 / n,
           "by_working_set": by_working_set()})
}

/// The two inline variants of the reduced product, when they are compiled in.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
fn dot_schoolbook(x: &[K], y: &[K]) -> K {
    x.iter().zip(y).fold(K::ZERO, |acc, (p, q)| acc + K(gf128::simd::mul_schoolbook(p.0, q.0)))
}
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
fn dot_karatsuba(x: &[K], y: &[K]) -> K {
    x.iter().zip(y).fold(K::ZERO, |acc, (p, q)| acc + K(gf128::simd::mul_karatsuba(p.0, q.0)))
}

/// Bench only: `dot` with VPCLMULQDQ on 256- and 512-bit vectors, 2 or 4 products per
/// instruction, accumulated unreduced and reduced once. Measures whether batching products
/// would pay on the CPU it runs on. Lengths must be multiples of 4.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
mod wide {
    use super::K;
    use std::arch::x86_64::*;

    fn finish(lo: [u128; 4], mid: [u128; 4], hi: [u128; 4]) -> K {
        let (l, m, h) = (lo.iter().fold(0, |a, b| a ^ b), mid.iter().fold(0, |a, b| a ^ b), hi.iter().fold(0, |a, b| a ^ b));
        K(gf128::reduce(h ^ (m >> 64), l ^ (m << 64)))
    }

    pub fn dot_ymm(x: &[K], y: &[K]) -> K {
        assert!(x.len() == y.len() && x.len() % 4 == 0);
        // SAFETY: the features are static (cfg above); loads are unaligned and within the slices.
        unsafe {
            let (mut lo, mut mid, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256());
            for i in (0..x.len()).step_by(2) {
                let a = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
                let b = _mm256_loadu_si256(y.as_ptr().add(i) as *const __m256i);
                lo = _mm256_xor_si256(lo, _mm256_clmulepi64_epi128(a, b, 0x00));
                hi = _mm256_xor_si256(hi, _mm256_clmulepi64_epi128(a, b, 0x11));
                mid = _mm256_ternarylogic_epi64(mid, _mm256_clmulepi64_epi128(a, b, 0x01), _mm256_clmulepi64_epi128(a, b, 0x10), 0x96);
            }
            let t = |v: __m256i| -> [u128; 4] {
                let p: [u128; 2] = std::mem::transmute(v);
                [p[0], p[1], 0, 0]
            };
            finish(t(lo), t(mid), t(hi))
        }
    }

    pub fn dot_zmm(x: &[K], y: &[K]) -> K {
        assert!(x.len() == y.len() && x.len() % 4 == 0);
        // SAFETY: as in `dot_ymm`.
        unsafe {
            let (mut lo, mut mid, mut hi) = (_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512());
            for i in (0..x.len()).step_by(4) {
                let a = _mm512_loadu_si512(x.as_ptr().add(i) as *const __m512i);
                let b = _mm512_loadu_si512(y.as_ptr().add(i) as *const __m512i);
                lo = _mm512_xor_si512(lo, _mm512_clmulepi64_epi128(a, b, 0x00));
                hi = _mm512_xor_si512(hi, _mm512_clmulepi64_epi128(a, b, 0x11));
                mid = _mm512_ternarylogic_epi64(mid, _mm512_clmulepi64_epi128(a, b, 0x01), _mm512_clmulepi64_epi128(a, b, 0x10), 0x96);
            }
            let t = |v: __m512i| -> [u128; 4] { std::mem::transmute(v) };
            finish(t(lo), t(mid), t(hi))
        }
    }
}

/// `Σ x_i + y_i`: the same loads as a dot product without the multiply (the bandwidth ceiling).
fn xor_sum(x: &[K], y: &[K]) -> K {
    x.iter().zip(y).fold(K::ZERO, |acc, (p, q)| acc + *p + *q)
}

/// Wall-clock ns per element of `kernel` over two vectors, at 1 thread and at all threads, for
/// three working sets: L1 (`2^9` elements per vector and thread, 16 KB), L2 (`2^14`, 512 KB) and
/// DRAM (two `2^26`-element vectors, 2 GiB in all, split across the threads and streamed once per
/// rep). Same element count per run so the figures compare.
fn by_working_set() -> serde_json::Value {
    let threads = rayon::current_num_threads();
    let big = 1usize << 26;
    let (a, b) = (rng_vec_par(big, 5), rng_vec_par(big, 6));
    // `dot`: `util::dot` (unreduced accumulation). `dot_reduced`: `acc + x*y`, what the
    // sum-check and GKR loops do, with whichever product `K::mul` compiles to.
    #[allow(unused_mut)]
    let mut kernels: Vec<(&str, fn(&[K], &[K]) -> K)> =
        vec![("dot", dot), ("dot_reduced", dot_reduced), ("xor_sum_no_multiply", xor_sum)];
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    kernels.extend([("dot_reduced_schoolbook", dot_schoolbook as fn(&[K], &[K]) -> K), ("dot_reduced_karatsuba", dot_karatsuba)]);
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    {
        let (x, y) = (&a[..1 << 12], &b[..1 << 12]);
        assert_eq!(wide::dot_ymm(x, y), dot(x, y));
        assert_eq!(wide::dot_zmm(x, y), dot(x, y));
        kernels.extend([("dot_ymm_2_per_instruction", wide::dot_ymm as fn(&[K], &[K]) -> K), ("dot_zmm_4_per_instruction", wide::dot_zmm)]);
    }
    let mut out = serde_json::Map::new();
    for (name, kernel) in kernels {
        let mut m = serde_json::Map::new();
        for (set, len) in [("l1", 1usize << 9), ("l2", 1 << 14)] {
            // 1 thread: one slice, repeated. All threads: each its own slice, repeated.
            let reps = (1usize << 27) / len;
            let t = Instant::now();
            let mut acc = K::ZERO;
            for _ in 0..reps / 16 {
                acc += kernel(black_box(&a[..len]), black_box(&b[..len]));
            }
            m.insert(format!("{set}_1_thread"), json!(t.elapsed().as_secs_f64() * 1e9 / ((reps / 16) * len) as f64));
            let t = Instant::now();
            let acc2 = (0..threads)
                .into_par_iter()
                .map(|i| {
                    let s = i * len;
                    let (x, y) = (&a[s..s + len], &b[s..s + len]);
                    (0..reps).fold(K::ZERO, |acc, _| acc + kernel(black_box(x), black_box(y)))
                })
                .reduce(|| K::ZERO, |p, q| p + q);
            m.insert(format!("{set}_all_threads_wall"), json!(t.elapsed().as_secs_f64() * 1e9 / (threads * reps * len) as f64));
            black_box((acc, acc2));
        }
        // DRAM: 1 thread streams a quarter of the vectors; all threads stream all of them, twice.
        let t = Instant::now();
        let acc = kernel(black_box(&a[..big / 4]), black_box(&b[..big / 4]));
        m.insert("dram_1_thread".into(), json!(t.elapsed().as_secs_f64() * 1e9 / (big / 4) as f64));
        let chunk = big / (threads * 16);
        let t = Instant::now();
        let mut acc2 = K::ZERO;
        for _ in 0..2 {
            acc2 += a.par_chunks(chunk).zip(b.par_chunks(chunk)).map(|(x, y)| kernel(x, y)).reduce(|| K::ZERO, |p, q| p + q);
        }
        m.insert("dram_all_threads_wall".into(), json!(t.elapsed().as_secs_f64() * 1e9 / (2 * big) as f64));
        black_box((acc, acc2));
        out.insert(name.into(), serde_json::Value::Object(m));
    }
    out.insert("units".into(), json!("wall ns per element pair (one product); 32 bytes read per pair"));
    serde_json::Value::Object(out)
}

fn rng_vec_par(n: usize, seed: u64) -> Vec<K> {
    let chunk = 1usize << 16;
    (0..n / chunk).into_par_iter().flat_map_iter(|c| rng_vec(chunk, seed ^ ((c as u64) << 20))).collect()
}

/// Lookups as `gkr::Leaves::entry` would make them column by column: for each column, a sweep over the groups,
/// one entry `lut[grp][byte(col, grp)]` each, the bytes column-major (the code uses
/// the group-major `Bytes` instead, which reads one group's table at a time). Into `2^16` tables of
/// `[K; 256]` (268 MB, `ℓ₁/8` at seq-32's `r₁ = 19`) against the same count into one 4 KB table.
/// The looked-up values are only added (XOR), so this times the loads.
fn lookup_bench() -> serde_json::Value {
    let groups = 1usize << 16;
    let lut: Vec<[K; 256]> =
        (0..groups).into_par_iter().map(|g| <[K; 256]>::try_from(rng_vec(256, 1000 + g as u64)).unwrap()).collect();
    let cols = 1usize << 10;
    let bytes: Vec<u8> = rng_vec(cols * groups / 16, 7).iter().flat_map(|x| x.0.to_le_bytes()).collect();
    let sweep = |c: usize, mask: usize| -> K {
        let bs = &bytes[c * groups..(c + 1) * groups];
        bs.iter().enumerate().fold(K::ZERO, |acc, (g, b)| acc + lut[g & mask][*b as usize])
    };
    let run = |mask: usize, threads: bool| -> f64 {
        let ncols = if threads { cols } else { cols / 16 };
        let t = Instant::now();
        let acc = if threads {
            (0..ncols).into_par_iter().map(|c| sweep(c, mask)).reduce(|| K::ZERO, |p, q| p + q)
        } else {
            (0..ncols).fold(K::ZERO, |acc, c| acc + sweep(c, mask))
        };
        black_box(acc);
        t.elapsed().as_secs_f64() * 1e9 / (ncols * groups) as f64
    };
    // Warm both (page faults, THP) before timing.
    black_box(run(groups - 1, true));
    json!({"tables": groups, "table_bytes": 4096, "lookups_all_threads": cols * groups,
           "ns_per_lookup_268MB_all_threads_wall": run(groups - 1, true),
           "ns_per_lookup_4KB_all_threads_wall": run(0, true),
           "ns_per_lookup_268MB_1_thread": run(groups - 1, false),
           "ns_per_lookup_4KB_1_thread": run(0, false)})
}
