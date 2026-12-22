// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure MoE routing math for [`ExpertRouter`](crate::ExpertRouter) backends.
//!
//! Extracted from corinth-canal `src/moe/routing.rs` patterns (`synthetic_gate_scores`,
//! softmax, top-k). **No** checkpoint matmul / GGUF / Safetensors I/O.
//!
//! Use these helpers to build deterministic, file-free routers such as
//! `StubExpertRouter` and `SyntheticExpertRouter` from the `backends` feature.

use std::cmp::Ordering;

use crate::error::{HybridError, Result};

/// Soft upper bound for synthetic / stub expert counts.
///
/// Two reasons, one numeric and one about resources:
///
/// - **Accuracy:** the `f64` softmax normalizer keeps the weight sum within f32
///   round-off for any `n` up to this bound (see `softmax`); past it nothing
///   here has been validated.
/// - **Memory and time per route:** every route materializes all `n` weights.
///   `softmax` materializes one `n`-element weight buffer (about 4n bytes peak
///   beyond the input slice, about 4 MB at this bound), and
///   `top_k_indices` builds `n` `(usize, f32)` pairs (16 bytes each on 64-bit).
///   Softmax costs about 5 ms at this bound on a desktop CPU (order of
///   magnitude, single run). This is a sanity bound, not a latency budget.
pub const MAX_REASONABLE_EXPERTS: usize = 1_000_000;

/// Synthetic gate scores from an embedding and expert count.
///
/// Partitions the embedding across experts so **every** element is used:
/// base chunk size `width / num_experts`, with the first `width % num_experts`
/// experts getting one extra element. When `num_experts > width`, the first
/// `width` experts each get one element and the rest score `0.0`.
///
/// Empty embedding → zeros for each expert. Zero experts → empty vec.
pub fn synthetic_gate_scores(num_experts: usize, embedding: &[f32]) -> Vec<f32> {
    if num_experts == 0 {
        return Vec::new();
    }
    if embedding.is_empty() {
        return vec![0.0; num_experts];
    }
    let width = embedding.len();
    let base = width / num_experts;
    let rem = width % num_experts;
    let mut gate_scores = Vec::with_capacity(num_experts);
    let mut start = 0;
    for expert_id in 0..num_experts {
        let len = base + usize::from(expert_id < rem);
        if len == 0 {
            gate_scores.push(0.0);
        } else {
            let end = start + len;
            gate_scores.push(embedding[start..end].iter().sum());
            start = end;
        }
    }
    debug_assert_eq!(start, width);
    gate_scores
}

/// Numerically stable softmax over scores (sums to ~1 when non-empty).
///
/// # Non-finite policy
///
/// Each case takes the limit of softmax for the scores it is given. No case
/// falls back to a uniform distribution to hide a bad score.
///
/// - **Any `NaN`** → `Err(InvalidConfig)` naming the first `NaN` index, even if
///   other scores are `±Inf`. A `NaN` score has no defined weight.
/// - **One or more `+Inf`** → each `+Inf` index gets `1 / k` of the mass
///   (`k` = number of `+Inf` scores) and every other index gets exactly `0.0`.
///   A single `+Inf` gives a one-hot result.
/// - **All `-Inf`** → uniform `1 / n`. All scores are equal, so this is the
///   limit of `softmax([c; n])` as `c → -∞`. Its normalized entropy is `1.0`,
///   so callers that need to detect "no expert scored" should check the scores.
/// - **Some `-Inf` with a finite max** → `-Inf` indices get exactly `0.0`.
/// - Empty input → `Ok(vec![])`.
///
/// Large finite scores (e.g. `1e30`) take the normal max-subtracted path.
///
/// # Errors
///
/// [`HybridError::InvalidConfig`] if any score is `NaN`.
pub fn softmax(scores: &[f32]) -> Result<Vec<f32>> {
    if let Some(index) = scores.iter().position(|s| s.is_nan()) {
        return Err(HybridError::InvalidConfig(format!(
            "softmax: score[{index}] is NaN (of {} scores); NaN scores are rejected, not \
             sanitized",
            scores.len()
        )));
    }
    if scores.is_empty() {
        return Ok(Vec::new());
    }
    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max_score == f32::INFINITY {
        let k = scores.iter().filter(|&&s| s == f32::INFINITY).count();
        let share = (1.0 / k as f64) as f32;
        return Ok(scores
            .iter()
            .map(|&s| if s == f32::INFINITY { share } else { 0.0 })
            .collect());
    }
    if max_score == f32::NEG_INFINITY {
        // NaN is excluded above, so every score is -Inf.
        let u = (1.0 / scores.len() as f64) as f32;
        return Ok(vec![u; scores.len()]);
    }
    let mut weights: Vec<f32> = Vec::with_capacity(scores.len());
    weights.extend(scores.iter().map(|&score| (score - max_score).exp()));
    // The normalizer MUST be accumulated in f64. Naive f32 summation of `n`
    // non-negative terms carries relative error up to `n * u` (u = 2^-24), and
    // that error lands on the denominator, so it passes essentially undivided
    // into the sum of the returned weights: at MAX_REASONABLE_EXPERTS the
    // weights re-accumulate to 1 +/- ~1.5e-2 (worse for score shapes whose tail
    // absorbs into the running sum, measured up to 4.8e-2). No downstream
    // tolerance can tell that apart from a genuinely unnormalized distribution.
    // In f64 the denominator is exact to ~n * 2^-53, leaving one f32 rounding
    // per weight -- a bound independent of `n`.
    //
    // With a finite max, the max term is exp(0) = 1 and every term lies in
    // [0, 1], so 1 <= sum_exp <= n. No fallback is needed.
    let sum_exp: f64 = weights.iter().map(|&v| f64::from(v)).sum();
    debug_assert!(sum_exp >= 1.0 && sum_exp.is_finite());
    for w in &mut weights {
        *w = (f64::from(*w) / sum_exp) as f32;
    }
    Ok(weights)
}

/// Indices of the `top_k` largest weights (descending). NaN weights sort last.
///
/// Returns at most `weights.len()` indices. `top_k == 0` yields empty. Ties
/// (including NaN with NaN) are broken by lower index first.
///
/// # Complexity
///
/// `O(n + k log k)` time for `n = weights.len()` and `k = top_k.min(n)`:
/// a quickselect partition around the `k`-th element, then a sort of only the
/// `k` winners. Extra memory is `n` `(usize, f32)` pairs.
pub fn top_k_indices(weights: &[f32], top_k: usize) -> Vec<usize> {
    if top_k == 0 || weights.is_empty() {
        return Vec::new();
    }
    let k = top_k.min(weights.len());
    let mut indexed: Vec<(usize, f32)> = weights.iter().copied().enumerate().collect();
    // Total order: descending weight, NaN last, then lower index first. The
    // index tie-break makes the unstable select/sort deterministic and equal to
    // a stable sort on the weight alone.
    let cmp =
        |a: &(usize, f32), b: &(usize, f32)| weight_order(a.1, b.1).then_with(|| a.0.cmp(&b.0));
    if k < indexed.len() {
        indexed.select_nth_unstable_by(k - 1, cmp);
        indexed.truncate(k);
    }
    indexed.sort_unstable_by(cmp);
    indexed.into_iter().map(|(idx, _)| idx).collect()
}

/// Descending weight order with NaN after every finite value.
fn weight_order(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.partial_cmp(&a).unwrap_or(Ordering::Equal),
    }
}

/// Shannon entropy of a discrete distribution, normalized by `ln(n)` into `[0, 1]`.
///
/// Finite positive weights are renormalized to sum to one in `f64` before the
/// entropy is calculated. Zero, negative, and non-finite weights are ignored;
/// `n` remains the input length. A vector with no positive finite mass returns
/// `0.0`. Empty or single-weight input also returns `0.0`.
///
/// Accumulates in `f64` for large expert counts.
pub fn routing_entropy(weights: &[f32]) -> f32 {
    if weights.len() <= 1 {
        return 0.0;
    }

    let weight_sum: f64 = weights
        .iter()
        .copied()
        .filter(|w| w.is_finite() && *w > 0.0)
        .map(f64::from)
        .sum();
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return 0.0;
    }

    let entropy: f64 = weights
        .iter()
        .copied()
        .filter(|w| w.is_finite() && *w > 0.0)
        .map(|w| {
            let probability = f64::from(w) / weight_sum;
            -probability * probability.ln()
        })
        .sum();
    let max_entropy = (weights.len() as f64).ln();
    if max_entropy > 0.0 {
        (entropy / max_entropy).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Return softmax weights, top-k expert IDs, and normalized routing entropy.
///
/// Selection ranks pre-softmax gate scores in descending order, with lower
/// expert IDs first on ties. This preserves the ranking when softmax rounds
/// distinct scores to the same weight. Entropy uses the full distribution.
///
/// # Errors
///
/// - Empty embedding
/// - `num_experts == 0` or `top_k == 0`
/// - `num_experts > MAX_REASONABLE_EXPERTS`
/// - Any gate score is `NaN`. This happens when the embedding contains `NaN`,
///   or when `+Inf` and `-Inf` fall in the same expert's chunk.
///
/// Gate scores follow the [`softmax`] non-finite policy. An expert whose chunk
/// sums to `+Inf` (an `Inf` element, or finite overflow) takes all the weight,
/// split equally with any other `+Inf` experts.
pub fn route_synthetic(
    embedding: &[f32],
    num_experts: usize,
    top_k: usize,
) -> Result<(Vec<f32>, Vec<usize>, f32)> {
    if embedding.is_empty() {
        return Err(HybridError::InvalidConfig(
            "route_synthetic: embedding must be non-empty".into(),
        ));
    }
    if num_experts == 0 {
        return Err(HybridError::InvalidConfig(
            "route_synthetic: num_experts must be >= 1".into(),
        ));
    }
    if num_experts > MAX_REASONABLE_EXPERTS {
        return Err(HybridError::InvalidConfig(format!(
            "route_synthetic: num_experts ({num_experts}) exceeds max {MAX_REASONABLE_EXPERTS}"
        )));
    }
    if top_k == 0 {
        return Err(HybridError::InvalidConfig(
            "route_synthetic: top_k must be >= 1".into(),
        ));
    }
    let scores = synthetic_gate_scores(num_experts, embedding);
    if let Some(expert) = scores.iter().position(|s| s.is_nan()) {
        return Err(HybridError::InvalidConfig(format!(
            "route_synthetic: gate score for expert {expert} is NaN (embedding contains NaN, \
             or +Inf and -Inf in the same chunk)"
        )));
    }
    let weights = softmax(&scores)?;
    let selected = top_k_indices(&scores, top_k.min(num_experts));
    let entropy = routing_entropy(&weights);
    Ok((weights, selected, entropy))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pre-RM-1470 softmax (separate `exp` buffer then second output `Vec`).
    /// Used as the independent two-buffer reference for bit-identical parity.
    fn softmax_reference(scores: &[f32]) -> Result<Vec<f32>> {
        if let Some(index) = scores.iter().position(|s| s.is_nan()) {
            return Err(HybridError::InvalidConfig(format!(
                "softmax: score[{index}] is NaN (of {} scores); NaN scores are rejected, not \
                 sanitized",
                scores.len()
            )));
        }
        if scores.is_empty() {
            return Ok(Vec::new());
        }
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_score == f32::INFINITY {
            let k = scores.iter().filter(|&&s| s == f32::INFINITY).count();
            let share = (1.0 / k as f64) as f32;
            return Ok(scores
                .iter()
                .map(|&s| if s == f32::INFINITY { share } else { 0.0 })
                .collect());
        }
        if max_score == f32::NEG_INFINITY {
            let u = (1.0 / scores.len() as f64) as f32;
            return Ok(vec![u; scores.len()]);
        }
        let exp_scores: Vec<f32> = scores
            .iter()
            .map(|&score| (score - max_score).exp())
            .collect();
        let sum_exp: f64 = exp_scores.iter().map(|&v| f64::from(v)).sum();
        Ok(exp_scores
            .into_iter()
            .map(|v| (f64::from(v) / sum_exp) as f32)
            .collect())
    }

    /// The pre-RM-1470 implementation: full stable sort.
    ///
    /// Deliberately has no index tie-break: it relies on `sort_by` being stable
    /// (guaranteed by std) so equal weights keep input order, i.e. lower index
    /// first. That is the independent oracle for the explicit tie-break in
    /// `top_k_indices`; keep `weight_order` free of index logic.
    fn top_k_reference(weights: &[f32], top_k: usize) -> Vec<usize> {
        if top_k == 0 || weights.is_empty() {
            return Vec::new();
        }
        let mut indexed: Vec<(usize, f32)> = weights.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| weight_order(a.1, b.1));
        indexed
            .into_iter()
            .take(top_k.min(weights.len()))
            .map(|(idx, _)| idx)
            .collect()
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn softmax_matches_two_buffer_reference_on_random_finite_and_non_finite_inputs() {
        let mut st = 0x1470_u64 ^ 0xBEEF_u64;
        for _ in 0..2_000 {
            let n = (lcg(&mut st) % 48) as usize + 1;
            let scores: Vec<f32> = (0..n)
                .map(|_| {
                    let kind = lcg(&mut st) % 12;
                    match kind {
                        0..=2 => 0.0,
                        3..=5 => (lcg(&mut st) % 20) as f32 * 0.1 - 1.0,
                        6 => f32::NEG_INFINITY,
                        7 => f32::INFINITY,
                        8 => f32::NAN,
                        _ => (lcg(&mut st) % 1000) as f32 / 100.0,
                    }
                })
                .collect();
            if scores.iter().any(|s| s.is_nan()) {
                assert_eq!(
                    softmax(&scores).map_err(|e| e.to_string()),
                    softmax_reference(&scores).map_err(|e| e.to_string())
                );
                continue;
            }
            let got = softmax(&scores).unwrap();
            let expect = softmax_reference(&scores).unwrap();
            assert_eq!(got, expect, "scores={scores:?}");
        }
    }

    #[test]
    fn softmax_matches_reference_on_fixed_non_finite_cases() {
        for scores in [
            vec![] as Vec<f32>,
            vec![1.0, 2.0, 3.0],
            vec![f32::INFINITY, 0.0, 0.0],
            vec![f32::INFINITY, f32::INFINITY, 1.0],
            vec![f32::NEG_INFINITY; 4],
            vec![f32::NEG_INFINITY, 0.0, 0.0],
            vec![0.0, 1e30, -1e30],
        ] {
            assert_eq!(
                softmax(&scores).unwrap(),
                softmax_reference(&scores).unwrap(),
                "{scores:?}"
            );
        }
    }

    #[test]
    fn top_k_matches_full_sort_on_random_inputs_with_nan_and_ties() {
        let mut st = 0x5eed_u64;
        for _ in 0..2_000 {
            let n = (lcg(&mut st) % 64) as usize + 1;
            let weights: Vec<f32> = (0..n)
                .map(|_| match lcg(&mut st) % 8 {
                    0 => f32::NAN,
                    1 => 0.0,
                    2 => -0.0,
                    3 => f32::INFINITY,
                    // few distinct values -> many ties
                    _ => (lcg(&mut st) % 5) as f32 * 0.25,
                })
                .collect();
            let k = (lcg(&mut st) % (n as u64 + 3)) as usize;
            assert_eq!(
                top_k_indices(&weights, k),
                top_k_reference(&weights, k),
                "weights={weights:?} k={k}"
            );
        }
    }

    #[test]
    fn top_k_ties_prefer_lower_index() {
        assert_eq!(top_k_indices(&[1.0, 1.0, 1.0, 1.0], 2), vec![0, 1]);
        assert_eq!(top_k_indices(&[f32::NAN, f32::NAN, 0.0], 3), vec![2, 0, 1]);
    }

    /// Exercises the largest accepted size. Run with
    /// `cargo test --release -- --ignored top_k_stress`.
    #[test]
    #[ignore = "stress: n = MAX_REASONABLE_EXPERTS"]
    fn top_k_stress_at_max_experts() {
        let n = MAX_REASONABLE_EXPERTS;
        let scores: Vec<f32> = (0..n).map(|i| ((i * 7919) % n) as f32 / n as f32).collect();
        let weights = softmax(&scores).unwrap();
        let top = top_k_indices(&weights, 8);
        assert_eq!(top.len(), 8);
        assert_eq!(top, top_k_reference(&weights, 8));
        assert!(top.windows(2).all(|w| weights[w[0]] >= weights[w[1]]));
    }

    #[test]
    fn softmax_sums_to_one() {
        let w = softmax(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(w.len(), 3);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(w[2] > w[1] && w[1] > w[0]);
    }

    /// Locks the invariant [`crate::ReverseHybridPath`] relies on: re-accumulating
    /// the returned `f32` weights in `f64` stays within a couple of `f32`
    /// roundings of `1.0` at **every** expert count and score shape.
    ///
    /// The adversarial shape is two-level -- a small head at the max and a long
    /// tail just small enough that its terms absorb into a running `f32` sum.
    /// With an `f32` denominator this drifts to ~4.8e-2 at
    /// [`MAX_REASONABLE_EXPERTS`]; with the `f64` denominator it stays under `2u`.
    #[test]
    fn softmax_sum_stays_within_f32_roundoff_at_every_scale() {
        const U: f64 = 5.960_464_477_539_063e-8; // f32::EPSILON / 2
        for n in [1_000usize, 100_000, MAX_REASONABLE_EXPERTS] {
            let hi = (n / 50).max(1); // 2% head: the measured worst case
            let m = -((hi as f64 * U).ln()) as f32;
            let mut scores = vec![-m; n];
            for s in scores.iter_mut().take(hi) {
                *s = 0.0;
            }
            let sum: f64 = softmax(&scores)
                .unwrap()
                .iter()
                .map(|&w| f64::from(w))
                .sum();
            assert!(
                (sum - 1.0).abs() <= 2.0 * U,
                "n={n}: f64-re-accumulated softmax sum {sum} drifts {:e} (> 2u)",
                (sum - 1.0).abs()
            );
        }
    }

    #[test]
    fn softmax_empty_is_empty() {
        assert!(softmax(&[]).unwrap().is_empty());
    }

    #[test]
    fn softmax_single_pos_inf_is_one_hot_on_that_index() {
        assert_eq!(
            softmax(&[f32::INFINITY, 0.0, 0.0]).unwrap(),
            vec![1.0, 0.0, 0.0]
        );
        // Not at index 0, alongside a larger finite score and a -Inf.
        assert_eq!(
            softmax(&[1e30, -3.0, f32::INFINITY, f32::NEG_INFINITY]).unwrap(),
            vec![0.0, 0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn softmax_multiple_pos_inf_split_mass_only_among_them() {
        let w = softmax(&[f32::INFINITY, 5.0, f32::INFINITY, 0.0, f32::INFINITY]).unwrap();
        let third = (1.0f64 / 3.0) as f32;
        assert_eq!(w, vec![third, 0.0, third, 0.0, third]);
        let sum: f64 = w.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() <= crate::WEIGHT_SUM_TOLERANCE);
    }

    #[test]
    fn softmax_rejects_any_nan() {
        for scores in [
            vec![f32::NAN, 1.0],
            vec![1.0, 2.0, f32::NAN],
            vec![f32::NAN, f32::NAN],
            // NaN must not be masked by the +Inf or all--Inf branches.
            vec![f32::INFINITY, f32::NAN],
            vec![f32::NEG_INFINITY, f32::NAN],
        ] {
            assert!(
                matches!(softmax(&scores), Err(HybridError::InvalidConfig(_))),
                "{scores:?} must be rejected"
            );
        }
    }

    #[test]
    fn softmax_all_neg_inf_is_uniform() {
        assert_eq!(softmax(&[f32::NEG_INFINITY; 4]).unwrap(), vec![0.25; 4]);
    }

    #[test]
    fn softmax_partial_neg_inf_gets_exact_zero() {
        let w = softmax(&[f32::NEG_INFINITY, 0.0, 0.0]).unwrap();
        assert_eq!(w, vec![0.0, 0.5, 0.5]);
    }

    #[test]
    fn softmax_large_finite_is_one_hot_and_normalized() {
        let w = softmax(&[0.0, 1e30, -1e30]).unwrap();
        assert_eq!(w, vec![0.0, 1.0, 0.0]);
        let sum: f64 = w.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() <= crate::WEIGHT_SUM_TOLERANCE);
    }

    #[test]
    fn top_k_deterministic() {
        let idx = top_k_indices(&[0.1, 0.5, 0.2, 0.2], 2);
        assert_eq!(idx, vec![1, 2]); // 0.5 first, then first 0.2 at index 2
        assert!(top_k_indices(&[1.0], 0).is_empty());
    }

    #[test]
    fn top_k_nan_sorts_last() {
        let idx = top_k_indices(&[0.1, f32::NAN, 0.9], 2);
        assert_eq!(idx, vec![2, 0]);
        assert!(!idx.contains(&1));
    }

    #[test]
    fn synthetic_scores_uses_full_embedding() {
        // len 5, 2 experts → chunks [0..3] and [3..5] (remainder to first)
        let emb = [1.0, 1.0, 1.0, 10.0, 10.0];
        let s = synthetic_gate_scores(2, &emb);
        assert_eq!(s.len(), 2);
        assert!((s[0] - 3.0).abs() < 1e-5);
        assert!((s[1] - 20.0).abs() < 1e-5);
    }

    #[test]
    fn synthetic_scores_more_experts_than_dims() {
        let emb = [1.0, 2.0];
        let s = synthetic_gate_scores(4, &emb);
        assert_eq!(s, vec![1.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn synthetic_scores_deterministic() {
        let emb = [1.0, 2.0, 3.0, 4.0];
        let a = synthetic_gate_scores(2, &emb);
        let b = synthetic_gate_scores(2, &emb);
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
    }

    #[test]
    fn entropy_uniform_near_one() {
        let u = vec![0.25; 4];
        assert!((routing_entropy(&u) - 1.0).abs() < 1e-5);
        assert!((routing_entropy(&[1.0, 1.0]) - 1.0).abs() < 1e-5);
        assert!((routing_entropy(&[1.0 / 3.0; 3]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn entropy_is_scale_invariant_and_delta_is_zero() {
        let normalized = routing_entropy(&[0.25, 0.75]);
        let unnormalized = routing_entropy(&[1.0, 3.0]);
        assert!((unnormalized - normalized).abs() < 1e-5);
        assert_eq!(routing_entropy(&[2.0, 0.0]), 0.0);
    }

    #[test]
    fn entropy_empty_and_single_weight_are_zero() {
        assert_eq!(routing_entropy(&[]), 0.0);
        assert_eq!(routing_entropy(&[0.0, 0.0]), 0.0);
        assert_eq!(routing_entropy(&[1.0]), 0.0);
        assert_eq!(routing_entropy(&[2.0]), 0.0);
    }

    #[test]
    fn route_synthetic_happy_path() {
        let (w, sel, h) = route_synthetic(&[1.0, 0.0, 2.0, 0.0], 4, 2).unwrap();
        assert_eq!(w.len(), 4);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(sel.len(), 2);
        assert!((0.0..=1.0).contains(&h));
    }

    #[test]
    fn route_synthetic_ranks_scores_when_tail_weights_underflow() {
        let (weights, selected, entropy) =
            route_synthetic(&[0.0, -200.0, -120.0, 0.0], 4, 3).unwrap();
        assert_eq!(weights, [0.5, 0.0, 0.0, 0.5]);
        assert_eq!(entropy, 0.5);
        assert_eq!(selected, [0, 3, 2]);
    }

    #[test]
    fn route_synthetic_rejects_empty_and_huge() {
        assert!(route_synthetic(&[], 2, 1).is_err());
        assert!(route_synthetic(&[1.0], 0, 1).is_err());
        assert!(route_synthetic(&[1.0], MAX_REASONABLE_EXPERTS + 1, 1).is_err());
    }

    #[test]
    fn route_synthetic_rejects_nan_gate_scores() {
        // NaN element in expert 1's chunk.
        assert!(matches!(
            route_synthetic(&[1.0, 0.0, f32::NAN, 0.0], 2, 1),
            Err(HybridError::InvalidConfig(_))
        ));
        // +Inf and -Inf in the same chunk sum to NaN.
        assert!(matches!(
            route_synthetic(&[f32::INFINITY, f32::NEG_INFINITY, 1.0, 2.0], 2, 1),
            Err(HybridError::InvalidConfig(_))
        ));
    }

    #[test]
    fn route_synthetic_pos_inf_chunk_takes_all_weight() {
        // Expert 2 sees +Inf; expert 0 has the largest finite score.
        let (w, sel, h) = route_synthetic(&[9.0, 0.0, f32::INFINITY, 0.0], 4, 2).unwrap();
        assert_eq!(w, vec![0.0, 0.0, 1.0, 0.0]);
        assert_eq!(sel[0], 2);
        assert_eq!(h, 0.0);
    }
}
