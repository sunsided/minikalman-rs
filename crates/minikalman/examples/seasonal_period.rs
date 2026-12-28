//! Finds the seasonal period of a time series with one runtime-sized filter.
//!
//! A daily count goes up and down with the week, a monthly one with the year. If the period is
//! unknown, try all of them: build the model for each candidate period, run the filter over the
//! series and add up the log-likelihood. The model that predicts the series best has the largest sum.
//!
//! ## Model
//!
//! The series is a slowly moving level plus a seasonal pattern that may change slowly, the basic
//! structural model of Harvey. For the period `s` it has `s` states: the level `μ` and the seasonal
//! effects `γ` of the current and the `s − 2` previous steps. The effects of one full season sum to
//! about zero, so the next one is minus the sum of the last `s − 1`:
//!
//! ```text
//! μₖ₊₁ = μₖ + noise
//! γₖ₊₁ = −(γₖ + γₖ₋₁ + … + γₖ₋ₛ₊₂) + noise
//! yₖ   = μₖ + γₖ + noise
//! ```
//!
//! With `s = 1` there is no season, only the level.
//!
//! ## Why a runtime-sized filter
//!
//! The number of states is the period, and the candidates go from 1 to 24. One compiled filter per
//! candidate means 24 copies of the code. One compiled filter for 24 states, with the unused ones
//! at zero, does the work of 24 states for every candidate. [`DynamicKalman`] needs one copy and only
//! does the work of the candidate. All candidates use the same workspace, one after the other.
//!
//! ## Comparing models of different size
//!
//! A larger model has more unknown start values, and learning them costs likelihood: until the first
//! season is over, every prediction is a guess. This is why a period of 24 does not win over 12,
//! although it describes the same series. It needs a realistic prior variance. With a huge one, the
//! penalty depends on that number instead of on the data.
//!
//! ## Output and bounds
//!
//! The example generates series with known periods, prints the best candidates for each, and fails
//! unless the true period wins every time. The noise is seeded, so the output is the same on every
//! run.
//!
//! Run with `cargo run --example seasonal-period --features=std`.

#![forbid(unsafe_code)]

use minikalman::dynamic::{DynamicKalman, workspace_len};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// The longest period to try, e.g. the hours of a day.
const LONGEST: usize = 24;

/// Length of every series.
const SAMPLES: usize = 200;

/// Variance of the change of the level per step.
const LEVEL_NOISE: f64 = 0.01;

/// Variance of the change of the seasonal pattern per step.
const SEASONAL_NOISE: f64 = 0.001;

/// Variance of the measurement noise.
const MEASUREMENT_NOISE: f64 = 0.25;

/// Prior variance of the level and of every seasonal effect.
const PRIOR: f64 = 4.0;

/// A candidate period with the log-likelihood of the series under its model.
#[derive(Clone, Copy)]
struct Candidate {
    /// The period in samples; `1` means no season.
    period: usize,
    /// The sum of the log-likelihoods of all samples.
    log_likelihood: f64,
}

fn main() {
    // One workspace for all models.
    let mut workspace = [0.0; workspace_len(LONGEST)];
    println!(
        "Workspace for up to {LONGEST} states: {} values",
        workspace.len()
    );

    for (seed, period) in [1, 4, 7, 12, 24].into_iter().enumerate() {
        let series = generate(period, seed as u64);
        let ranking = rank_periods(&series, &mut workspace);

        println!("\nTrue period {period}:");
        for candidate in &ranking[..3] {
            println!(
                "  period {:2}   log-likelihood {:8.1}",
                candidate.period, candidate.log_likelihood
            );
        }

        assert_eq!(ranking[0].period, period, "the true period must win");
    }
}

/// Returns all candidate periods, the most likely one first.
fn rank_periods(series: &[f64], workspace: &mut [f64]) -> Vec<Candidate> {
    let mut candidates: Vec<_> = (1..=LONGEST)
        .map(|period| Candidate {
            period,
            log_likelihood: log_likelihood(period, series, workspace),
        })
        .collect();

    candidates.sort_by(|a, b| b.log_likelihood.total_cmp(&a.log_likelihood));
    candidates
}

/// Returns the log-likelihood of `series` under the seasonal model with the given period.
fn log_likelihood(period: usize, series: &[f64], workspace: &mut [f64]) -> f64 {
    let mut filter = seasonal_filter(period, workspace);

    // y = μ + γ; without a season there is no γ.
    let mut h = [0.0; LONGEST];
    h[..period.min(2)].fill(1.0);

    let mut total = 0.0;
    for &y in series {
        let status = filter.correct_scalar(&h[..period], y, MEASUREMENT_NOISE);
        assert!(status.is_applied(), "the model has positive variances");
        total += filter.log_likelihood();
        filter.predict();
    }

    total
}

/// Sets up the filter of the seasonal model: state 0 is the level, the others are the seasonal
/// effects, the current one first.
fn seasonal_filter(period: usize, workspace: &mut [f64]) -> DynamicKalman<'_, f64> {
    let n = period;
    let mut filter =
        DynamicKalman::new(n, workspace).expect("the workspace fits the longest period");

    let a = filter.state_transition_mut();
    a[0] = 1.0;
    if n > 1 {
        a[n + 1..2 * n].fill(-1.0);
    }
    for i in 2..n {
        a[i * n + i - 1] = 1.0;
    }

    let q = filter.process_noise_mut();
    q[0] = LEVEL_NOISE;
    if n > 1 {
        q[n + 1] = SEASONAL_NOISE;
    }

    for i in 0..n {
        filter.estimate_covariance_mut()[i * n + i] = PRIOR;
    }

    filter
}

/// Generates a series with a random seasonal pattern of the given period around a moving level.
fn generate(period: usize, seed: u64) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut normal = |variance: f64| {
        Normal::new(0.0, variance.sqrt())
            .expect("the variance is positive")
            .sample(&mut rng)
    };

    let mut pattern: Vec<f64> = (0..period).map(|_| normal(1.0)).collect();
    let mean = pattern.iter().sum::<f64>() / period as f64;
    pattern.iter_mut().for_each(|effect| *effect -= mean);

    let mut level = 1.0;
    (0..SAMPLES)
        .map(|k| {
            level += normal(LEVEL_NOISE);
            level + pattern[k % period] + normal(MEASUREMENT_NOISE)
        })
        .collect()
}
