//! The particle filter against exact results.

#![cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
#![forbid(unsafe_code)]

use minikalman::particle::{ParticleFilter, workspace_len};
use minikalman::prelude::CorrectionStatus;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

/// `ln 2π`.
const LN_TWO_PI: f64 = 1.837_877_066_409_345_5;

/// Asserts that the weights are not negative and add up to one.
fn assert_normalized(weights: &[f32]) {
    assert!(weights.iter().all(|&weight| weight >= 0.0));
    let sum: f32 = weights.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "{sum}");
}

#[test]
fn a_missing_particle_or_a_short_workspace_gives_no_filter() {
    let mut workspace = [7.0_f32; workspace_len(3) + 1];
    assert!(ParticleFilter::new(&mut [0_u8; 0], &mut workspace).is_none());
    assert!(ParticleFilter::new(&mut [0_u8; 4], &mut workspace).is_none());

    let mut particles = [1_u8, 2, 3];
    let filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();
    assert_eq!(filter.particles(), [1, 2, 3]);
    assert_normalized(filter.weights());
    assert_eq!(workspace[6], 7.0);
}

/// For a linear model with Gaussian noise, the Kalman filter is exact.
#[test]
fn a_linear_model_agrees_with_the_kalman_filter() {
    const N: usize = 20_000;
    const Q: f64 = 0.04;
    const R: f64 = 0.25;

    let mut rng = StdRng::seed_from_u64(1);
    let start = Normal::new(0.0, 2.0_f64.sqrt()).unwrap();
    let noise = Normal::new(0.0, Q.sqrt()).unwrap();

    let mut particles: Vec<f64> = (0..N).map(|_| start.sample(&mut rng)).collect();
    let mut workspace = vec![0.0_f64; workspace_len(N)];
    let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

    let (mut x, mut p) = (0.0, 2.0);
    let (mut log_likelihood, mut expected_log_likelihood) = (0.0, 0.0);

    for z in [1.0, 0.6, 1.3, 0.9, 1.1, 1.7, 1.2, 0.8] {
        filter.predict(|value| *value = 0.9 * *value + noise.sample(&mut rng));
        x *= 0.9;
        p = 0.81 * p + Q;

        let status = filter.correct(|value| {
            let error = z - *value;
            -0.5 * (LN_TWO_PI + R.ln() + error * error / R)
        });
        assert_eq!(status, CorrectionStatus::Applied);
        log_likelihood += filter.log_likelihood();

        let s = p + R;
        expected_log_likelihood += -0.5 * (LN_TWO_PI + s.ln() + (z - x) * (z - x) / s);
        x += p / s * (z - x);
        p *= R / s;

        if filter.effective_sample_size() < 0.5 * N as f64 {
            filter.resample(rng.r#gen());
        }

        let [mean] = filter.mean(|&value| [value]);
        let [variance] = filter.mean(|&value| [(value - mean) * (value - mean)]);
        assert!((mean - x).abs() < 0.03, "{mean} != {x}");
        assert!((variance / p - 1.0).abs() < 0.1, "{variance} != {p}");
    }

    // The logarithm of `micromath` is off by up to 0.1 in each of the eight steps.
    let tolerance = if cfg!(any(feature = "std", feature = "libm")) {
        0.15
    } else {
        1.0
    };
    let difference = log_likelihood - expected_log_likelihood;
    assert!(difference.abs() < tolerance, "{difference}");
}

/// Each particle gets `N·w` copies, rounded up or down, and survivors keep their place.
#[test]
fn resampling_copies_in_proportion_to_the_weight() {
    const N: usize = 64;
    let mut rng = StdRng::seed_from_u64(2);

    for round in 0..200 {
        let mut particles: Vec<usize> = (0..N).collect();
        let mut workspace = [0.0_f32; workspace_len(N)];
        let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

        // From nearly equal weights to a few heavy ones.
        let spread = 0.1 * round as f32;
        let status = filter.correct(|_| -spread * rng.r#gen::<f32>());
        assert!(status.is_applied());
        let weights = filter.weights().to_vec();
        assert_normalized(&weights);

        let uniform = match round {
            0 => 0.0,
            1 => 0.999_999_94,
            _ => rng.r#gen(),
        };
        filter.resample(uniform);

        for (i, weight) in weights.iter().enumerate() {
            let copies = filter.particles().iter().filter(|&&p| p == i).count();
            let expected = weight * N as f32;
            assert!(
                (copies as f32 - expected).abs() < 1.001,
                "round {round}: {copies} copies for {expected}"
            );
            assert!(copies == 0 || filter.particles()[i] == i);
        }

        assert!(filter.weights().iter().all(|&w| w == 1.0 / N as f32));
    }
}

/// A bad random number neither panics nor favors one particle.
#[test]
fn a_bad_random_number_still_resamples() {
    for uniform in [1.0, 5.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut particles = [0, 1, 2, 3];
        let mut workspace = [0.0_f32; workspace_len(4)];
        let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

        filter.resample(uniform);
        assert_eq!(filter.particles(), [0, 1, 2, 3], "{uniform}");
    }
}

/// All weight on one particle gives copies of only that particle.
#[test]
fn a_single_survivor_fills_every_place() {
    for survivor in 0..5 {
        let mut particles = [0, 1, 2, 3, 4];
        let mut workspace = [0.0_f32; workspace_len(5)];
        let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

        let status = filter.correct(|&mut p| {
            if p == survivor {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        });
        assert!(status.is_applied());
        assert!((filter.effective_sample_size() - 1.0).abs() < 1e-6);

        filter.resample(0.9);
        assert_eq!(filter.particles(), [survivor; 5]);
        assert!((filter.effective_sample_size() - 5.0).abs() < 1e-3);
    }
}

/// `e^-10000` is zero in `f32`, but the ratio of two such likelihoods is not.
#[test]
fn a_measurement_far_from_all_particles_still_ranks_them() {
    let mut particles = [0.0_f32, 1.0, 2.0];
    let mut workspace = [0.0_f32; workspace_len(3)];
    let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

    assert!(filter.correct(|&mut p| -10_000.0 + p).is_applied());
    assert_normalized(filter.weights());
    let ratio = filter.weights()[2] / filter.weights()[1];
    assert!((ratio - std::f32::consts::E).abs() < 0.1, "{ratio}");
    assert!((filter.log_likelihood() + 9_998.7).abs() < 0.2);
}

/// A `NaN` only removes its own particle.
#[test]
fn an_impossible_particle_loses_its_weight() {
    for first in [true, false] {
        let mut particles = [first, !first, false];
        let mut workspace = [0.0_f32; workspace_len(3)];
        let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

        let status = filter.correct(|&mut bad| if bad { f32::NAN } else { -1.0 });
        assert!(status.is_applied());
        assert_normalized(filter.weights());
        for (&bad, &weight) in filter.particles().iter().zip(filter.weights()) {
            assert_eq!(bad, weight == 0.0);
        }

        // Its weight stays zero, even if it is the only one that fits the next measurement.
        let status = filter.correct(|&mut bad| if bad { 0.0 } else { f32::NEG_INFINITY });
        assert_eq!(status, CorrectionStatus::NoLikelihood);
        let status = filter.correct(|&mut bad| if bad { 1e6 } else { -1.0 });
        assert!(status.is_applied());
        assert_normalized(filter.weights());
    }
}

/// A measurement that no particle explains changes nothing.
#[test]
fn a_rejected_measurement_keeps_the_weights() {
    let mut particles = [1.0_f32, 2.0, 3.0];
    let mut workspace = [0.0_f32; workspace_len(3)];
    let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();
    assert!(filter.correct(|&mut p| -p).is_applied());

    let weights = filter.weights().to_vec();
    let log_likelihood = filter.log_likelihood();
    for value in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        let status = filter.correct(|_| value);
        assert_eq!(status, CorrectionStatus::NoLikelihood);
        assert!(!status.is_applied());
        assert_eq!(filter.weights(), weights);
        assert_eq!(filter.log_likelihood(), log_likelihood);
    }

    filter.particles_mut().fill(5.0);
    filter.reset_weights();
    assert_eq!(filter.particles(), [5.0; 3]);
    assert!((filter.effective_sample_size() - 3.0).abs() < 1e-3);
}

/// A Kalman filter for a constant position, for one possible offset of the sensor.
#[derive(Clone)]
struct Hypothesis {
    /// The sensor measures the position plus this offset.
    offset: f64,
    /// Mean of the position.
    x: f64,
    /// Variance of the position.
    p: f64,
}

/// Particles that carry a Kalman filter give the exact posterior over the offsets.
#[test]
fn a_particle_can_hold_a_kalman_filter() {
    const R: f64 = 0.5;
    let mut particles = [-2.0, 0.0, 2.0].map(|offset| Hypothesis {
        offset,
        x: 0.0,
        p: 1.0,
    });
    let mut workspace = [0.0_f64; workspace_len(3)];
    let mut filter = ParticleFilter::new(&mut particles, &mut workspace).unwrap();

    let measurements = [1.4, 0.7, 1.2];
    for z in measurements {
        let status = filter.correct(|particle| {
            let y = z - particle.offset - particle.x;
            let s = particle.p + R;
            particle.x += particle.p / s * y;
            particle.p *= R / s;
            -0.5 * (s.ln() + y * y / s)
        });
        assert!(status.is_applied());
    }

    // The exact likelihood of all measurements for one offset: a Gaussian with S = 1 + R·I.
    let likelihood = |offset: f64| {
        let errors = measurements.map(|z| z - offset);
        let squares: f64 = errors.iter().map(|error| error * error).sum();
        let sum: f64 = errors.iter().sum();
        (-0.5 * (squares - sum * sum / (3.0 + R)) / R).exp()
    };
    let total: f64 = [-2.0, 0.0, 2.0].map(likelihood).iter().sum();
    let tolerance = if cfg!(any(feature = "std", feature = "libm")) {
        1e-9
    } else {
        0.05
    };
    for (particle, weight) in filter.particles().iter().zip(filter.weights()) {
        let expected = likelihood(particle.offset) / total;
        assert!(
            (weight - expected).abs() < tolerance,
            "{weight} != {expected}"
        );
    }
}
