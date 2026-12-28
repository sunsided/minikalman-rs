//! Corrections with redrawn sigma points keep the variances positive on every float backend.
//!
//! The square root of `micromath` is off by several percent, so the redrawn points do not have exactly
//! the covariance `P`. A precise measurement must not take more than `P` out of it.

#![cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
#![forbid(unsafe_code)]

use minikalman::manifold::{ManifoldKalman, So3};
use minikalman::prelude::*;
use minikalman::unscented::{FilterStorage, ObservationStorage};

/// Asserts that all variances of the row-major `N × N` covariance `p` are positive.
fn assert_positive_variances<const N: usize>(p: &[f32], what: &str) {
    for i in 0..N {
        assert!(p[i * N + i] > 0.0, "{what}: {p:?}");
    }
}

/// The second correction in a row redraws the points.
#[test]
fn repeated_corrections_keep_the_variance_positive() {
    for variance in [0.1_f32, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0] {
        let mut storage = FilterStorage::<1, 3, f32>::new(0.0);
        let mut sensor_storage = ObservationStorage::<1, 1, 3, f32>::new(0.0);
        let mut filter = storage.build(1.0, 2.0, 1.0);
        let mut sensor = sensor_storage.build();
        filter.estimate_covariance_mut().make_scalar(variance);

        for step in 0..5 {
            sensor
                .measurement_noise_covariance_mut()
                .make_scalar(variance * 0.01);
            let status = filter.correct_sigma_point(&mut sensor, |sigma, observed| {
                for k in 0..3 {
                    observed.set_at(0, k, sigma.get_at(0, k));
                }
            });
            assert!(status.is_applied());

            let what = format!("variance {variance}, step {step}");
            assert_positive_variances::<1>(filter.estimate_covariance().as_slice(), &what);
        }
    }
}

/// The manifold filter redraws the points for every correction.
#[test]
fn an_attitude_keeps_its_variances_positive() {
    let mut storage = FilterStorage::<3, 7, f32>::new(0.0);
    let mut sensor_storage = ObservationStorage::<3, 3, 7, f32>::new(0.0);
    let mut filter = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), So3::identity());
    let mut gravity = sensor_storage.build();
    filter.estimate_covariance_mut().make_scalar(0.5);
    filter.direct_process_noise_mut().make_scalar(1e-4);
    gravity.measurement_noise_covariance_mut().make_scalar(0.01);

    let down = [0.0, 0.0, 1.0];
    let seen = So3::exp([0.5, 0.0, 0.0]).inverse_rotate(down);
    gravity
        .measurement_vector_mut()
        .as_mut_slice()
        .copy_from_slice(&seen);

    for step in 0..50 {
        filter.predict(|_| {});
        let status = filter.correct(&mut gravity, |attitude, z| {
            *z = attitude.inverse_rotate(down);
        });
        assert!(status.is_applied());

        let what = format!("step {step}");
        assert_positive_variances::<3>(filter.estimate_covariance().as_slice(), &what);
    }

    let predicted = filter.nominal().inverse_rotate(down);
    for (p, s) in predicted.iter().zip(&seen) {
        assert!((p - s).abs() < 0.05, "{predicted:?} != {seen:?}");
    }
}
