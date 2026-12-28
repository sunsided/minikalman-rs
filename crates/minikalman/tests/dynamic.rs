//! The runtime-sized filter against the regular filter of the same size.

#![cfg(any(feature = "std", feature = "libm"))]
#![forbid(unsafe_code)]

use minikalman::dynamic::{DynamicKalman, workspace_len};
use minikalman::matrix::Logarithm;
use minikalman::prelude::*;
use minikalman::regular::{FilterStorage, ObservationStorage};

/// The workspace length of the largest filter in these tests.
const WORKSPACE: usize = workspace_len(8);

/// Converts an `f64` constant.
fn c<T: MatrixDataType>(value: f64) -> T {
    T::from_f64(value).unwrap()
}

/// Asserts that two slices agree up to `tolerance`.
fn assert_close<T: MatrixDataType>(actual: &[T], expected: &[T], tolerance: T, what: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let difference = if a > e { a - e } else { e - a };
        assert!(difference <= tolerance, "{what}[{i}]");
    }
}

/// A stable dense transition of `n` states.
fn transition(n: usize, i: usize, j: usize) -> f64 {
    let sign = if (i + 2 * j) % 3 == 0 { -1.0 } else { 1.0 };
    let coupling = sign * 0.3 / n as f64;

    coupling + if i == j { 0.6 } else { 0.0 }
}

/// A symmetric positive definite process noise.
fn process_noise(i: usize, j: usize) -> f64 {
    if i == j { 0.2 } else { 0.05 / (i + j) as f64 }
}

/// The observation matrix of `M` measurements.
fn observation(row: usize, i: usize) -> f64 {
    if i == row {
        1.0
    } else {
        0.2 / (1 + row + i) as f64
    }
}

/// Runs the regular filter with one vector correction per step and the runtime-sized one with `M`
/// scalar corrections, and compares `x` and `P` after every step.
fn check_against_regular<const N: usize, const M: usize, T: MatrixDataType>(tolerance: f64) {
    let mut storage = FilterStorage::<N, T>::new(T::zero());
    let mut observation_storage = ObservationStorage::<N, M, T>::new(T::zero());
    let mut regular = storage.build();
    let mut sensor = observation_storage.build();
    let mut workspace = [T::one(); WORKSPACE];
    let mut dynamic = DynamicKalman::new(N, &mut workspace).unwrap();
    assert_eq!(dynamic.states(), N);

    let mut h = [[T::zero(); N]; M];
    for i in 0..N {
        for j in 0..N {
            let (a, q) = (c(transition(N, i, j)), c(process_noise(i, j)));
            regular.state_transition_mut().apply(|m| m.set_at(i, j, a));
            regular
                .direct_process_noise_mut()
                .apply(|m| m.set_at(i, j, q));
            dynamic.state_transition_mut()[i * N + j] = a;
            dynamic.process_noise_mut()[i * N + j] = q;
        }
        regular
            .estimate_covariance_mut()
            .apply(|m| m.set_at(i, i, c(2.0)));
        dynamic.estimate_covariance_mut()[i * N + i] = c(2.0);
        for (row, h) in h.iter_mut().enumerate() {
            h[i] = c(observation(row, i));
            sensor
                .observation_matrix_mut()
                .apply(|m| m.set_at(row, i, h[i]));
        }
    }
    for row in 0..M {
        sensor
            .measurement_noise_covariance_mut()
            .apply(|m| m.set_at(row, row, c(0.5 + row as f64)));
    }

    for step in 0..40 {
        regular.predict();
        dynamic.predict();
        for (row, h) in h.iter().enumerate() {
            let z = c(((step * (row + 3)) as f64 * 0.37).sin());
            sensor
                .measurement_vector_mut()
                .apply(|m| m.set_at(row, 0, z));
            let status = dynamic.correct_scalar(h, z, c(0.5 + row as f64));
            assert_eq!(status, CorrectionStatus::Applied);
        }
        assert!(regular.correct(&mut sensor).is_applied());

        let tolerance = c(tolerance);
        let (x, p) = (regular.state_vector(), regular.estimate_covariance());
        assert_close(dynamic.state_vector(), x.as_slice(), tolerance, "x");
        assert_close(dynamic.estimate_covariance(), p.as_slice(), tolerance, "P");
    }
}

/// Sizes from one to eight states, with one to three measurements.
fn check_sizes<T: MatrixDataType>(tolerance: f64) {
    check_against_regular::<1, 1, T>(tolerance);
    check_against_regular::<2, 1, T>(tolerance);
    check_against_regular::<3, 1, T>(tolerance);
    check_against_regular::<4, 2, T>(tolerance);
    check_against_regular::<6, 3, T>(tolerance);
    check_against_regular::<8, 2, T>(tolerance);
}

#[test]
fn matches_the_regular_filter() {
    check_sizes::<f64>(1e-13);
    check_sizes::<f32>(2e-6);
}

#[cfg(feature = "fixed")]
#[test]
fn matches_the_regular_filter_in_fixed_point() {
    check_sizes::<I16F16>(2e-3);
    check_sizes::<I32F32>(1e-7);
}

/// An ARMA(2, 1) log-likelihood in `n` states, with the companion or the dense prediction.
fn arma<T: Logarithm>(n: usize, companion: bool) -> T {
    let mut workspace = [T::zero(); WORKSPACE];
    let mut filter = DynamicKalman::new(n, &mut workspace).unwrap();
    let mut phi = [T::zero(); 8];
    (phi[0], phi[1]) = (c(0.5), c(-0.3));
    let theta = [1.0, 0.4];

    for (i, &phi) in phi.iter().enumerate().take(n) {
        filter.state_transition_mut()[i * n] = phi;
        if i + 1 < n {
            filter.state_transition_mut()[i * n + i + 1] = T::one();
        }
    }
    for i in 0..2 {
        filter.estimate_covariance_mut()[i * n + i] = c(4.0);
        for j in 0..2 {
            filter.process_noise_mut()[i * n + j] = c(theta[i] * theta[j]);
        }
    }

    let mut h = [T::zero(); 8];
    h[0] = T::one();
    let mut total = T::zero();
    for step in 0..60 {
        if companion {
            filter.predict_companion(&phi[..n]);
        } else {
            filter.predict();
        }
        let y = c((step as f64 * 1.3).sin());
        assert!(filter.correct_scalar(&h[..n], y, T::zero()).is_applied());
        total += filter.log_likelihood();
    }

    total
}

#[test]
fn companion_prediction_matches_the_dense_one() {
    for n in 2..=8 {
        let difference = arma::<f64>(n, true) - arma::<f64>(n, false);
        assert!(difference.abs() < 1e-10, "{n} states: {difference}");
    }
}

#[test]
fn unused_states_do_not_change_the_likelihood() {
    let expected = arma::<f64>(2, true);
    for n in 3..=8 {
        assert!((arma::<f64>(n, true) - expected).abs() < 1e-10);
    }
}

#[test]
fn log_likelihood_matches_the_regular_filter() {
    let phi = [0.5, -0.3];
    let mut storage = FilterStorage::<2, f64>::new(0.0);
    let mut observation_storage = ObservationStorage::<2, 1, f64>::new(0.0);
    let mut filter = storage.build();
    let mut sensor = observation_storage.build();
    filter
        .direct_process_noise_mut()
        .as_mut_slice()
        .copy_from_slice(&[1.0, 0.4, 0.4, 0.16]);
    filter
        .estimate_covariance_mut()
        .as_mut_slice()
        .copy_from_slice(&[4.0, 0.0, 0.0, 4.0]);
    sensor.observation_matrix_mut().as_mut_slice()[0] = 1.0;

    let mut expected = 0.0;
    for step in 0..60 {
        filter.predict_companion(&phi);
        sensor.measurement_vector_mut().as_mut_slice()[0] = (step as f64 * 1.3).sin();
        assert!(filter.correct(&mut sensor).is_applied());
        expected += sensor.log_likelihood();
    }

    assert!((arma::<f64>(2, true) - expected).abs() < 1e-10);
}

#[test]
fn rejected_measurements_change_nothing() {
    let mut workspace = [0.0_f64; workspace_len(2)];
    let mut filter = DynamicKalman::new(2, &mut workspace).unwrap();
    filter
        .estimate_covariance_mut()
        .copy_from_slice(&[1.0, 0.2, 0.2, 1.0]);
    filter.state_vector_mut().copy_from_slice(&[0.5, -0.5]);
    assert!(filter.log_likelihood().is_nan());
    assert_eq!(filter.nis(), 0.0);

    filter.set_gate(Some(6.63));
    assert_eq!(filter.gate(), Some(6.63));
    let h = [1.0, 0.0];
    let cases = [
        (100.0, 1.0, CorrectionStatus::Gated),
        (0.0, -1.0, CorrectionStatus::NotPositiveDefinite),
        (0.0, -2.0, CorrectionStatus::NotPositiveDefinite),
        (0.0, f64::INFINITY, CorrectionStatus::NotPositiveDefinite),
        (0.0, f64::NAN, CorrectionStatus::NotPositiveDefinite),
        (f64::NAN, 1.0, CorrectionStatus::NotPositiveDefinite),
    ];
    for (z, r, expected) in cases {
        assert_eq!(
            filter.correct_scalar(&h, z, r),
            expected,
            "z = {z}, r = {r}"
        );
        assert_eq!(filter.state_vector(), [0.5, -0.5]);
        assert_eq!(filter.estimate_covariance(), [1.0, 0.2, 0.2, 1.0]);
        let gated = expected == CorrectionStatus::Gated;
        assert_eq!(filter.log_likelihood().is_nan(), !gated, "z = {z}, r = {r}");
    }

    assert!(filter.correct_scalar(&h, 0.6, 1.0).is_applied());
    assert!((filter.nis() - 0.005).abs() < 1e-12);
}

/// With a small `s`, `y/s` overflows here although the NIS `y²/s` fits.
#[cfg(feature = "fixed")]
#[test]
fn fixed_point_gates_an_outlier_with_a_small_innovation_variance() {
    let variance = I16F16::from_bits(1);
    let z = c::<I16F16>(0.6);
    let gate = c::<I16F16>(6.63);

    let mut storage = FilterStorage::<1, I16F16>::new(c(0.0));
    let mut observation_storage = ObservationStorage::<1, 1, I16F16>::new(c(0.0));
    let mut regular = storage.build();
    let mut sensor = observation_storage.build();
    regular.estimate_covariance_mut().as_mut_slice()[0] = variance;
    sensor.observation_matrix_mut().as_mut_slice()[0] = c(1.0);
    sensor.measurement_vector_mut().as_mut_slice()[0] = z;
    sensor.set_gate(Some(gate));
    assert_eq!(regular.correct(&mut sensor), CorrectionStatus::Gated);

    let mut workspace = [c::<I16F16>(0.0); workspace_len(1)];
    let mut dynamic = DynamicKalman::new(1, &mut workspace).unwrap();
    dynamic.estimate_covariance_mut()[0] = variance;
    dynamic.set_gate(Some(gate));
    let status = dynamic.correct_scalar(&[c(1.0)], z, c(0.0));

    assert_eq!(status, CorrectionStatus::Gated);
    assert_eq!(dynamic.nis(), sensor.nis());
    assert_eq!(dynamic.state_vector(), [c::<I16F16>(0.0)]);
    assert_eq!(dynamic.estimate_covariance(), [variance]);
}

#[test]
fn workspace_must_be_large_enough() {
    assert_eq!(workspace_len(3), 42);
    let mut workspace = [7.0_f32; workspace_len(3) + 1];
    assert!(DynamicKalman::new(0, &mut workspace).is_none());
    assert!(DynamicKalman::new(4, &mut workspace).is_none());
    assert!(DynamicKalman::new(usize::MAX, &mut workspace).is_none());
    assert!(DynamicKalman::new(1 << (usize::BITS / 2 - 1), &mut workspace).is_none());
    assert!(DynamicKalman::new(3, &mut workspace[..workspace_len(3) - 1]).is_none());

    // A used workspace starts from zero again; values beyond the needed length stay.
    let filter = DynamicKalman::new(3, &mut workspace).unwrap();
    assert!(filter.state_vector().iter().all(|&v| v == 0.0));
    assert!(filter.state_transition().iter().all(|&v| v == 0.0));
    assert!(filter.estimate_covariance().iter().all(|&v| v == 0.0));
    assert!(filter.process_noise().iter().all(|&v| v == 0.0));
    assert_eq!(workspace[workspace_len(3)], 7.0);
}

#[test]
#[should_panic(expected = "one observation coefficient per state")]
fn observation_row_must_fit() {
    let mut workspace = [0.0_f32; workspace_len(2)];
    let mut filter = DynamicKalman::new(2, &mut workspace).unwrap();
    let _ = filter.correct_scalar(&[1.0, 0.0, 0.0], 0.0, 1.0);
}

#[test]
#[should_panic(expected = "one coefficient per state")]
fn companion_coefficients_must_fit() {
    let mut workspace = [0.0_f32; workspace_len(2)];
    let mut filter = DynamicKalman::new(2, &mut workspace).unwrap();
    filter.predict_companion(&[1.0]);
}
