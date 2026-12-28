//! The unscented filter on manifolds against the regular, the extended and the plain unscented one.

#![cfg(any(feature = "std", feature = "libm"))]
#![forbid(unsafe_code)]

use minikalman::angles::wrap_pi;
use minikalman::manifold::{LocalDifference, ManifoldKalman, So2, So3};
use minikalman::prelude::*;
use minikalman::{extended, regular, unscented};

/// Asserts that two slices agree up to `tolerance`.
fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tolerance, "{what}[{i}]: {a} != {e}");
    }
}

/// On a vector space with a linear model, the unscented transform is exact.
#[test]
fn matches_the_regular_filter_on_a_vector_space() {
    let mut regular_storage = regular::FilterStorage::<2, f64>::new(0.0);
    let mut regular_sensor = regular::ObservationStorage::<2, 1, f64>::new(0.0);
    let mut storage = unscented::FilterStorage::<2, 5, f64>::new(0.0);
    let mut sensor_storage = unscented::ObservationStorage::<2, 1, 5, f64>::new(0.0);

    let mut expected = regular_storage.build();
    let mut expected_sensor = regular_sensor.build();
    let mut filter = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), [0.3, -0.2]);
    let mut sensor = sensor_storage.build();
    assert_eq!(filter.states(), 2);

    let (p, q) = ([2.0, 0.3, 0.3, 1.0], [0.02, 0.01, 0.01, 0.03]);
    expected
        .state_vector_mut()
        .as_mut_slice()
        .copy_from_slice(&[0.3, -0.2]);
    expected
        .state_transition_mut()
        .as_mut_slice()
        .copy_from_slice(&[1.0, 0.1, 0.0, 0.9]);
    expected
        .estimate_covariance_mut()
        .as_mut_slice()
        .copy_from_slice(&p);
    expected
        .direct_process_noise_mut()
        .as_mut_slice()
        .copy_from_slice(&q);
    expected_sensor
        .observation_matrix_mut()
        .as_mut_slice()
        .copy_from_slice(&[1.0, 0.5]);
    expected_sensor
        .measurement_noise_covariance_mut()
        .set_at(0, 0, 0.4);
    filter
        .estimate_covariance_mut()
        .as_mut_slice()
        .copy_from_slice(&p);
    filter
        .direct_process_noise_mut()
        .as_mut_slice()
        .copy_from_slice(&q);
    sensor.measurement_noise_covariance_mut().set_at(0, 0, 0.4);

    assert_eq!(filter.direct_process_noise().as_slice(), q);

    for step in 0..30 {
        let z = (step as f64 * 0.3).sin();
        expected.predict();
        filter.predict(|x| *x = [x[0] + 0.1 * x[1], 0.9 * x[1]]);

        // Two corrections in a row, because the second one must use new sigma points.
        for z in [z, z + 0.1] {
            expected_sensor.measurement_vector_mut().set_row(0, z);
            sensor.measurement_vector_mut().set_row(0, z);
            assert!(expected.correct(&mut expected_sensor).is_applied());
            let status = filter.correct(&mut sensor, |x, z| z[0] = x[0] + 0.5 * x[1]);
            assert!(status.is_applied());
        }

        let what = format!("step {step}");
        assert_close(
            filter.nominal(),
            expected.state_vector().as_slice(),
            1e-12,
            &what,
        );
        assert_close(
            filter.estimate_covariance().as_slice(),
            expected.estimate_covariance().as_slice(),
            1e-12,
            &what,
        );
    }
}

/// Runs both manifold filters on a tilted, turning body that sees two directions, from an initial
/// error of `error`. Returns the final attitude errors of the extended and the unscented filter in
/// radians, and the largest difference of their covariances at the end.
fn attitude_errors(error: [f64; 3]) -> (f64, f64, f64) {
    let variance = (error.iter().map(|e| e * e).sum::<f64>() / 3.0).max(1e-4);
    let mut truth = So3::exp([0.3, -0.2, 0.5]);
    let start = truth.compose(&So3::exp(error));

    let mut extended_storage = extended::FilterStorage::<3, f64>::new(0.0);
    let mut extended_sensor = extended::ObservationStorage::<3, 6, f64>::new(0.0);
    let mut storage = unscented::FilterStorage::<3, 7, f64>::new(0.0);
    let mut sensor_storage = unscented::ObservationStorage::<3, 6, 7, f64>::new(0.0);

    let mut ekf = ManifoldKalman::new(extended_storage.build(), start);
    let mut ekf_sensor = extended_sensor.build();
    let mut ukf = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), start);
    let mut ukf_sensor = sensor_storage.build();
    ekf.estimate_covariance_mut().make_scalar(variance);
    ukf.estimate_covariance_mut().make_scalar(variance);
    ekf.direct_process_noise_mut().make_scalar(1e-6);
    ukf.direct_process_noise_mut().make_scalar(1e-6);
    ekf_sensor
        .measurement_noise_covariance_mut()
        .make_scalar(1e-2);
    ukf_sensor
        .measurement_noise_covariance_mut()
        .make_scalar(1e-2);

    let directions = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    let see = |attitude: &So3<f64>| -> [f64; 6] {
        let seen = directions.map(|d| attitude.inverse_rotate(d));
        core::array::from_fn(|i| seen[i / 3][i % 3])
    };

    let turn = So3::exp([0.01, 0.02, -0.03]);
    for _ in 0..30 {
        truth = truth.compose(&turn);
        let z = see(&truth);

        let turned_back = turn.inverse().matrix();
        ekf.state_transition_jacobian_mut()
            .as_mut_slice()
            .copy_from_slice(turned_back.as_flattened());
        ekf.predict(|attitude| *attitude = attitude.compose(&turn));
        ukf.predict(|attitude| *attitude = attitude.compose(&turn));

        // d/dξ (X·Exp(ξ))⁻¹·v = [X⁻¹·v]×
        for (block, d) in directions.into_iter().enumerate() {
            let h = So3::skew(ekf.nominal().inverse_rotate(d));
            ekf_sensor.observation_jacobian_matrix_mut().as_mut_slice()[block * 9..][..9]
                .copy_from_slice(h.as_flattened());
        }
        ekf_sensor
            .measurement_vector_mut()
            .as_mut_slice()
            .copy_from_slice(&z);
        ukf_sensor
            .measurement_vector_mut()
            .as_mut_slice()
            .copy_from_slice(&z);
        let status = ekf.correct(&mut ekf_sensor, |attitude, z| {
            for (i, value) in see(attitude).into_iter().enumerate() {
                z.set_row(i, value);
            }
        });
        assert!(status.is_applied());
        assert!(
            ukf.correct(&mut ukf_sensor, |attitude, z| *z = see(attitude))
                .is_applied()
        );
    }

    let angle = |attitude: &So3<f64>| {
        let error = attitude.difference(&truth);
        error.iter().map(|e| e * e).sum::<f64>().sqrt()
    };
    let spread = ekf
        .estimate_covariance()
        .as_slice()
        .iter()
        .zip(ukf.estimate_covariance().as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);

    (angle(ekf.nominal()), angle(ukf.nominal()), spread)
}

#[test]
fn agrees_with_the_extended_filter_for_small_errors() {
    let (ekf, ukf, spread) = attitude_errors([0.01, -0.01, 0.005]);

    assert!((ekf - ukf).abs() < 1e-5, "{ekf} {ukf}");
    assert!(spread < 1e-6, "{spread}");
}

#[test]
fn recovers_from_a_large_attitude_error() {
    let (_, ukf, _) = attitude_errors([1.0, -0.8, 0.9]);

    assert!(ukf < 0.02, "{ukf}");
}

/// The mean of a nonlinear transition moves the nominal state: `E[x²] = x̂² + σ²`.
#[test]
fn the_unscented_mean_moves_the_nominal_state() {
    let mut storage = unscented::FilterStorage::<1, 3, f64>::new(0.0);
    let mut filter = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), [3.0]);
    filter.estimate_covariance_mut().make_scalar(0.25);

    filter.predict(|x| x[0] *= x[0]);

    assert!((filter.nominal()[0] - 9.25).abs() < 1e-12);
}

#[test]
fn a_heading_crosses_the_wrap_point() {
    let mut storage = unscented::FilterStorage::<1, 3, f64>::new(0.0);
    let mut sensor_storage = unscented::ObservationStorage::<1, 1, 3, f64>::new(0.0);
    let mut filter = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), So2::new(3.1));
    let mut compass = sensor_storage.build();
    filter.estimate_covariance_mut().make_scalar(0.1);
    compass
        .measurement_noise_covariance_mut()
        .make_scalar(0.001);

    filter.predict(|heading| *heading = heading.compose(&So2::new(0.1)));
    assert!((filter.nominal().angle() - wrap_pi(3.2)).abs() < 1e-12);

    compass.measurement_vector_mut().set_row(0, 3.13);
    let status = filter.correct_with(
        &mut compass,
        |heading, z| z[0] = heading.angle(),
        |y| y[0] = wrap_pi(y[0]),
    );
    assert!(status.is_applied());
    assert!(wrap_pi(filter.nominal().angle() - 3.13).abs() < 1e-2);
}

#[test]
fn rejected_measurements_change_nothing() {
    let mut storage = unscented::FilterStorage::<2, 5, f64>::new(0.0);
    let mut sensor_storage = unscented::ObservationStorage::<2, 1, 5, f64>::new(0.0);
    let mut filter = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), [1.0, 2.0]);
    let mut sensor = sensor_storage.build();
    filter.estimate_covariance_mut().make_identity();
    sensor.set_gate(Some(6.63));

    for (z, r, expected) in [
        (100.0, 1.0, CorrectionStatus::Gated),
        (1.0, -5.0, CorrectionStatus::NotPositiveDefinite),
    ] {
        sensor.measurement_vector_mut().set_row(0, z);
        sensor.measurement_noise_covariance_mut().set_at(0, 0, r);
        let status = filter.correct(&mut sensor, |x, z| z[0] = x[0]);

        assert_eq!(status, expected);
        assert_eq!(filter.nominal(), &[1.0, 2.0]);
        assert_eq!(
            filter.estimate_covariance().as_slice(),
            [1.0, 0.0, 0.0, 1.0]
        );
    }
}
