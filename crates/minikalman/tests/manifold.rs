//! The manifold filter: equal to the plain EKF on a vector space, injects exactly the applied
//! corrections, and hands the state before the injection to the covariance reset.

#![forbid(unsafe_code)]
#![cfg(any(
    feature = "std",
    feature = "libm",
    feature = "micromath",
    feature = "fixed"
))]

use minikalman::extended::{
    BorrowedKalman, CorrectionScratch, FilterStorage, LeanObservationStorage, ObservationStorage,
};
use minikalman::manifold::{ManifoldKalman, ResetTarget, reset_covariance_block};
use minikalman::prelude::*;

/// Time step of the constant-velocity model in seconds.
const DELTA_T: f64 = 0.5;

/// Position measurements of the test track.
const MEASUREMENTS: [f64; 8] = [0.4, 1.1, 1.4, 2.2, 2.4, 3.1, 3.4, 4.2];

/// The correction method under test.
#[derive(Clone, Copy, Debug)]
enum Method {
    /// `correct` against `correct_nonlinear`.
    Plain,
    /// `correct_in` against `correct_nonlinear_in`, on a lean observation.
    Scratch,
    /// `correct_robust` against `correct_nonlinear_robust`.
    Robust,
}

/// Converts a constant to the element type.
fn num<T: MatrixDataType>(value: f64) -> T {
    T::from_f64(value).expect("the constant fits")
}

/// Writes the constant-velocity model and the prior into an extended filter.
fn set_up_filter<T: MatrixDataType>(filter: &mut BorrowedKalman<'_, 2, T>) {
    filter.state_transition_jacobian_mut().apply(|a| {
        a.make_identity();
        a.set_at(0, 1, num(DELTA_T));
    });
    filter.estimate_covariance_mut().make_scalar(num(4.0));
    filter.direct_process_noise_mut().make_scalar(num(0.01));
}

/// Writes a position sensor with a variance of `0.25` into an observation.
macro_rules! set_up_sensor {
    ($sensor:expr) => {
        $sensor
            .observation_jacobian_matrix_mut()
            .set_at(0, 0, T::one());
        $sensor
            .measurement_noise_covariance_mut()
            .make_scalar(num(0.25));
    };
}

/// Runs the plain EKF and the manifold filter over `[T; 2]` on the same track and asserts that
/// the estimates and covariances stay within `tolerance`.
fn assert_matches_extended<T: MatrixDataType>(method: Method, lambda: Option<f64>, tolerance: f64) {
    let (mut plain_storage, mut manifold_storage) = (
        FilterStorage::<2, T>::new(T::zero()),
        FilterStorage::<2, T>::new(T::zero()),
    );
    let mut sensor_storage = ObservationStorage::<2, 1, T>::new(T::zero());
    let mut lean_storage = LeanObservationStorage::<2, 1, T>::new(T::zero());
    let mut scratch = CorrectionScratch::<2, 1, T>::new(T::zero());
    let mut workspace =
        minikalman::buffers::types::TemporaryResidualCovarianceInvertedMatrixBuffer::from(
            [T::zero(); 1],
        );
    let robust = RobustCorrection {
        weight: RobustWeight::StudentT { dof: num(4.0) },
        iterations: 20,
    };

    let mut plain = plain_storage.build();
    set_up_filter(&mut plain);
    let mut inner = manifold_storage.build();
    set_up_filter(&mut inner);
    let mut manifold = ManifoldKalman::new(inner, [T::zero(); 2]);

    let mut sensor = sensor_storage.build();
    set_up_sensor!(sensor);
    let mut lean = lean_storage.build();
    set_up_sensor!(lean);

    let dt: T = num(DELTA_T);
    for z in MEASUREMENTS {
        let advance = |x: &mut [T; 2]| x[0] += dt * x[1];
        match lambda {
            None => {
                plain.predict_nonlinear(|x, next| {
                    next.set_row(0, x.get_row(0) + dt * x.get_row(1));
                    next.set_row(1, x.get_row(1));
                });
                manifold.predict(advance);
            }
            Some(lambda) => {
                plain.predict_tuned_nonlinear(num(lambda), |x, next| {
                    next.set_row(0, x.get_row(0) + dt * x.get_row(1));
                    next.set_row(1, x.get_row(1));
                });
                manifold.predict_tuned(num(lambda), advance);
            }
        }

        sensor.measurement_vector_mut().set_row(0, num(z));
        lean.measurement_vector_mut().set_row(0, num(z));
        let statuses = match method {
            Method::Plain => [
                plain.correct_nonlinear(&mut sensor, |x, h| h.set_row(0, x.get_row(0))),
                manifold.correct(&mut sensor, |x, h| h.set_row(0, x[0])),
            ],
            Method::Scratch => [
                plain.correct_nonlinear_in(&mut lean, &mut scratch, |x, h| {
                    h.set_row(0, x.get_row(0));
                }),
                manifold.correct_in(&mut lean, &mut scratch, |x, h| h.set_row(0, x[0])),
            ],
            Method::Robust => [
                plain.correct_nonlinear_robust(
                    &mut sensor,
                    |x, h| h.set_row(0, x.get_row(0)),
                    &mut workspace,
                    robust,
                ),
                manifold.correct_robust(
                    &mut sensor,
                    |x, h| h.set_row(0, x[0]),
                    &mut workspace,
                    robust,
                ),
            ],
        };
        assert!(statuses[0].is_applied());
        assert_eq!(statuses[0], statuses[1]);

        for r in 0..2 {
            let expected = plain.state_vector().get_row(r);
            assert_close(manifold.nominal()[r], expected, tolerance);
            for c in 0..2 {
                assert_close(
                    manifold.estimate_covariance().get_at(r, c),
                    plain.estimate_covariance().get_at(r, c),
                    tolerance,
                );
            }
        }
    }
}

/// Asserts `|actual − expected| ≤ tolerance`.
fn assert_close<T: MatrixDataType>(actual: T, expected: T, tolerance: f64) {
    let difference = actual - expected;
    let tolerance: T = num(tolerance);
    assert!(difference <= tolerance && -difference <= tolerance);
}

/// On `ℝⁿ`, every correction path of the manifold filter reproduces the plain EKF in `f32`.
#[cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
#[test]
fn matches_extended_on_a_vector_space() {
    for method in [Method::Plain, Method::Scratch, Method::Robust] {
        assert_matches_extended::<f32>(method, None, 1e-5);
    }

    assert_matches_extended::<f32>(Method::Plain, Some(0.95), 1e-5);
}

/// The same in Q16.16 fixed point, which needs no float backend.
#[cfg(feature = "fixed")]
#[test]
fn matches_extended_in_fixed_point() {
    assert_matches_extended::<I16F16>(Method::Plain, None, 1e-3);
    assert_matches_extended::<I16F16>(Method::Scratch, None, 1e-3);
    assert_matches_extended::<I16F16>(Method::Robust, None, 1e-2);
}

/// The filter can be configured through the wrapper alone, and adapts `Q` as the plain EKF does
/// although its error is zeroed after every correction.
#[cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
#[test]
fn settings_and_process_noise_adaptation_match_extended() {
    let (mut plain_storage, mut manifold_storage) =
        (FilterStorage::new(0.0), FilterStorage::new(0.0));
    let mut sensor_storage = ObservationStorage::<2, 1, f32>::new(0.0);
    let adaptation = NoiseAdaptation {
        forgetting: 0.8,
        floor: 1e-4,
    };

    let mut plain = plain_storage.build();
    set_up_filter::<f32>(&mut plain);
    plain.set_process_noise_adaptation(Some(adaptation));

    let mut manifold = ManifoldKalman::new(manifold_storage.build(), [9.0; 2]);
    manifold.state_transition_jacobian_mut().apply(|a| {
        a.make_identity();
        a.set_at(0, 1, num(DELTA_T));
    });
    manifold.estimate_covariance_mut().make_scalar(4.0);
    manifold.direct_process_noise_mut().make_scalar(0.01);
    manifold.set_process_noise_adaptation(Some(adaptation));
    *manifold.nominal_mut() = [0.0; 2];

    assert_eq!(manifold.states(), 2);
    assert_eq!(manifold.state_transition_jacobian().get_at(0, 1), 0.5);
    assert_eq!(
        manifold.process_noise_adaptation().map(|a| a.forgetting),
        Some(0.8)
    );

    let mut sensor = sensor_storage.build();
    sensor.observation_jacobian_matrix_mut().set_at(0, 0, 1.0);
    sensor.measurement_noise_covariance_mut().make_scalar(0.25);

    for z in MEASUREMENTS {
        plain.predict_nonlinear(|x, next| {
            next.set_row(0, x.get_row(0) + 0.5 * x.get_row(1));
            next.set_row(1, x.get_row(1));
        });
        manifold.predict(|x| x[0] += 0.5 * x[1]);

        sensor.measurement_vector_mut().set_row(0, num(z));
        plain.correct_nonlinear(&mut sensor, |x, h| h.set_row(0, x.get_row(0)));
        manifold.correct(&mut sensor, |x, h| h.set_row(0, x[0]));
    }

    let (adapted, expected) = (
        manifold.direct_process_noise(),
        plain.direct_process_noise(),
    );
    assert!((expected.get_at(0, 0) - 0.01).abs() > 1e-3, "Q must adapt");
    for r in 0..2 {
        assert_close(manifold.nominal()[r], plain.state_vector().get_row(r), 1e-5);
        for c in 0..2 {
            assert_close(adapted.get_at(r, c), expected.get_at(r, c), 1e-5);
        }
    }
}

/// How the filter calls the [`Manifold`](minikalman::manifold::Manifold) methods of its state.
#[cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
mod injection {
    use std::cell::Cell;

    use minikalman::extended::BorrowedObservation;
    use minikalman::manifold::Manifold;

    use super::*;

    /// A scalar state that records how the filter calls its [`Manifold`] methods.
    #[derive(Debug, Clone, PartialEq)]
    struct Recorder {
        /// The state itself.
        value: f32,
        /// The state that the last covariance reset saw, `None` before the first one.
        seen_by_reset: Cell<Option<f32>>,
        /// Number of injections.
        retractions: usize,
    }

    impl Recorder {
        /// Creates the state at `value` without any recorded call.
        fn new(value: f32) -> Self {
            Self {
                value,
                seen_by_reset: Cell::new(None),
                retractions: 0,
            }
        }
    }

    impl Manifold<1, f32> for Recorder {
        fn retract(&mut self, delta: &[f32; 1]) {
            self.value += delta[0];
            self.retractions += 1;
        }

        /// Doubles the covariance, so that a missing or repeated reset shows.
        fn reset_covariance<P: ResetTarget<1, f32>>(&self, _delta: &[f32; 1], p: &mut P) {
            self.seen_by_reset.set(Some(self.value));
            reset_covariance_block(p, 0, &[[core::f32::consts::SQRT_2]]);
        }
    }

    /// A manifold filter over the [`Recorder`] with `P = 1`, and a sensor with `H = R = 1`.
    fn recorded<'a>(
        filter: &'a mut FilterStorage<1, f32>,
        sensor: &'a mut ObservationStorage<1, 1, f32>,
    ) -> (
        ManifoldKalman<Recorder, BorrowedKalman<'a, 1, f32>>,
        BorrowedObservation<'a, 1, 1, f32>,
    ) {
        let mut inner = filter.build();
        inner.estimate_covariance_mut().make_scalar(1.0);
        // Leftover state in the wrapped filter must not leak into the first injection.
        inner.state_vector_mut().set_row(0, 100.0);
        let filter = ManifoldKalman::new(inner, Recorder::new(5.0));

        let mut sensor = sensor.build();
        sensor.observation_jacobian_matrix_mut().make_scalar(1.0);
        sensor.measurement_noise_covariance_mut().make_scalar(1.0);

        (filter, sensor)
    }

    /// Each applied correction resets `P` once, at the state before the injection, and injects once.
    #[test]
    fn applied_correction_resets_then_injects_once() {
        let mut storage = FilterStorage::<1, f32>::new(0.0);
        let mut sensor_storage = ObservationStorage::<1, 1, f32>::new(0.0);
        let (mut filter, mut sensor) = recorded(&mut storage, &mut sensor_storage);

        sensor.measurement_vector_mut().set_row(0, 7.0);
        let status = filter.correct(&mut sensor, |x, z| z.set_row(0, x.value));
        assert_eq!(status, CorrectionStatus::Applied);

        // K = 1/2 and the innovation is 2; P = 1/2 is doubled by the reset.
        let state = filter.nominal();
        assert_close(state.value, 6.0, 1e-2);
        assert_eq!(state.seen_by_reset.get(), Some(5.0));
        assert_eq!(state.retractions, 1);
        assert_close(filter.estimate_covariance().get_at(0, 0), 1.0, 1e-2);

        // Same prior again: a leftover error would be injected a second time.
        filter.correct(&mut sensor, |x, z| z.set_row(0, x.value));
        assert_close(filter.nominal().value, 6.5, 1e-2);
        assert_eq!(filter.nominal().retractions, 2);
    }

    /// Gated measurements and a singular `S` leave the nominal state and `P` untouched.
    #[test]
    fn rejected_correction_changes_nothing() {
        let mut storage = FilterStorage::<1, f32>::new(0.0);
        let mut sensor_storage = ObservationStorage::<1, 1, f32>::new(0.0);
        let (mut filter, mut sensor) = recorded(&mut storage, &mut sensor_storage);
        let before = filter.nominal().clone();

        sensor.set_gate(Some(4.0));
        sensor.measurement_vector_mut().set_row(0, 50.0);
        let status = filter.correct(&mut sensor, |x, z| z.set_row(0, x.value));
        assert_eq!(status, CorrectionStatus::Gated);
        assert_eq!(filter.nominal(), &before);
        assert_eq!(filter.estimate_covariance().get_at(0, 0), 1.0);

        sensor.set_gate(None);
        sensor.measurement_noise_covariance_mut().make_scalar(-2.0);
        let status = filter.correct(&mut sensor, |x, z| z.set_row(0, x.value));
        assert_eq!(status, CorrectionStatus::NotPositiveDefinite);
        assert_eq!(filter.nominal(), &before);
        assert_eq!(filter.estimate_covariance().get_at(0, 0), 1.0);
    }

    /// `fix` sees the nominal state and its result is what the filter applies.
    #[test]
    fn fix_gets_the_nominal_state_and_adjusts_the_innovation() {
        let mut storage = FilterStorage::<1, f32>::new(0.0);
        let mut sensor_storage = ObservationStorage::<1, 1, f32>::new(0.0);
        let (mut filter, mut sensor) = recorded(&mut storage, &mut sensor_storage);

        sensor.measurement_vector_mut().set_row(0, 50.0);
        filter.correct_with(
            &mut sensor,
            |x, z| z.set_row(0, x.value),
            |x, y| {
                assert_eq!((x.value, y[0]), (5.0, 45.0));
                y[0] = -2.0;
            },
        );

        assert_close(filter.nominal().value, 4.0, 1e-2);
    }
}
