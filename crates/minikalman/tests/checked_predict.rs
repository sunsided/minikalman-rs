//! The checked predictions: equal to the unchecked ones for a valid model, and without any effect
//! on the filter when the model produces a `NaN` or an infinity.

#![forbid(unsafe_code)]
#![cfg(any(
    feature = "std",
    feature = "libm",
    feature = "micromath",
    feature = "fixed"
))]

use minikalman::extended::{BorrowedKalman, FilterStorage};
use minikalman::manifold::ManifoldKalman;
use minikalman::prelude::*;

/// Converts a constant to the element type.
fn num<T: MatrixDataType>(value: f64) -> T {
    T::from_f64(value).expect("the constant fits")
}

/// Writes a state, a constant-velocity Jacobian, `P` and `Q` into a filter.
fn set_up<T: MatrixDataType>(filter: &mut BorrowedKalman<'_, 2, T>) {
    filter.state_vector_mut().set_row(0, num(1.0));
    filter.state_vector_mut().set_row(1, num(2.0));
    filter.state_transition_jacobian_mut().make_identity();
    filter
        .state_transition_jacobian_mut()
        .set_at(0, 1, num(0.5));
    filter.estimate_covariance_mut().make_scalar(num(4.0));
    filter.direct_process_noise_mut().make_scalar(num(0.25));
}

/// Returns `x`, then the rows of `P`.
fn estimate<T: MatrixDataType>(filter: &BorrowedKalman<'_, 2, T>) -> [T; 6] {
    let (x, p) = (filter.state_vector(), filter.estimate_covariance());
    [
        x.get_row(0),
        x.get_row(1),
        p.get_at(0, 0),
        p.get_at(0, 1),
        p.get_at(1, 0),
        p.get_at(1, 1),
    ]
}

/// Moves the position by half the velocity.
fn advance<T: MatrixDataType>([position, velocity]: [T; 2]) -> [T; 2] {
    [position + velocity * num(0.5), velocity]
}

/// Writes the state after `x` into `next`.
fn step<T: MatrixDataType>(x: &impl Matrix<2, 1, T>, next: &mut impl MatrixMut<2, 1, T>) {
    for (i, value) in advance([x.get_row(0), x.get_row(1)])
        .into_iter()
        .enumerate()
    {
        next.set_row(i, value);
    }
}

/// Asserts that a valid step of both checked predictions equals the unchecked one.
fn assert_valid_steps_agree<T: MatrixDataType + core::fmt::Debug>() {
    let mut storage = FilterStorage::<2, T>::new(num(0.0));
    let mut plain = storage.build();
    set_up(&mut plain);
    plain.predict_nonlinear(|x, next| step(x.as_matrix(), next.as_matrix_mut()));
    let expected = estimate(&plain);

    let mut storage = FilterStorage::<2, T>::new(num(0.0));
    let mut checked = storage.build();
    set_up(&mut checked);
    assert!(checked.try_predict_nonlinear(|x, next| step(x.as_matrix(), next.as_matrix_mut())));
    assert_eq!(estimate(&checked), expected);

    let mut storage = FilterStorage::<2, T>::new(num(0.0));
    let mut error = storage.build();
    set_up(&mut error);
    let mut manifold = ManifoldKalman::new(error, [num::<T>(1.0), num(2.0)]);
    assert!(manifold.try_predict(|&x| Some(advance(x))));
    let p = manifold.estimate_covariance();
    let [x, y] = *manifold.nominal();
    assert_eq!(
        [
            x,
            y,
            p.get_at(0, 0),
            p.get_at(0, 1),
            p.get_at(1, 0),
            p.get_at(1, 1)
        ],
        expected
    );
}

#[test]
#[cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
fn valid_steps_agree() {
    assert_valid_steps_agree::<f32>();
    assert_valid_steps_agree::<f64>();
}

#[test]
#[cfg(feature = "fixed")]
fn valid_steps_agree_in_fixed_point() {
    assert_valid_steps_agree::<fixed::types::I16F16>();
}

/// Models that produce a `NaN` or an infinity, which fixed-point types do not have.
#[cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
mod bad_model {
    use super::*;
    use minikalman::manifold::Manifold;

    /// Where a test puts the value that is not finite.
    #[derive(Clone, Copy, Debug)]
    enum Fault {
        /// The second entry of the predicted state.
        State,
        /// An entry of the Jacobian `A`.
        Jacobian,
        /// An entry of the process noise `Q`.
        Noise,
    }

    /// Every place for every value that is not finite.
    fn faults() -> impl Iterator<Item = (Fault, f32)> {
        [Fault::State, Fault::Jacobian, Fault::Noise]
            .into_iter()
            .flat_map(|fault| [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(|bad| (fault, bad)))
    }

    /// Writes the value into `A` or `Q` if the fault is there.
    fn inject(filter: &mut BorrowedKalman<'_, 2, f32>, fault: Fault, bad: f32) {
        match fault {
            Fault::State => {}
            Fault::Jacobian => filter.state_transition_jacobian_mut().set_at(1, 0, bad),
            Fault::Noise => filter.direct_process_noise_mut().set_at(1, 1, bad),
        }
    }

    #[test]
    fn extended_filter_survives_a_bad_model() {
        for (fault, bad) in faults() {
            let mut storage = FilterStorage::<2, f32>::new(0.0);
            let mut filter = storage.build();
            set_up(&mut filter);
            let before = estimate(&filter);
            inject(&mut filter, fault, bad);

            let predicted = filter.try_predict_nonlinear(|x, next| {
                next.set_row(0, x.get_row(0));
                next.set_row(
                    1,
                    if matches!(fault, Fault::State) {
                        bad
                    } else {
                        0.0
                    },
                );
            });

            assert!(!predicted, "{fault:?} {bad}");
            assert_eq!(estimate(&filter), before, "{fault:?} {bad}");
        }
    }

    #[test]
    fn manifold_filter_survives_a_bad_model() {
        /// A state that is not `Clone`, which `try_predict` must not need.
        struct Track([f32; 2]);

        impl Manifold<2, f32> for Track {
            fn retract(&mut self, delta: &[f32; 2]) {
                self.0.retract(delta);
            }
        }

        for (fault, bad) in faults() {
            let mut storage = FilterStorage::<2, f32>::new(0.0);
            let mut error = storage.build();
            set_up(&mut error);
            inject(&mut error, fault, bad);
            let mut filter = ManifoldKalman::new(error, Track([1.0, 2.0]));

            let predicted = filter
                .try_predict(|_| (!matches!(fault, Fault::State)).then_some(Track([7.0, 7.0])));

            assert!(!predicted, "{fault:?} {bad}");
            assert_eq!(filter.nominal().0, [1.0, 2.0], "{fault:?} {bad}");
            let p = filter.estimate_covariance();
            assert_eq!(
                [p.get_at(0, 0), p.get_at(0, 1), p.get_at(1, 1)],
                [4.0, 0.0, 4.0]
            );
        }
    }
}

/// The unscented filter, which draws sigma points and so keeps more than `x` and `P`.
#[cfg(all(
    feature = "alloc",
    any(feature = "std", feature = "libm", feature = "micromath")
))]
mod unscented {
    use super::*;
    use minikalman::unscented::builder::{
        KalmanFilterBuilder, KalmanFilterObservationType, KalmanFilterType,
    };

    /// A filter of position and velocity with five sigma points.
    type Filter = KalmanFilterType<2, 5, f64>;

    /// A position sensor.
    type Sensor = KalmanFilterObservationType<2, 1, 5, f64>;

    /// Creates a filter at `(1, 2)` and its sensor, without any step yet.
    fn set_up() -> (Filter, Sensor) {
        let builder = KalmanFilterBuilder::<2, f64>::default();
        let mut filter = builder.build::<5>();
        let mut sensor = builder.observations().build::<1, 5>();
        filter.set_alpha(1.0);
        filter.state_vector_mut().set_row(0, 1.0);
        filter.state_vector_mut().set_row(1, 2.0);
        filter.estimate_covariance_mut().make_scalar(4.0);
        filter.direct_process_noise_mut().make_scalar(0.25);
        sensor.measurement_noise_covariance_mut().make_scalar(1.0);
        sensor.measurement_vector_mut().set_row(0, 3.0);

        (filter, sensor)
    }

    /// Returns `x`, then the rows of `P`, as bits.
    fn bits(filter: &Filter) -> [u64; 6] {
        let (x, p) = (filter.state_vector(), filter.estimate_covariance());
        [
            x.get_row(0),
            x.get_row(1),
            p.get_at(0, 0),
            p.get_at(0, 1),
            p.get_at(1, 0),
            p.get_at(1, 1),
        ]
        .map(f64::to_bits)
    }

    /// Moves one sigma point.
    fn advance_point(x: &mut impl MatrixMut<2, 1, f64>) {
        let [position, velocity] = advance([x.get_row(0), x.get_row(1)]);
        x.set_row(0, position);
        x.set_row(1, velocity);
    }

    /// Corrects with the position of every sigma point.
    fn correct(filter: &mut Filter, sensor: &mut Sensor) -> CorrectionStatus {
        filter.correct_sigma_point(sensor, |sigma, observed| {
            for k in 0..5 {
                observed.set_at(0, k, sigma.get_at(0, k));
            }
        })
    }

    #[test]
    fn valid_steps_agree() {
        let ((mut plain, mut plain_sensor), (mut checked, mut checked_sensor)) =
            (set_up(), set_up());
        plain.predict_nonlinear(|x| advance_point(x.as_matrix_mut()));
        assert!(checked.try_predict_nonlinear(|x| advance_point(x.as_matrix_mut())));
        assert_eq!(bits(&checked), bits(&plain));

        correct(&mut plain, &mut plain_sensor);
        correct(&mut checked, &mut checked_sensor);
        assert_eq!(bits(&checked), bits(&plain));
    }

    /// A single bad sigma point rejects the step, and a correction afterwards starts from the
    /// kept `x` and `P`, not from the propagated points.
    #[test]
    fn survives_a_bad_model() {
        for bad_point in 0..5 {
            let (mut filter, mut sensor) = set_up();
            filter.predict_nonlinear(|x| advance_point(x.as_matrix_mut()));

            // A new filter with the same estimate.
            let (mut expected, mut expected_sensor) = set_up();
            filter
                .state_vector()
                .as_matrix()
                .copy_to(expected.state_vector_mut().as_matrix_mut());
            filter
                .estimate_covariance()
                .as_matrix()
                .copy_to(expected.estimate_covariance_mut().as_matrix_mut());

            let mut point = 0;
            let predicted = filter.try_predict_nonlinear(|x| {
                advance_point(x.as_matrix_mut());
                if point == bad_point {
                    x.set_row(1, f64::NAN);
                }
                point += 1;
            });
            assert!(!predicted);
            assert_eq!(bits(&filter), bits(&expected));

            assert!(correct(&mut filter, &mut sensor).is_applied());
            correct(&mut expected, &mut expected_sensor);
            assert_eq!(bits(&filter), bits(&expected));
        }
    }

    #[test]
    fn rejects_bad_process_noise() {
        let (mut filter, _) = set_up();
        let before = bits(&filter);
        filter
            .direct_process_noise_mut()
            .set_at(0, 0, f64::INFINITY);

        assert!(!filter.try_predict_nonlinear(|x| advance_point(x.as_matrix_mut())));
        assert_eq!(bits(&filter), before);
    }
}
