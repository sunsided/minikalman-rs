//! Delayed measurements with [`DelayedKalman`]: the late correction must give what a filter that
//! got the measurement in time gives.

#![forbid(unsafe_code)]
#![cfg(any(
    feature = "std",
    feature = "libm",
    feature = "micromath",
    feature = "fixed"
))]

use minikalman::delayed::{DelayedKalman, SnapshotStorage};
use minikalman::extended;
use minikalman::prelude::*;
use minikalman::regular::{
    BorrowedKalman, BorrowedObservation, CorrectionScratch, FilterStorage, LeanObservationStorage,
    ObservationStorage,
};

/// The number of states of the test model.
const N: usize = 3;

/// The time step after which the delayed measurement is taken.
const CAPTURE: usize = 2;

/// The number of time steps of a run.
const STEPS: usize = 9;

/// The delayed measurements, of the states `(x₀ + x₂/2, x₁)`.
const LATE: [f64; 2] = [0.7, -0.4];

/// Converts between a number type and `f64`, for running one test in several types.
trait Number: MatrixDataType {
    /// Returns the closest value to `value`.
    fn of(value: f64) -> Self;

    /// Returns the value as `f64`.
    fn f64(self) -> f64;
}

/// Implements [`Number`] for the float types.
#[cfg(any(feature = "std", feature = "libm", feature = "micromath"))]
macro_rules! float_number {
    ($($t:ty),*) => {
        $(impl Number for $t {
            fn of(value: f64) -> Self {
                value as $t
            }

            fn f64(self) -> f64 {
                f64::from(self)
            }
        })*
    };
}

#[cfg(any(feature = "std", feature = "libm"))]
float_number!(f32, f64);

#[cfg(all(feature = "micromath", not(any(feature = "std", feature = "libm"))))]
float_number!(f32);

#[cfg(feature = "fixed")]
impl Number for fixed::types::I16F16 {
    fn of(value: f64) -> Self {
        Self::from_num(value)
    }

    fn f64(self) -> f64 {
        self.to_num()
    }
}

/// Writes the transition of step `k`. It changes over time and is far from symmetric, so that a
/// transposed product cannot go unnoticed.
fn write_transition<T: Number>(k: usize, a: &mut impl MatrixMut<N, N, T>) {
    let dt = 0.1 + 0.05 * (k % 3) as f64;
    let values = [1.0, dt, 0.0, -0.2, 0.9, dt, 0.1, 0.0, 0.8];
    for (i, value) in values.into_iter().enumerate() {
        a.set(i / N, i % N, T::of(value));
    }
}

/// Sets up the model noise and the prior.
fn set_up<T: Number>(filter: &mut BorrowedKalman<'_, N, T>) {
    for (i, (x, p)) in [(0.3, 0.8), (-0.5, 0.5), (0.2, 0.6)]
        .into_iter()
        .enumerate()
    {
        filter.state_vector_mut().set_at(i, 0, T::of(x));
        filter.estimate_covariance_mut().set_at(i, i, T::of(p));
        filter.direct_process_noise_mut().set_at(i, i, T::of(0.02));
    }
    filter.estimate_covariance_mut().set_at(0, 1, T::of(0.1));
    filter.estimate_covariance_mut().set_at(1, 0, T::of(0.1));
}

/// Sets up the observation of the two delayed measurements.
fn set_up_late<T: Number>(late: &mut BorrowedObservation<'_, N, 2, T>) {
    late.observation_matrix_mut().set_at(0, 0, T::of(1.0));
    late.observation_matrix_mut().set_at(0, 2, T::of(0.5));
    late.observation_matrix_mut().set_at(1, 1, T::of(1.0));
    late.measurement_noise_covariance_mut()
        .set_at(0, 0, T::of(0.1));
    late.measurement_noise_covariance_mut()
        .set_at(1, 1, T::of(0.2));
    late.measurement_vector_mut().set_at(0, 0, T::of(LATE[0]));
    late.measurement_vector_mut().set_at(1, 0, T::of(LATE[1]));
}

/// Writes `H`, `R` and the measurement of step `k` of the sensor that is always in time.
fn write_prompt<T: Number>(k: usize, prompt: &mut BorrowedObservation<'_, N, 1, T>) {
    prompt.observation_matrix_mut().set_at(0, 0, T::of(0.3));
    prompt.observation_matrix_mut().set_at(0, 2, T::of(1.0));
    prompt
        .measurement_noise_covariance_mut()
        .set_at(0, 0, T::of(0.15));
    let z = if k % 2 == 0 { 0.4 } else { -0.1 };
    prompt.measurement_vector_mut().set_at(0, 0, T::of(z));
}

/// The state and the covariance of a filter.
type Estimate = ([f64; N], [[f64; N]; N]);

/// Reads the estimate of a filter.
fn estimate<T: Number>(filter: &BorrowedKalman<'_, N, T>) -> Estimate {
    let (x, p) = (filter.state_vector(), filter.estimate_covariance());
    (
        core::array::from_fn(|i| x.get_at(i, 0).f64()),
        core::array::from_fn(|i| core::array::from_fn(|j| p.get_at(i, j).f64())),
    )
}

/// Returns the largest difference between two estimates, over the state and the covariance.
fn distance(a: &Estimate, b: &Estimate) -> f64 {
    let pairs = a.0.iter().zip(&b.0);
    let covariances = a.1.iter().flatten().zip(b.1.iter().flatten());
    pairs
        .chain(covariances)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Runs the model with a plain filter that gets the late measurements right at [`CAPTURE`], if
/// `with_late`.
fn run_in_time<T: Number>(with_late: bool) -> Estimate {
    let mut storage = FilterStorage::<N, T>::new(T::zero());
    let mut late_storage = ObservationStorage::<N, 2, T>::new(T::zero());
    let mut prompt_storage = ObservationStorage::<N, 1, T>::new(T::zero());
    let (mut filter, mut late, mut prompt) = (
        storage.build(),
        late_storage.build(),
        prompt_storage.build(),
    );
    set_up(&mut filter);
    set_up_late(&mut late);

    for k in 0..STEPS {
        filter
            .state_transition_mut()
            .apply(|a| write_transition(k, a));
        filter.predict();
        if with_late && k == CAPTURE {
            assert!(filter.correct(&mut late).is_applied());
        }

        write_prompt(k, &mut prompt);
        assert!(filter.correct(&mut prompt).is_applied());
    }

    estimate(&filter)
}

/// Runs the same model with the late measurements arriving `delay` steps after [`CAPTURE`].
fn run_delayed<T: Number>(delay: usize) -> Estimate {
    let mut storage = FilterStorage::<N, T>::new(T::zero());
    let mut snapshot_storage = SnapshotStorage::<N, T>::new(T::zero());
    let mut late_storage = ObservationStorage::<N, 2, T>::new(T::zero());
    let mut prompt_storage = ObservationStorage::<N, 1, T>::new(T::zero());
    let (mut filter, mut late, mut prompt) = (
        storage.build(),
        late_storage.build(),
        prompt_storage.build(),
    );
    set_up(&mut filter);
    set_up_late(&mut late);
    let mut filter = DelayedKalman::new(filter, snapshot_storage.build());

    for k in 0..STEPS {
        filter
            .state_transition_mut()
            .apply(|a| write_transition(k, a));
        filter.predict();
        if k == CAPTURE {
            filter.capture();
        }

        if k == CAPTURE + delay {
            assert!(filter.is_pending());
            assert!(filter.correct_delayed(&mut late).is_applied());
            assert!(!filter.is_pending());
        }

        write_prompt(k, &mut prompt);
        assert!(filter.correct(&mut prompt).is_applied());
    }

    estimate(filter.filter())
}

/// Asserts that every delay gives the estimate of the filter that got everything in time.
fn assert_delay_does_not_matter<T: Number>(tolerance: f64) {
    let expected = run_in_time::<T>(true);
    let without = run_in_time::<T>(false);
    assert!(
        distance(&expected, &without) > 0.01,
        "the late measurements must matter for this test"
    );

    for delay in 0..STEPS - CAPTURE {
        let distance = distance(&run_delayed::<T>(delay), &expected);
        assert!(distance < tolerance, "delay {delay}: off by {distance:e}");
    }
}

#[test]
#[cfg(any(feature = "std", feature = "libm"))]
fn a_delay_does_not_change_the_result_f64() {
    assert_delay_does_not_matter::<f64>(1e-13);
}

#[test]
#[cfg(any(feature = "std", feature = "libm"))]
fn a_delay_does_not_change_the_result_f32() {
    assert_delay_does_not_matter::<f32>(1e-6);
}

#[test]
#[cfg(feature = "fixed")]
fn a_delay_does_not_change_the_result_fixed() {
    assert_delay_does_not_matter::<fixed::types::I16F16>(2e-3);
}

/// The tests whose behavior does not depend on the number type.
#[cfg(any(feature = "std", feature = "libm"))]
mod f64_only {
    use super::*;

    /// Runs `test` on a filter with a pending snapshot that is one prediction old, with the late
    /// and the prompt observation.
    fn with_pending(
        test: impl FnOnce(
            &mut DelayedKalman<'_, N, f64, BorrowedKalman<'_, N, f64>>,
            &mut BorrowedObservation<'_, N, 2, f64>,
            &mut BorrowedObservation<'_, N, 1, f64>,
        ),
    ) {
        let mut storage = FilterStorage::<N, f64>::new(0.0);
        let mut snapshot_storage = SnapshotStorage::<N, f64>::new(0.0);
        let mut late_storage = ObservationStorage::<N, 2, f64>::new(0.0);
        let mut prompt_storage = ObservationStorage::<N, 1, f64>::new(0.0);
        let (mut filter, mut late, mut prompt) = (
            storage.build(),
            late_storage.build(),
            prompt_storage.build(),
        );
        set_up(&mut filter);
        set_up_late(&mut late);
        write_prompt(0, &mut prompt);

        let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
        filter
            .state_transition_mut()
            .apply(|a| write_transition(1, a));
        filter.capture();
        filter.predict();

        test(&mut filter, &mut late, &mut prompt);
    }

    /// Returns the state of the pending snapshot.
    fn snapshot(filter: &DelayedKalman<'_, N, f64, BorrowedKalman<'_, N, f64>>) -> [f64; N] {
        let x = filter.snapshot_state().expect("a snapshot is pending");
        core::array::from_fn(|i| x.get_at(i, 0))
    }

    #[test]
    fn without_a_snapshot_nothing_changes() {
        with_pending(|filter, late, _| {
            assert!(filter.correct_delayed(late).is_applied());

            // The second fix belongs to no captured state.
            let before = estimate(filter.filter());
            assert_eq!(filter.correct_delayed(late), CorrectionStatus::NoSnapshot);
            assert!(!CorrectionStatus::NoSnapshot.is_applied());
            assert_eq!(estimate(filter.filter()), before);
            assert!(filter.snapshot_state().is_none());
        });
    }

    #[test]
    fn release_gives_up_the_measurement() {
        with_pending(|filter, late, _| {
            filter.release();
            assert!(!filter.is_pending());
            assert_eq!(filter.correct_delayed(late), CorrectionStatus::NoSnapshot);
        });
    }

    #[test]
    fn a_gated_delayed_measurement_changes_nothing_but_releases_the_snapshot() {
        with_pending(|filter, late, _| {
            late.set_gate(Some(9.0));
            late.measurement_vector_mut().set_at(0, 0, 100.0);

            let before = estimate(filter.filter());
            assert_eq!(filter.correct_delayed(late), CorrectionStatus::Gated);
            assert!(late.nis() > 9.0);
            assert_eq!(estimate(filter.filter()), before);
            assert!(!filter.is_pending());
        });
    }

    #[test]
    fn a_gated_prompt_measurement_leaves_the_snapshot_alone() {
        let mut expected = None;
        with_pending(|filter, late, _| {
            assert!(filter.correct_delayed(late).is_applied());
            expected = Some(estimate(filter.filter()));
        });

        with_pending(|filter, late, prompt| {
            let before = snapshot(filter);
            prompt.set_gate(Some(9.0));
            prompt.measurement_vector_mut().set_at(0, 0, 100.0);
            assert_eq!(filter.correct(prompt), CorrectionStatus::Gated);
            assert_eq!(snapshot(filter), before);

            assert!(filter.correct_delayed(late).is_applied());
            assert_eq!(Some(estimate(filter.filter())), expected);
        });
    }

    #[test]
    fn a_prompt_measurement_also_improves_the_snapshot() {
        with_pending(|filter, _, prompt| {
            let before = snapshot(filter);
            assert!(filter.correct(prompt).is_applied());
            assert_ne!(snapshot(filter), before);
        });
    }

    /// A second capture takes the current state: with no further delay, the correction is then
    /// the one of the plain filter.
    #[test]
    fn capture_replaces_the_snapshot() {
        let mut expected = None;
        with_pending(|filter, late, _| {
            assert!(filter.release().correct(late).is_applied());
            expected = Some(estimate(filter.filter()));
        });

        with_pending(|filter, late, _| {
            filter.capture();
            assert!(filter.correct_delayed(late).is_applied());
            let expected = expected.expect("set above");
            assert!(distance(&estimate(filter.filter()), &expected) < 1e-14);
        });
    }

    /// Lean observations with a shared scratch give the same bits as those with their own
    /// temporaries.
    #[test]
    fn lean_observations_give_the_same_result() {
        let mut expected = None;
        with_pending(|filter, late, prompt| {
            assert!(filter.correct(prompt).is_applied());
            assert!(filter.correct_delayed(late).is_applied());
            expected = Some(estimate(filter.filter()));
        });

        with_pending(|filter, late, prompt| {
            let mut scratch = CorrectionScratch::<N, 2, f64>::new(0.0);
            let mut lean_late_storage = LeanObservationStorage::<N, 2, f64>::new(0.0);
            let mut lean_prompt_storage = LeanObservationStorage::<N, 1, f64>::new(0.0);
            let mut lean_late = lean_late_storage.build();
            let mut lean_prompt = lean_prompt_storage.build();

            late.observation_matrix()
                .copy_to(lean_late.observation_matrix_mut().as_matrix_mut());
            late.measurement_noise_covariance()
                .copy_to(lean_late.measurement_noise_covariance_mut().as_matrix_mut());
            late.measurement_vector()
                .copy_to(lean_late.measurement_vector_mut().as_matrix_mut());
            prompt
                .observation_matrix()
                .copy_to(lean_prompt.observation_matrix_mut().as_matrix_mut());
            prompt.measurement_noise_covariance().copy_to(
                lean_prompt
                    .measurement_noise_covariance_mut()
                    .as_matrix_mut(),
            );
            prompt
                .measurement_vector()
                .copy_to(lean_prompt.measurement_vector_mut().as_matrix_mut());

            assert!(
                filter
                    .correct_in(&mut lean_prompt, &mut scratch)
                    .is_applied()
            );
            assert!(
                filter
                    .correct_delayed_in(&mut lean_late, &mut scratch)
                    .is_applied()
            );
            assert_eq!(Some(estimate(filter.filter())), expected);
        });
    }

    /// Writes the next state of a pendulum, `(angle, rate)`, and returns the Jacobian's entries.
    fn pendulum([angle, rate]: [f64; 2]) -> ([f64; 2], [f64; 4]) {
        const DT: f64 = 0.02;
        (
            [angle + DT * rate, rate - DT * 9.81 * angle.sin()],
            [1.0, DT, -DT * 9.81 * angle.cos(), 1.0],
        )
    }

    /// Runs a pendulum whose horizontal position `sin(angle)` is measured in step 5 and applied
    /// `delay` steps later. Between the two, the rate is measured in every step.
    fn run_pendulum(delay: usize, use_checked_predict: bool) -> [f64; 2] {
        let mut storage = extended::FilterStorage::<2, f64>::new(0.0);
        let mut snapshot_storage = SnapshotStorage::<2, f64>::new(0.0);
        let mut camera_storage = extended::ObservationStorage::<2, 1, f64>::new(0.0);
        let mut gyro_storage = extended::ObservationStorage::<2, 1, f64>::new(0.0);

        let mut filter = storage.build();
        filter.state_vector_mut().set_row(0, 0.5);
        filter.estimate_covariance_mut().make_scalar(0.01);
        filter.direct_process_noise_mut().make_scalar(1e-6);
        let mut camera = camera_storage.build();
        camera.measurement_noise_covariance_mut().set_at(0, 0, 1e-4);
        let mut gyro = gyro_storage.build();
        gyro.observation_jacobian_matrix_mut().set_at(0, 1, 1.0);
        gyro.measurement_noise_covariance_mut().set_at(0, 0, 1e-2);

        let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
        let mut truth = [0.55, 0.0];
        for k in 0..30 {
            truth = pendulum(truth).0;
            let x = filter.state_vector();
            let (next, jacobian) = pendulum([x[0], x[1]]);
            for (i, value) in jacobian.into_iter().enumerate() {
                filter
                    .state_transition_jacobian_mut()
                    .set_at(i / 2, i % 2, value);
            }

            if use_checked_predict {
                // A failed prediction in between must not touch the snapshot either.
                assert!(!filter.try_predict_nonlinear(|_, x| x[0] = f64::NAN));
                assert!(filter.try_predict_nonlinear(|_, x| (x[0], x[1]) = (next[0], next[1])));
            } else {
                filter.predict_nonlinear(|_, x| (x[0], x[1]) = (next[0], next[1]));
            }

            if k == 5 {
                camera.measurement_vector_mut().set_row(0, truth[0].sin());
                filter.capture();
            }

            if k == 5 + delay {
                let angle = filter.snapshot_state().expect("captured in step 5")[0];
                camera
                    .observation_jacobian_matrix_mut()
                    .set_at(0, 0, angle.cos());
                let status = filter.correct_nonlinear_delayed(&mut camera, |x, z| {
                    z.set_row(0, x[0].sin());
                });
                assert!(status.is_applied());
            }

            gyro.measurement_vector_mut().set_row(0, truth[1]);
            let status = filter.correct_nonlinear(&mut gyro, |x, z| z.set_row(0, x[1]));
            assert!(status.is_applied());
        }

        let x = filter.state_vector();
        [x[0] - truth[0], x[1] - truth[1]]
    }

    /// The delayed correction of a nonlinear model agrees with the one in time to first order:
    /// the difference is far smaller than the error it corrects.
    #[test]
    fn the_extended_filter_agrees_to_first_order() {
        let in_time = run_pendulum(0, false);
        let late = run_pendulum(15, false);
        for (late, in_time) in late.into_iter().zip(in_time) {
            assert!((late - in_time).abs() < 1e-3, "{late} against {in_time}");
            assert!(late.abs() < 5e-3, "the error was 0.05 at the start: {late}");
        }
    }

    #[test]
    fn a_rejected_prediction_leaves_the_snapshot_alone() {
        assert_eq!(run_pendulum(15, true), run_pendulum(15, false));
    }

    /// How a correction is called: which of the `_with` and `_in` variants.
    #[derive(Clone, Copy, Debug)]
    struct Variant {
        /// Measure a full turn too much and let `fix` remove it from the innovation.
        fix: bool,
        /// Use lean observations with a shared scratch.
        lean: bool,
    }

    /// All four variants, the plain call first.
    const VARIANTS: [Variant; 4] = [
        Variant {
            fix: false,
            lean: false,
        },
        Variant {
            fix: true,
            lean: false,
        },
        Variant {
            fix: false,
            lean: true,
        },
        Variant {
            fix: true,
            lean: true,
        },
    ];

    impl Variant {
        /// Returns the measurement to report for the value `z`.
        fn measured(self, z: f64) -> f64 {
            if self.fix { z + 360.0 } else { z }
        }
    }

    /// Removes the turn that [`Variant::measured`] added.
    fn unwrap_turn(y: &mut [f64]) {
        y[0] -= 360.0;
    }

    /// Asserts that `run` gives the same estimate for all variants, up to the rounding of the turn.
    fn assert_variants_agree(run: impl Fn(Variant) -> Estimate) {
        let expected = run(VARIANTS[0]);
        for variant in &VARIANTS[1..] {
            let distance = distance(&run(*variant), &expected);
            assert!(distance < 1e-12, "{variant:?}: off by {distance:e}");
        }
    }

    /// Returns the measured state, `R` and `z` of the late or the prompt scalar measurement.
    fn scalar_model(is_late: bool) -> (usize, f64, f64) {
        if is_late {
            (0, 0.1, 0.7)
        } else {
            (2, 0.15, 0.4)
        }
    }

    /// Corrects the regular filter with one prompt and one late measurement, in one variant.
    fn run_regular_variant(variant: Variant) -> Estimate {
        let mut result = None;
        with_pending(|filter, _, _| {
            let mut scratch = CorrectionScratch::<N, 1, f64>::new(0.0);
            for is_late in [false, true] {
                let (state, r, z) = scalar_model(is_late);
                let mut storage = ObservationStorage::<N, 1, f64>::new(0.0);
                let mut lean_storage = LeanObservationStorage::<N, 1, f64>::new(0.0);
                let mut observation = storage.build();
                observation.observation_matrix_mut().set_at(0, state, 1.0);
                observation
                    .measurement_noise_covariance_mut()
                    .set_at(0, 0, r);
                observation
                    .measurement_vector_mut()
                    .set_at(0, 0, variant.measured(z));
                let mut lean = lean_storage.build();
                lean.observation_matrix_mut().set_at(0, state, 1.0);
                lean.measurement_noise_covariance_mut().set_at(0, 0, r);
                lean.measurement_vector_mut()
                    .set_at(0, 0, variant.measured(z));

                let (o, l, t) = (&mut observation, &mut lean, &mut scratch);
                let status = match (is_late, variant.lean, variant.fix) {
                    (false, false, false) => filter.correct(o),
                    (false, false, true) => filter.correct_with(o, unwrap_turn),
                    (false, true, false) => filter.correct_in(l, t),
                    (false, true, true) => filter.correct_with_in(l, t, unwrap_turn),
                    (true, false, false) => filter.correct_delayed(o),
                    (true, false, true) => filter.correct_delayed_with(o, unwrap_turn),
                    (true, true, false) => filter.correct_delayed_in(l, t),
                    (true, true, true) => filter.correct_delayed_with_in(l, t, unwrap_turn),
                };
                assert!(status.is_applied(), "{variant:?}");
            }
            result = Some(estimate(filter.filter()));
        });

        result.expect("set above")
    }

    #[test]
    fn the_variants_of_the_regular_corrections_agree() {
        assert_variants_agree(run_regular_variant);
    }

    /// Corrects the extended filter with one prompt and one late measurement, in one variant.
    /// The measurements are `sin` of a state.
    fn run_extended_variant(variant: Variant) -> Estimate {
        let mut storage = extended::FilterStorage::<N, f64>::new(0.0);
        let mut snapshot_storage = SnapshotStorage::<N, f64>::new(0.0);
        let mut filter = storage.build();
        filter.state_vector_mut().set_row(0, 0.3);
        filter.estimate_covariance_mut().make_scalar(0.5);
        let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
        filter
            .state_transition_jacobian_mut()
            .apply(|a| write_transition(1, a));
        filter.direct_process_noise_mut().make_scalar(0.02);
        filter.capture();
        filter.predict_nonlinear(|x, next| {
            next.set_row(0, x[0] + 0.15 * x[1]);
            next.set_row(1, -0.2 * x[0] + 0.9 * x[1] + 0.15 * x[2]);
            next.set_row(2, 0.1 * x[0] + 0.8 * x[2]);
        });

        let mut scratch = extended::CorrectionScratch::<N, 1, f64>::new(0.0);
        for is_late in [false, true] {
            let (state, r, z) = scalar_model(is_late);
            let angle = if is_late {
                filter.snapshot_state().expect("captured above")[state]
            } else {
                filter.state_vector()[state]
            };
            let mut storage = extended::ObservationStorage::<N, 1, f64>::new(0.0);
            let mut lean_storage = extended::LeanObservationStorage::<N, 1, f64>::new(0.0);
            let mut observation = storage.build();
            observation
                .observation_jacobian_matrix_mut()
                .set_at(0, state, angle.cos());
            observation
                .measurement_noise_covariance_mut()
                .set_at(0, 0, r);
            observation
                .measurement_vector_mut()
                .set_at(0, 0, variant.measured(z));
            let mut lean = lean_storage.build();
            lean.observation_jacobian_matrix_mut()
                .set_at(0, state, angle.cos());
            lean.measurement_noise_covariance_mut().set_at(0, 0, r);
            lean.measurement_vector_mut()
                .set_at(0, 0, variant.measured(z));

            let (o, l, t) = (&mut observation, &mut lean, &mut scratch);
            let status = match (is_late, variant.lean, variant.fix) {
                (false, false, false) => {
                    filter.correct_nonlinear(o, |x, z| z.set_row(0, x[state].sin()))
                }
                (false, false, true) => filter.correct_nonlinear_with(
                    o,
                    |x, z| z.set_row(0, x[state].sin()),
                    unwrap_turn,
                ),
                (false, true, false) => {
                    filter.correct_nonlinear_in(l, t, |x, z| z.set_row(0, x[state].sin()))
                }
                (false, true, true) => filter.correct_nonlinear_with_in(
                    l,
                    t,
                    |x, z| z.set_row(0, x[state].sin()),
                    unwrap_turn,
                ),
                (true, false, false) => {
                    filter.correct_nonlinear_delayed(o, |x, z| z.set_row(0, x[state].sin()))
                }
                (true, false, true) => filter.correct_nonlinear_delayed_with(
                    o,
                    |x, z| z.set_row(0, x[state].sin()),
                    unwrap_turn,
                ),
                (true, true, false) => {
                    filter.correct_nonlinear_delayed_in(l, t, |x, z| z.set_row(0, x[state].sin()))
                }
                (true, true, true) => filter.correct_nonlinear_delayed_with_in(
                    l,
                    t,
                    |x, z| z.set_row(0, x[state].sin()),
                    unwrap_turn,
                ),
            };
            assert!(status.is_applied(), "{variant:?}");
        }

        let (x, p) = (filter.state_vector(), filter.estimate_covariance());
        (
            core::array::from_fn(|i| x.get_at(i, 0)),
            core::array::from_fn(|i| core::array::from_fn(|j| p.get_at(i, j))),
        )
    }

    #[test]
    fn the_variants_of_the_extended_corrections_agree() {
        assert_variants_agree(run_extended_variant);
    }

    #[test]
    fn without_a_snapshot_the_extended_filter_does_not_change() {
        let mut storage = extended::FilterStorage::<1, f64>::new(1.0);
        let mut snapshot_storage = SnapshotStorage::<1, f64>::new(0.0);
        let mut observation_storage = extended::ObservationStorage::<1, 1, f64>::new(1.0);
        let mut lean_storage = extended::LeanObservationStorage::<1, 1, f64>::new(1.0);
        let mut scratch = extended::CorrectionScratch::<1, 1, f64>::new(0.0);
        let mut filter = DelayedKalman::new(storage.build(), snapshot_storage.build());

        let status = filter.correct_nonlinear_delayed(&mut observation_storage.build(), |x, z| {
            z.set_row(0, x[0]);
        });
        assert_eq!(status, CorrectionStatus::NoSnapshot);
        let status =
            filter.correct_nonlinear_delayed_in(&mut lean_storage.build(), &mut scratch, |x, z| {
                z.set_row(0, x[0])
            });
        assert_eq!(status, CorrectionStatus::NoSnapshot);
        assert_eq!(filter.state_vector()[0], 1.0);
        assert_eq!(filter.estimate_covariance().get_at(0, 0), 1.0);
    }

    /// Without a delay, the covariance form and the noise adaptation of the observation do what they
    /// do in the plain filter, including the adapted `R`.
    #[test]
    fn covariance_form_and_noise_adaptation_apply_to_a_delayed_measurement() {
        let run = |is_delayed: bool, update: CovarianceUpdate| {
            let mut result = None;
            with_pending(|filter, late, _| {
                let r_before = late.measurement_noise_covariance().get_at(0, 0);
                late.set_covariance_update(update);
                late.set_noise_adaptation(Some(NoiseAdaptation {
                    forgetting: 0.9,
                    floor: 1e-3,
                }));

                let status = if is_delayed {
                    filter.capture();
                    filter.correct_delayed(late)
                } else {
                    filter.release().correct(late)
                };

                assert!(status.is_applied());
                let r = late.measurement_noise_covariance().get_at(0, 0);
                assert_ne!(r, r_before, "R must have been adapted");
                result = Some((estimate(filter.filter()), r));
            });

            result.expect("set above")
        };

        for update in [CovarianceUpdate::Standard, CovarianceUpdate::Joseph] {
            let ((delayed, r_delayed), (plain, r_plain)) = (run(true, update), run(false, update));
            assert!(distance(&delayed, &plain) < 1e-14, "{update:?}");
            assert!((r_delayed - r_plain).abs() < 1e-15, "{update:?}");
        }
    }

    /// `Q` written through the wrapper and a control input both reach the filter, and the control
    /// does not disturb a pending snapshot.
    #[test]
    fn process_noise_and_controls_reach_the_filter() {
        let run = |is_delayed: bool| {
            let mut result = None;
            with_pending(|filter, late, _| {
                // `with_pending` ran one prediction; start over with the snapshot taken now.
                filter.capture();
                if !is_delayed {
                    assert!(filter.correct_delayed(late).is_applied());
                }

                let mut storage = minikalman::regular::ControlStorage::<N, 1, f64>::new(0.0);
                let mut control = storage.build();
                control.control_matrix_mut().set_at(1, 0, 1.0);
                control.control_vector_mut().set_at(0, 0, 2.0);
                control.process_noise_covariance_mut().set_at(0, 0, 0.3);
                filter.direct_process_noise_mut().make_scalar(0.5);
                filter.predict().control(&mut control);
                assert!(filter.estimate_covariance().get_at(1, 1) > 0.8);

                if is_delayed {
                    assert!(filter.correct_delayed(late).is_applied());
                }
                result = Some(estimate(filter.filter()));
            });

            result.expect("set above")
        };

        assert!(distance(&run(true), &run(false)) < 1e-13);
    }
}
