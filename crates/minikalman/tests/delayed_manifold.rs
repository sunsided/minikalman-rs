//! Delayed measurements on the manifold filter.
//!
//! The reference is the filter that [`DelayedKalman`] saves you from running: a plain [`ManifoldKalman`] on
//! the doubled state (current, snapshot). The snapshot there is an ordinary part of the state that
//! does not move, so both must agree up to rounding, also for large corrections on a curved state.

#![forbid(unsafe_code)]
#![cfg(any(feature = "std", feature = "libm"))]

use minikalman::delayed::{DelayedKalman, SnapshotStorage};
use minikalman::extended::{
    BorrowedKalman, BorrowedObservation, CorrectionScratch, FilterStorage, ObservationStorage,
};
use minikalman::manifold::{Manifold, ManifoldKalman, ResetTarget, So3, reset_covariance_block};
use minikalman::prelude::*;

/// Number of entries of the error: three of the attitude and one of a scalar bias.
const N: usize = 4;

/// Number of entries of the error of the doubled state.
const DOUBLED: usize = 2 * N;

/// Index of the attitude error. Not zero, so that a wrong block offset shows.
const ATTITUDE: usize = 1;

/// The directions of two reference vectors in the world, for the prompt and the late sensor.
const REFERENCES: [[f64; 3]; 2] = [[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]];

/// The prior covariance, large enough that each correction rotates the estimate visibly. Entries
/// off the diagonal make `G·P` differ from `P·Gᵀ`.
const PRIOR: [[f64; N]; N] = [
    [0.5, 0.05, -0.1, 0.02],
    [0.05, 0.6, 0.1, -0.05],
    [-0.1, 0.1, 0.4, 0.08],
    [0.02, -0.05, 0.08, 0.7],
];

/// An attitude with a scalar, the error being `(scalar, attitude)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pose {
    /// The flat part of the state.
    scalar: f64,
    /// The curved part of the state.
    attitude: So3<f64>,
}

impl Pose {
    /// The state at the beginning of every test.
    fn initial() -> Self {
        Self {
            scalar: 0.2,
            attitude: So3::exp([0.2, -0.1, 0.4]),
        }
    }

    /// Returns the state after one step: a rotation by a fixed increment that also depends on the
    /// scalar, about the body `x` axis.
    fn moved(&self) -> Self {
        Self {
            scalar: self.scalar,
            attitude: self.attitude.compose(&So3::exp(self.increment())),
        }
    }

    /// Returns the rotation vector of one step.
    fn increment(&self) -> [f64; 3] {
        [0.3 + 0.1 * self.scalar, -0.2, 0.25]
    }

    /// Returns the error Jacobian of [`moved`](Self::moved).
    fn transition(&self) -> [[f64; N]; N] {
        let increment = self.increment();
        let rotation = So3::exp(increment).inverse().matrix();
        let jacobian = So3::right_jacobian(increment);

        let mut a = [[0.0; N]; N];
        a[0][0] = 1.0;
        for r in 0..3 {
            a[ATTITUDE + r][0] = 0.1 * jacobian[r][0];
            a[ATTITUDE + r][ATTITUDE..].copy_from_slice(&rotation[r]);
        }

        a
    }

    /// Returns the expected measurement of the reference direction with the given index, shifted
    /// by the scalar.
    fn observe(&self, reference: usize) -> [f64; 3] {
        let direction = self.attitude.inverse_rotate(REFERENCES[reference]);
        direction.map(|value| value + self.scalar)
    }

    /// Returns the Jacobian of [`observe`](Self::observe) with respect to the error.
    fn observation_jacobian(&self, reference: usize) -> [[f64; N]; 3] {
        let skew = So3::skew(self.attitude.inverse_rotate(REFERENCES[reference]));
        skew.map(|[x, y, z]| [1.0, x, y, z])
    }
}

impl Manifold<N, f64> for Pose {
    fn retract(&mut self, &[scalar, x, y, z]: &[f64; N]) {
        self.scalar += scalar;
        self.attitude.retract(&[x, y, z]);
    }

    fn reset_covariance<P: ResetTarget<N, f64>>(&self, &[_, x, y, z]: &[f64; N], p: &mut P) {
        reset_covariance_block(p, ATTITUDE, &So3::reset_jacobian([x, y, z]));
    }
}

/// The state of the reference filter.
#[derive(Clone, Copy, Debug)]
struct Doubled {
    /// The current state.
    current: Pose,
    /// The copy from the time of the late measurement.
    snapshot: Pose,
}

impl Manifold<DOUBLED, f64> for Doubled {
    fn retract(&mut self, delta: &[f64; DOUBLED]) {
        self.current.retract(&core::array::from_fn(|i| delta[i]));
        self.snapshot
            .retract(&core::array::from_fn(|i| delta[N + i]));
    }

    fn reset_covariance<P: ResetTarget<DOUBLED, f64>>(&self, delta: &[f64; DOUBLED], p: &mut P) {
        for offset in [ATTITUDE, N + ATTITUDE] {
            let rotation = core::array::from_fn(|i| delta[offset + i]);
            reset_covariance_block(p, offset, &So3::reset_jacobian(rotation));
        }
    }
}

/// The pose and the covariance of its error.
type Estimate = (Pose, [[f64; N]; N]);

/// Reads the `N × N` covariance block that begins at `(offset, offset)`.
fn block<const S: usize>(p: &impl Matrix<S, S, f64>, offset: usize) -> [[f64; N]; N] {
    core::array::from_fn(|r| core::array::from_fn(|c| p.get(offset + r, offset + c)))
}

/// Asserts that two estimates agree up to rounding.
#[track_caller]
fn assert_same(actual: &Estimate, expected: &Estimate) {
    let rotation = actual.0.attitude.matrix().into_iter().flatten();
    let pairs = rotation
        .zip(expected.0.attitude.matrix().into_iter().flatten())
        .chain([(actual.0.scalar, expected.0.scalar)])
        .chain(
            actual
                .1
                .into_iter()
                .flatten()
                .zip(expected.1.into_iter().flatten()),
        );

    for (actual, expected) in pairs {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

/// Returns the measurement of the prompt sensor at step `k`, far from what the filter expects.
fn prompt_value(k: usize) -> [f64; 3] {
    let k = k as f64;
    [0.9 - 0.1 * k, 0.5, 0.3 + 0.2 * k]
}

/// The measurement of the late sensor, also far from the expectation.
const LATE: [f64; 3] = [0.1, 1.2, 0.5];

/// Writes the noise and the value of a sensor.
fn set_up_sensor<const S: usize>(sensor: &mut BorrowedObservation<'_, S, 3, f64>, z: [f64; 3]) {
    sensor.measurement_noise_covariance_mut().make_scalar(0.2);
    for (i, value) in z.into_iter().enumerate() {
        sensor.measurement_vector_mut().set_row(i, value);
    }
}

/// Writes `rows` into the first rows of `target`, beginning at the column `offset`.
fn write_rows<const R: usize, const C: usize, const K: usize>(
    target: &mut impl MatrixMut<R, C, f64>,
    offset: usize,
    rows: &[[f64; N]; K],
) {
    for (r, row) in rows.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            target.set(r, offset + c, *value);
        }
    }
}

/// Writes the Jacobian `h` into the columns of a sensor that begin at `offset`.
fn write_jacobian<const S: usize>(
    sensor: &mut BorrowedObservation<'_, S, 3, f64>,
    offset: usize,
    h: &[[f64; N]; 3],
) {
    sensor
        .observation_jacobian_matrix_mut()
        .apply(|target| write_rows(target, offset, h));
}

/// Writes the expected measurement into the vector that the filter passes.
fn write_expected(z: &mut impl MatrixMut<3, 1, f64>, values: [f64; 3]) {
    for (i, value) in values.into_iter().enumerate() {
        z.set(i, 0, value);
    }
}

/// Runs the reference filter on the doubled state: capture, `delay` steps with a prompt correction
/// each, the late correction.
fn run_doubled(delay: usize) -> Estimate {
    let mut storage = FilterStorage::<DOUBLED, f64>::new(0.0);
    let mut sensor_storage = ObservationStorage::<DOUBLED, 3, f64>::new(0.0);
    let mut inner = storage.build();
    for r in 0..DOUBLED {
        // Right after the capture, both states have the same error.
        for c in 0..DOUBLED {
            inner
                .estimate_covariance_mut()
                .set_at(r, c, PRIOR[r % N][c % N]);
        }
    }
    for i in 0..N {
        inner.direct_process_noise_mut().set_at(i, i, 0.01);
    }

    let start = Doubled {
        current: Pose::initial(),
        snapshot: Pose::initial(),
    };
    let mut filter = ManifoldKalman::new(inner, start);

    for k in 0..delay {
        let a = filter.nominal().current.transition();
        filter.state_transition_jacobian_mut().apply(|target| {
            target.make_identity();
            write_rows(target, 0, &a);
        });
        filter.predict(|state| state.current = state.current.moved());

        let mut prompt = sensor_storage.build();
        prompt.observation_jacobian_matrix_mut().clear();
        set_up_sensor(&mut prompt, prompt_value(k));
        write_jacobian(
            &mut prompt,
            0,
            &filter.nominal().current.observation_jacobian(0),
        );
        let status = filter.correct(&mut prompt, |state, z| {
            write_expected(z.as_matrix_mut(), state.current.observe(0))
        });
        assert!(status.is_applied());
    }

    let mut late = sensor_storage.build();
    late.observation_jacobian_matrix_mut().clear();
    set_up_sensor(&mut late, LATE);
    write_jacobian(
        &mut late,
        N,
        &filter.nominal().snapshot.observation_jacobian(1),
    );
    let status = filter.correct(&mut late, |state, z| {
        write_expected(z.as_matrix_mut(), state.snapshot.observe(1))
    });
    assert!(status.is_applied());

    (
        filter.nominal().current,
        block(filter.estimate_covariance().as_matrix(), 0),
    )
}

/// The filter under test.
type Delayed<'a> = DelayedKalman<'a, N, f64, ManifoldKalman<Pose, BorrowedKalman<'a, N, f64>>>;

/// Reads the estimate of the filter under test.
fn estimate(filter: &Delayed<'_>) -> Estimate {
    (
        *filter.nominal(),
        block(filter.estimate_covariance().as_matrix(), 0),
    )
}

/// Which variant of the predictions and corrections to call.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant {
    /// `predict`, `correct` and `correct_delayed`.
    Plain,
    /// `try_predict` and the variants that fix the innovation.
    With,
    /// The variants with borrowed temporaries.
    In,
    /// The variants with both.
    WithIn,
}

/// Predicts one step and returns whether the filter moved.
fn predict(filter: &mut Delayed<'_>, variant: Variant) -> bool {
    let a = filter.nominal().transition();
    filter
        .state_transition_jacobian_mut()
        .apply(|target| write_rows(target, 0, &a));

    if variant == Variant::Plain {
        filter.predict(|pose| *pose = pose.moved());
        true
    } else {
        filter.try_predict(|pose| Some(pose.moved()))
    }
}

/// Corrects with the prompt sensor, whose value must be set.
///
/// The variants that fix the innovation are handed an expectation that is off by the scalar of the
/// nominal state and have to undo that.
fn correct_prompt(
    filter: &mut Delayed<'_>,
    sensor: &mut BorrowedObservation<'_, N, 3, f64>,
    variant: Variant,
) -> CorrectionStatus {
    write_jacobian(sensor, 0, &filter.nominal().observation_jacobian(0));
    let mut scratch = CorrectionScratch::<N, 3, f64>::new(0.0);

    match variant {
        Variant::Plain => filter.correct(sensor, |pose, z| {
            write_expected(z.as_matrix_mut(), pose.observe(0))
        }),
        Variant::In => filter.correct_in(sensor, &mut scratch, |pose, z| {
            write_expected(z.as_matrix_mut(), pose.observe(0))
        }),
        Variant::With => filter.correct_with(
            sensor,
            |pose, z| write_expected(z.as_matrix_mut(), shifted(pose, 0)),
            undo_shift,
        ),
        Variant::WithIn => filter.correct_with_in(
            sensor,
            &mut scratch,
            |pose, z| write_expected(z.as_matrix_mut(), shifted(pose, 0)),
            undo_shift,
        ),
    }
}

/// Corrects with the late sensor, like [`correct_prompt`].
fn correct_late(
    filter: &mut Delayed<'_>,
    sensor: &mut BorrowedObservation<'_, N, 3, f64>,
    variant: Variant,
) -> CorrectionStatus {
    if let Some(pose) = filter.snapshot_nominal() {
        write_jacobian(sensor, 0, &pose.observation_jacobian(1));
    }
    let mut scratch = CorrectionScratch::<N, 3, f64>::new(0.0);

    match variant {
        Variant::Plain => filter.correct_delayed(sensor, |pose, z| {
            write_expected(z.as_matrix_mut(), pose.observe(1))
        }),
        Variant::In => filter.correct_delayed_in(sensor, &mut scratch, |pose, z| {
            write_expected(z.as_matrix_mut(), pose.observe(1))
        }),
        Variant::With => filter.correct_delayed_with(
            sensor,
            |pose, z| write_expected(z.as_matrix_mut(), shifted(pose, 1)),
            undo_shift,
        ),
        Variant::WithIn => filter.correct_delayed_with_in(
            sensor,
            &mut scratch,
            |pose, z| write_expected(z.as_matrix_mut(), shifted(pose, 1)),
            undo_shift,
        ),
    }
}

/// Returns the expected measurement plus the scalar of the state.
fn shifted(pose: &Pose, reference: usize) -> [f64; 3] {
    pose.observe(reference).map(|value| value + pose.scalar)
}

/// Removes the offset of [`shifted`] from the innovation.
fn undo_shift(pose: &Pose, y: &mut [f64]) {
    y.iter_mut().for_each(|value| *value += pose.scalar);
}

/// Hands `test` a filter at the initial state without a snapshot, the prompt and the late sensor.
fn with_filter<R>(
    test: impl FnOnce(
        &mut Delayed<'_>,
        &mut BorrowedObservation<'_, N, 3, f64>,
        &mut BorrowedObservation<'_, N, 3, f64>,
    ) -> R,
) -> R {
    let mut storage = FilterStorage::<N, f64>::new(0.0);
    let mut snapshot_storage = SnapshotStorage::<N, f64>::new(0.0);
    let mut prompt_storage = ObservationStorage::<N, 3, f64>::new(0.0);
    let mut late_storage = ObservationStorage::<N, 3, f64>::new(0.0);
    let (mut prompt, mut late) = (prompt_storage.build(), late_storage.build());
    set_up_sensor(&mut prompt, prompt_value(0));
    set_up_sensor(&mut late, LATE);

    let mut inner = storage.build();
    for (r, row) in PRIOR.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            inner.estimate_covariance_mut().set_at(r, c, *value);
        }
    }

    // Leftover state in the wrapped filter must not leak into the snapshot.
    inner.state_vector_mut().set_row(ATTITUDE, 100.0);
    let filter = ManifoldKalman::new(inner, Pose::initial());
    let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
    filter.direct_process_noise_mut().make_scalar(0.01);

    test(&mut filter, &mut prompt, &mut late)
}

/// Runs the filter under test like [`run_doubled`].
fn run_delayed(delay: usize, variant: Variant) -> Estimate {
    with_filter(|filter, prompt, late| {
        filter.capture();
        for k in 0..delay {
            assert!(predict(filter, variant));
            set_up_sensor(prompt, prompt_value(k));
            assert!(correct_prompt(filter, prompt, variant).is_applied());
        }

        assert!(correct_late(filter, late, variant).is_applied());
        assert!(!filter.is_pending());

        estimate(filter)
    })
}

/// Every variant gives what the filter on the doubled state gives, for any delay.
#[test]
fn matches_the_filter_on_the_doubled_state() {
    for delay in 0..5 {
        let expected = run_doubled(delay);
        for variant in [Variant::Plain, Variant::With, Variant::In, Variant::WithIn] {
            assert_same(&run_delayed(delay, variant), &expected);
        }
    }
}

/// The corrections of the test are large enough that the reset matters, or the comparison with the
/// doubled state would not check it.
#[test]
fn the_corrections_are_not_small() {
    with_filter(|filter, prompt, _| {
        let before = filter.nominal().attitude;
        assert!(correct_prompt(filter, prompt, Variant::Plain).is_applied());

        let turn = before.inverse().compose(&filter.nominal().attitude).log();
        assert!(turn.iter().any(|angle| angle.abs() > 0.1), "{turn:?}");
    });
}

/// Without a captured state, nothing changes and the status says so.
#[test]
fn without_a_snapshot_nothing_changes() {
    with_filter(|filter, _, late| {
        let before = estimate(filter);
        for variant in [Variant::Plain, Variant::With, Variant::In, Variant::WithIn] {
            let status = correct_late(filter, late, variant);
            assert_eq!(status, CorrectionStatus::NoSnapshot);
        }

        assert!(filter.snapshot_nominal().is_none());
        assert_eq!(estimate(filter), before);
    });
}

/// A rejected measurement leaves both states alone, and a late one releases the snapshot.
#[test]
fn gated_measurements_change_nothing() {
    with_filter(|filter, prompt, late| {
        filter.capture();
        assert!(predict(filter, Variant::Plain));
        prompt.set_gate(Some(1e-6));
        late.set_gate(Some(1e-6));
        let (before, snapshot) = (estimate(filter), filter.snapshot_nominal().copied());

        assert!(!correct_prompt(filter, prompt, Variant::Plain).is_applied());
        assert_eq!(filter.snapshot_nominal().copied(), snapshot);

        assert!(!correct_late(filter, late, Variant::Plain).is_applied());
        assert!(!filter.is_pending());
        assert_eq!(estimate(filter), before);
    });
}

/// A refused prediction changes neither the estimate nor what the snapshot leads to.
#[test]
fn a_refused_prediction_leaves_the_snapshot_alone() {
    let run = |with_refused: bool| {
        with_filter(|filter, _, late| {
            filter.capture();
            assert!(predict(filter, Variant::With));
            if with_refused {
                let before = estimate(filter);
                assert!(!filter.try_predict(|_| None));
                assert_eq!(estimate(filter), before);
            }

            assert!(correct_late(filter, late, Variant::Plain).is_applied());
            estimate(filter)
        })
    };

    assert_eq!(run(true), run(false));
}

/// With nothing pending, the filter does what the wrapped one does.
#[test]
fn without_a_snapshot_the_filter_is_unchanged() {
    let run = |is_pending: bool| {
        with_filter(|filter, prompt, _| {
            if is_pending {
                filter.capture();
            }
            assert!(predict(filter, Variant::Plain));
            assert!(correct_prompt(filter, prompt, Variant::Plain).is_applied());
            estimate(filter)
        })
    };

    assert_eq!(run(false), run(true));
}

/// A second capture replaces the first one, also its nominal state.
#[test]
fn capturing_again_replaces_the_snapshot() {
    with_filter(|filter, _, _| {
        filter.capture();
        assert_eq!(filter.snapshot_nominal(), Some(&Pose::initial()));

        assert!(predict(filter, Variant::Plain));
        filter.capture();
        assert_eq!(filter.snapshot_nominal(), Some(filter.nominal()));
    });
}
