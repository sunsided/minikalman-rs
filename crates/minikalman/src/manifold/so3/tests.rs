//! Properties of the rotation group that [`So3`] must keep, on every float backend.

use core::f64::consts::PI;

use proptest::prelude::*;

use super::*;
use crate::matrix::{MatrixData, MatrixDataType, RowMajorSequentialData, SquareMatrixMut};

/// Whether sine, cosine and arctangent are exact to rounding.
const EXACT: bool = cfg!(any(feature = "std", feature = "libm"));

/// Largest accepted error of one operation; `micromath` approximates the functions.
const TOLERANCE: f64 = if EXACT { 1e-9 } else { 2e-2 };

/// Largest accepted error of a logarithm relative to its angle; `micromath`'s sine and square
/// root both scale the angle.
const RELATIVE: f64 = if EXACT { 1e-9 } else { 1e-1 };

/// Largest accepted deviation of the length from one.
const UNIT: f64 = if EXACT { 1e-12 } else { 1e-4 };

/// Returns the length of the quaternion.
fn length(q: &So3<f64>) -> f64 {
    let q = q.quaternion();
    dot(&q, &q).square_root()
}

/// Asserts that two arrays agree to `tolerance`.
fn assert_close<const N: usize>(actual: [f64; N], expected: [f64; N], tolerance: f64) {
    for (a, e) in actual.iter().zip(&expected) {
        assert!(
            (a - e).abs() <= tolerance,
            "{actual:?} is not {expected:?} within {tolerance}"
        );
    }
}

/// Largest angle in radians with an unambiguous logarithm. Close to half a turn, the errors of
/// `micromath` can turn it into the rotation about the opposite axis.
const LIMIT: f64 = if EXACT { PI - 0.05 } else { 2.4 };

/// Returns the accepted error of a logarithm that should be `theta`.
fn log_tolerance(theta: [f64; 3]) -> f64 {
    TOLERANCE + RELATIVE * dot(&theta, &theta).square_root()
}

/// Generates rotation vectors with an angle of at most `limit` radians.
fn rotation_vector(limit: f64) -> impl Strategy<Value = [f64; 3]> {
    let axis = [-1.0..1.0_f64, -1.0..1.0, -1.0..1.0];
    (axis, 0.0..limit)
        .prop_filter("the axis needs a direction", |(a, _)| dot(a, a) > 1e-2)
        .prop_map(|(a, angle)| scaled(a, angle / dot(&a, &a).square_root()))
        .prop_filter("an approximate root may exceed the limit", move |v| {
            dot(v, v) < limit * limit
        })
}

proptest! {
    /// `Log` inverts `Exp` below half a turn.
    #[test]
    fn log_inverts_exp(theta in rotation_vector(LIMIT)) {
        let q = So3::exp(theta);

        let error = (length(&q) - 1.0).abs();
        prop_assert!(error < UNIT, "the length is off by {error}");
        assert_close(q.log(), theta, log_tolerance(theta));
    }

    /// Both quaternions of a rotation have the same logarithm and rotate alike.
    #[test]
    fn both_quaternion_signs_agree(theta in rotation_vector(LIMIT)) {
        let q = So3::exp(theta);
        let negated = So3::from_quaternion(q.quaternion().map(|x| -x)).expect("not zero");

        assert_close(negated.log(), q.log(), TOLERANCE);
        assert_close(negated.rotate([1.0, 2.0, 3.0]), q.rotate([1.0, 2.0, 3.0]), 5.0 * TOLERANCE);
    }

    /// The difference after a retraction is the error that was applied, in the body frame.
    #[test]
    fn retract_applies_the_error_on_the_right(
        theta in rotation_vector(PI),
        delta in rotation_vector(1.0),
    ) {
        let before = So3::exp(theta);
        let mut after = before;
        after.retract(&delta);

        assert_close(before.inverse().compose(&after).log(), delta, log_tolerance(delta));
    }

    /// The quaternion and the matrix rotate alike, and the inverse undoes it.
    #[test]
    fn rotate_matches_the_matrix(theta in rotation_vector(PI), v in [-9.0..9.0_f64, -9.0..9.0, -9.0..9.0]) {
        let q = So3::exp(theta);
        let world = q.rotate(v);

        assert_close(q.matrix().map(|row| dot(&row, &v)), world, 10.0 * TOLERANCE);
        assert_close(q.inverse_rotate(world), v, 20.0 * TOLERANCE);
    }
}

/// Tiny angles keep their relative accuracy, and angles next to π stay accurate.
#[test]
fn extreme_angles_survive_the_round_trip() {
    for angle in [0.0, 1e-160, 1e-9, 1e-5, 2e-4, 0.049_999, 0.050_001] {
        let log = So3::exp([0.0, angle, 0.0]).log();
        let tolerance = if EXACT {
            1e-12 * angle
        } else {
            RELATIVE * angle
        };
        assert_close(log, [0.0, angle, 0.0], tolerance);
    }

    if EXACT {
        let angle = PI - 1e-7;
        assert_close(So3::exp([angle, 0.0, 0.0]).log(), [angle, 0.0, 0.0], 1e-12);
    }
}

/// Half a turn has two logarithms; either is accepted, but it must have the length π.
#[test]
fn half_a_turn_has_length_pi() {
    let [x, y, z] = So3::exp([0.0, 0.0, PI]).log();
    assert_close(
        [x, y, z.abs()],
        [0.0, 0.0, PI],
        log_tolerance([0.0, 0.0, PI]),
    );
}

/// A hundred thousand `f32` steps do not change the length of the quaternion.
#[test]
fn the_quaternion_stays_unit() {
    let mut q = So3::<f32>::identity();
    for _ in 0..100_000 {
        q.retract(&[0.003, -0.002, 0.001]);
    }

    let q = q.quaternion();
    assert!((dot(&q, &q) - 1.0).abs() < 1e-6);
}

/// `f32` agrees with `f64` beyond the range of the series, where it uses its own functions.
#[test]
fn single_precision_matches_double() {
    let theta = [0.8, -0.5, 1.1];
    let single = So3::exp(theta.map(|x| x as f32));
    let tolerance = if EXACT { 1e-6 } else { TOLERANCE };

    assert_close(
        single.quaternion().map(f64::from),
        So3::exp(theta).quaternion(),
        tolerance,
    );
    assert_close(
        single.log().map(f64::from),
        So3::exp(theta).log(),
        tolerance,
    );
}

/// Any usable quaternion is scaled to unit length; the others are refused.
#[test]
fn from_quaternion_normalizes_or_refuses() {
    let q = So3::from_quaternion([0.0, 0.0, 3.0, -4.0]).expect("a usable quaternion");
    assert_close(
        q.quaternion(),
        [0.0, 0.0, 0.6, -0.8],
        1e-4_f64.min(TOLERANCE),
    );

    assert_eq!(So3::from_quaternion([0.0_f64; 4]), None);
    assert_eq!(So3::from_quaternion([f64::NAN, 0.0, 0.0, 1.0]), None);
    assert_eq!(So3::from_quaternion([f64::INFINITY, 0.0, 0.0, 1.0]), None);
}

/// Returns `∂Log(Exp(θ)⁻¹·Exp(θ + ε))/∂ε` at zero by central differences.
fn numeric_right_jacobian(theta: [f64; 3]) -> [[f64; 3]; 3] {
    const STEP: f64 = 1e-5;
    let base = So3::exp(theta).inverse();
    let shifted = |column: usize, step: f64| {
        let mut theta = theta;
        theta[column] += step;
        base.compose(&So3::exp(theta)).log()
    };

    core::array::from_fn(|r| {
        core::array::from_fn(|c| (shifted(c, STEP)[r] - shifted(c, -STEP)[r]) / (2.0 * STEP))
    })
}

/// The right Jacobian matches differences on both sides of the series limit, and the reset
/// Jacobian matches it to first order.
#[test]
fn jacobians_match_finite_differences() {
    if !EXACT {
        return;
    }

    for scale in [0.0, 0.01, 0.049, 0.051, 0.3, 1.5, 2.8] {
        let theta = [0.6 * scale, -0.48 * scale, 0.64 * scale];
        let numeric = numeric_right_jacobian(theta);
        let exact = So3::right_jacobian(theta);
        let first_order = So3::reset_jacobian(theta);

        for r in 0..3 {
            assert_close(exact[r], numeric[r], 1e-8);
            assert_close(first_order[r], exact[r], scale * scale / 6.0 + 1e-15);
        }
    }
}

/// The manifold resets `P` with the first-order Jacobian: `P = I` becomes `G·Gᵀ`.
#[test]
fn reset_uses_the_first_order_jacobian() {
    let delta = [0.1, -0.2, 0.3];
    let mut p = MatrixData::new_array::<3, 3, 9, f64>([0.0; 9]);
    p.make_identity();
    So3::identity().reset_covariance(&delta, &mut p);

    let g = So3::reset_jacobian(delta);
    for r in 0..3 {
        for c in 0..3 {
            assert!((p.get_at(r, c) - dot(&g[r], &g[c])).abs() < 1e-12);
        }
    }
}
