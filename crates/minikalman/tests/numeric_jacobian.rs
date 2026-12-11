//! Numeric Jacobians against the closed forms of the models in the examples.

#![forbid(unsafe_code)]
#![cfg(any(feature = "std", feature = "libm", feature = "fixed"))]

use minikalman::manifold::numeric_jacobian;
use minikalman::prelude::*;

/// Asserts that two matrices, given as rows, agree to `tolerance`.
#[cfg(any(feature = "std", feature = "libm"))]
fn assert_close<const R: usize, const C: usize>(
    actual: [[f64; C]; R],
    expected: [[f64; C]; R],
    tolerance: f64,
) {
    let (a, e) = (actual.as_flattened(), expected.as_flattened());
    assert!(
        a.iter().zip(e).all(|(a, e)| (a - e).abs() <= tolerance),
        "{actual:?} is not {expected:?} within {tolerance}"
    );
}

/// On a linear model the differences are exact, in fixed point too.
#[cfg(feature = "fixed")]
#[test]
fn linear_model_is_exact_in_fixed_point() {
    let n = I16F16::from_num::<f32>;
    let mut a = MatrixData::new_array::<2, 2, 4, I16F16>([I16F16::ZERO; 4]);
    let step = |x: &[I16F16; 2]| [x[0] + n(0.5) * x[1], x[1]];
    numeric_jacobian(&[n(3.0), n(-2.0)], &[n(0.25); 2], step, &mut a);

    assert_eq!(a.as_slice(), &[n(1.0), n(0.5), n(0.0), n(1.0)]);
}

/// Models with trigonometry, against their closed forms.
#[cfg(any(feature = "std", feature = "libm"))]
mod nonlinear {
    use core::f64::consts::PI;

    use minikalman::manifold::{LocalDifference, Manifold, So2, So3};

    use super::*;

    /// Differentiates `model` in `f64` and returns the Jacobian as rows.
    fn jacobian<N, Y, const DOF: usize, const OUTPUTS: usize>(
        nominal: &N,
        model: impl FnMut(&N) -> Y,
    ) -> [[f64; DOF]; OUTPUTS]
    where
        N: Manifold<DOF, f64> + Clone,
        Y: LocalDifference<OUTPUTS, f64>,
    {
        let mut buffer = [[0.0; DOF]; OUTPUTS];
        let mut matrix = MatrixData::new_mut::<OUTPUTS, DOF, f64>(buffer.as_flattened_mut());
        numeric_jacobian(nominal, &[1e-5; DOF], model, &mut matrix);

        buffer
    }

    /// Range and bearing of a target `(x, y)`, as in the radar example.
    #[derive(Clone, Copy)]
    struct RangeBearing {
        /// Distance.
        range: f64,
        /// Direction.
        bearing: So2<f64>,
    }

    impl RangeBearing {
        /// Observes the target from the origin.
        fn of(&[x, y]: &[f64; 2]) -> Self {
            Self {
                range: x.hypot(y),
                bearing: So2::new(y.atan2(x)),
            }
        }
    }

    impl LocalDifference<2, f64> for RangeBearing {
        fn difference(&self, origin: &Self) -> [f64; 2] {
            let [bearing] = self.bearing.difference(&origin.bearing);
            [self.range - origin.range, bearing]
        }
    }

    /// The radar Jacobian matches, also on the negative x axis, where the bearing jumps by 2π.
    #[test]
    fn radar_matches_the_closed_form() {
        for target in [[3.0, 4.0], [-5.0, 0.0]] {
            let [x, y]: [f64; 2] = target;
            let range = x.hypot(y);
            let expected = [
                [x / range, y / range],
                [-y / (range * range), x / (range * range)],
            ];

            assert_close(jacobian(&target, RangeBearing::of), expected, 1e-8);
        }
    }

    /// A planar pose whose position error is in the body frame and not coupled to the heading
    /// error, so that swapping the arguments of the difference does not just flip its sign.
    #[derive(Clone, Copy)]
    struct Pose {
        /// Position in the world frame.
        position: [f64; 2],
        /// Heading.
        heading: So2<f64>,
    }

    impl Pose {
        /// Drives `distance` forward, then turns by `turn`.
        fn drive(&self, distance: f64, turn: f64) -> Self {
            let [dx, dy] = self.heading.rotate([distance, 0.0]);
            Self {
                position: [self.position[0] + dx, self.position[1] + dy],
                heading: So2::new(self.heading.angle() + turn),
            }
        }
    }

    impl Manifold<3, f64> for Pose {
        fn retract(&mut self, &[x, y, turn]: &[f64; 3]) {
            self.position.retract(&self.heading.rotate([x, y]));
            self.heading.retract(&[turn]);
        }
    }

    impl LocalDifference<3, f64> for Pose {
        fn difference(&self, origin: &Self) -> [f64; 3] {
            let moved = self.position.difference(&origin.position);
            let [x, y] = origin.heading.inverse_rotate(moved);
            let [turn] = self.heading.difference(&origin.heading);
            [x, y, turn]
        }
    }

    /// The differences are taken around the nominal output, not from one sample to the other,
    /// which would be off by the size of the step for this pose.
    #[test]
    fn pose_matches_the_closed_form() {
        let pose = Pose {
            position: [1.0, 2.0],
            heading: So2::new(0.7),
        };
        let (distance, turn) = (2.0, 0.4_f64);
        let (sin, cos) = turn.sin_cos();

        let expected = [
            [cos, sin, distance * sin],
            [-sin, cos, distance * cos],
            [0.0, 0.0, 1.0],
        ];
        assert_close(jacobian(&pose, |p| p.drive(distance, turn)), expected, 1e-8);
    }

    /// The attitude Jacobians match: `Exp(u)ᵀ` for a gyro step, `[Rᵀ·g]×` for a measured vector.
    #[test]
    fn attitude_matches_the_closed_form() {
        let attitude = So3::exp([0.4, -0.3, 2.0]);

        let step = [0.3, -0.2, 0.5];
        let transition = jacobian(&attitude, |q| q.compose(&So3::exp(step)));
        assert_close(transition, So3::exp(step).inverse().matrix(), 1e-9);

        let gravity = [0.0, 0.0, 9.81];
        let tilt = jacobian(&attitude, |q| q.inverse_rotate(gravity));
        assert_close(tilt, So3::skew(attitude.inverse_rotate(gravity)), 1e-8);
    }

    /// With the recommended step, `f32` keeps about four digits.
    #[test]
    fn single_precision_keeps_four_digits() {
        let attitude = So3::exp([0.4_f32, -0.3, 2.0]);
        let mut tilt = MatrixData::new_array::<3, 3, 9, f32>([0.0; 9]);
        let model = |q: &So3<f32>| q.inverse_rotate([0.0, 0.0, 1.0]);
        numeric_jacobian(&attitude, &[5e-3; 3], model, &mut tilt);

        let expected = So3::skew(model(&attitude));
        for (r, row) in expected.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                assert!((tilt.get_at(r, c) - value).abs() < 1e-4);
            }
        }
    }

    /// `origin ⊞ (x ⊟ origin) = x` for every included type.
    #[test]
    fn difference_undoes_retract() {
        let mut heading = So2::new(PI - 0.1);
        let target = So2::new(0.2 - PI);
        assert!((target.difference(&heading)[0] - 0.3).abs() < 1e-12);
        heading.retract(&target.difference(&heading));
        assert!((heading.angle() - target.angle()).abs() < 1e-12);

        let mut attitude = So3::exp([0.4, -0.3, 2.0]);
        let target = So3::exp([-1.0, 0.2, 0.7]);
        attitude.retract(&target.difference(&attitude));
        assert_close([target.difference(&attitude)], [[0.0; 3]], 1e-12);

        let mut vector = [1.0, 2.0];
        vector.retract(&[4.0, 6.0].difference(&vector));
        assert_close([vector], [[4.0, 6.0]], 0.0);
    }
}
