//! The default state for planar headings.

use core::ops::Rem;

use crate::angles::wrap_pi;
use crate::manifold::{LocalDifference, Manifold};
use crate::matrix::{MatrixDataType, Trigonometry};

/// A planar rotation or heading on SO(2), stored as an angle in `(−π, π]` radians.
///
/// As a [`Manifold`] its error is the difference of the angles. The covariance needs no reset.
/// Only [`rotate`](Self::rotate) and [`inverse_rotate`](Self::inverse_rotate) need
/// trigonometry, so a heading filter works in fixed point too.
///
/// ## Example
/// ```
/// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
/// use minikalman::manifold::{Manifold, So2};
///
/// let mut heading = So2::new(3.1_f32);
/// heading.retract(&[0.1]);
/// assert!((heading.angle() - -3.083).abs() < 1e-3);
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct So2<T> {
    /// The angle in `(−π, π]` radians.
    angle: T,
}

impl<T> So2<T>
where
    T: MatrixDataType + Rem<Output = T>,
{
    /// Creates the rotation by `angle` radians, wrapped into `(−π, π]`.
    #[must_use]
    pub fn new(angle: T) -> Self {
        Self {
            angle: wrap_pi(angle),
        }
    }

    /// Returns the rotation by zero.
    #[must_use]
    pub fn identity() -> Self {
        Self { angle: T::zero() }
    }

    /// Returns the angle in `(−π, π]` radians.
    #[must_use]
    pub fn angle(&self) -> T {
        self.angle
    }

    /// Returns this rotation followed by `other`.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        Self::new(self.angle + other.angle)
    }

    /// Returns the rotation that undoes this one.
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self::new(-self.angle)
    }
}

impl<T> So2<T>
where
    T: Trigonometry,
{
    /// Rotates a vector from the body into the world frame.
    #[must_use]
    pub fn rotate(&self, [x, y]: [T; 2]) -> [T; 2] {
        let (sin, cos) = self.angle.sine_cosine();

        [cos * x - sin * y, sin * x + cos * y]
    }

    /// Rotates a vector from the world into the body frame.
    #[must_use]
    pub fn inverse_rotate(&self, [x, y]: [T; 2]) -> [T; 2] {
        let (sin, cos) = self.angle.sine_cosine();

        [cos * x + sin * y, cos * y - sin * x]
    }
}

impl<T> Manifold<1, T> for So2<T>
where
    T: MatrixDataType + Rem<Output = T>,
{
    fn retract(&mut self, delta: &[T; 1]) {
        *self = Self::new(self.angle + delta[0]);
    }
}

impl<T> LocalDifference<1, T> for So2<T>
where
    T: MatrixDataType + Rem<Output = T>,
{
    fn difference(&self, origin: &Self) -> [T; 1] {
        [wrap_pi(self.angle - origin.angle)]
    }
}

#[cfg(all(test, any(feature = "std", feature = "libm", feature = "micromath")))]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    /// Largest accepted error; `micromath` approximates sine and cosine.
    const TOLERANCE: f64 = if cfg!(any(feature = "std", feature = "libm")) {
        1e-12
    } else {
        5e-3
    };

    /// Errors add up across ±π and the inverse undoes a rotation.
    #[test]
    fn angles_wrap() {
        let mut heading = So2::new(PI - 0.1);
        heading.retract(&[0.3]);
        assert!((heading.angle() - (0.2 - PI)).abs() < 1e-12);

        let back = heading.compose(&heading.inverse());
        assert!(back.angle().abs() < 1e-12);
        assert_eq!(So2::<f64>::identity().angle(), 0.0);
    }

    /// A quarter turn takes x to y, and the inverse rotation takes it back.
    #[test]
    fn rotates_between_frames() {
        let quarter = So2::new(0.5 * PI);
        let world = quarter.rotate([1.0, 0.0]);
        assert!(world[0].abs() < TOLERANCE && (world[1] - 1.0).abs() < TOLERANCE);

        let body = quarter.inverse_rotate(world);
        assert!((body[0] - 1.0).abs() < 2.0 * TOLERANCE && body[1].abs() < 2.0 * TOLERANCE);
    }
}

#[cfg(all(test, feature = "fixed"))]
mod fixed_tests {
    use super::*;
    use fixed::types::I16F16;

    /// A heading in Q16.16 wraps across ±π without any trigonometry.
    #[test]
    fn fixed_point_heading_wraps() {
        let mut heading = So2::new(I16F16::from_num(3.1));
        heading.retract(&[I16F16::from_num(0.1)]);

        let expected = I16F16::from_num(3.2 - core::f64::consts::TAU);
        assert!((heading.angle() - expected).abs() < I16F16::from_num(1e-3));
    }
}
