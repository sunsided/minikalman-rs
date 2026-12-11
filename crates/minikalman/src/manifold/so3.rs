//! The default state for 3-D attitudes.

use crate::manifold::{LocalDifference, Manifold, dot, reset_covariance_block};
use crate::matrix::{MatrixMut, Trigonometry};

/// Rotation angle in radians below which series replace the trigonometric functions.
///
/// The first omitted terms are below `1e-17` there for sine and cosine. For the arctangent it is
/// `t⁹/9` with `t ≈ α/2`, below `2e-14` relative to the angle. Gyro increments and corrections
/// are almost always this small, which matters on a microcontroller: `libm` computes the `f32`
/// sine in software `f64`.
const SERIES_ANGLE: f64 = 0.05;

/// A 3-D rotation or attitude on SO(3), stored as a unit quaternion.
///
/// Read as an attitude, it takes vectors from the body into the world frame. As a [`Manifold`]
/// its error `δθ` is a rotation vector in radians, applied on the right, `q ← q·Exp(δθ)`, so it
/// is expressed in the body frame. `P`, `Q` and all Jacobians refer to that error. If you need
/// the error in the world frame, implement [`Manifold`] on your own type.
///
/// After a correction the covariance is reset to first order in `δθ`, see
/// [`reset_jacobian`](Self::reset_jacobian). For very large corrections, a type of your own can
/// use the exact [`right_jacobian`](Self::right_jacobian) instead.
///
/// With the `micromath` backend, [`exp`](Self::exp) and [`log`](Self::log) are exact to rounding
/// below 0.05 rad, which covers gyro increments and most corrections. Beyond that, each is off by
/// up to about 0.05 rad, and by up to 0.2 rad towards half a turn, where `log` may also return the
/// rotation about the opposite axis.
///
/// For an attitude within a larger state, see the
/// [module documentation](crate::manifold#defaults).
///
/// ## Example
/// ```
/// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
/// use minikalman::manifold::{Manifold, So3};
///
/// // Yaw by a quarter turn: the body's x axis then points along the world's y axis.
/// let mut attitude = So3::<f32>::identity();
/// attitude.retract(&[0.0, 0.0, core::f32::consts::FRAC_PI_2]);
///
/// let [x, y, z] = attitude.rotate([1.0, 0.0, 0.0]);
/// assert!(x.abs() < 0.05 && (y - 1.0).abs() < 0.05 && z.abs() < 0.05);
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct So3<T> {
    /// The scalar part `w` of the unit quaternion (Hamilton convention).
    w: T,
    /// The vector part `(x, y, z)`.
    v: [T; 3],
}

impl<T> So3<T>
where
    T: Trigonometry,
{
    /// Returns the rotation by zero.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            w: T::one(),
            v: [T::zero(); 3],
        }
    }

    /// Creates a rotation from the quaternion `[w, x, y, z]` (Hamilton convention, scalar
    /// first), which is scaled to unit length.
    ///
    /// Returns `None` if the square of its length is zero or not finite.
    #[must_use]
    pub fn from_quaternion(quaternion: [T; 4]) -> Option<Self> {
        let scale = dot(&quaternion, &quaternion).square_root().recip();
        let [w, x, y, z] = quaternion.map(|entry| entry * scale);
        let squared = dot(&[w, x, y, z], &[w, x, y, z]);

        // False for NaN and for lengths whose square over- or underflows. The range is wide
        // because an approximate square root is off by a few percent.
        let usable = squared > constant(0.5) && squared < constant(1.5);
        usable.then(|| {
            Self { w, v: [x, y, z] }
                .renormalized()
                .renormalized()
                .renormalized()
        })
    }

    /// Returns the unit quaternion `[w, x, y, z]`, scalar first.
    ///
    /// `q` and `−q` are the same rotation; which of the two is returned is unspecified.
    #[must_use]
    pub fn quaternion(&self) -> [T; 4] {
        let [x, y, z] = self.v;

        [self.w, x, y, z]
    }

    /// Returns `Exp(θ)`, the rotation by `|θ|` radians about the axis `θ/|θ|`.
    #[must_use]
    pub fn exp(theta: [T; 3]) -> Self {
        let squared = dot(&theta, &theta);
        if squared < constant(SERIES_ANGLE * SERIES_ANGLE) {
            return Self {
                w: series(squared, [1.0, -1.0 / 8.0, 1.0 / 384.0, -1.0 / 46_080.0]),
                v: scaled(theta, half_sine_series(squared)),
            };
        }

        let angle = squared.square_root();
        let (sin, cos) = (angle * constant(0.5)).sine_cosine();

        // The second step is for `micromath`, whose quaternion is off by up to 6 % before.
        Self {
            w: cos,
            v: scaled(theta, sin / angle),
        }
        .renormalized()
        .renormalized()
    }

    /// Returns `Log(R)`, the rotation vector with a length in `[0, π]` radians.
    ///
    /// This is the shortest rotation: both quaternions of a rotation give the same vector,
    /// except at exactly half a turn, where the two directions of the axis are equally short.
    #[must_use]
    pub fn log(&self) -> [T; 3] {
        let (w, v) = if self.w < T::zero() {
            (-self.w, self.v.map(|x| -x))
        } else {
            (self.w, self.v)
        };
        let squared = dot(&v, &v);
        let two = constant::<T>(2.0);

        // 2·atan(t)/|v| with t = |v|/w ≈ α/2; the first omitted term, t⁹/9, is below 2e-14·t.
        if squared < constant(SERIES_ANGLE * SERIES_ANGLE / 4.0) {
            let arctangent = series(squared / (w * w), [1.0, -1.0 / 3.0, 1.0 / 5.0, -1.0 / 7.0]);
            return scaled(v, two / w * arctangent);
        }

        let length = squared.square_root();
        scaled(v, two * length.arctangent2(w) / length)
    }

    /// Returns this rotation followed by `other` in the rotated frame, the product `self·other`.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        let (a, b) = (self.v, other.v);
        let c = cross(a, b);

        Self {
            w: self.w * other.w - dot(&a, &b),
            v: core::array::from_fn(|i| self.w * b[i] + other.w * a[i] + c[i]),
        }
        .renormalized()
    }

    /// Returns the rotation that undoes this one.
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self {
            w: self.w,
            v: self.v.map(|x| -x),
        }
    }

    /// Rotates a vector from the body into the world frame, `R·v`.
    ///
    /// For several vectors, compute [`matrix`](Self::matrix) once instead.
    #[must_use]
    pub fn rotate(&self, v: [T; 3]) -> [T; 3] {
        // v + w·t + q×t with t = 2·q×v.
        let t = cross(self.v, v).map(|x| x + x);
        let c = cross(self.v, t);

        core::array::from_fn(|i| v[i] + self.w * t[i] + c[i])
    }

    /// Rotates a vector from the world into the body frame, `Rᵀ·v`.
    #[must_use]
    pub fn inverse_rotate(&self, v: [T; 3]) -> [T; 3] {
        self.inverse().rotate(v)
    }

    /// Returns the rotation matrix `R` (body to world) as rows.
    #[must_use]
    pub fn matrix(&self) -> [[T; 3]; 3] {
        let (one, two) = (T::one(), constant::<T>(2.0));
        let Self { w, v: [x, y, z] } = *self;

        [
            [
                one - two * (y * y + z * z),
                two * (x * y - w * z),
                two * (x * z + w * y),
            ],
            [
                two * (x * y + w * z),
                one - two * (x * x + z * z),
                two * (y * z - w * x),
            ],
            [
                two * (x * z - w * y),
                two * (y * z + w * x),
                one - two * (x * x + y * y),
            ],
        ]
    }

    /// Returns the skew-symmetric matrix `[v]×` as rows, so that `[v]×·u = v × u`.
    ///
    /// Attitude Jacobians are built from it: a world vector `g` seen from the body, `Rᵀ·g`, has
    /// the derivative `[Rᵀ·g]×` with respect to the error `δθ`.
    #[must_use]
    pub fn skew([x, y, z]: [T; 3]) -> [[T; 3]; 3] {
        let zero = T::zero();

        [[zero, -z, y], [z, zero, -x], [-y, x, zero]]
    }

    /// Returns the first-order reset Jacobian `I − ½[δθ]×` as rows.
    ///
    /// Pass it to [`reset_covariance_block`] for an attitude within a larger state. It differs
    /// from [`right_jacobian`](Self::right_jacobian) by about `|δθ|²/6`.
    #[must_use]
    pub fn reset_jacobian(delta: [T; 3]) -> [[T; 3]; 3] {
        let half = constant(0.5);
        let mut g = Self::skew(delta).map(|row| row.map(|x| -(x * half)));
        (0..3).for_each(|i| g[i][i] = T::one());

        g
    }

    /// Returns the exact right Jacobian
    /// `J_r(θ) = I − (1 − cos|θ|)/|θ|²·[θ]× + (|θ| − sin|θ|)/|θ|³·[θ]×²` as rows.
    ///
    /// It relates a change of the rotation vector to the body-frame error:
    /// `Exp(θ + ε) ≈ Exp(θ)·Exp(J_r(θ)·ε)`.
    #[must_use]
    pub fn right_jacobian(theta: [T; 3]) -> [[T; 3]; 3] {
        let squared = dot(&theta, &theta);
        let (linear, quadratic) = right_jacobian_coefficients(squared);
        let skew = Self::skew(theta);

        // [θ]×² = θ·θᵀ − |θ|²·I
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                let square = quadratic * theta[r] * theta[c] - linear * skew[r][c];
                if r == c {
                    T::one() - quadratic * squared + square
                } else {
                    square
                }
            })
        })
    }

    /// Returns the quaternion with its length error squared away, for one that is close to unit.
    ///
    /// One Newton step of `1/√x` at one. It needs neither a square root nor a division, and is
    /// exact to rounding for the product of two unit quaternions.
    fn renormalized(self) -> Self {
        let squared = self.w * self.w + dot(&self.v, &self.v);
        let scale = constant::<T>(1.5) - constant::<T>(0.5) * squared;

        Self {
            w: self.w * scale,
            v: scaled(self.v, scale),
        }
    }
}

impl<T> Manifold<3, T> for So3<T>
where
    T: Trigonometry,
{
    fn retract(&mut self, delta: &[T; 3]) {
        *self = self.compose(&Self::exp(*delta));
    }

    fn reset_covariance<P>(&self, delta: &[T; 3], p: &mut P)
    where
        P: MatrixMut<3, 3, T>,
    {
        reset_covariance_block(p, 0, &Self::reset_jacobian(*delta));
    }
}

impl<T> LocalDifference<3, T> for So3<T>
where
    T: Trigonometry,
{
    fn difference(&self, origin: &Self) -> [T; 3] {
        origin.inverse().compose(self).log()
    }
}

/// Returns `(1 − cos α)/α²` and `(α − sin α)/α³` for `α²`.
fn right_jacobian_coefficients<T: Trigonometry>(squared: T) -> (T, T) {
    if squared < constant(SERIES_ANGLE * SERIES_ANGLE) {
        let half = half_sine_series(squared);
        let quadratic = [1.0 / 6.0, -1.0 / 120.0, 1.0 / 5_040.0, -1.0 / 362_880.0];
        return ((half + half) * half, series(squared, quadratic));
    }

    let angle = squared.square_root();
    let (sin, _) = angle.sine_cosine();
    // 1 − cos α = 2·sin²(α/2) does not cancel for small angles.
    let (half_sin, _) = (angle * constant(0.5)).sine_cosine();

    (
        (half_sin + half_sin) * half_sin / squared,
        (angle - sin) / (angle * squared),
    )
}

/// Returns `sin(α/2)/α` for a small `α²`.
fn half_sine_series<T: Trigonometry>(squared: T) -> T {
    series(squared, [0.5, -1.0 / 48.0, 1.0 / 3_840.0, -1.0 / 645_120.0])
}

/// Evaluates the polynomial with the given coefficients, constant term first.
///
/// Converting the array with `map` instead costs 5 % of an attitude step on a Cortex-M4F at
/// `opt-level = "s"`.
#[inline]
fn series<T: Trigonometry>(x: T, [c0, c1, c2, c3]: [f64; 4]) -> T {
    constant::<T>(c0) + x * (constant::<T>(c1) + x * (constant::<T>(c2) + x * constant::<T>(c3)))
}

/// Converts a constant into `T`; compiles to the plain constant for floats.
#[inline(always)]
fn constant<T: Trigonometry>(value: f64) -> T {
    T::from_f64(value).expect("a type with trigonometry holds small constants")
}

/// Returns `v·s`.
#[inline]
fn scaled<T: Trigonometry>(v: [T; 3], s: T) -> [T; 3] {
    v.map(|x| x * s)
}

/// Returns `a × b`.
#[inline]
fn cross<T: Trigonometry>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(all(test, any(feature = "std", feature = "libm", feature = "micromath")))]
mod tests;
