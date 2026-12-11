//! # Filtering on manifolds
//!
//! A heading, a 3-D attitude or a pose is not a vector: adding `K·y` to a quaternion or to Euler
//! angles leaves the space the state lives in. [`ManifoldKalman`] keeps such a state, the
//! *nominal state* `X̂`, in whatever representation suits it and estimates only the small error
//! `ξ` around it, which is a vector. It is an error-state (multiplicative) extended Kalman
//! filter that moves the error into `X̂` and resets it after every applied correction:
#![doc = diagram!("manifold-loop.mmd", "inject")]
//!
//! ## Bring your own state
//!
//! Any type works as the nominal state once it implements [`Manifold`], which has a single
//! required method: how to apply an error to the state. A heading takes a few lines:
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::angles::wrap_pi;
//! use minikalman::extended::{FilterStorage, ObservationStorage};
//! use minikalman::manifold::{Manifold, ManifoldKalman};
//! use minikalman::prelude::*;
//!
//! /// A heading in `(−π, π]` radians.
//! struct Heading(f32);
//!
//! impl Manifold<1, f32> for Heading {
//!     fn retract(&mut self, delta: &[f32; 1]) {
//!         self.0 = wrap_pi(self.0 + delta[0]);
//!     }
//! }
//!
//! let mut filter_storage = FilterStorage::<1, f32>::new(0.0);
//! let mut compass_storage = ObservationStorage::<1, 1, f32>::new(0.0);
//!
//! // Start at 3.1 rad, just below +π.
//! let mut filter = ManifoldKalman::new(filter_storage.build(), Heading(3.1));
//! filter.state_transition_jacobian_mut().make_identity();
//! filter.estimate_covariance_mut().make_scalar(0.1);
//! filter.direct_process_noise_mut().make_scalar(0.001);
//!
//! let mut compass = compass_storage.build();
//! compass.observation_jacobian_matrix_mut().make_identity();
//! compass.measurement_noise_covariance_mut().make_scalar(0.01);
//!
//! // Turn by 0.1 rad across ±π, then read the compass.
//! filter.predict(|heading| heading.retract(&[0.1]));
//! compass.measurement_vector_mut().set_row(0, -3.08);
//! let status = filter.correct_with(
//!     &mut compass,
//!     |heading, z| z.set_row(0, heading.0),
//!     |_, y| y[0] = wrap_pi(y[0]),
//! );
//!
//! assert!(status.is_applied());
//! assert!((filter.nominal().0 - -3.08).abs() < 0.01);
//! # }
//! ```
//!
//! ## Defaults
//!
//! The module ships implementations for the common cases. They use nothing that your own type
//! could not use, so replace them when you need another representation or error convention.
//!
//! | Type | State | Error | Covariance reset |
//! |---|---|---|---|
//! | `[T; N]` | vector | vector | none needed |
//! | [`So2`] | planar heading | angle | none needed |
//! | [`So3`] | 3-D attitude, unit quaternion | rotation vector, body frame | first order |
//!
//! Most filters need a combination, such as an attitude and a gyro bias. Put the parts into a
//! struct and hand each its share of the error. Only the curved parts need a covariance reset:
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::manifold::{Manifold, So3, reset_covariance_block};
//! use minikalman::prelude::*;
//!
//! /// An attitude and the bias of the gyro that propagates it, with the error `(δθ, δb)`.
//! struct Imu {
//!     /// Body to world.
//!     attitude: So3<f32>,
//!     /// In rad/s.
//!     bias: [f32; 3],
//! }
//!
//! impl Manifold<6, f32> for Imu {
//!     fn retract(&mut self, &[x, y, z, bx, by, bz]: &[f32; 6]) {
//!         self.attitude.retract(&[x, y, z]);
//!         self.bias.retract(&[bx, by, bz]);
//!     }
//!
//!     fn reset_covariance<P>(&self, &[x, y, z, ..]: &[f32; 6], p: &mut P)
//!     where
//!         P: MatrixMut<6, 6, f32>,
//!     {
//!         reset_covariance_block(p, 0, &So3::reset_jacobian([x, y, z]));
//!     }
//! }
//!
//! let mut imu = Imu { attitude: So3::identity(), bias: [0.0; 3] };
//! imu.retract(&[0.0, 0.0, 0.1, 0.01, 0.0, 0.0]);
//!
//! assert!((imu.attitude.log()[2] - 0.1).abs() < 1e-2);
//! assert_eq!(imu.bias, [0.01, 0.0, 0.0]);
//! # }
//! ```
//!
//! The `attitude-eskf` example runs this state as a complete filter.
//!
//! ## Jacobians
//!
//! `A` and `H` are derivatives with respect to the error `ξ`, not to the entries of `X̂`, and
//! they follow the side on which [`Manifold::retract`] applies it: with `X̂·Exp(ξ)` the error is
//! expressed in the body frame, with `Exp(ξ)·X̂` in the world frame. `P` and `Q` are covariances
//! of `ξ` in the same frame. [`numeric_jacobian`] computes both by central differences if you have
//! no closed form yet, or want to check one. The [`extended`](crate::extended) module documentation has the
//! background, including when the invariant form of the error pays off.

use core::ops::AddAssign;

use crate::matrix::{MatrixDataType, MatrixMut};

mod filter;
mod numeric_jacobian;
mod so2;
mod so3;

pub use filter::ManifoldKalman;
pub use numeric_jacobian::{LocalDifference, numeric_jacobian};
pub use so2::So2;
pub use so3::So3;

/// A state whose errors are vectors of `DOF` entries, although the state itself need not be one.
///
/// Implement it for your own nominal state to run it in a [`ManifoldKalman`]. Only
/// [`retract`](Self::retract) is required. The trait needs no trigonometry and no square root
/// of `T`, so fixed-point implementations work too.
///
/// For a state made of several parts, implement it on a struct that hands each part its slice
/// of `delta`, and forward [`reset_covariance`](Self::reset_covariance) with
/// [`reset_covariance_block`] for the parts that need it.
pub trait Manifold<const DOF: usize, T> {
    /// Moves the state by the error `delta`, `X̂ ← X̂ ⊞ δ`, e.g. `X̂·Exp(δ)` on a Lie group.
    ///
    /// `delta = 0` must leave the state unchanged. Re-normalize here if the representation
    /// needs it, e.g. a unit quaternion.
    fn retract(&mut self, delta: &[T; DOF]);

    /// Moves the covariance `p` of the error along with [`retract`](Self::retract),
    /// `P ← G·P·Gᵀ`.
    ///
    /// The filter calls this after an applied correction, before `retract`: `self` is the state
    /// that `delta` is about to be applied to. `G` is the derivative of the error after the
    /// injection with respect to the error before it, at `delta`; for `X̂·Exp(δ)` that is the
    /// right Jacobian `J_r(δ)`.
    ///
    /// The default keeps `P`, i.e. `G = I`. That is exact on a vector space and for planar
    /// headings. Elsewhere it neglects a term proportional to `delta`, which matters after
    /// large corrections.
    #[inline(always)]
    fn reset_covariance<P>(&self, _delta: &[T; DOF], _p: &mut P)
    where
        P: MatrixMut<DOF, DOF, T>,
    {
    }
}

/// The vector space `ℝⁿ`: the error is added entry by entry.
///
/// A [`ManifoldKalman`] on an array computes what
/// [`ExtendedKalman`](crate::extended::ExtendedKalman) computes.
impl<const N: usize, T> Manifold<N, T> for [T; N]
where
    T: Copy + AddAssign,
{
    #[inline(always)]
    fn retract(&mut self, delta: &[T; N]) {
        for (x, d) in self.iter_mut().zip(delta) {
            *x += *d;
        }
    }
}

/// Replaces the symmetric `P` by `G·P·Gᵀ`, where `G` is the identity except for the `K × K`
/// block `g` at `(offset, offset)`.
///
/// This is the covariance reset of a state with one curved part, such as the attitude in
/// `(position, velocity, attitude, bias)`. It costs about `2·K²·N` multiplications instead of
/// the `2·N³` of the full product, and the result is exactly symmetric if `p` is.
///
/// ## Arguments
/// * `p` - The covariance `P`, symmetric.
/// * `offset` - The index of the first error entry of the block.
/// * `g` - The block as rows.
///
/// ## Panics
/// If the block does not fit, i.e. `offset + K > N`.
///
/// ## Example
/// ```
/// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
/// use minikalman::manifold::reset_covariance_block;
/// use minikalman::prelude::*;
///
/// let mut p = MatrixData::new_array::<2, 2, 4, f32>([4.0, 1.0, 1.0, 2.0]);
/// reset_covariance_block(&mut p, 1, &[[0.5]]);
///
/// assert_eq!(p.as_slice(), &[4.0, 0.5, 0.5, 0.5]);
/// # }
/// ```
pub fn reset_covariance_block<const N: usize, const K: usize, T, P>(
    p: &mut P,
    offset: usize,
    g: &[[T; K]; K],
) where
    T: MatrixDataType,
    P: MatrixMut<N, N, T>,
{
    assert!(offset + K <= N, "the block must fit into P");

    // Rows: P[o..o+K, :] ← g·P[o..o+K, :].
    for c in 0..N {
        let column: [T; K] = core::array::from_fn(|k| p.get_at(offset + k, c));
        for (r, row) in g.iter().enumerate() {
            p.set_at(offset + r, c, dot(row, &column));
        }
    }

    // Columns outside the block: P is symmetric, so they mirror the rows just written.
    for r in (0..offset).chain(offset + K..N) {
        for c in offset..offset + K {
            p.set_at(r, c, p.get_at(c, r));
        }
    }

    reset_diagonal_block(p, offset, g);
}

/// Finishes [`reset_covariance_block`] for the block itself, `B ← B·gᵀ`.
///
/// Computes the lower triangle only and mirrors it, so rounding cannot make `P` asymmetric.
fn reset_diagonal_block<const N: usize, const K: usize, T, P>(
    p: &mut P,
    offset: usize,
    g: &[[T; K]; K],
) where
    T: MatrixDataType,
    P: MatrixMut<N, N, T>,
{
    let block: [[T; K]; K] =
        core::array::from_fn(|r| core::array::from_fn(|c| p.get_at(offset + r, offset + c)));

    for (r, row) in block.iter().enumerate() {
        for (c, g_row) in g.iter().enumerate().take(r + 1) {
            let value = dot(g_row, row);
            p.set_at(offset + r, offset + c, value);
            p.set_at(offset + c, offset + r, value);
        }
    }
}

/// Returns the dot product of two `K`-vectors.
#[inline(always)]
fn dot<const K: usize, T: MatrixDataType>(a: &[T; K], b: &[T; K]) -> T {
    let mut total = a[0] * b[0];
    for k in 1..K {
        total += a[k] * b[k];
    }

    total
}

#[cfg(all(test, any(feature = "std", feature = "libm", feature = "micromath")))]
mod tests {
    use super::*;
    use crate::matrix::{Matrix, MatrixData, RowMajorSequentialData};

    /// The block to insert, deliberately not symmetric.
    const BLOCK: [[f64; 2]; 2] = [[0.9, -0.2], [0.3, 1.1]];

    /// A symmetric positive definite 4×4 covariance.
    const COVARIANCE: [f64; 16] = [
        4.0, 0.5, -0.3, 0.2, //
        0.5, 3.0, 0.4, -0.1, //
        -0.3, 0.4, 2.0, 0.6, //
        0.2, -0.1, 0.6, 1.0,
    ];

    /// Returns the dense 4×4 `G` with [`BLOCK`] at `offset`.
    fn dense_g(offset: usize) -> [f64; 16] {
        let mut g = [0.0; 16];
        (0..4).for_each(|i| g[i * 5] = 1.0);
        for (r, row) in BLOCK.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                g[(offset + r) * 4 + offset + c] = *value;
            }
        }

        g
    }

    /// The block reset equals the dense `G·P·Gᵀ` at every offset and stays exactly symmetric.
    #[test]
    fn block_reset_matches_dense_product() {
        for offset in 0..=2 {
            let g = dense_g(offset);
            let g = MatrixData::new_ref::<4, 4, f64>(&g);
            let p = MatrixData::new_ref::<4, 4, f64>(&COVARIANCE);
            let mut gp = MatrixData::new_array::<4, 4, 16, f64>([0.0; 16]);
            let mut expected = MatrixData::new_array::<4, 4, 16, f64>([0.0; 16]);
            g.mult(&p, &mut gp);
            gp.mult_transb(&g, &mut expected);

            let mut actual = MatrixData::new_array::<4, 4, 16, f64>(COVARIANCE);
            reset_covariance_block(&mut actual, offset, &BLOCK);

            for r in 0..4 {
                for c in 0..4 {
                    assert!((actual.get_at(r, c) - expected.get_at(r, c)).abs() < 1e-12);
                    assert_eq!(actual.get_at(r, c), actual.get_at(c, r));
                }
            }
        }
    }

    /// A block that reaches past the last row is refused before anything is written.
    #[test]
    #[should_panic(expected = "the block must fit into P")]
    fn block_reset_rejects_an_offset_out_of_range() {
        let mut p = MatrixData::new_array::<4, 4, 16, f64>(COVARIANCE);
        reset_covariance_block(&mut p, 3, &BLOCK);
    }
}
