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
//! use minikalman::manifold::{Manifold, ResetTarget, So3, reset_covariance_block};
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
//!         P: ResetTarget<6, f32>,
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
//!
//! ## Without Jacobians
//!
//! [`ManifoldKalman::unscented`] wraps an [`UnscentedKalman`](crate::unscented::UnscentedKalman)
//! instead. It sends sigma points of the error through your models, so it needs no `A` and `H`, and
//! it handles larger errors. The state must implement [`LocalDifference`] and `Clone` as well:
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::manifold::{ManifoldKalman, So3};
//! use minikalman::prelude::*;
//! use minikalman::unscented::{FilterStorage, ObservationStorage};
//!
//! let mut filter_storage = FilterStorage::<3, 7, f32>::new(0.0);
//! let mut gravity_storage = ObservationStorage::<3, 3, 7, f32>::new(0.0);
//!
//! let mut filter =
//!     ManifoldKalman::unscented(filter_storage.build(1.0, 2.0, 1.0), So3::identity());
//! filter.estimate_covariance_mut().make_scalar(0.5);
//! filter.direct_process_noise_mut().make_scalar(1e-4);
//!
//! let mut gravity = gravity_storage.build();
//! gravity.measurement_noise_covariance_mut().make_scalar(0.01);
//!
//! // The gyro reads a slow turn, the accelerometer says that the body is tilted by 0.5 rad.
//! let turn = So3::exp([0.0, 0.0, 0.01]);
//! let up = So3::exp([0.5, 0.0, 0.0]).inverse_rotate([0.0, 0.0, 1.0]);
//! for _ in 0..20 {
//!     filter.predict(|attitude| *attitude = attitude.compose(&turn));
//!     gravity.measurement_vector_mut().apply(|z| z.as_mut_slice().copy_from_slice(&up));
//!     let status = filter.correct(&mut gravity, |attitude, z| {
//!         *z = attitude.inverse_rotate([0.0, 0.0, 1.0]);
//!     });
//!     assert!(status.is_applied());
//! }
//!
//! let predicted = filter.nominal().inverse_rotate([0.0, 0.0, 1.0]);
//! assert!((predicted[1] - up[1]).abs() < 0.05);
//! # }
//! ```
//!
//! ## Choosing the error coordinates
//!
//! [`Manifold::retract`] and [`LocalDifference::difference`] decide in which coordinates the error is
//! Gaussian. They need not be those of the state. A position measured by its distance can have its
//! error in polar coordinates, although the state and its motion stay Cartesian: the distance is then
//! close to linear in the error, and the prior bends along the circle that the measurement describes.
//!
//! If the motion model is good and the measurements are noisy or few, choose the coordinates for the
//! measurement (Scheiber, Ge, Delama, Weiss, Mahony,
//! [arXiv:2612.26910](https://arxiv.org/abs/2612.26910)). The `range-only` example compares both
//! choices with both filters: there, the coordinates matter more than the kind of filter.

use core::ops::AddAssign;

use crate::matrix::MatrixDataType;

mod filter;
mod numeric_jacobian;
mod reset;
mod so2;
mod so3;
mod unscented;

pub use filter::ManifoldKalman;
pub use numeric_jacobian::{LocalDifference, numeric_jacobian};
pub(crate) use reset::{ResetColumns, ResetRows};
pub use reset::{ResetTarget, reset_covariance_block};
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
    /// Apply the part of `G` that is not the identity with [`reset_covariance_block`]. `G` must
    /// depend on `self` and `delta` only. `p` is usually `P`, but a filter with
    /// [delayed measurements](crate::delayed) also passes the cross-covariance of two errors, of
    /// which `G` changes one side only.
    ///
    /// The default keeps `P`, i.e. `G = I`. That is exact on a vector space and for planar
    /// headings. Elsewhere it neglects a term proportional to `delta`, which matters after
    /// large corrections.
    #[inline(always)]
    fn reset_covariance<P>(&self, _delta: &[T; DOF], _p: &mut P)
    where
        P: ResetTarget<DOF, T>,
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

/// Returns the dot product of two `K`-vectors.
#[inline(always)]
fn dot<const K: usize, T: MatrixDataType>(a: &[T; K], b: &[T; K]) -> T {
    let mut total = a[0] * b[0];
    for k in 1..K {
        total += a[k] * b[k];
    }

    total
}
