//! # Delayed measurements
//!
//! Some sensors report late: a GNSS fix or a camera pose is valid for a moment 50 to 200 ms ago.
//! Correcting the current state with it as if it were new is wrong by the motion since then.
//! [`DelayedKalman`] wraps a [`RegularKalman`](crate::regular::RegularKalman), an
//! [`ExtendedKalman`](crate::extended::ExtendedKalman) or a
//! [`ManifoldKalman`](crate::manifold::ManifoldKalman) and applies such a measurement to the
//! moment it belongs to:
#![doc = diagram!("delayed-loop.mmd", "snapshot", "delayed")]
//!
//! 1. [`capture`](DelayedKalman::capture) when the measurement is *taken*. This copies the state.
//! 2. Predict and correct with the other sensors as usual. The wrapper keeps the copy `xₛ` and its
//!    cross-covariance `C` with the current state up to date.
//! 3. `correct_delayed`, or `correct_nonlinear_delayed` for the extended filter, when the measurement
//!    *arrives*. It is compared with `xₛ`, and `C` carries the correction to the current state.
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::delayed::{DelayedKalman, SnapshotStorage};
//! use minikalman::prelude::*;
//! use minikalman::regular::{FilterStorage, ObservationStorage};
//!
//! let mut filter_storage = FilterStorage::<2, f32>::new(0.0);
//! let mut snapshot_storage = SnapshotStorage::<2, f32>::new(0.0);
//! let mut gnss_storage = ObservationStorage::<2, 1, f32>::new(0.0);
//!
//! // Position and velocity, 10 steps per second, moving at 5 m/s.
//! let mut filter = filter_storage.build();
//! filter.state_vector_mut().set_row(1, 5.0);
//! filter.estimate_covariance_mut().make_identity();
//! filter.state_transition_mut().apply(|a| {
//!     a.make_identity();
//!     a.set_at(0, 1, 0.1);
//! });
//!
//! let mut gnss = gnss_storage.build();
//! gnss.observation_matrix_mut().set_at(0, 0, 1.0);
//! gnss.measurement_noise_covariance_mut().set_at(0, 0, 0.01);
//!
//! let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
//!
//! // The time pulse of the receiver fires at position 0. The fix itself takes two steps.
//! filter.capture();
//! filter.predict();
//! filter.predict();
//!
//! // "You were at 0", which agrees with the estimate of back then.
//! gnss.measurement_vector_mut().set_row(0, 0.0);
//! let status = filter.correct_delayed(&mut gnss);
//!
//! assert!(status.is_applied());
//! assert!((filter.state_vector().get_row(0) - 1.0).abs() < 1e-6); // not pulled back to 0
//! # }
//! ```
//!
//! The `delayed-gnss` example shows what ignoring the delay costs in a 400 Hz loop.
//!
//! On a [`ManifoldKalman`](crate::manifold::ManifoldKalman), the snapshot includes a clone of the
//! nominal state. Evaluate `H` of the late measurement at
//! [`snapshot_nominal`](DelayedKalman::snapshot_nominal):
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::delayed::{DelayedKalman, SnapshotStorage};
//! use minikalman::extended::{FilterStorage, ObservationStorage};
//! use minikalman::manifold::{ManifoldKalman, So2};
//! use minikalman::prelude::*;
//!
//! let mut filter_storage = FilterStorage::<1, f32>::new(0.0);
//! let mut snapshot_storage = SnapshotStorage::<1, f32>::new(0.0);
//! let mut compass_storage = ObservationStorage::<1, 1, f32>::new(0.0);
//!
//! // A heading that turns by 0.5 rad per step.
//! let mut inner = filter_storage.build();
//! inner.estimate_covariance_mut().make_identity();
//! inner.state_transition_jacobian_mut().make_identity();
//! let filter = ManifoldKalman::new(inner, So2::new(3.0));
//! let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
//!
//! let mut compass = compass_storage.build();
//! compass.measurement_noise_covariance_mut().make_scalar(0.01);
//!
//! filter.capture();
//! filter.predict(|heading| *heading = heading.compose(&So2::new(0.5)));
//!
//! // "You were heading to 3 rad": the eastward component of the heading back then.
//! let heading = filter.snapshot_nominal().expect("captured above").angle();
//! compass.observation_jacobian_matrix_mut().set_at(0, 0, heading.cos());
//! compass.measurement_vector_mut().set_row(0, 3.0_f32.sin());
//! let status = filter.correct_delayed(&mut compass, |heading, z| {
//!     z.set_row(0, heading.angle().sin());
//! });
//!
//! assert!(status.is_applied());
//! let expected = So2::new(3.5).angle(); // not turned back to 3 rad
//! assert!((filter.nominal().angle() - expected).abs() < 1e-6);
//! # }
//! ```
//!
//! ## Accuracy
//!
//! For a linear model, the result equals the one of a filter that got the measurement in time, up
//! to rounding and for any delay. This holds for the state and for `P`, also if other corrections
//! were applied in between. For a nonlinear model it is correct to first order, like the extended
//! filter itself.
//!
//! Three things differ from a measurement in time, because it was not known while they happened:
//! corrections in between were linearized and gated with the older estimate, and the adaptation of
//! `Q` and `R`, if enabled, has seen them in a different order.
//!
//! The [`CovarianceUpdate`](crate::regular::CovarianceUpdate) of an observation applies to the state
//! it measures: the current one in time, the snapshot when delayed. The covariance of the other one
//! always becomes `P − W·S⁻¹·Wᵀ` with its correlation `W` to the measurement. That is equal up to
//! rounding and keeps `P` symmetric, but as with the standard form, rounding can make an
//! ill-conditioned `P` indefinite.
//!
//! ## Requirements
//!
//! - **You must know when the measurement is taken**, before the next prediction, e.g. from the pulse
//!   of a GNSS receiver or the trigger of a camera. A time stamp that only arrives with the
//!   measurement is too late.
//! - **One measurement can be pending at a time.** A second [`capture`](DelayedKalman::capture)
//!   replaces the first, so the delay must be shorter than the interval between two measurements.
//!   Values that share the moment, such as the position and the velocity of one fix, belong into one
//!   observation.
//!
//! ## Cost
//!
//! The memory does not depend on the delay. All of it is sized at compile time:
//!
//! | What | Values |
//! |---|---|
//! | [`SnapshotStorage`] | `2·STATES² + STATES` |
//! | Nominal state, only for the manifold filter | one clone |
//! | Stack, during a correction while pending | `OBSERVATIONS·(STATES + OBSERVATIONS)` |
//!
//! The manifold filter needs two more error vectors on the stack. A correction in time resets the
//! covariances three times more while pending, so keep
//! [`reset_covariance`](crate::manifold::Manifold::reset_covariance) to the curved blocks.
//!
//! While nothing is pending, predictions and corrections cost what the wrapped filter costs. While a
//! measurement is pending, every prediction needs one more `STATES × STATES` matrix product, and
//! every correction a second update of similar size. Instructions for a 12-state extended filter in
//! `f32` on a Cortex-M4F, at `opt-level = 3`:
//!
//! | Operation | Nothing pending | Pending |
//! |---|---:|---:|
//! | Prediction | 9 776 | 14 333 |
//! | Correction with 1 measurement | 2 881 | 5 139 |
//! | Correction with 5 measurements, delayed | 12 213 (in time) | 17 890 |
//!
//! `benches/mcu/README.md` in the repository has the counts for `"s"` and for the Cortex-M0+.

mod extended;
mod filter;
mod manifold;
mod regular;
mod snapshot;

pub use crate::storage::delayed::SnapshotStorage;
pub use filter::{DelayedFilter, DelayedKalman};
pub use snapshot::Snapshot;
