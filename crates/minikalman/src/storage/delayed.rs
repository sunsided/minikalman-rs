//! Storage for the snapshot of a filter with delayed measurements.

use super::layout::flat;
use crate::delayed::Snapshot;
use crate::matrix::MatrixDataType;

/// Storage for the [`Snapshot`] of a [`DelayedKalman`](crate::delayed::DelayedKalman) with
/// `STATES` states.
///
/// Holds one vector and two `STATES × STATES` matrices as nested arrays, whatever the delay. That
/// is 1 200 bytes for 12 `f32` states. See [`regular::FilterStorage`](crate::regular::FilterStorage)
/// for placement and memory, and the [module documentation](crate::delayed) for an example.
#[allow(non_snake_case)]
pub struct SnapshotStorage<const STATES: usize, T> {
    /// The state at the time of the measurement.
    x: [T; STATES],
    /// Its covariance.
    P: [[T; STATES]; STATES],
    /// Its cross-covariance with the current state.
    C: [[T; STATES]; STATES],
}

impl<const STATES: usize, T: Copy> SnapshotStorage<STATES, T> {
    /// Creates the storage with every entry set to `init`, e.g. `0.0` or `I16F16::ZERO`.
    pub const fn new(init: T) -> Self {
        Self {
            x: [init; STATES],
            P: [[init; STATES]; STATES],
            C: [[init; STATES]; STATES],
        }
    }
}

impl<const STATES: usize, T: MatrixDataType> SnapshotStorage<STATES, T> {
    /// Wires a [`Snapshot`] whose buffers borrow this storage.
    pub fn build(&mut self) -> Snapshot<'_, STATES, T> {
        Snapshot {
            x: self.x.as_mut_slice().into(),
            P: flat(&mut self.P).into(),
            C: flat(&mut self.C).into(),
        }
    }
}
