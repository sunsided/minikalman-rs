//! The parts of [`DelayedKalman`] that do not depend on the wrapped filter.

use super::Snapshot;
use crate::kalman::*;
use crate::matrix::MatrixDataType;
use crate::storage::layout::StateVectorRef;

/// A Kalman filter `F` that can apply one measurement after it was taken.
///
#[doc = diagram!("delayed-loop.mmd")]
/// Owns the filter, so that no prediction or correction can miss the [`Snapshot`]. `F` is a
/// [`RegularKalman`](crate::regular::RegularKalman), an
/// [`ExtendedKalman`](crate::extended::ExtendedKalman) or a
/// [`ManifoldKalman`](crate::manifold::ManifoldKalman). Their predictions and corrections have the
/// same names and results here.
///
/// ## Not supported
/// The snapshot can only follow a correction with the Kalman gain and a prediction with the stored
/// `A`. This leaves out the robust, recalibrated and predictively oriented corrections, those with
/// an external gain, and the fading-memory and companion predictions. Use
/// [`release`](Self::release) to reach them while nothing is pending.
///
/// See the [module documentation](crate::delayed) for an example, accuracy and cost.
pub struct DelayedKalman<'a, const STATES: usize, T, F>
where
    F: DelayedFilter<STATES, T>,
{
    /// The filter of the current state.
    ///
    /// Only handed out mutably without a pending snapshot, which would miss the change.
    pub(super) filter: F,

    /// The state at the time of the pending measurement. Meaningless unless `is_pending`.
    pub(super) snapshot: Snapshot<'a, STATES, T>,

    /// The nominal state at that time, for filters that have one.
    pub(super) nominal: F::Nominal,

    /// Whether a measurement was captured and has neither arrived nor been given up.
    pub(super) is_pending: bool,
}

/// A filter that [`DelayedKalman`] can wrap. Only implemented by the filters of this crate.
pub trait DelayedFilter<const STATES: usize, T>: Sealed {
    /// What the filter keeps of its state besides the vector: the nominal state of a
    /// [`ManifoldKalman`](crate::manifold::ManifoldKalman), or nothing.
    type Nominal;

    /// Returns a copy of the current nominal state.
    #[doc(hidden)]
    fn copy_nominal(&self) -> Self::Nominal;

    /// Copies the current state vector and covariance into `snapshot`.
    #[doc(hidden)]
    fn capture_into(&self, snapshot: &mut Snapshot<'_, STATES, T>);
}

/// Keeps [`DelayedFilter`] from being implemented outside of this crate.
pub trait Sealed {}

impl<'a, const STATES: usize, T, F> DelayedKalman<'a, STATES, T, F>
where
    F: DelayedFilter<STATES, T>,
{
    /// Wraps `filter`. No measurement is pending at first.
    ///
    /// ## Arguments
    /// * `filter` - The filter, set up as usual.
    /// * `snapshot` - The buffers of the snapshot, from
    ///   [`SnapshotStorage::build`](super::SnapshotStorage::build). Their contents do not matter.
    pub fn new(filter: F, snapshot: Snapshot<'a, STATES, T>) -> Self {
        Self {
            nominal: filter.copy_nominal(),
            filter,
            snapshot,
            is_pending: false,
        }
    }

    /// Returns the wrapped filter for reading.
    #[inline(always)]
    pub const fn filter(&self) -> &F {
        &self.filter
    }

    /// Gives up a pending measurement, if any, and returns the wrapped filter.
    ///
    /// Use it when the measurement will not arrive, which saves the cost of tracking it, or to
    /// change what the wrapper does not offer, such as the state itself. The snapshot could not
    /// follow such a change, which is why it has to go.
    #[inline(always)]
    pub const fn release(&mut self) -> &mut F {
        self.is_pending = false;
        &mut self.filter
    }

    /// Returns `true` between [`capture`](Self::capture) and the delayed correction or
    /// [`release`](Self::release).
    #[inline(always)]
    pub const fn is_pending(&self) -> bool {
        self.is_pending
    }

    /// Returns the state at the time of the pending measurement, or `None` if there is none.
    ///
    /// It includes everything learned since [`capture`](Self::capture). Evaluate the observation
    /// Jacobian of a delayed nonlinear measurement here, when the measurement arrives.
    #[inline(always)]
    pub fn snapshot_state(&self) -> Option<&StateVectorRef<'a, STATES, T>>
    where
        F: DelayedFilter<STATES, T, Nominal = ()>,
    {
        self.is_pending.then_some(&self.snapshot.x)
    }

    /// Returns the current state estimate `x`.
    #[inline(always)]
    pub fn state_vector(&self) -> &F::StateVector
    where
        F: KalmanFilterStateVector<STATES, T>,
    {
        self.filter.state_vector()
    }

    /// Returns the covariance `P` of the current state estimate.
    #[inline(always)]
    pub fn estimate_covariance(&self) -> &F::EstimateCovarianceMatrix
    where
        F: KalmanFilterEstimateCovariance<STATES, T>,
    {
        self.filter.estimate_covariance()
    }

    /// Marks the current state as the one a later measurement belongs to.
    ///
    /// Call it when the sensor takes the measurement, after the prediction to that time. It copies
    /// the state once and `P` twice. A measurement that is still pending is given up.
    pub fn capture(&mut self) {
        self.nominal = self.filter.copy_nominal();
        self.filter.capture_into(&mut self.snapshot);
        self.is_pending = true;
    }

    /// Lets a pending snapshot follow a correction of the current state with the given status.
    /// Returns the status unchanged.
    pub(super) fn follow_correction<M, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &M,
        status: CorrectionStatus,
    ) -> CorrectionStatus
    where
        T: MatrixDataType,
        M: KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        if self.is_pending && status.is_applied() {
            self.is_pending = self
                .snapshot
                .follow_correction(&measurement.correction_terms());
        }

        status
    }
}
