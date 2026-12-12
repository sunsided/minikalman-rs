//! The predictions and corrections of a [`DelayedKalman`] around a [`RegularKalman`].

use super::filter::Sealed;
use super::{DelayedFilter, DelayedKalman, Snapshot};
use crate::kalman::*;
use crate::matrix::MatrixDataType;
use crate::regular::{CorrectionScratch, RegularKalman};

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> Sealed
    for RegularKalman<STATES, T, A, X, P, Q, PX, TempP>
{
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> DelayedFilter<STATES, T>
    for RegularKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    T: MatrixDataType,
    X: StateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    type Nominal = ();

    fn copy_nominal(&self) {}

    fn capture_into(&self, snapshot: &mut Snapshot<'_, STATES, T>) {
        snapshot.capture(
            self.state_vector().as_matrix(),
            self.estimate_covariance().as_matrix(),
        );
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<'_, STATES, T, RegularKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    X: StateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Returns the state transition matrix `A` for writing it before a prediction.
    #[inline(always)]
    pub fn state_transition_mut(&mut self) -> &mut A
    where
        A: StateTransitionMatrixMut<STATES, T>,
    {
        self.filter.state_transition_mut()
    }

    /// Returns the process noise covariance `Q` for writing it before a prediction.
    #[inline(always)]
    pub fn direct_process_noise_mut(&mut self) -> &mut Q
    where
        Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
    {
        self.filter.direct_process_noise_mut()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<'_, STATES, T, RegularKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    X: StateVectorMut<STATES, T>,
    A: StateTransitionMatrix<STATES, T>,
    PX: PredictedStateEstimateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    TempP: TemporaryStateMatrix<STATES, T>,
{
    /// Predicts one step, see [`RegularKalman::predict`].
    ///
    /// Returns the [`TimeUpdate`] handle for control inputs. They need no special care: an input
    /// moves the current state only, and its noise is not correlated with the snapshot.
    pub fn predict(&mut self) -> TimeUpdate<'_, RegularKalman<STATES, T, A, X, P, Q, PX, TempP>> {
        self.follow_prediction();
        self.filter.predict()
    }

    /// Lets a pending snapshot follow a prediction with the current `A`.
    fn follow_prediction(&mut self) {
        if self.is_pending {
            let (a, temp) = self.filter.transition_and_temporary();
            self.snapshot.follow_prediction(a, temp);
        }
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<'_, STATES, T, RegularKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    X: StateVectorMut<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Corrects the current state, see [`RegularKalman::correct`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    pub fn correct<M, const OBSERVATIONS: usize>(&mut self, measurement: &mut M) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectFilter<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        self.correct_with(measurement, |_| {})
    }

    /// Corrects the current state, see [`RegularKalman::correct_with`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_with<M, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectFilter<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        N: FnMut(&mut [T]),
    {
        let status = self.filter.correct_with(measurement, fix);
        self.follow_correction(measurement, status)
    }

    /// Corrects the current state, see [`RegularKalman::correct_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    pub fn correct_in<M, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectIn<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        self.correct_with_in(measurement, scratch, |_| {})
    }

    /// Corrects the current state, see [`RegularKalman::correct_with_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_with_in<M, N, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectIn<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        N: FnMut(&mut [T]),
    {
        let status = self.filter.correct_with_in(measurement, scratch, fix);
        self.follow_correction(measurement, status)
    }

    /// Corrects with a measurement of the [captured](Self::capture) state that arrives only now.
    ///
    /// The gate and the NIS of the measurement refer to the state back then. The snapshot is
    /// released, also if the measurement is rejected. Afterwards, the measurement holds the gain
    /// of the correction of the snapshot, not the one of the current state. `Q` is not adapted.
    ///
    /// Returns [`CorrectionStatus::NoSnapshot`] and changes nothing if no snapshot is pending.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    pub fn correct_delayed<M, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectFilter<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        self.correct_delayed_with(measurement, |_| {})
    }

    /// Corrects like [`correct_delayed`](Self::correct_delayed), but normalizes the innovation before it is
    /// used, e.g. to wrap an angle.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_delayed_with<M, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectFilter<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        N: FnMut(&mut [T]),
    {
        if !self.is_pending {
            return CorrectionStatus::NoSnapshot;
        }

        let status = measurement.correct_with(&mut self.snapshot.x, &mut self.snapshot.P, fix);
        self.correct_current(measurement, status)
    }

    /// Corrects like [`correct_delayed`](Self::correct_delayed) with the temporaries borrowed from `scratch`.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    pub fn correct_delayed_in<M, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectIn<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        self.correct_delayed_with_in(measurement, scratch, |_| {})
    }

    /// Corrects like [`correct_delayed_with`](Self::correct_delayed_with) with the temporaries borrowed from
    /// `scratch`.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_delayed_with_in<M, N, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectIn<STATES, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        N: FnMut(&mut [T]),
    {
        if !self.is_pending {
            return CorrectionStatus::NoSnapshot;
        }

        let status =
            measurement.correct_with_in(&mut self.snapshot.x, &mut self.snapshot.P, scratch, fix);
        self.correct_current(measurement, status)
    }

    /// Carries a correction of the snapshot with the given status over to the current state, and
    /// releases the snapshot. Returns the status unchanged.
    fn correct_current<M, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &M,
        status: CorrectionStatus,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        self.is_pending = false;
        if !status.is_applied() {
            return status;
        }

        let (x, p) = self.filter.state_and_covariance_mut();
        let terms = measurement.correction_terms();
        if self.snapshot.correct_current(&terms, x, p) {
            status
        } else {
            CorrectionStatus::NotPositiveDefinite
        }
    }
}
