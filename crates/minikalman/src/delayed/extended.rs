//! The predictions and corrections of a [`DelayedKalman`] around an [`ExtendedKalman`].

use super::filter::Sealed;
use super::{DelayedFilter, DelayedKalman, Snapshot};
use crate::extended::{CorrectionScratch, ExtendedKalman};
use crate::kalman::*;
use crate::matrix::MatrixDataType;
use crate::storage::layout::StateVectorRef;

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> Sealed
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
{
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> DelayedFilter<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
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
    DelayedKalman<'_, STATES, T, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    X: StateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Returns the state transition Jacobian `A` for writing it before a prediction.
    #[inline(always)]
    pub fn state_transition_jacobian_mut(&mut self) -> &mut A
    where
        A: StateTransitionMatrixMut<STATES, T>,
    {
        self.filter.state_transition_jacobian_mut()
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
    DelayedKalman<'_, STATES, T, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    X: StateVectorMut<STATES, T>,
    A: StateTransitionMatrix<STATES, T>,
    PX: PredictedStateEstimateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    TempP: TemporaryStateMatrix<STATES, T>,
{
    /// Predicts one step, see [`ExtendedKalman::predict_nonlinear`].
    ///
    /// ## Arguments
    /// * `state_transition` - Writes the state after the step, given the state before it.
    pub fn predict_nonlinear<F>(&mut self, state_transition: F)
    where
        F: FnMut(&X, &mut PX),
    {
        self.follow_prediction();
        self.filter.predict_nonlinear(state_transition);
    }

    /// Predicts one step unless the model produced a `NaN` or an infinity, see
    /// [`ExtendedKalman::try_predict_nonlinear`].
    ///
    /// Returns `false` if it did. Neither the estimate nor a pending snapshot changes then.
    ///
    /// ## Arguments
    /// * `state_transition` - Writes the state after the step, given the state before it.
    #[must_use = "the state did not advance if this returns `false`"]
    pub fn try_predict_nonlinear<F>(&mut self, state_transition: F) -> bool
    where
        F: FnMut(&X, &mut PX),
    {
        let is_predicted = self.filter.try_predict_nonlinear(state_transition);
        if is_predicted {
            self.follow_prediction();
        }

        is_predicted
    }

    /// Lets a pending snapshot follow a prediction with the current `A`.
    fn follow_prediction(&mut self) {
        if self.is_pending {
            let (a, temp) = self.filter.transition_and_temporary();
            self.snapshot.follow_prediction(a, temp);
        }
    }
}

impl<'s, const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<'s, STATES, T, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    X: StateVectorMut<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Corrects the current state, see [`ExtendedKalman::correct_nonlinear`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the current state.
    pub fn correct_nonlinear<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
    {
        self.correct_nonlinear_with(measurement, observation, |_| {})
    }

    /// Corrects the current state, see [`ExtendedKalman::correct_nonlinear_with`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the current state.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_nonlinear_with<M, F, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        let status = self
            .filter
            .correct_nonlinear_with(measurement, observation, fix);
        self.follow_correction(measurement, status)
    }

    /// Corrects the current state, see [`ExtendedKalman::correct_nonlinear_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the current state.
    pub fn correct_nonlinear_in<M, F, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
    {
        self.correct_nonlinear_with_in(measurement, scratch, observation, |_| {})
    }

    /// Corrects the current state, see [`ExtendedKalman::correct_nonlinear_with_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the current state.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_nonlinear_with_in<
        M,
        F,
        N,
        const OBSERVATIONS: usize,
        const MAX_OBSERVATIONS: usize,
    >(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        let status = self
            .filter
            .correct_nonlinear_with_in(measurement, scratch, observation, fix);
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
    /// Write the Jacobian `H` at [`snapshot_state`](Self::snapshot_state) first, and read that
    /// state when the measurement arrives, because corrections in between have changed it.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the captured state.
    pub fn correct_nonlinear_delayed<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&StateVectorRef<'s, STATES, T>, &mut M::ObservationVector),
    {
        self.correct_nonlinear_delayed_with(measurement, observation, |_| {})
    }

    /// Corrects like [`correct_nonlinear_delayed`](Self::correct_nonlinear_delayed), but normalizes the innovation before it is
    /// used, e.g. to wrap an angle.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the captured state.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_nonlinear_delayed_with<M, F, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&StateVectorRef<'s, STATES, T>, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        if !self.is_pending {
            return CorrectionStatus::NoSnapshot;
        }

        let status = measurement.correct_nonlinear_with(
            &mut self.snapshot.x,
            &mut self.snapshot.P,
            observation,
            fix,
        );
        self.correct_current(measurement, status)
    }

    /// Corrects like [`correct_nonlinear_delayed`](Self::correct_nonlinear_delayed) with the temporaries borrowed from `scratch`.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the captured state.
    pub fn correct_nonlinear_delayed_in<
        M,
        F,
        const OBSERVATIONS: usize,
        const MAX_OBSERVATIONS: usize,
    >(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&StateVectorRef<'s, STATES, T>, &mut M::ObservationVector),
    {
        self.correct_nonlinear_delayed_with_in(measurement, scratch, observation, |_| {})
    }

    /// Corrects like [`correct_nonlinear_delayed_with`](Self::correct_nonlinear_delayed_with) with the temporaries borrowed from
    /// `scratch`.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the captured state.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_nonlinear_delayed_with_in<
        M,
        F,
        N,
        const OBSERVATIONS: usize,
        const MAX_OBSERVATIONS: usize,
    >(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&StateVectorRef<'s, STATES, T>, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        if !self.is_pending {
            return CorrectionStatus::NoSnapshot;
        }

        let status = measurement.correct_nonlinear_with_in(
            &mut self.snapshot.x,
            &mut self.snapshot.P,
            scratch,
            observation,
            fix,
        );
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
