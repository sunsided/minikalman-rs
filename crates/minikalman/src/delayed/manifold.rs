//! The predictions and corrections of a [`DelayedKalman`] around a [`ManifoldKalman`].

use super::filter::Sealed;
use super::{DelayedFilter, DelayedKalman, Snapshot};
use crate::extended::{CorrectionScratch, ExtendedKalman};
use crate::kalman::*;
use crate::manifold::{Manifold, ManifoldKalman};
use crate::matrix::{MatrixDataType, RowMajorSequentialData};

impl<N, F> Sealed for ManifoldKalman<N, F> {}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP> DelayedFilter<STATES, T>
    for ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    N: Manifold<STATES, T> + Clone,
    X: StateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    type Nominal = N;

    fn copy_nominal(&self) -> N {
        self.nominal.clone()
    }

    /// The state vector is the error, which is zero between two steps.
    fn capture_into(&self, snapshot: &mut Snapshot<'_, STATES, T>) {
        self.filter.capture_into(snapshot);
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<
        '_,
        STATES,
        T,
        ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>,
    >
where
    T: MatrixDataType,
    N: Manifold<STATES, T> + Clone,
    X: StateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Returns the current estimate, i.e. the nominal state `X̂`.
    #[inline(always)]
    pub const fn nominal(&self) -> &N {
        self.filter.nominal()
    }

    /// Returns the nominal state at the time of the pending measurement, or `None` if there is
    /// none.
    ///
    /// It includes everything learned since [`capture`](Self::capture). Evaluate the observation
    /// Jacobian of the delayed measurement here, when the measurement arrives.
    #[inline(always)]
    pub fn snapshot_nominal(&self) -> Option<&N> {
        self.is_pending.then_some(&self.nominal)
    }

    /// Returns the Jacobian `A` of the error dynamics for writing it before a prediction.
    #[inline(always)]
    pub fn state_transition_jacobian_mut(&mut self) -> &mut A
    where
        A: StateTransitionMatrixMut<STATES, T>,
    {
        self.filter.state_transition_jacobian_mut()
    }

    /// Returns the process noise covariance `Q` of the error for writing it before a prediction.
    #[inline(always)]
    pub fn direct_process_noise_mut(&mut self) -> &mut Q
    where
        Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
    {
        self.filter.direct_process_noise_mut()
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<
        '_,
        STATES,
        T,
        ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>,
    >
where
    T: MatrixDataType,
    N: Manifold<STATES, T> + Clone,
    X: StateVector<STATES, T>,
    A: StateTransitionMatrix<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    TempP: TemporaryStateMatrix<STATES, T>,
{
    /// Predicts one step, see [`ManifoldKalman::predict`].
    ///
    /// ## Arguments
    /// * `transition` - Moves the nominal state by one step in place.
    pub fn predict(&mut self, transition: impl FnOnce(&mut N)) {
        self.filter.predict(transition);
        self.follow_prediction();
    }

    /// Predicts one step unless the model cannot provide a valid one, see
    /// [`ManifoldKalman::try_predict`].
    ///
    /// Returns `false` in that case. Neither the estimate nor a pending snapshot changes then.
    ///
    /// ## Arguments
    /// * `transition` - Returns the nominal state after one step, or `None`.
    #[must_use = "the state did not advance if this returns `false`"]
    pub fn try_predict(&mut self, transition: impl FnOnce(&N) -> Option<N>) -> bool {
        let is_predicted = self.filter.try_predict(transition);
        if is_predicted {
            self.follow_prediction();
        }

        is_predicted
    }

    /// Lets a pending snapshot follow a prediction with the current `A`.
    fn follow_prediction(&mut self) {
        if self.is_pending {
            let (a, temp) = self.filter.filter.transition_and_temporary();
            self.snapshot.follow_prediction(a, temp);
        }
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    DelayedKalman<
        '_,
        STATES,
        T,
        ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>,
    >
where
    T: MatrixDataType,
    N: Manifold<STATES, T> + Clone,
    X: StateVectorMut<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Corrects the current state, see [`ManifoldKalman::correct`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the current nominal state.
    pub fn correct<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
    {
        self.correct_with(measurement, observation, |_, _| {})
    }

    /// Corrects the current state, see [`ManifoldKalman::correct_with`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the current nominal state.
    /// * `fix` - Adjusts the innovation in place, given the current nominal state.
    pub fn correct_with<M, F, Fix, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        mut observation: F,
        mut fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
    {
        let nominal = &self.filter.nominal;
        let status = self.filter.filter.correct_nonlinear_with(
            measurement,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
        );

        self.follow_and_inject(measurement, status)
    }

    /// Corrects the current state, see [`ManifoldKalman::correct_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the current nominal state.
    pub fn correct_in<M, F, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
    {
        self.correct_with_in(measurement, scratch, observation, |_, _| {})
    }

    /// Corrects the current state, see [`ManifoldKalman::correct_with_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the current nominal state.
    /// * `fix` - Adjusts the innovation in place, given the current nominal state.
    pub fn correct_with_in<M, F, Fix, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        mut observation: F,
        mut fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
    {
        let nominal = &self.filter.nominal;
        let status = self.filter.filter.correct_nonlinear_with_in(
            measurement,
            scratch,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
        );

        self.follow_and_inject(measurement, status)
    }

    /// Corrects with a measurement of the [captured](Self::capture) state that arrives only now.
    ///
    /// Write the Jacobian `H` with respect to the error at [`snapshot_nominal`](Self::snapshot_nominal)
    /// first, and read that state when the measurement arrives, because corrections in between have
    /// changed it.
    ///
    /// The gate and the NIS of the measurement refer to the state back then. The snapshot is
    /// released, also if the measurement is rejected. Afterwards, the measurement holds the gain
    /// of the correction of the snapshot, not the one of the current state. `Q` is not adapted.
    ///
    /// Returns [`CorrectionStatus::NoSnapshot`] and changes nothing if no snapshot is pending.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the captured nominal state.
    pub fn correct_delayed<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
    {
        self.correct_delayed_with(measurement, observation, |_, _| {})
    }

    /// Corrects like [`correct_delayed`](Self::correct_delayed), but adjusts the innovation before it is
    /// used, see [`ManifoldKalman::correct_with`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the captured nominal state.
    /// * `fix` - Adjusts the innovation in place, given the captured nominal state.
    pub fn correct_delayed_with<M, F, Fix, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        mut observation: F,
        mut fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
    {
        if !self.is_pending {
            return CorrectionStatus::NoSnapshot;
        }

        let nominal = &self.nominal;
        let status = measurement.correct_nonlinear_with(
            &mut self.snapshot.x,
            &mut self.snapshot.P,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
        );

        self.correct_current(measurement, status)
    }

    /// Corrects like [`correct_delayed`](Self::correct_delayed) with the temporaries borrowed from
    /// `scratch`.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the captured nominal state.
    pub fn correct_delayed_in<M, F, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
    {
        self.correct_delayed_with_in(measurement, scratch, observation, |_, _| {})
    }

    /// Corrects like [`correct_delayed_with`](Self::correct_delayed_with) with the temporaries borrowed
    /// from `scratch`.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the captured nominal state.
    /// * `fix` - Adjusts the innovation in place, given the captured nominal state.
    pub fn correct_delayed_with_in<
        M,
        F,
        Fix,
        const OBSERVATIONS: usize,
        const MAX_OBSERVATIONS: usize,
    >(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        mut observation: F,
        mut fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>
            + KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
    {
        if !self.is_pending {
            return CorrectionStatus::NoSnapshot;
        }

        let nominal = &self.nominal;
        let status = measurement.correct_nonlinear_with_in(
            &mut self.snapshot.x,
            &mut self.snapshot.P,
            scratch,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
        );

        self.correct_current(measurement, status)
    }

    /// Finishes a correction of the current error with the given status: lets a pending snapshot
    /// follow it, then moves the errors into the nominal states. Returns the status unchanged.
    fn follow_and_inject<M, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &M,
        status: CorrectionStatus,
    ) -> CorrectionStatus
    where
        M: KalmanFilterObservationCorrectionTerms<STATES, OBSERVATIONS, T>,
    {
        let status = self.follow_correction(measurement, status);
        if self.is_pending && status.is_applied() {
            let x = self.filter.filter.state_vector().as_matrix();
            let delta = core::array::from_fn(|i| x.get_at(i, 0));
            self.snapshot
                .inject(&mut self.nominal, &self.filter.nominal, &delta);
        }

        self.filter.inject(status)
    }

    /// Carries a correction of the snapshot with the given status over to the current state, and
    /// releases the snapshot.
    ///
    /// Returns the status, or [`CorrectionStatus::NotPositiveDefinite`] if the measurement does not
    /// provide a usable `S`. The current state is unchanged then.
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

        let (x, p) = self.filter.filter.state_and_covariance_mut();
        let terms = measurement.correction_terms();
        if self.snapshot.correct_current(&terms, x, p) {
            self.filter.inject(status)
        } else {
            CorrectionStatus::NotPositiveDefinite
        }
    }
}
