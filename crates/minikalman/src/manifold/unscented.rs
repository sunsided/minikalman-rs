//! The unscented error-state filter over a [`Manifold`] state.

use super::filter::take_error;
use super::{LocalDifference, Manifold, ManifoldKalman};
use crate::kalman::*;
use crate::matrix::{Matrix, MatrixDataType, MatrixMut};
use crate::prelude::{AsMatrix, AsMatrixMut};
use crate::unscented::UnscentedKalman;

impl<N, const STATES: usize, const NUM_SIGMA: usize, T, X, P, Q, PX, SP, SW, SX, TempP>
    ManifoldKalman<N, UnscentedKalman<STATES, NUM_SIGMA, T, X, P, Q, PX, SP, SW, SX, TempP>>
where
    T: MatrixDataType,
    N: Manifold<STATES, T>,
    X: StateVectorMut<STATES, T>,
{
    /// Creates the filter from an [`UnscentedKalman`] of the error and the initial state.
    ///
    /// The filter needs no Jacobians. It draws sigma points of the error around zero, applies each of
    /// them to the nominal state with [`Manifold::retract`], and sends the result through your model.
    ///
    /// The state vector of `filter` is set to zero; its other matrices and settings are kept. Set the
    /// sigma point parameters and the process noise adaptation before you pass it.
    ///
    /// The recalibrated and the robust corrections are not available.
    ///
    /// ## Arguments
    /// * `filter` - The filter of the error, with `STATES` degrees of freedom.
    /// * `nominal` - The initial estimate. `P` is the covariance of the error around it.
    ///
    /// See the [module documentation](crate::manifold#without-jacobians) for an example.
    pub fn unscented(
        mut filter: UnscentedKalman<STATES, NUM_SIGMA, T, X, P, Q, PX, SP, SW, SX, TempP>,
        nominal: N,
    ) -> Self {
        filter.state_vector_mut().as_matrix_mut().set_zero();
        Self { nominal, filter }
    }
}

impl<N, const STATES: usize, const NUM_SIGMA: usize, T, X, P, Q, PX, SP, SW, SX, TempP>
    ManifoldKalman<N, UnscentedKalman<STATES, NUM_SIGMA, T, X, P, Q, PX, SP, SW, SX, TempP>>
{
    /// Returns the number of degrees of freedom of the error.
    pub const fn states(&self) -> usize {
        STATES
    }

    /// Returns the covariance `P` of the error around the nominal state.
    #[inline(always)]
    pub fn estimate_covariance(&self) -> &P
    where
        P: EstimateCovarianceMatrix<STATES, T>,
    {
        self.filter.estimate_covariance()
    }

    /// Returns the covariance `P` of the error for writing it, e.g. the prior.
    #[inline(always)]
    pub fn estimate_covariance_mut(&mut self) -> &mut P
    where
        P: EstimateCovarianceMatrix<STATES, T>,
    {
        self.filter.estimate_covariance_mut()
    }

    /// Returns the process noise covariance `Q` of the error.
    #[inline(always)]
    pub fn direct_process_noise(&self) -> &Q
    where
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    {
        self.filter.direct_process_noise()
    }

    /// Returns the process noise covariance `Q` of the error for writing it.
    ///
    /// `Q` is in the coordinates of the error at the predicted state. Transform the noise of an input
    /// that is given in other coordinates before each prediction, or make it a part of the state.
    #[inline(always)]
    pub fn direct_process_noise_mut(&mut self) -> &mut Q
    where
        Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
    {
        self.filter.direct_process_noise_mut()
    }
}

impl<N, const STATES: usize, const NUM_SIGMA: usize, T, X, P, Q, PX, SP, SW, SX, TempP>
    ManifoldKalman<N, UnscentedKalman<STATES, NUM_SIGMA, T, X, P, Q, PX, SP, SW, SX, TempP>>
where
    T: MatrixDataType + Default,
    N: Manifold<STATES, T> + Clone,
    X: StateVectorMut<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    PX: PredictedStateEstimateVector<STATES, T>,
    SP: SigmaPointMatrix<STATES, NUM_SIGMA, T>,
    SW: SigmaWeightsVectorMut<NUM_SIGMA, T>,
    SX: SigmaPropagatedMatrix<STATES, NUM_SIGMA, T> + AsMatrix<STATES, NUM_SIGMA, T>,
    TempP: TempSigmaPMatrix<STATES, T>,
{
    /// Predicts the state and the covariance by sending sigma points through `transition`.
    ///
    /// The mean of the propagated errors moves into the nominal state, so the estimate is the
    /// unscented mean, not only the propagated nominal state.
    ///
    /// The result is not checked: a `NaN` or an infinity from `transition` or `Q` destroys the
    /// estimate.
    ///
    /// ## Arguments
    /// * `transition` - Moves a state by one step in place. The filter calls it once for the nominal
    ///   state and once per sigma point, so it must do the same each time.
    pub fn predict(&mut self, mut transition: impl FnMut(&mut N))
    where
        N: LocalDifference<STATES, T>,
    {
        let before = self.nominal.clone();
        transition(&mut self.nominal);
        let after = &self.nominal;

        self.filter.predict_nonlinear(|error| {
            let error = error.as_matrix_mut();
            let mut point = displaced(&before, |i| error.get(i, 0));
            transition(&mut point);
            for (i, value) in point.difference(after).into_iter().enumerate() {
                error.set(i, 0, value);
            }
        });

        self.inject();
    }

    /// Corrects with a measurement, then moves the error into the nominal state.
    ///
    /// Returns whether the measurement was applied. If not, neither the nominal state nor `P` change.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement `h(X)` that is expected in the state `X`. The filter
    ///   calls it once per sigma point.
    pub fn correct<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterUnscentedObservationCorrectFilter<STATES, OBSERVATIONS, NUM_SIGMA, T>,
        F: FnMut(&N, &mut [T; OBSERVATIONS]),
    {
        self.correct_with(measurement, observation, |_| {})
    }

    /// Corrects like [`correct`](Self::correct), but normalizes differences between measurements
    /// before they are used, e.g. wraps an angle.
    ///
    /// See [`correct_sigma_point_with`](KalmanFilterSigmaPointCorrect::correct_sigma_point_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement that is expected in a state.
    /// * `fix` - Normalizes a difference of two measurements in place.
    pub fn correct_with<M, F, Fix, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        mut observation: F,
        fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterUnscentedObservationCorrectFilter<STATES, OBSERVATIONS, NUM_SIGMA, T>,
        F: FnMut(&N, &mut [T; OBSERVATIONS]),
        Fix: FnMut(&mut [T]),
    {
        let nominal = &self.nominal;
        let observe = |errors: &SX, observed: &mut M::ObservedSigmaPoints| {
            let errors = AsMatrix::as_matrix(errors);
            let observed = observed.as_matrix_mut();
            for k in 0..NUM_SIGMA {
                let mut z = [T::zero(); OBSERVATIONS];
                observation(&displaced(nominal, |i| errors.get(i, k)), &mut z);
                for (i, value) in z.into_iter().enumerate() {
                    observed.set(i, k, value);
                }
            }
        };

        let status = self
            .filter
            .correct_sigma_point_with(measurement, observe, fix);
        if status.is_applied() {
            self.inject();
        }

        status
    }

    /// Moves the error into the nominal state, resets `P` and zeroes the error.
    fn inject(&mut self) {
        let delta = take_error(self.filter.state_vector_mut().as_matrix_mut());
        let p = self.filter.estimate_covariance_mut().as_matrix_mut();
        self.nominal.reset_covariance(&delta, p);
        self.nominal.retract(&delta);

        // The sigma points are errors around the nominal state from before.
        self.filter.invalidate_sigma_points();
    }
}

/// Returns a copy of `nominal`, moved by the error with the entries `error(i)`.
fn displaced<N, const STATES: usize, T>(nominal: &N, error: impl FnMut(usize) -> T) -> N
where
    N: Manifold<STATES, T> + Clone,
{
    let mut point = nominal.clone();
    point.retract(&core::array::from_fn(error));

    point
}
