//! The error-state filter over a [`Manifold`] state.

use super::Manifold;
use crate::extended::ExtendedKalman;
use crate::kalman::*;
use crate::matrix::{MatrixDataType, MatrixMut};
use crate::observations::NoiseAdaptation;
use crate::observations::robust::RobustCorrection;
use crate::observations::scratch::CorrectionScratch;

/// An error-state Kalman filter whose state `N` lives on a [`Manifold`].
///
#[doc = diagram!("manifold-loop.mmd")]
/// Wraps an [`ExtendedKalman`] `F` that estimates the error `ξ`, and owns the nominal state `X̂`.
/// After every applied correction, the filter moves `ξ` into `X̂`, resets `P` with
/// [`Manifold::reset_covariance`] and sets `ξ` to zero, so `X̂` is always the estimate. A
/// correction that is not [applied](CorrectionStatus::is_applied) changes neither `X̂` nor `P`.
///
/// ## Extended or unscented
/// [`new`](Self::new) takes the extended filter described here, which needs the Jacobians `A` and
/// `H`. [`unscented`](ManifoldKalman::unscented) takes an
/// [`UnscentedKalman`](crate::unscented::UnscentedKalman) instead, which only needs the models.
///
/// ## Memory
/// The buffers are those of the wrapped filter, from
/// [`FilterStorage`](crate::extended::FilterStorage), the `impl_buffer_*` macros or the `alloc`
/// builder; only the nominal state comes on top, plus one copy of `ξ` on the stack while a
/// correction injects it. Corrections use the ordinary
/// [`ExtendedObservation`](crate::extended::ExtendedObservation)s, so the NIS gate, the noise
/// adaptation, the covariance update form and shared scratch memory work as usual.
///
/// ## Not supported
/// The recalibrated and the predictively oriented corrections, some of which evaluate the
/// observation at a shifted state, and corrections with an external gain.
///
/// See the [module documentation](crate::manifold) for an example.
pub struct ManifoldKalman<N, F> {
    /// The nominal state `X̂`.
    pub(crate) nominal: N,

    /// The filter of the error. Its state `ξ` is zero between steps.
    ///
    /// Never handed out mutably: a correction on it directly would skip the injection.
    pub(crate) filter: F,
}

impl<N, F> ManifoldKalman<N, F> {
    /// Returns the estimate, i.e. the nominal state `X̂`.
    #[inline(always)]
    pub const fn nominal(&self) -> &N {
        &self.nominal
    }

    /// Returns the nominal state for overwriting it, e.g. to re-initialize the filter.
    ///
    /// The covariance does not follow such a change. Use
    /// [`estimate_covariance_mut`](Self::estimate_covariance_mut) to set it as well.
    #[inline(always)]
    pub const fn nominal_mut(&mut self) -> &mut N {
        &mut self.nominal
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    N: Manifold<STATES, T>,
    X: StateVectorMut<STATES, T>,
{
    /// Creates the filter from an [`ExtendedKalman`] of the error and the initial state.
    ///
    /// The state vector of `filter` is set to zero; its other matrices and settings are kept.
    ///
    /// ## Arguments
    /// * `filter` - The filter of the error, with `STATES` degrees of freedom.
    /// * `nominal` - The initial estimate. `P` is the covariance of the error around it.
    pub fn new(mut filter: ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>, nominal: N) -> Self {
        filter.state_vector_mut().as_matrix_mut().set_zero();
        Self { nominal, filter }
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
{
    /// Returns the number of degrees of freedom of the error.
    pub const fn states(&self) -> usize {
        STATES
    }

    /// Returns the Jacobian `A` of the error dynamics.
    #[inline(always)]
    pub fn state_transition_jacobian(&self) -> &A
    where
        A: StateTransitionMatrix<STATES, T>,
    {
        self.filter.state_transition_jacobian()
    }

    /// Returns the Jacobian `A` of the error dynamics for writing it before a prediction.
    ///
    /// `A` maps the error before the step to the error after it, e.g. `Exp(u)ᵀ` for an attitude
    /// that moves as `X̂ ← X̂·Exp(u)`.
    #[inline(always)]
    pub fn state_transition_jacobian_mut(&mut self) -> &mut A
    where
        A: StateTransitionMatrixMut<STATES, T>,
    {
        self.filter.state_transition_jacobian_mut()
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
    #[inline(always)]
    pub fn direct_process_noise_mut(&mut self) -> &mut Q
    where
        Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
    {
        self.filter.direct_process_noise_mut()
    }

    /// Returns the online adaptation of `Q`, see
    /// [`ExtendedKalman::process_noise_adaptation`].
    #[inline(always)]
    pub fn process_noise_adaptation(&self) -> Option<NoiseAdaptation<T>>
    where
        T: MatrixDataType,
        Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
    {
        self.filter.process_noise_adaptation()
    }

    /// Enables or disables the online adaptation of `Q` from the corrections `ξ`, see
    /// [`ExtendedKalman::set_process_noise_adaptation`].
    #[inline(always)]
    pub fn set_process_noise_adaptation(&mut self, adaptation: Option<NoiseAdaptation<T>>)
    where
        T: MatrixDataType,
        Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
    {
        self.filter.set_process_noise_adaptation(adaptation);
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    A: StateTransitionMatrix<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    TempP: TemporaryStateMatrix<STATES, T>,
{
    /// Predicts the nominal state with `transition` and the covariance with `P ← A·P·Aᵀ + Q`.
    ///
    #[doc = diagram!("manifold-loop.mmd", "predict")]
    ///
    /// Write `A`, and `Q` if it varies, for the current step first; both are derivatives at the
    /// nominal state *before* `transition` runs.
    ///
    /// The result is not checked: a `NaN` or an infinity from `transition`, `A` or `Q` destroys
    /// the estimate. Use [`try_predict`](Self::try_predict) if your model can produce one.
    ///
    /// ## Arguments
    /// * `transition` - Moves the nominal state by one step in place.
    pub fn predict(&mut self, transition: impl FnOnce(&mut N)) {
        transition(&mut self.nominal);
        self.filter.predict_P();
    }

    /// Predicts like [`predict`](Self::predict), unless the model cannot provide a valid step.
    ///
    /// Returns `false`, leaving the nominal state and the covariance unchanged, if `transition`
    /// returns `None`, or if `A` or `Q` has an entry that is `NaN` or infinite. The estimate then
    /// still describes the previous time step, so predict over the whole gap next time or raise
    /// `P`.
    ///
    /// The filter cannot look into a state of type `N`, so `transition` has to return `None` if
    /// the new state is not finite. An overflow inside `A·P·Aᵀ + Q` of finite values is not
    /// detected.
    ///
    /// ## Arguments
    /// * `transition` - Returns the nominal state after one step, or `None`.
    ///
    /// ## Example
    /// ```
    /// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
    /// use minikalman::extended::FilterStorage;
    /// use minikalman::manifold::{ManifoldKalman, So2};
    /// use minikalman::prelude::*;
    ///
    /// let mut storage = FilterStorage::<1, f32>::new(0.0);
    /// let mut filter = ManifoldKalman::new(storage.build(), So2::new(0.5));
    /// filter.state_transition_jacobian_mut().make_identity();
    ///
    /// // The gyro driver reports a failed reading as NaN.
    /// let turn = f32::NAN;
    /// let predicted = filter.try_predict(|heading| {
    ///     turn.is_finite().then(|| heading.compose(&So2::new(turn)))
    /// });
    ///
    /// assert!(!predicted);
    /// assert_eq!(filter.nominal().angle(), 0.5);
    /// # }
    /// ```
    #[must_use = "the state did not advance if this returns `false`"]
    pub fn try_predict(&mut self, transition: impl FnOnce(&N) -> Option<N>) -> bool {
        if !self.filter.is_linearization_finite() {
            return false;
        }

        let Some(next) = transition(&self.nominal) else {
            return false;
        };

        self.nominal = next;
        self.filter.predict_P();
        true
    }

    /// Predicts like [`predict`](Self::predict), but fades old measurements with
    /// `P ← A·P·Aᵀ/λ² + Q`.
    ///
    /// ## Arguments
    /// * `lambda` - The fading-memory factor, `0 < λ ≤ 1`; see
    ///   [`ExtendedKalman::predict_tuned_nonlinear`].
    /// * `transition` - Moves the nominal state by one step in place.
    pub fn predict_tuned(&mut self, lambda: T, transition: impl FnOnce(&mut N)) {
        transition(&mut self.nominal);
        self.filter.predict_P_tuned(lambda);
    }
}

impl<N, const STATES: usize, T, A, X, P, Q, PX, TempP>
    ManifoldKalman<N, ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>>
where
    T: MatrixDataType,
    N: Manifold<STATES, T>,
    X: StateVectorMut<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Corrects with a measurement, then moves the error into the nominal state.
    ///
    #[doc = diagram!("manifold-loop.mmd", "correct", "inject")]
    ///
    /// Write the Jacobian `H` of the observation with respect to the error, at the current
    /// nominal state, into `measurement` first.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the nominal state, `h(X̂)`.
    pub fn correct<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
    {
        self.correct_with(measurement, observation, |_, _| {})
    }

    /// Corrects like [`correct`](Self::correct), but adjusts the innovation before it is used.
    ///
    /// `fix` gets the nominal state and the innovation `y = z − h(X̂)`. Use it to wrap an angle,
    /// or to turn `y` into an invariant innovation, e.g. rotate it into the body frame; `R` must
    /// then describe the noise in that frame. The gate and the NIS see the adjusted innovation.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the nominal state.
    /// * `fix` - Adjusts the innovation in place.
    pub fn correct_with<M, F, Fix, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        mut observation: F,
        mut fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
    {
        let nominal = &self.nominal;
        let status = self.filter.correct_nonlinear_with(
            measurement,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
        );

        self.inject(status)
    }

    /// Corrects like [`correct`](Self::correct) with the temporaries borrowed from `scratch`,
    /// see [`ExtendedKalman::correct_nonlinear_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the nominal state.
    pub fn correct_in<M, F, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
    {
        self.correct_with_in(measurement, scratch, observation, |_, _| {})
    }

    /// Corrects like [`correct_with`](Self::correct_with) with the temporaries borrowed from
    /// `scratch`, see [`ExtendedKalman::correct_nonlinear_with_in`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - Writes the measurement predicted from the nominal state.
    /// * `fix` - Adjusts the innovation in place.
    pub fn correct_with_in<M, F, Fix, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        mut observation: F,
        mut fix: Fix,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
    {
        let nominal = &self.nominal;
        let status = self.filter.correct_nonlinear_with_in(
            measurement,
            scratch,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
        );

        self.inject(status)
    }

    /// Corrects with Student-t measurement noise, which limits the pull of outliers, see
    /// [`ExtendedKalman::correct_nonlinear_robust`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the nominal state.
    /// * `workspace` - One `OBSERVATIONS × OBSERVATIONS` scratch matrix.
    /// * `robust` - The noise model and the iteration budget, e.g. `20`.
    pub fn correct_robust<M, F, W, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        workspace: &mut W,
        robust: RobustCorrection<T>,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectRobust<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        W: TemporaryResidualCovarianceInvertedMatrix<OBSERVATIONS, T>,
    {
        self.correct_robust_with(measurement, observation, |_, _| {}, workspace, robust)
    }

    /// Corrects like [`correct_robust`](Self::correct_robust), but adjusts the innovation before
    /// it is used, see [`correct_with`](Self::correct_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - Writes the measurement predicted from the nominal state.
    /// * `fix` - Adjusts the innovation in place.
    /// * `workspace` - One `OBSERVATIONS × OBSERVATIONS` scratch matrix.
    /// * `robust` - The noise model and the iteration budget.
    pub fn correct_robust_with<M, F, Fix, W, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        mut observation: F,
        mut fix: Fix,
        workspace: &mut W,
        robust: RobustCorrection<T>,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectRobust<STATES, OBSERVATIONS, T>,
        F: FnMut(&N, &mut M::ObservationVector),
        Fix: FnMut(&N, &mut [T]),
        W: TemporaryResidualCovarianceInvertedMatrix<OBSERVATIONS, T>,
    {
        let nominal = &self.nominal;
        let status = self.filter.correct_nonlinear_robust_with(
            measurement,
            |_, z| observation(nominal, z),
            |y| fix(nominal, y),
            workspace,
            robust,
        );

        self.inject(status)
    }

    /// Moves the error into the nominal state, resets `P` and zeroes the error, if the
    /// correction with the given status was applied. Returns the status unchanged.
    pub(crate) fn inject(&mut self, status: CorrectionStatus) -> CorrectionStatus {
        if !status.is_applied() {
            return status;
        }

        let delta = take_error(self.filter.state_vector_mut().as_matrix_mut());
        let p = self.filter.estimate_covariance_mut().as_matrix_mut();
        self.nominal.reset_covariance(&delta, p);
        self.nominal.retract(&delta);

        status
    }
}

/// Returns the error `x` and sets it to zero.
#[inline(always)]
pub(super) fn take_error<const STATES: usize, T>(
    x: &mut impl MatrixMut<STATES, 1, T>,
) -> [T; STATES]
where
    T: MatrixDataType,
{
    let delta = core::array::from_fn(|i| x.get_at(i, 0));
    x.set_zero();

    delta
}

/// `P` is the covariance of the error around the nominal state.
impl<N, F, const STATES: usize, T> KalmanFilterEstimateCovariance<STATES, T>
    for ManifoldKalman<N, F>
where
    F: KalmanFilterEstimateCovariance<STATES, T>,
{
    type EstimateCovarianceMatrix = F::EstimateCovarianceMatrix;

    #[inline(always)]
    fn estimate_covariance(&self) -> &Self::EstimateCovarianceMatrix {
        self.filter.estimate_covariance()
    }
}
