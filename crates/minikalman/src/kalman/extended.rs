//! # Extended Kalman Filter

use crate::kalman::process_noise::{ProcessNoiseAdapter, correct_adapting_process_noise};
use crate::kalman::*;
use crate::matrix::MatrixDataType;
use crate::observations::NoiseAdaptation;
use crate::prelude::Matrix;
use core::marker::PhantomData;

/// A builder for a [`ExtendedKalman`] filter instances.
#[allow(clippy::type_complexity)]
pub struct ExtendedKalmanBuilder<A, X, P, Q, PX, TempP> {
    _phantom: (
        PhantomData<A>,
        PhantomData<X>,
        PhantomData<P>,
        PhantomData<Q>,
        PhantomData<PX>,
        PhantomData<TempP>,
    ),
}

impl<A, X, P, Q, PX, TempP> ExtendedKalmanBuilder<A, X, P, Q, PX, TempP> {
    /// Initializes a Kalman filter instance.
    ///
    /// ## Arguments
    /// * `A` - The Jacobian of the state transition matrix (`STATES` × `STATES`).
    /// * `x` - The state vector (`STATES` × `1`).
    /// * `P` - The state covariance matrix (`STATES` × `STATES`).
    /// * `Q` - The direct process noise matrix (`STATES` × `STATES`).
    /// * `predictedX` - The temporary vector for predicted states (`STATES` × `1`).
    /// * `temp_P` - The temporary vector for P calculation (`STATES` × `STATES`).
    ///
    /// ## Example
    ///
    /// ```
    /// # #![allow(non_snake_case)]
    /// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
    /// # use minikalman::*;
    /// use minikalman::regular::RegularKalmanBuilder;
    /// # const NUM_STATES: usize = 3;
    /// # const NUM_CONTROLS: usize = 0;
    /// # const NUM_OBSERVATIONS: usize = 1;
    /// // System buffers.
    /// impl_buffer_x!(mut gravity_x, NUM_STATES, f32, 0.0);
    /// impl_buffer_A!(mut gravity_A, NUM_STATES, f32, 0.0);
    /// impl_buffer_P!(mut gravity_P, NUM_STATES, f32, 0.0);
    /// impl_buffer_Q_direct!(mut gravity_Q, NUM_STATES, f32, 0.0);
    ///
    /// // Filter temporaries.
    /// impl_buffer_temp_x!(mut gravity_temp_x, NUM_STATES, f32, 0.0);
    /// impl_buffer_temp_P!(mut gravity_temp_P, NUM_STATES, f32, 0.0);
    ///
    /// let mut filter = RegularKalmanBuilder::new::<NUM_STATES, f32>(
    ///     gravity_A,
    ///     gravity_x,
    ///     gravity_P,
    ///     gravity_Q,
    ///     gravity_temp_x,
    ///     gravity_temp_P,
    ///  );
    /// # }
    /// ```
    #[allow(non_snake_case, clippy::too_many_arguments, clippy::new_ret_no_self)]
    pub fn new<const STATES: usize, T>(
        A: A,
        x: X,
        P: P,
        Q: Q,
        predicted_x: PX,
        temp_P: TempP,
    ) -> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
    where
        T: MatrixDataType,
        A: StateTransitionMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        PX: PredictedStateEstimateVector<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
    {
        ExtendedKalman::<STATES, T, _, _, _, _, _, _> {
            x,
            A,
            P,
            Q,
            predicted_x,
            temp_P,
            process_noise_adaptation: None,
            _phantom: Default::default(),
        }
    }
}

/// Kalman Filter structure.  See [`ExtendedKalmanBuilder`] for construction.
///
#[doc = diagram!("extended-loop.mmd")]
#[allow(non_snake_case, unused)]
pub struct ExtendedKalman<const STATES: usize, T, A, X, P, Q, PX, TempP> {
    /// State vector.
    x: X,

    /// System matrix. In Extended Kalman Filters, the Jacobian of the system matrix.
    ///
    /// See also [`P`].
    A: A,

    /// Estimation covariance matrix.
    ///
    /// See also [`A`].
    P: P,

    /// Direct process noise matrix.
    ///
    /// See also [`P`].
    Q: Q,

    /// x-sized temporary vector.
    predicted_x: PX,

    /// P-Sized temporary matrix (number of states × number of states).
    ///
    /// A buffer of its own; it never shares memory with a control's `B×Q` temporary.
    temp_P: TempP,

    /// Online adaptation of `Q` from the state corrections; `None` (the default) disables it.
    ///
    /// See [`set_process_noise_adaptation`](Self::set_process_noise_adaptation).
    process_noise_adaptation: Option<ProcessNoiseAdapter<STATES, T, Q>>,

    _phantom: PhantomData<T>,
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
{
    /// Returns the number of states.
    pub const fn states(&self) -> usize {
        STATES
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    X: StateVector<STATES, T>,
{
    /// Gets a reference to the state vector x.
    ///
    /// The state vector represents the internal state of the system at a given time. It contains
    /// all the necessary information to describe the system's current situation.
    #[inline(always)]
    pub fn state_vector(&self) -> &X {
        &self.x
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    X: StateVectorMut<STATES, T>,
{
    /// Gets a reference to the state vector x.
    ///
    /// The state vector represents the internal state of the system at a given time. It contains
    /// all the necessary information to describe the system's current situation.
    #[inline(always)]
    #[doc(alias = "kalman_get_state_vector")]
    pub fn state_vector_mut(&mut self) -> &mut X {
        &mut self.x
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    A: StateTransitionMatrix<STATES, T>,
{
    /// Gets a reference to the state transition matrix A/F, or its Jacobian
    ///
    /// ## Extended Kalman Filters
    /// When updating using [`correct_nonlinear`](Self::correct_nonlinear),
    /// this matrix is treated as the Jacobian of the state transition matrix, i.e. the derivative
    /// of the state transition matrix with respect to the state vector.
    ///
    /// See e.g. [`predict_nonlinear`](Self::predict_nonlinear) for use.
    #[inline(always)]
    #[doc(alias = "system_matrix")]
    #[doc(alias = "system_jacobian_matrix")]
    pub fn state_transition_jacobian(&self) -> &A {
        &self.A
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    A: StateTransitionMatrixMut<STATES, T>,
{
    /// Gets a reference to the state transition matrix A/F, or its Jacobian.
    ///
    /// This matrix describes how the state vector evolves from one time step to the next in the
    /// absence of control inputs. It defines the relationship between the previous state and the
    /// current state, accounting for the inherent dynamics of the system.
    ///
    /// ## Extended Kalman Filters
    /// When updating using [`correct_nonlinear`](Self::correct_nonlinear),
    /// this matrix is treated as the Jacobian of the state transition matrix, i.e. the derivative
    /// of the state transition matrix with respect to the state vector.
    ///
    /// See e.g. [`predict_nonlinear`](Self::predict_nonlinear) for use.
    #[inline(always)]
    #[doc(alias = "system_matrix_mut")]
    #[doc(alias = "system_jacobian_matrix_mut")]
    #[doc(alias = "kalman_get_state_transition")]
    pub fn state_transition_jacobian_mut(&mut self) -> &mut A {
        &mut self.A
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    P: EstimateCovarianceMatrix<STATES, T>,
{
    /// Gets a reference to the system covariance matrix P.
    ///
    /// This matrix represents the uncertainty in the state estimate. It quantifies how much the
    /// state estimate is expected to vary, providing a measure of confidence in the estimate.
    #[inline(always)]
    #[doc(alias = "system_covariance")]
    pub fn estimate_covariance(&self) -> &P {
        &self.P
    }

    /// Gets a mutable reference to the system covariance matrix P.
    ///
    /// This matrix represents the uncertainty in the state estimate. It quantifies how much the
    /// state estimate is expected to vary, providing a measure of confidence in the estimate.
    #[inline(always)]
    #[doc(alias = "system_covariance_mut")]
    #[doc(alias = "kalman_get_system_covariance")]
    pub fn estimate_covariance_mut(&mut self) -> &mut P {
        &mut self.P
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
{
    /// Gets a reference to the direct process noise matrix Q.
    ///
    /// This matrix represents the process noise covariance. It quantifies the uncertainty
    /// introduced by the model dynamics and process variations, providing a measure of
    /// how much the true state is expected to deviate from the predicted state due to
    /// inherent system noise and external influences.
    #[inline(always)]
    pub fn direct_process_noise(&self) -> &Q {
        &self.Q
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
{
    /// Gets a mutable reference to the direct process noise matrix Q.
    ///
    /// This matrix represents the process noise covariance. It quantifies the uncertainty
    /// introduced by the model dynamics and process variations, providing a measure of
    /// how much the true state is expected to deviate from the predicted state due to
    /// inherent system noise and external influences.
    #[inline(always)]
    pub fn direct_process_noise_mut(&mut self) -> &mut Q {
        &mut self.Q
    }

    /// Returns the online adaptation of the process noise `Q`, if enabled with
    /// [`set_process_noise_adaptation`](Self::set_process_noise_adaptation).
    #[inline(always)]
    pub fn process_noise_adaptation(&self) -> Option<NoiseAdaptation<T>>
    where
        T: MatrixDataType,
    {
        self.process_noise_adaptation
            .map(|adapter| adapter.settings())
    }

    /// Enables or disables the online adaptation of the process noise `Q`.
    ///
    /// With `Some`, every applied [`correct_nonlinear`](Self::correct_nonlinear) or
    /// [`correct_nonlinear_with`](Self::correct_nonlinear_with)
    /// replaces `Q` by `α×Q + (1−α)×Δx×Δxᵀ` from the state correction `Δx = x⁺ − x⁻`, then
    /// raises every diagonal entry to at least the floor; `Q` stays symmetric positive
    /// semi-definite. The estimate is unbiased only for a steady state with `A×P⁺×Aᵀ = P⁺`,
    /// e.g. a random walk; otherwise it is biased, and with a steady-state gain it has rank
    /// one along `K`. Corrections with an external gain, recalibrated and predictively
    /// oriented corrections do not adapt `Q`, as for the regular filter. `None` (the default) leaves `Q` untouched.
    ///
    /// See [`NoiseAdaptation`] for the forgetting factor, the method and its limits.
    #[inline(always)]
    pub fn set_process_noise_adaptation(&mut self, adaptation: Option<NoiseAdaptation<T>>)
    where
        T: MatrixDataType,
    {
        self.process_noise_adaptation = adaptation.map(ProcessNoiseAdapter::new);
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
{
    /// Performs a nonlinear state transition only involving the current state.
    ///
    #[doc = diagram!("extended-loop.mmd", "predict")]
    ///
    /// ## Extended Kalman Filters
    /// This function can be used to implement the nonlinear state prediction step of the
    /// Extended Kalman Filter. Since it predicts both the next state and the next
    /// state estimate covariance, it interprets the state transition matrix ("A" or "F") as
    /// the Jacobian of the state transition instead.
    ///
    /// Callers need to use the [`state_transition_jacobian_mut`](Self::state_transition_jacobian_mut) (or external
    /// access to the state transition matrix) to linearize it around the current state.
    ///
    /// The result is not checked: a `NaN` or an infinity from `state_transition`, `A` or `Q`
    /// destroys the estimate. Use [`try_predict_nonlinear`](Self::try_predict_nonlinear) if
    /// your model can produce one.
    ///
    /// ## Arguments
    /// * `state_transition` - An immutable closure that takes the current state and returns the next state.
    ///
    /// ## Example
    /// ```
    /// # #![allow(non_snake_case)]
    /// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
    /// use minikalman::prelude::*;
    /// use minikalman::extended::*;
    /// # const NUM_STATES: usize = 3;
    /// # const NUM_CONTROLS: usize = 0;
    /// # const NUM_OBSERVATIONS: usize = 1;
    /// # // System buffers.
    /// # impl_buffer_x!(mut gravity_x, NUM_STATES, f32, 0.0);
    /// # impl_buffer_A!(mut gravity_A, NUM_STATES, f32, 0.0);
    /// # impl_buffer_P!(mut gravity_P, NUM_STATES, f32, 0.0);
    /// # impl_buffer_Q_direct!(mut gravity_Q, NUM_STATES, f32, 0.0);
    /// #
    /// # // Filter temporaries.
    /// # impl_buffer_temp_x!(mut gravity_temp_x, NUM_STATES, f32, 0.0);
    /// # impl_buffer_temp_P!(mut gravity_temp_P, NUM_STATES, f32, 0.0);
    /// #
    /// # let mut filter = ExtendedKalmanBuilder::new::<NUM_STATES, f32>(
    /// #     gravity_A,
    /// #     gravity_x,
    /// #     gravity_P,
    /// #     gravity_Q,
    /// #     gravity_temp_x,
    /// #     gravity_temp_P,
    /// #  );
    /// #
    /// # // Observation buffers.
    /// # impl_buffer_z!(mut gravity_z, NUM_OBSERVATIONS, f32, 0.0);
    /// # impl_buffer_H!(mut gravity_H, NUM_OBSERVATIONS, NUM_STATES, f32, 0.0);
    /// # impl_buffer_R!(mut gravity_R, NUM_OBSERVATIONS, f32, 0.0);
    /// # impl_buffer_y!(mut gravity_y, NUM_OBSERVATIONS, f32, 0.0);
    /// # impl_buffer_S!(mut gravity_S, NUM_OBSERVATIONS, f32, 0.0);
    /// # impl_buffer_K!(mut gravity_K, NUM_STATES, NUM_OBSERVATIONS, f32, 0.0);
    /// #
    /// # // Observation temporaries.
    /// # impl_buffer_temp_S_inv!(mut gravity_temp_S_inv, NUM_OBSERVATIONS, f32, 0.0);
    /// # impl_buffer_temp_HP!(mut gravity_temp_HP, NUM_OBSERVATIONS, NUM_STATES, f32, 0.0);
    /// # impl_buffer_temp_PHt!(mut gravity_temp_PHt, NUM_STATES, NUM_OBSERVATIONS, f32, 0.0);
    /// # impl_buffer_temp_KHP!(mut gravity_temp_KHP, NUM_STATES, f32, 0.0);
    /// #
    /// # let mut measurement = ExtendedObservationBuilder::new::<NUM_STATES, NUM_OBSERVATIONS, f32>(
    /// #     gravity_H,
    /// #     gravity_z,
    /// #     gravity_R,
    /// #     gravity_y,
    /// #     gravity_S,
    /// #     gravity_K,
    /// #     gravity_temp_S_inv,
    /// #     gravity_temp_HP,
    /// #     gravity_temp_PHt,
    /// #     gravity_temp_KHP,
    /// # );
    /// #
    /// # const REAL_DISTANCE: &[f32] = &[0.0, 0.0, 0.0];
    /// # const OBSERVATION_ERROR: &[f32] = &[0.0, 0.0, 0.0];
    /// #
    /// for t in 0..REAL_DISTANCE.len() {
    ///
    ///     // TODO: update the state Jacobian
    ///
    ///     // Prediction.
    ///     filter.predict_nonlinear(|current, next| {
    ///         // Any arbitrary state transition.
    ///         next[0] = current[0] + current[1].cos();
    ///         next[1] = current[1] + current[1].sin();
    ///     });
    ///
    ///     // Measure ...
    ///     let m = REAL_DISTANCE[t] + OBSERVATION_ERROR[t];
    ///
    ///     // TODO: update the measurement Jacobian
    ///
    ///     // Apply a measurement of the unchanged state.
    ///     filter.correct_nonlinear(&mut measurement, |state, observation| {
    ///         // Any arbitrary observation.
    ///         observation[0] = state[0].cos() * state[1];
    ///     });
    /// }
    /// # }
    /// ```
    pub fn predict_nonlinear<F>(&mut self, state_transition: F)
    where
        X: StateVectorMut<STATES, T>,
        A: StateTransitionMatrix<STATES, T>,
        PX: PredictedStateEstimateVector<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
        T: MatrixDataType,
        F: FnMut(&X, &mut PX),
    {
        // Predict next state using system dynamics
        // x = a(x)
        self.predict_x_nonlinear(state_transition);

        // Predict next covariance using system dynamics and control
        // P = A*P*Aᵀ + Q
        self.predict_P();
    }

    /// Predicts like [`predict_nonlinear`](Self::predict_nonlinear), unless the model produced a
    /// `NaN` or an infinity.
    ///
    /// Returns `false`, leaving the state and the covariance unchanged, if the predicted state,
    /// the Jacobian `A` or the process noise `Q` has an entry that is not finite. The estimate
    /// then still describes the previous time step, so predict over the whole gap next time or
    /// raise `P`.
    ///
    /// An overflow inside `A·P·Aᵀ + Q` of finite values is not detected. The check costs one
    /// subtraction and one comparison per entry. Fixed-point types have no such values, so this
    /// always returns `true` for them.
    ///
    /// ## Arguments
    /// * `state_transition` - Takes the current state and writes the next state.
    ///
    /// ## Example
    /// ```
    /// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
    /// use minikalman::extended::FilterStorage;
    /// use minikalman::prelude::*;
    ///
    /// let mut storage = FilterStorage::<1, f32>::new(0.0);
    /// let mut filter = storage.build();
    /// filter.state_vector_mut().set_row(0, 2.0);
    /// filter.state_transition_jacobian_mut().make_identity();
    ///
    /// // A sensor that feeds the model reports zero.
    /// let divisor = 0.0;
    /// let predicted = filter.try_predict_nonlinear(|x, next| next.set_row(0, x.get_row(0) / divisor));
    ///
    /// assert!(!predicted);
    /// assert_eq!(filter.state_vector().get_row(0), 2.0);
    /// # }
    /// ```
    #[must_use = "the state did not advance if this returns `false`"]
    pub fn try_predict_nonlinear<F>(&mut self, mut state_transition: F) -> bool
    where
        X: StateVectorMut<STATES, T>,
        A: StateTransitionMatrix<STATES, T>,
        PX: PredictedStateEstimateVector<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
        T: MatrixDataType,
        F: FnMut(&X, &mut PX),
    {
        state_transition(&self.x, &mut self.predicted_x);
        if !all_finite(self.predicted_x.as_matrix()) || !self.is_linearization_finite() {
            return false;
        }

        self.predicted_x.as_matrix().copy_to(self.x.as_matrix_mut());
        self.predict_P();
        true
    }

    /// Returns `true` if neither `A` nor `Q` has a `NaN` or infinite entry.
    pub(crate) fn is_linearization_finite(&self) -> bool
    where
        A: StateTransitionMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        T: MatrixDataType,
    {
        all_finite(self.A.as_matrix()) && all_finite(self.Q.as_matrix())
    }

    /// Nonlinear state transformation with a state estimation covariance tuning factor.
    ///
    #[doc = diagram!("extended-loop.mmd", "predict")]
    ///
    /// ## Arguments
    /// * `lambda` - The fading-memory (forgetting) factor, `0 < λ ≤ 1`. `1` is the plain
    ///   prediction; smaller values forget old measurements faster (see below).
    /// * `state_transition` - The nonlinear state transition function.
    ///
    #[doc = include_str!("../../docs/fading-memory.md")]
    ///
    /// ## Extended Kalman Filters
    /// This function can be used to implement the nonlinear state prediction step of the
    /// Extended Kalman Filter. Since it predicts both the next state and the next
    /// state estimate covariance, it interprets the state transition matrix ("A" or "F") as
    /// the Jacobian of the state transition instead.
    ///
    /// Callers need to use the [`state_transition_jacobian_mut`](Self::state_transition_jacobian_mut) (or external
    /// access to the state transition matrix) to linearize it around the current state.
    ///
    /// ## Example
    /// See [`predict_nonlinear`](Self::predict_nonlinear) for an example.
    #[doc(alias = "kalman_predict_tuned")]
    #[doc(alias = "fading_memory")]
    #[doc(alias = "forgetting_factor")]
    pub fn predict_tuned_nonlinear<F>(&mut self, lambda: T, state_transition: F)
    where
        X: StateVectorMut<STATES, T>,
        A: StateTransitionMatrix<STATES, T>,
        PX: PredictedStateEstimateVector<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
        T: MatrixDataType,
        F: FnMut(&X, &mut PX),
    {
        // Predict next state using system dynamics
        // x = a(x)
        self.predict_x_nonlinear(state_transition);

        // Predict next covariance using system dynamics and control
        // P = A*P*Aᵀ * 1/lambda^2
        self.predict_P_tuned(lambda);
    }

    /// Performs the potentially non-linear time update / prediction step of only the state vector
    #[allow(non_snake_case)]
    fn predict_x_nonlinear<F>(&mut self, mut state_transition: F)
    where
        X: StateVectorMut<STATES, T>,
        PX: PredictedStateEstimateVector<STATES, T>,
        T: MatrixDataType,
        F: FnMut(&X, &mut PX),
    {
        state_transition(&self.x, &mut self.predicted_x);

        let x = self.x.as_matrix_mut();
        let x_predicted = self.predicted_x.as_matrix_mut();
        x_predicted.copy_to(x);
    }

    /// Returns `A` and the covariance temporary, which is free between two predictions.
    pub(crate) fn transition_and_temporary(&mut self) -> (&A::Target, &mut TempP::TargetMut)
    where
        A: StateTransitionMatrix<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
    {
        (self.A.as_matrix(), self.temp_P.as_matrix_mut())
    }

    /// Returns the state vector and the estimate covariance, for a correction from outside.
    pub(crate) fn state_and_covariance_mut(&mut self) -> (&mut X::TargetMut, &mut P::TargetMut)
    where
        X: StateVectorMut<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
    {
        (self.x.as_matrix_mut(), self.P.as_matrix_mut())
    }

    /// Predicts the covariance only, `P ← A·P·Aᵀ + Q`.
    #[allow(non_snake_case)]
    #[doc(alias = "kalman_predict_P")]
    pub(crate) fn predict_P(&mut self)
    where
        A: StateTransitionMatrix<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
        T: MatrixDataType,
    {
        crate::kalman::predict_covariance(
            self.A.as_matrix(),
            self.P.as_matrix_mut(),
            self.Q.as_matrix(),
            self.temp_P.as_matrix_mut(),
            None,
        );
    }

    /// Predicts the covariance only, with fading memory, `P ← A·P·Aᵀ/λ² + Q`.
    #[allow(non_snake_case)]
    #[doc(alias = "kalman_predict_Q")]
    pub(crate) fn predict_P_tuned(&mut self, lambda: T)
    where
        A: StateTransitionMatrix<STATES, T>,
        P: EstimateCovarianceMatrix<STATES, T>,
        Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
        TempP: TemporaryStateMatrix<STATES, T>,
        T: MatrixDataType,
    {
        crate::kalman::predict_covariance(
            self.A.as_matrix(),
            self.P.as_matrix_mut(),
            self.Q.as_matrix(),
            self.temp_P.as_matrix_mut(),
            Some(lambda),
        );
    }

    /// Performs the nonlinear measurement update step.
    ///
    #[doc = diagram!("extended-correct.mmd")]
    ///
    /// ## Extended Kalman Filters
    /// This function expects that the Jacobian of the observation transformation function
    /// is correctly set up for the measurement. See [`KalmanFilterObservationTransformationMut`](KalmanFilterObservationTransformationMut::observation_matrix_mut)
    /// for more information.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    pub fn correct_nonlinear<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
    {
        correct_adapting_process_noise(
            self.process_noise_adaptation,
            &mut self.x,
            &mut self.Q,
            |x| measurement.correct_nonlinear(x, &mut self.P, observation),
        )
    }

    /// Performs the nonlinear measurement update step, normalizing the innovation before
    /// it is applied.
    ///
    #[doc = diagram!("extended-correct.mmd")]
    ///
    /// The innovation `y = z - h(x)` is computed by plain subtraction. For measurements that
    /// wrap around, such as a bearing from `atan2`, `fix` can wrap each entry back into range,
    /// e.g. `|y| y[1] = angles::wrap_pi(y[1])` with [`angles::wrap_pi`](crate::angles::wrap_pi).
    ///
    /// ## Extended Kalman Filters
    /// This function expects that the Jacobian of the observation transformation function
    /// is correctly set up for the measurement. See [`KalmanFilterObservationTransformationMut`](KalmanFilterObservationTransformationMut::observation_matrix_mut)
    /// for more information.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_nonlinear_with<M, F, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        correct_adapting_process_noise(
            self.process_noise_adaptation,
            &mut self.x,
            &mut self.Q,
            |x| measurement.correct_nonlinear_with(x, &mut self.P, observation, fix),
        )
    }

    /// Performs the nonlinear measurement update step with the observation's temporaries
    /// borrowed from `scratch`.
    ///
    /// Computes exactly what [`correct_nonlinear`](Self::correct_nonlinear) computes. A lean
    /// observation (see
    /// [`ExtendedObservationBuilder::new_lean`](crate::extended::ExtendedObservationBuilder::new_lean)
    /// or [`LeanObservationStorage`](crate::extended::LeanObservationStorage)) holds no
    /// temporaries, so one [`CorrectionScratch`](crate::extended::CorrectionScratch) sized for
    /// the largest observation serves all of them, one correction after the other.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries, for any `MAX_OBSERVATIONS ≥ OBSERVATIONS`.
    /// * `observation` - The observation function.
    pub fn correct_nonlinear_in<M, F, const OBSERVATIONS: usize, const MAX_OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        scratch: &mut crate::extended::CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
    {
        self.correct_nonlinear_with_in(measurement, scratch, observation, |_| {})
    }

    /// Performs the nonlinear measurement update step with the observation's temporaries
    /// borrowed from `scratch`, normalizing the innovation before it is applied.
    ///
    /// See [`correct_nonlinear_in`](Self::correct_nonlinear_in) and
    /// [`correct_nonlinear_with`](Self::correct_nonlinear_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `scratch` - The temporaries.
    /// * `observation` - The observation function.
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
        scratch: &mut crate::extended::CorrectionScratch<STATES, MAX_OBSERVATIONS, T>,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectIn<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        correct_adapting_process_noise(
            self.process_noise_adaptation,
            &mut self.x,
            &mut self.Q,
            |x| measurement.correct_nonlinear_with_in(x, &mut self.P, scratch, observation, fix),
        )
    }

    /// Performs an outlier-robust nonlinear measurement update step with Student-t
    /// measurement noise.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// A Kalman update with the noise covariance `R/w`, where the weight `w` is fitted to the
    /// innovation by a few variational Bayes iterations (Piché, Särkkä, Hartikainen, IEEE
    /// MLSP 2012). Works for any number of measurements; the Jacobian must be set up at the
    /// prior. See
    /// [`ExtendedObservation::correct_nonlinear_robust_with`](crate::extended::ExtendedObservation::correct_nonlinear_robust_with)
    /// for the linearization, and
    /// [`RegularObservation::correct_robust_with`](crate::regular::RegularObservation::correct_robust_with)
    /// for the update, its status, and when to prefer it over the
    /// [predictively oriented](Self::correct_nonlinear_predictively_oriented) correction.
    ///
    /// The [process noise adaptation](Self::set_process_noise_adaptation) runs on applied
    /// corrections, including [`CorrectionStatus::NotConverged`].
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `workspace` - One `OBSERVATIONS × OBSERVATIONS` scratch matrix.
    /// * `robust` - The noise model and the iteration budget, e.g. `20`.
    pub fn correct_nonlinear_robust<M, F, W, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        workspace: &mut W,
        robust: crate::prelude::RobustCorrection<T>,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectRobust<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        W: TemporaryResidualCovarianceInvertedMatrix<OBSERVATIONS, T>,
    {
        correct_adapting_process_noise(
            self.process_noise_adaptation,
            &mut self.x,
            &mut self.Q,
            |x| {
                measurement.correct_nonlinear_robust(x, &mut self.P, observation, workspace, robust)
            },
        )
    }

    /// Performs an outlier-robust nonlinear measurement update step with Student-t
    /// measurement noise, normalizing the innovation before it is applied.
    ///
    /// See [`correct_nonlinear_robust`](Self::correct_nonlinear_robust) and
    /// [`correct_nonlinear_with`](Self::correct_nonlinear_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `fix` - Normalizes the innovation vector in place.
    /// * `workspace` - One `OBSERVATIONS × OBSERVATIONS` scratch matrix.
    /// * `robust` - The noise model and the iteration budget.
    pub fn correct_nonlinear_robust_with<M, F, N, W, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
        workspace: &mut W,
        robust: crate::prelude::RobustCorrection<T>,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectRobust<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
        W: TemporaryResidualCovarianceInvertedMatrix<OBSERVATIONS, T>,
    {
        correct_adapting_process_noise(
            self.process_noise_adaptation,
            &mut self.x,
            &mut self.Q,
            |x| {
                measurement.correct_nonlinear_robust_with(
                    x,
                    &mut self.P,
                    observation,
                    fix,
                    workspace,
                    robust,
                )
            },
        )
    }

    /// Performs the nonlinear measurement update step with the externally supplied Kalman
    /// gain stored in the measurement, instead of computing it.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// See [`KalmanFilterNonlinearObservationCorrectWithGain`]: the observation matrix must
    /// hold the Jacobian of `observation`, `P` is updated with the Joseph form, the gate is
    /// not evaluated and the NIS is not updated.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement, with its gain set via `kalman_gain_mut`.
    /// * `observation` - The observation function.
    pub fn correct_nonlinear_with_gain<M, F, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectWithGain<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
    {
        measurement.correct_nonlinear_with_gain(&mut self.x, &mut self.P, observation)
    }

    /// Performs the nonlinear measurement update step with the externally supplied Kalman
    /// gain stored in the measurement, normalizing the innovation before it is applied.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// See [`correct_nonlinear_with_gain`](Self::correct_nonlinear_with_gain).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement, with its gain set via `kalman_gain_mut`.
    /// * `observation` - The observation function.
    /// * `fix` - Normalizes the innovation vector `y = z - h(x)` in place.
    pub fn correct_nonlinear_with_gain_with<M, F, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectWithGain<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        measurement.correct_nonlinear_with_gain_with(&mut self.x, &mut self.P, observation, fix)
    }

    /// Performs the nonlinear measurement update step with covariance recalibration.
    ///
    #[doc = diagram!("extended-recalibrated.mmd")]
    ///
    /// The gain and the state update are the same as in
    /// [`correct_nonlinear`](Self::correct_nonlinear). The covariance is then recalibrated
    /// with the observation Jacobian at the updated state, which keeps the filter from
    /// becoming overconfident when the prior is poor; if that would increase the trace of
    /// `P`, the measurement is backed out and [`CorrectionStatus::BackedOut`] is returned.
    /// See [`KalmanFilterNonlinearObservationCorrectRecalibrated`] for the algorithm and the
    /// reference (Jiang, Shi and Moura, Automatica 2026,
    /// [arXiv:2407.05717](https://arxiv.org/abs/2407.05717)).
    ///
    /// ## Extended Kalman Filters
    /// The Jacobian of the observation function must be set up at the current state, as for
    /// [`correct_nonlinear`](Self::correct_nonlinear). `jacobian` is called with the updated
    /// state and overwrites it, so set it up again before the next correction.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `jacobian` - Writes the observation Jacobian at the given state.
    ///
    /// ## Example
    ///
    /// ```
    /// # #[cfg(all(feature = "alloc", any(feature = "std", feature = "libm", feature = "micromath")))] {
    /// use minikalman::extended::builder::KalmanFilterBuilder;
    /// use minikalman::prelude::*;
    ///
    /// let builder = KalmanFilterBuilder::<1, f64>::default();
    /// let mut filter = builder.build();
    /// let mut measurement = builder.observations().build::<1>();
    /// filter.estimate_covariance_mut().make_scalar(1.0);
    /// measurement.measurement_noise_covariance_mut().make_scalar(0.01);
    /// measurement.measurement_vector_mut().set_at(0, 0, 0.5);
    ///
    /// // h(x) = x², linearized at the prior x = 1.
    /// filter.state_vector_mut().set_at(0, 0, 1.0);
    /// measurement.observation_jacobian_matrix_mut().set_at(0, 0, 2.0);
    ///
    /// let status = filter.correct_nonlinear_recalibrated(
    ///     &mut measurement,
    ///     |x, z| z.set_at(0, 0, x.get_at(0, 0).powi(2)),
    ///     |x, h| h.set_at(0, 0, 2.0 * x.get_at(0, 0)),
    /// );
    /// assert_eq!(status, CorrectionStatus::Applied);
    /// # }
    /// ```
    pub fn correct_nonlinear_recalibrated<M, F, J, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        jacobian: J,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectRecalibrated<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        J: FnMut(&X, &mut M::ObservationJacobian),
    {
        measurement.correct_nonlinear_recalibrated(&mut self.x, &mut self.P, observation, jacobian)
    }

    /// Performs the nonlinear measurement update step with covariance recalibration,
    /// normalizing the innovation before it is applied.
    ///
    #[doc = diagram!("extended-recalibrated.mmd")]
    ///
    /// See [`correct_nonlinear_recalibrated`](Self::correct_nonlinear_recalibrated) and
    /// [`correct_nonlinear_with`](Self::correct_nonlinear_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `jacobian` - Writes the observation Jacobian at the given state.
    /// * `fix` - Normalizes the innovation vector in place.
    pub fn correct_nonlinear_recalibrated_with<M, F, J, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        jacobian: J,
        fix: N,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectRecalibrated<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        J: FnMut(&X, &mut M::ObservationJacobian),
        N: FnMut(&mut [T]),
    {
        measurement.correct_nonlinear_recalibrated_with(
            &mut self.x,
            &mut self.P,
            observation,
            jacobian,
            fix,
        )
    }

    /// Performs the predictively oriented (PrO) measurement update step with the observation
    /// linearized at the current state.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// See
    /// [`ExtendedObservation::correct_nonlinear_predictively_oriented`](crate::extended::ExtendedObservation::correct_nonlinear_predictively_oriented)
    /// for the algorithm, and
    /// [`RegularObservation::correct_predictively_oriented`](crate::regular::RegularObservation::correct_predictively_oriented)
    /// for the objective, its cost, and when it helps. Only scalar observations support it.
    ///
    /// ## Extended Kalman Filters
    /// The Jacobian of the observation function must be set up at the current state, as for
    /// [`correct_nonlinear`](Self::correct_nonlinear).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `max_iterations` - The budget of Newton steps for the stationarity condition, e.g. `20`.
    ///
    /// ## Example
    ///
    /// ```
    /// # #[cfg(all(feature = "alloc", any(feature = "std", feature = "libm", feature = "micromath")))] {
    /// use minikalman::extended::builder::KalmanFilterBuilder;
    /// use minikalman::prelude::*;
    ///
    /// let builder = KalmanFilterBuilder::<1, f64>::default();
    /// let mut filter = builder.build();
    /// let mut measurement = builder.observations().build::<1>();
    /// filter.estimate_covariance_mut().make_scalar(1.0);
    /// measurement.measurement_noise_covariance_mut().make_scalar(0.01);
    /// measurement.measurement_vector_mut().set_at(0, 0, 0.5);
    ///
    /// // h(x) = x², linearized at the prior x = 1.
    /// filter.state_vector_mut().set_at(0, 0, 1.0);
    /// measurement.observation_jacobian_matrix_mut().set_at(0, 0, 2.0);
    ///
    /// let status = filter.correct_nonlinear_predictively_oriented(
    ///     &mut measurement,
    ///     |x, z| z.set_at(0, 0, x.get_at(0, 0).powi(2)),
    ///     20,
    /// );
    /// assert_eq!(status, CorrectionStatus::Applied);
    /// # }
    /// ```
    pub fn correct_nonlinear_predictively_oriented<M, F>(
        &mut self,
        measurement: &mut M,
        observation: F,
        max_iterations: usize,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectPredictivelyOriented<STATES, T>,
        F: FnMut(&X, &mut M::ObservationVector),
    {
        measurement.correct_nonlinear_predictively_oriented(
            &mut self.x,
            &mut self.P,
            observation,
            max_iterations,
        )
    }

    /// Performs the predictively oriented (PrO) measurement update step with the observation
    /// linearized at the current state, normalizing the innovation before it is applied.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// See [`correct_nonlinear_predictively_oriented`](Self::correct_nonlinear_predictively_oriented)
    /// and [`correct_nonlinear_with`](Self::correct_nonlinear_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `fix` - Normalizes the innovation vector `y = z - h(x)` in place.
    /// * `max_iterations` - The budget of Newton steps for the stationarity condition, e.g. `20`.
    pub fn correct_nonlinear_predictively_oriented_with<M, F, N>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
        max_iterations: usize,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectPredictivelyOriented<STATES, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        measurement.correct_nonlinear_predictively_oriented_with(
            &mut self.x,
            &mut self.P,
            observation,
            fix,
            max_iterations,
        )
    }

    /// Performs the predictively oriented (PrO) measurement update step, relinearizing the
    /// observation at the PrO mean in iterated-EKF style.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// See
    /// [`ExtendedObservation::correct_nonlinear_predictively_oriented_iterated`](crate::extended::ExtendedObservation::correct_nonlinear_predictively_oriented_iterated)
    /// for the algorithm and its limits. Only scalar observations support it.
    ///
    /// ## Extended Kalman Filters
    /// The Jacobian of the observation function must be set up at the current state, as for
    /// [`correct_nonlinear`](Self::correct_nonlinear). `jacobian` overwrites it at every new
    /// linearization point, so set it up again before the next correction.
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `jacobian` - Writes the observation Jacobian at the given state.
    /// * `relinearizations` - The number of relinearization rounds, e.g. `3`.
    /// * `max_iterations` - The budget of Newton steps for each stationarity condition, e.g. `20`.
    ///
    /// ## Example
    ///
    /// ```
    /// # #[cfg(all(feature = "alloc", any(feature = "std", feature = "libm", feature = "micromath")))] {
    /// use minikalman::extended::builder::KalmanFilterBuilder;
    /// use minikalman::prelude::*;
    ///
    /// let builder = KalmanFilterBuilder::<1, f64>::default();
    /// let mut filter = builder.build();
    /// let mut measurement = builder.observations().build::<1>();
    /// filter.estimate_covariance_mut().make_scalar(1.0);
    /// measurement.measurement_noise_covariance_mut().make_scalar(0.01);
    /// measurement.measurement_vector_mut().set_at(0, 0, 0.5);
    ///
    /// // h(x) = x², linearized at the prior x = 1, then at the PrO mean.
    /// filter.state_vector_mut().set_at(0, 0, 1.0);
    /// measurement.observation_jacobian_matrix_mut().set_at(0, 0, 2.0);
    ///
    /// let status = filter.correct_nonlinear_predictively_oriented_iterated(
    ///     &mut measurement,
    ///     |x, z| z.set_at(0, 0, x.get_at(0, 0).powi(2)),
    ///     |x, h| h.set_at(0, 0, 2.0 * x.get_at(0, 0)),
    ///     3,
    ///     20,
    /// );
    /// assert_eq!(status, CorrectionStatus::Applied);
    /// # }
    /// ```
    pub fn correct_nonlinear_predictively_oriented_iterated<M, F, J>(
        &mut self,
        measurement: &mut M,
        observation: F,
        jacobian: J,
        relinearizations: usize,
        max_iterations: usize,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectPredictivelyOriented<STATES, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        J: FnMut(&X, &mut M::ObservationJacobian),
    {
        measurement.correct_nonlinear_predictively_oriented_iterated(
            &mut self.x,
            &mut self.P,
            observation,
            jacobian,
            relinearizations,
            max_iterations,
        )
    }

    /// Performs the predictively oriented (PrO) measurement update step, relinearizing the
    /// observation at the PrO mean and normalizing every innovation before it is used.
    ///
    #[doc = diagram!("extended-loop.mmd", "correct")]
    ///
    /// See
    /// [`correct_nonlinear_predictively_oriented_iterated`](Self::correct_nonlinear_predictively_oriented_iterated)
    /// and [`correct_nonlinear_with`](Self::correct_nonlinear_with).
    ///
    /// ## Arguments
    /// * `measurement` - The measurement.
    /// * `observation` - The observation function.
    /// * `jacobian` - Writes the observation Jacobian at the given state.
    /// * `fix` - Normalizes the innovation vector `y = z - h(m)` in place.
    /// * `relinearizations` - The number of relinearization rounds, e.g. `3`.
    /// * `max_iterations` - The budget of Newton steps for each stationarity condition, e.g. `20`.
    pub fn correct_nonlinear_predictively_oriented_iterated_with<M, F, J, N>(
        &mut self,
        measurement: &mut M,
        observation: F,
        jacobian: J,
        fix: N,
        relinearizations: usize,
        max_iterations: usize,
    ) -> CorrectionStatus
    where
        P: EstimateCovarianceMatrix<STATES, T>,
        X: StateVectorMut<STATES, T>,
        T: MatrixDataType,
        M: KalmanFilterNonlinearObservationCorrectPredictivelyOriented<STATES, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        J: FnMut(&X, &mut M::ObservationJacobian),
        N: FnMut(&mut [T]),
    {
        measurement.correct_nonlinear_predictively_oriented_iterated_with(
            &mut self.x,
            &mut self.P,
            observation,
            jacobian,
            fix,
            relinearizations,
            max_iterations,
        )
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterNumStates<STATES>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
{
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterStateVector<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    X: StateVector<STATES, T>,
{
    type StateVector = X;

    #[inline(always)]
    fn state_vector(&self) -> &Self::StateVector {
        self.state_vector()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterStateVectorMut<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    X: StateVectorMut<STATES, T>,
{
    type StateVectorMut = X;

    #[inline(always)]
    fn state_vector_mut(&mut self) -> &mut Self::StateVectorMut {
        self.state_vector_mut()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> ExtendedKalmanFilterStateTransition<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    A: StateTransitionMatrix<STATES, T>,
{
    type StateTransitionMatrix = A;

    #[inline(always)]
    fn state_transition_jacobian(&self) -> &Self::StateTransitionMatrix {
        self.state_transition_jacobian()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    ExtendedKalmanFilterStateTransitionMut<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    A: StateTransitionMatrixMut<STATES, T>,
{
    type StateTransitionMatrixMut = A;

    #[inline(always)]
    fn state_transition_jacobian_mut(&mut self) -> &mut Self::StateTransitionMatrixMut {
        self.state_transition_jacobian_mut()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterEstimateCovariance<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    P: EstimateCovarianceMatrix<STATES, T>,
{
    type EstimateCovarianceMatrix = P;

    #[inline(always)]
    fn estimate_covariance(&self) -> &Self::EstimateCovarianceMatrix {
        self.estimate_covariance()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterEstimateCovarianceMut<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    P: EstimateCovarianceMatrix<STATES, T>,
{
    type EstimateCovarianceMatrixMut = P;

    #[inline(always)]
    fn estimate_covariance_mut(&mut self) -> &mut Self::EstimateCovarianceMatrixMut {
        self.estimate_covariance_mut()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP>
    KalmanFilterDirectProcessNoiseCovariance<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
{
    type ProcessNoiseCovarianceMatrix = Q;

    #[inline(always)]
    fn direct_process_noise(&self) -> &Self::ProcessNoiseCovarianceMatrix {
        self.direct_process_noise()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterDirectProcessNoiseMut<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    Q: DirectProcessNoiseCovarianceMatrixMut<STATES, T>,
{
    type ProcessNoiseCovarianceMatrixMut = Q;

    #[inline(always)]
    fn direct_process_noise_mut(&mut self) -> &mut Self::ProcessNoiseCovarianceMatrixMut {
        self.direct_process_noise_mut()
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterNonlinearPredict<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    X: StateVectorMut<STATES, T>,
    A: StateTransitionMatrix<STATES, T>,
    PX: PredictedStateEstimateVector<STATES, T>,
    P: EstimateCovarianceMatrix<STATES, T>,
    Q: DirectProcessNoiseCovarianceMatrix<STATES, T>,
    TempP: TemporaryStateMatrix<STATES, T>,
    T: MatrixDataType,
{
    type NextStateVector = PX;

    #[inline(always)]
    fn predict_nonlinear<F>(&mut self, state_transition: F)
    where
        F: FnMut(&X, &mut Self::NextStateVector),
    {
        self.predict_nonlinear(state_transition)
    }
}

impl<const STATES: usize, T, A, X, P, Q, PX, TempP> KalmanFilterNonlinearUpdate<STATES, T>
    for ExtendedKalman<STATES, T, A, X, P, Q, PX, TempP>
where
    P: EstimateCovarianceMatrix<STATES, T>,
    X: StateVectorMut<STATES, T>,
    T: MatrixDataType,
{
    #[inline(always)]
    fn correct_nonlinear_with<M, F, N, const OBSERVATIONS: usize>(
        &mut self,
        measurement: &mut M,
        observation: F,
        fix: N,
    ) -> CorrectionStatus
    where
        M: KalmanFilterNonlinearObservationCorrectFilter<STATES, OBSERVATIONS, T>,
        F: FnMut(&X, &mut M::ObservationVector),
        N: FnMut(&mut [T]),
    {
        self.correct_nonlinear_with(measurement, observation, fix)
    }
}

#[cfg(all(test, any(feature = "std", feature = "libm", feature = "micromath")))]
mod tests {
    use super::*;
    use crate::prelude::{AsMatrix, AsMatrixMut, MatrixMut};
    use crate::test_dummies::make_dummy_filter_ekf;

    fn trait_impl<const STATES: usize, T, K>(mut filter: K) -> K
    where
        K: ExtendedKalmanFilter<STATES, T> + ExtendedKalmanFilterStateTransitionMut<STATES, T>,
        T: Copy,
    {
        assert_eq!(filter.states(), STATES);

        let test_fn = || 42;

        let mut temp = 0;
        let mut test_fn_mut = || {
            temp += 0;
            42
        };

        let _vec = filter.state_vector();
        let _vec = filter.state_vector_mut();
        let _ = filter.state_vector().as_matrix().inspect(|_vec| test_fn());
        let _ = filter
            .state_vector_mut()
            .as_matrix()
            .inspect(|_vec| test_fn_mut());
        filter
            .state_vector_mut()
            .as_matrix_mut()
            .apply(|_vec| test_fn());
        filter
            .state_vector_mut()
            .as_matrix_mut()
            .apply(|_vec| test_fn_mut());

        let _mat = filter.state_transition_jacobian();
        let _mat = filter.state_transition_jacobian_mut();
        let _ = filter
            .state_transition_jacobian()
            .as_matrix()
            .inspect(|_mat| test_fn());
        let _ = filter
            .state_transition_jacobian_mut()
            .as_matrix()
            .inspect(|_mat| test_fn_mut());
        filter
            .state_transition_jacobian_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn());
        filter
            .state_transition_jacobian_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn_mut());

        let _mat = filter.estimate_covariance();
        let _mat = filter.estimate_covariance_mut();
        let _ = filter
            .estimate_covariance()
            .as_matrix()
            .inspect(|_mat| test_fn());
        let _ = filter
            .estimate_covariance_mut()
            .as_matrix()
            .inspect(|_mat| test_fn_mut());
        filter
            .estimate_covariance_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn());
        filter
            .estimate_covariance_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn_mut());

        filter.predict_nonlinear(|state, next| state.as_matrix().copy_to(next.as_matrix_mut()));

        filter
    }

    #[test]
    fn builder_simple() {
        let filter = make_dummy_filter_ekf();

        let mut filter = trait_impl(filter);
        assert_eq!(filter.states(), 3);

        let test_fn = || 42;

        let mut temp = 0;
        let mut test_fn_mut = || {
            temp += 0;
            42
        };

        let _vec = filter.state_vector();
        let _vec = filter.state_vector_mut();
        let _ = filter.state_vector().as_matrix().inspect(|_vec| test_fn());
        let _ = filter
            .state_vector_mut()
            .as_matrix()
            .inspect(|_vec| test_fn_mut());
        filter
            .state_vector_mut()
            .as_matrix_mut()
            .apply(|_vec| test_fn());
        filter
            .state_vector_mut()
            .as_matrix_mut()
            .apply(|_vec| test_fn_mut());

        let _mat = filter.state_transition_jacobian();
        let _mat = filter.state_transition_jacobian_mut();
        let _ = filter
            .state_transition_jacobian()
            .as_matrix()
            .inspect(|_mat| test_fn());
        let _ = filter
            .state_transition_jacobian_mut()
            .as_matrix()
            .inspect(|_mat| test_fn_mut());
        filter
            .state_transition_jacobian_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn());
        filter
            .state_transition_jacobian_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn_mut());

        let _mat = filter.estimate_covariance();
        let _mat = filter.estimate_covariance_mut();
        let _ = filter
            .estimate_covariance()
            .as_matrix()
            .inspect(|_mat| test_fn());
        let _ = filter
            .estimate_covariance_mut()
            .as_matrix()
            .inspect(|_mat| test_fn_mut());
        filter
            .estimate_covariance_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn());
        filter
            .estimate_covariance_mut()
            .as_matrix_mut()
            .apply(|_mat| test_fn_mut());

        filter.predict_nonlinear(|state, next| state.as_matrix().copy_to(next.as_matrix_mut()));
    }

    #[test]
    #[cfg(feature = "alloc")]
    fn test_nonlinear() {
        use crate::prelude::*;
        use assert_float_eq::*;

        let mut example = crate::test_filter::create_test_filter_ekf(1.0);

        // The estimate covariance still is scalar.
        assert!(
            example
                .filter
                .estimate_covariance()
                .inspect(|mat| (0..3).into_iter().all(|i| { mat.get_at(i, i) == 0.1 }))
        );

        // Trivial state progression.
        for _ in 0..5 {
            // Direct call.
            example.filter.predict_nonlinear(|current, next| {
                current.copy_to(next);
            });

            // Call via trait.
            KalmanFilterNonlinearPredict::predict_nonlinear(
                &mut example.filter,
                |current, next| {
                    current.copy_to(next);
                },
            );
        }

        // All states are zero.
        assert!(
            example
                .filter
                .state_vector()
                .as_ref()
                .iter()
                .all(|&x| x == 0.0)
        );

        // The estimate covariance has changed.
        example.filter.estimate_covariance().inspect(|mat| {
            assert_f32_near!(mat.get_at(0, 0), 260.1);
            assert_f32_near!(mat.get_at(1, 1), 10.1);
            assert_f32_near!(mat.get_at(2, 2), 0.1);
        });

        // The measurement is zero.
        example
            .measurement
            .measurement_vector_mut()
            .set_at(0, 0, 0.0);

        // Apply a measurement of the unchanged state.
        example
            .filter
            .correct_nonlinear(&mut example.measurement, |state, observation| {
                observation[0] = state[0].sin();
                observation[1] = state[0] * state[1];
            });

        // All states are still zero.
        assert!(
            example
                .filter
                .state_vector()
                .as_ref()
                .iter()
                .all(|&x| x == 0.0)
        );

        // The estimate covariance has improved.
        example.filter.estimate_covariance().inspect(|mat| {
            assert!(mat.get_at(0, 0) < 1.0);
            assert!(mat.get_at(1, 1) < 0.2);
            assert!(mat.get_at(2, 2) < 0.01);
        });

        // Predict again.
        example
            .filter
            .predict_tuned_nonlinear(0.2, |current, next| {
                next[0] = current[0] + current[1].cos();
                next[1] = current[1] + current[1].sin();
            });

        // Apply a measurement through the trait
        KalmanFilterNonlinearUpdate::correct_nonlinear(
            &mut example.filter,
            &mut example.measurement,
            |state, observation| {
                observation[0] = state[0].sin();
                observation[1] = state[0] * state[1];
            },
        );
    }
}
