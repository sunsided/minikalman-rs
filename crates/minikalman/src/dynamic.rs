//! # Runtime-Sized Filter
//!
//! [`DynamicKalman`] is a linear Kalman filter whose number of states is a runtime value. It
//! allocates nothing: all matrices live in one slice that the caller provides, so you still decide
//! where the memory is and how large it can get.
//!
//! Every other filter of this crate has its size in its type. Prefer those when you know the size at
//! compile time: they are faster, and the compiler checks the shapes.
//!
//! ## When to use it
//!
//! It fits when the model decides the size, and the size varies a lot: the seasonal period of a time
//! series, the order of a model that you are still selecting, or a configuration file. If the sizes
//! have a known maximum, two other ways work too:
//!
//! | | speed | code size |
//! |---|---|---|
//! | One compiled filter per size, chosen with `match` | best | grows with every size |
//! | One filter of the largest size, unused states zero | that of the largest size | one filter |
//! | `DynamicKalman` | mostly slower than a compiled filter of the same size | one filter |
//!
//! For the second one, set the rows and columns of the unused states in `A`, `Q`, `P` and `H` to zero.
//! They then stay zero, and the other states behave as in a small filter. This is the simplest way if
//! the sizes are close together, such as ARMA models of order 1 to 4. It is wasteful if they are not:
//! the cost of a prediction grows with the cube of the size.
//!
//! How much slower `DynamicKalman` is depends on the optimization level. Instructions per prediction
//! on a Cortex-M4F in `f32`, compared with a compiled filter: 1.9 times as many for two states and
//! about the same from four states on at `opt-level = "s"`, but 3 to 5 times as many at
//! `opt-level = 3`, where the compiler unrolls the loops of a known size.
//!
//! ## Measurements
//!
//! [`correct_scalar`](DynamicKalman::correct_scalar) takes one measured value, as a row of `H`. For a
//! sensor with several values whose noise is independent, you can call it once per value. The result
//! is the same as that of one correction with all of them, but the [gate](DynamicKalman::set_gate)
//! decides about each value on its own.
//!
//! [`correct`](DynamicKalman::correct) takes all `m` values of a measurement at once, with a full
//! noise covariance `R`. Use it if the noise of the values is correlated, or if the gate must accept
//! or reject the measurement as a whole. It needs a scratch slice of [`scratch_len`] values, which
//! several sensors can share.
//!
//! ## Example
//!
//! A constant-velocity model, with the size as a variable:
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::dynamic::{DynamicKalman, workspace_len};
//!
//! // Room for up to four states.
//! let mut workspace = [0.0_f32; workspace_len(4)];
//!
//! let n = 2;
//! let mut filter = DynamicKalman::new(n, &mut workspace).expect("the workspace is large enough");
//!
//! // Matrices are row-major slices of n × n values.
//! filter.state_transition_mut().copy_from_slice(&[1.0, 0.1, 0.0, 1.0]);
//! filter.process_noise_mut().copy_from_slice(&[0.0, 0.0, 0.0, 0.01]);
//! filter.estimate_covariance_mut().copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
//!
//! for k in 1..=100 {
//!     let position = 0.2 * k as f32;
//!     filter.predict();
//!     assert!(filter.correct_scalar(&[1.0, 0.0], position, 0.1).is_applied());
//! }
//!
//! // 0.2 per step of 0.1 seconds.
//! assert!((filter.state_vector()[1] - 2.0).abs() < 0.05);
//! # }
//! ```

use crate::kalman::CorrectionStatus;
use crate::matrix::triangular::is_finite;
use crate::matrix::{Logarithm, MatrixData, MatrixDataType};
use crate::observations::innovation_factor::is_number;

/// Returns the number of values a [`DynamicKalman`] with `states` states needs as its workspace,
/// `4·n² + 2·n`.
///
/// This is a `const fn`, so it can size an array for the largest filter you expect. It grows with
/// `states`, so a workspace for the largest filter fits all smaller ones.
#[must_use]
pub const fn workspace_len(states: usize) -> usize {
    4 * states * states + 2 * states
}

/// Returns the number of values that [`DynamicKalman::correct`] needs as its scratch for a filter with
/// `states = n` and a measurement of `measurements = m` values, `m·n + m² + m`.
///
/// This is a `const fn`, so it can size an array. It grows with both arguments, so a scratch for the
/// largest filter and the largest measurement fits all smaller ones.
#[must_use]
pub const fn scratch_len(states: usize, measurements: usize) -> usize {
    measurements * (states + measurements + 1)
}

/// A linear Kalman filter whose number of states `n` is a runtime value.
///
/// See the [module documentation](self) for when to use it. All matrices are row-major slices of
/// `n × n` values, so entry `(i, j)` is at index `i * n + j`.
#[allow(non_snake_case)]
pub struct DynamicKalman<'a, T> {
    /// The number of states `n`, at least one.
    states: usize,

    /// State vector (`n` values).
    x: &'a mut [T],

    /// State transition matrix (`n × n`).
    A: &'a mut [T],

    /// Estimate covariance (`n × n`), symmetric.
    P: &'a mut [T],

    /// Process noise covariance (`n × n`), symmetric.
    Q: &'a mut [T],

    /// Scratch matrix (`n × n`): `A×P` in a prediction, the gain in its first row in a correction.
    temp_P: &'a mut [T],

    /// Scratch vector (`n` values): `A×x` in a prediction, `P×hᵀ` in a correction.
    temp_x: &'a mut [T],

    /// The NIS gate, or `None` to accept every measurement.
    gate: Option<T>,

    /// The NIS of the last correction with a positive definite innovation covariance.
    nis: T,

    /// The determinant of the innovation covariance of the last correction, divided by
    /// `4^determinant_exponent`. For one measured value, this is its innovation variance `s`. Zero
    /// before the first correction.
    determinant: T,

    /// The power of four that was taken out of `determinant`, so that it neither overflows nor
    /// underflows for many values. Zero for one value.
    determinant_exponent: i32,

    /// The number of values of the last measurement.
    measurements: usize,
}

impl<'a, T> DynamicKalman<'a, T>
where
    T: MatrixDataType,
{
    /// Creates a filter with `states` states in `workspace`, or returns `None` if `states` is zero or
    /// `workspace` holds fewer than [`workspace_len(states)`](workspace_len) values.
    ///
    /// Sets the state and all matrices to zero, so a workspace can be used again for the next model.
    /// Values beyond the needed length are not touched.
    #[must_use]
    #[allow(non_snake_case)]
    pub fn new(states: usize, workspace: &'a mut [T]) -> Option<Self> {
        // `workspace_len` with checks, because a size that overflows must not look small.
        let square = states.checked_mul(states)?;
        let len = square.checked_mul(4)?.checked_add(states.checked_mul(2)?)?;
        if states == 0 || workspace.len() < len {
            return None;
        }

        let workspace = &mut workspace[..len];
        workspace.fill(T::zero());

        let (x, rest) = workspace.split_at_mut(states);
        let (temp_x, rest) = rest.split_at_mut(states);
        let (A, rest) = rest.split_at_mut(square);
        let (P, rest) = rest.split_at_mut(square);
        let (Q, temp_P) = rest.split_at_mut(square);

        Some(Self {
            states,
            x,
            A,
            P,
            Q,
            temp_P,
            temp_x,
            gate: None,
            nis: T::zero(),
            determinant: T::zero(),
            determinant_exponent: 0,
            measurements: 1,
        })
    }

    /// Returns the number of states `n`.
    #[must_use]
    pub fn states(&self) -> usize {
        self.states
    }

    /// Returns the state estimate `x` (`n` values).
    #[must_use]
    pub fn state_vector(&self) -> &[T] {
        self.x
    }

    /// Returns the state estimate `x` (`n` values) for writing, e.g. to set the initial state or to
    /// add a control input after [`predict`](Self::predict).
    pub fn state_vector_mut(&mut self) -> &mut [T] {
        self.x
    }

    /// Returns the state transition matrix `A` (`n × n`).
    #[must_use]
    pub fn state_transition(&self) -> &[T] {
        self.A
    }

    /// Returns the state transition matrix `A` (`n × n`) for writing.
    pub fn state_transition_mut(&mut self) -> &mut [T] {
        self.A
    }

    /// Returns the estimate covariance `P` (`n × n`).
    #[must_use]
    pub fn estimate_covariance(&self) -> &[T] {
        self.P
    }

    /// Returns the estimate covariance `P` (`n × n`) for writing. Keep it symmetric.
    pub fn estimate_covariance_mut(&mut self) -> &mut [T] {
        self.P
    }

    /// Returns the process noise covariance `Q` (`n × n`).
    #[must_use]
    pub fn process_noise(&self) -> &[T] {
        self.Q
    }

    /// Returns the process noise covariance `Q` (`n × n`) for writing. Keep it symmetric.
    pub fn process_noise_mut(&mut self) -> &mut [T] {
        self.Q
    }

    /// Returns the gate set by [`set_gate`](Self::set_gate).
    #[must_use]
    pub fn gate(&self) -> Option<T> {
        self.gate
    }

    /// Sets an innovation gate: a correction whose [normalized innovation squared](Self::nis)
    /// exceeds `threshold` is skipped and leaves the state and covariance unchanged.
    ///
    /// A value of `6.63` rejects about 1 % of the measurements of a consistent filter (chi-square
    /// with one degree of freedom). [`correct`](Self::correct) compares the NIS of the whole
    /// measurement, so use the quantile for its `m` degrees of freedom there, e.g. `9.21` for two.
    /// `None`, the default, disables the gate.
    pub fn set_gate(&mut self, threshold: Option<T>) {
        self.gate = threshold;
    }

    /// Returns the normalized innovation squared `yᵀ×S⁻¹×y` of the last correction, with the innovation
    /// `y = z − H×x` and its covariance `S = H×P×Hᵀ + R`. For one value, this is `y²/s`.
    ///
    /// For a consistent filter it averages to the number of values. A [gated](Self::set_gate)
    /// correction also sets it. One whose `S` is not positive definite keeps the previous value. It is
    /// zero before the first correction.
    #[must_use]
    pub fn nis(&self) -> T {
        self.nis
    }

    /// Returns the Gaussian log-likelihood of the last measurement with `m` values,
    /// `−½·(m·ln 2π + ln det S + yᵀ×S⁻¹×y)`.
    ///
    /// The sum over all corrections of a run is the log-likelihood of the measurements under the
    /// model, which compares models of different size (see
    /// [Likelihood of a Model](crate#likelihood-of-a-model)). It is also set by a
    /// [gated](Self::set_gate) correction. It is `NaN` if `S` was not positive definite, and
    /// before the first correction.
    ///
    /// Only for `f32` and `f64` with a float backend, see [`Logarithm`]. For an own number type that
    /// keeps [`SQUARE_ROOT_FREE_GAIN`](MatrixDataType::SQUARE_ROOT_FREE_GAIN) at `false`, it is `NaN`
    /// after [`correct`](Self::correct).
    #[must_use]
    pub fn log_likelihood(&self) -> T
    where
        T: Logarithm,
    {
        let determinant = [self.determinant];
        let determinant = MatrixData::new_ref::<1, 1, T>(&determinant);
        let one_value = crate::observations::log_likelihood(&determinant, self.nis);
        if self.measurements == 1 && self.determinant_exponent == 0 {
            return one_value;
        }

        // The terms that `one_value` leaves out: ln 2π for the other values and the scale of det S.
        let others = float::<T>(self.measurements as f64 - 1.0);
        let exponent = float::<T>(f64::from(self.determinant_exponent));
        let ln_two_pi = float::<T>(1.837_877_066_409_345_5);
        let two = T::one() + T::one();

        one_value - (others * ln_two_pi / two + exponent * two.logarithm())
    }

    /// Performs the time update: `x ← A×x` and `P ← A×P×Aᵀ + Q`.
    ///
    /// For a control input, add `B×u` to [`state_vector_mut`](Self::state_vector_mut) afterwards.
    pub fn predict(&mut self) {
        let n = self.states;

        for (predicted, a) in self.temp_x.iter_mut().zip(self.A.chunks_exact(n)) {
            *predicted = dot(a, self.x);
        }
        self.x.copy_from_slice(self.temp_x);

        // A×P, one row at a time, so that the inner loop runs over contiguous values.
        for (row, a) in self.temp_P.chunks_exact_mut(n).zip(self.A.chunks_exact(n)) {
            row.fill(T::zero());
            for (&a_ik, p_k) in a.iter().zip(self.P.chunks_exact(n)) {
                for (total, &p_kj) in row.iter_mut().zip(p_k) {
                    *total += a_ik * p_kj;
                }
            }
        }

        for i in 0..n {
            let row = &self.temp_P[i * n..(i + 1) * n];
            for (j, a) in self.A.chunks_exact(n).enumerate().take(i + 1) {
                let value = dot(row, a) + self.Q[i * n + j];
                set_symmetric(self.P, n, i, j, value);
            }
        }
    }

    /// Performs the time update for a companion transition in `O(n²)` instead of `O(n³)`.
    ///
    /// The transition has `coefficients` as its first column, ones above the diagonal and zeros
    /// everywhere else, as in the state-space form of an ARMA model. See
    /// [`RegularKalman::predict_companion`](crate::regular::RegularKalman::predict_companion) for the
    /// matrix and the ARMA setup. The filter's own [transition](Self::state_transition) is neither read
    /// nor written.
    ///
    /// # Panics
    ///
    /// Panics if `coefficients` does not have `n` values.
    #[doc(alias = "arma")]
    pub fn predict_companion(&mut self, coefficients: &[T]) {
        let n = self.states;
        assert_eq!(coefficients.len(), n, "one coefficient per state");

        // Row i of A×M is φᵢ times row 0 of M plus row i + 1 of M.
        let first = self.x[0];
        for (i, &phi) in coefficients.iter().enumerate() {
            let next = self.x.get(i + 1).copied().unwrap_or_else(T::zero);
            self.x[i] = phi * first + next;
        }

        for (i, &phi) in coefficients.iter().enumerate() {
            for j in 0..n {
                let next = self.P.get((i + 1) * n + j).copied();
                self.temp_P[i * n + j] = phi * self.P[j] + next.unwrap_or_else(T::zero);
            }
        }

        // The same for the columns of (A×P)×Aᵀ.
        for i in 0..n {
            let row = &self.temp_P[i * n..(i + 1) * n];
            for (j, &phi) in coefficients.iter().enumerate().take(i + 1) {
                let next = row.get(j + 1).copied().unwrap_or_else(T::zero);
                let value = row[0] * phi + next + self.Q[i * n + j];
                set_symmetric(self.P, n, i, j, value);
            }
        }
    }

    /// Corrects the estimate with one measurement `z = h×x + v`, where `v` has the variance `r`.
    ///
    /// Uses the Joseph form of the covariance update, as the other filters do by default, and costs
    /// `O(n²)`. For several independent measurements at the same time, call it once for each.
    ///
    /// ## Arguments
    /// * `h` - The row of the observation matrix (`n` values).
    /// * `z` - The measured value.
    /// * `r` - The variance of the measurement noise. Zero is allowed while `h×P×hᵀ` is positive.
    ///
    /// ## Status
    /// Returns [`CorrectionStatus::NotPositiveDefinite`] if the innovation variance `h×P×hᵀ + r` is
    /// not positive or not finite, or if the innovation is `NaN`, and [`CorrectionStatus::Gated`] if
    /// the NIS exceeds the [gate](Self::set_gate). Both leave `x` and `P` unchanged.
    ///
    /// # Panics
    ///
    /// Panics if `h` does not have `n` values.
    pub fn correct_scalar(&mut self, h: &[T], z: T, r: T) -> CorrectionStatus {
        let n = self.states;
        assert_eq!(h.len(), n, "one observation coefficient per state");

        for (value, p) in self.temp_x.iter_mut().zip(self.P.chunks_exact(n)) {
            *value = dot(p, h);
        }

        let y = z - dot(h, self.x);
        let s = dot(h, self.temp_x) + r;
        self.determinant = s;
        self.determinant_exponent = 0;
        self.measurements = 1;
        if s <= T::zero() || !is_finite(s) {
            return CorrectionStatus::NotPositiveDefinite;
        }

        self.nis = normalized_square(y, s);
        if !is_number(self.nis) {
            return CorrectionStatus::NotPositiveDefinite;
        }

        if self.gate.is_some_and(|gate| self.nis > gate) {
            return CorrectionStatus::Gated;
        }

        self.apply_gain(y, s);
        CorrectionStatus::Applied
    }

    /// Corrects the estimate with a measurement `z = H×x + v` of `m` values, where `v` has the
    /// covariance `R`.
    ///
    /// The values may have correlated noise, and the [gate](Self::set_gate) accepts or rejects them
    /// together. There may be more values than states. An empty `z` changes nothing.
    ///
    /// Factors the innovation covariance `S = H×P×Hᵀ + R` as `L×D×Lᵀ`, without square roots in floating
    /// point. The values of `L⁻¹×y` are independent, so each one then corrects the estimate as in
    /// [`correct_scalar`](Self::correct_scalar). For `m = 1`, both give the same result bit for bit.
    ///
    /// ## Arguments
    /// * `h` - The observation matrix `H` (`m × n`, row-major).
    /// * `z` - The measured values (`m` values).
    /// * `r` - The measurement noise covariance `R` (`m × m`), symmetric; only the lower triangle is
    ///   read. It may be singular while `S` is positive definite.
    /// * `scratch` - At least [`scratch_len(n, m)`](scratch_len) values. Their content does not matter,
    ///   so all sensors can use the same slice.
    ///
    /// ## Status
    /// Returns [`CorrectionStatus::NotPositiveDefinite`] if `S` is not positive definite or not finite,
    /// or if the innovation is `NaN`, and [`CorrectionStatus::Gated`] if the NIS exceeds the gate. Both
    /// leave `x` and `P` unchanged.
    ///
    /// # Panics
    ///
    /// Panics if `h` or `r` does not have the size given by `z`, or if `scratch` is too short.
    ///
    /// ## Example
    ///
    /// ```
    /// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
    /// use minikalman::dynamic::{DynamicKalman, scratch_len, workspace_len};
    ///
    /// let mut workspace = [0.0_f32; workspace_len(2)];
    /// let mut scratch = [0.0_f32; scratch_len(2, 2)];
    ///
    /// let mut filter = DynamicKalman::new(2, &mut workspace).expect("the workspace is large enough");
    /// filter.estimate_covariance_mut().copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    /// filter.set_gate(Some(9.21)); // 1 % for two values
    ///
    /// // Both values share a part of their noise.
    /// let h = [1.0, 0.0, 0.0, 1.0];
    /// let r = [0.2, 0.1, 0.1, 0.2];
    /// let status = filter.correct(&h, &[0.5, -0.5], &r, &mut scratch);
    /// assert!(status.is_applied());
    /// # }
    /// ```
    pub fn correct(&mut self, h: &[T], z: &[T], r: &[T], scratch: &mut [T]) -> CorrectionStatus {
        let (n, m) = (self.states, z.len());
        assert_eq!(h.len(), m * n, "one row of H per measured value");
        assert_eq!(
            r.len(),
            m * m,
            "R is square, with one row per measured value"
        );
        assert!(
            scratch.len() >= scratch_len(n, m),
            "the scratch is too short"
        );

        let (pht, rest) = scratch.split_at_mut(m * n);
        let (factor, rest) = rest.split_at_mut(m * m);
        let y = &mut rest[..m];

        // The likelihood is `NaN` unless all of `S` turns out to be positive definite.
        self.determinant = T::zero();
        let Some(nis) = self.whiten(h, z, r, pht, factor, y) else {
            return CorrectionStatus::NotPositiveDefinite;
        };

        self.nis = nis;
        self.measurements = m;
        if T::SQUARE_ROOT_FREE_GAIN {
            // Only floating point has a likelihood; the scaling could overflow a fixed-point type.
            self.set_determinant((0..m).map(|i| factor[i * m + i]));
        }

        if !is_number(nis) {
            return CorrectionStatus::NotPositiveDefinite;
        }

        if self.gate.is_some_and(|gate| nis > gate) {
            return CorrectionStatus::Gated;
        }

        for (i, (pht, &y)) in pht.chunks_exact(n).zip(&*y).enumerate() {
            self.temp_x.copy_from_slice(pht);
            self.apply_gain(y, factor[i * m + i]);
        }

        CorrectionStatus::Applied
    }

    /// Factors `S = H×P×Hᵀ + R = L×D×Lᵀ` and turns the measurement into `m` independent values.
    ///
    /// Only reads the estimate. Afterwards, `factor` (`m × m`) holds the variances `D` on its diagonal
    /// and `L` below, `y` (`m` values) holds `L⁻¹×(z − H×x)`, and `pht` (`m × n`) holds
    /// `L⁻¹×H×P`. Row `i` of `pht` is `P×hᵀ` as a scalar correction with value `i` finds it after the
    /// corrections with all values before it.
    ///
    /// Returns the NIS, or `None` if `S` is not positive definite or not finite.
    fn whiten(
        &self,
        h: &[T],
        z: &[T],
        r: &[T],
        pht: &mut [T],
        factor: &mut [T],
        y: &mut [T],
    ) -> Option<T> {
        let (n, m) = (self.states, z.len());
        let mut nis = T::zero();

        for (i, h_i) in h.chunks_exact(n).enumerate() {
            let (pht_before, pht) = pht.split_at_mut(i * n);
            let pht = &mut pht[..n];
            for (value, p) in pht.iter_mut().zip(self.P.chunks_exact(n)) {
                *value = dot(p, h_i);
            }

            let (factor_before, row) = factor.split_at_mut(i * m);
            let mut residual = z[i] - dot(h_i, self.x);
            let mut variance = dot(h_i, pht) + r[i * m + i];

            // Row i of L×D, by forward substitution.
            for (k, h_k) in h.chunks_exact(n).enumerate().take(i) {
                let covariance = dot(h_k, pht) + r[i * m + k];
                row[k] = covariance - dot(&factor_before[k * m..k * m + k], &row[..k]);
            }

            // Take out what the values before this one already explain.
            for (k, pht_k) in pht_before.chunks_exact(n).enumerate() {
                let l = row[k] / factor_before[k * m + k];
                variance -= l * row[k];
                residual -= l * y[k];
                for (value, &before) in pht.iter_mut().zip(pht_k) {
                    *value -= l * before;
                }
                row[k] = l;
            }

            if variance <= T::zero() || !is_finite(variance) {
                return None;
            }

            row[i] = variance;
            y[i] = residual;
            nis += normalized_square(residual, variance);
        }

        Some(nis)
    }

    /// Stores the product of the positive, finite `variances` as the determinant of `S`.
    ///
    /// Moves powers of four into the exponent, which is exact in floating point.
    fn set_determinant(&mut self, variances: impl Iterator<Item = T>) {
        let two = T::one() + T::one();
        let four = two * two;
        let quarter = four.recip();
        let (mut product, mut exponent) = (T::one(), 0);

        for mut factor in variances {
            while factor >= four {
                factor = factor * quarter;
                exponent += 1;
            }
            while factor < quarter {
                factor = factor * four;
                exponent -= 1;
            }

            // Both factors are in [¼, 4), so the product is in [1/16, 16).
            product = product * factor;
            if product >= four {
                product = product * quarter;
                exponent += 1;
            } else if product < quarter {
                product = product * four;
                exponent -= 1;
            }
        }

        self.determinant = product;
        self.determinant_exponent = exponent;
    }

    /// Applies the gain `k = P×hᵀ/s` to the state and the covariance, with `P×hᵀ` in `temp_x`.
    ///
    /// The Joseph form `(I − k×h)×P×(I − k×h)ᵀ + k×r×kᵀ` is computed as
    /// `P − k×(P×hᵀ)ᵀ − (P×hᵀ)×kᵀ + k×s×kᵀ`.
    fn apply_gain(&mut self, y: T, s: T) {
        let n = self.states;
        let pht = &*self.temp_x;
        let gain = &mut self.temp_P[..n];

        for ((k, x), &value) in gain.iter_mut().zip(self.x.iter_mut()).zip(pht) {
            *k = value / s;
            *x += *k * y;
        }

        for i in 0..n {
            let gain_s = gain[i] * s;
            for j in 0..=i {
                let value = self.P[i * n + j] - gain[i] * pht[j] - pht[i] * gain[j];
                set_symmetric(self.P, n, i, j, value + gain_s * gain[j]);
            }
        }
    }
}

/// Returns `y²/s` for a positive `s`.
#[inline(always)]
fn normalized_square<T>(y: T, s: T) -> T
where
    T: MatrixDataType,
{
    if T::SQUARE_ROOT_FREE_GAIN {
        y * (y / s)
    } else {
        // In fixed point, y/s can overflow although y²/s fits.
        let whitened = y * s.square_root().recip();
        whitened * whitened
    }
}

/// Converts `value` to the floating-point type `T`.
fn float<T>(value: f64) -> T
where
    T: Logarithm,
{
    T::from_f64(value).expect("a float type holds every rounded f64 of this size")
}

/// Returns the dot product of two slices of the same length.
#[inline(always)]
fn dot<T>(a: &[T], b: &[T]) -> T
where
    T: MatrixDataType,
{
    let mut total = T::zero();
    for (&a, &b) in a.iter().zip(b) {
        total += a * b;
    }

    total
}

/// Writes `value` to the entries `(i, j)` and `(j, i)` of the row-major `n × n` matrix `m`.
#[inline(always)]
fn set_symmetric<T>(m: &mut [T], n: usize, i: usize, j: usize, value: T)
where
    T: MatrixDataType,
{
    m[i * n + j] = value;
    m[j * n + i] = value;
}
