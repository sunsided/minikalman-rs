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
//! [`correct_scalar`](DynamicKalman::correct_scalar) takes one measurement at a time, as a row of `H`.
//! For a sensor with several values whose noise is independent, call it once per value. The result is
//! the same as that of one correction with all of them, and no matrix has to be factored. Values with
//! correlated noise must be decorrelated first.
//!
//! The [gate](DynamicKalman::set_gate) then also decides about each value on its own, not about the
//! whole measurement.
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

    /// The NIS of the last correction with a positive innovation variance.
    nis: T,

    /// The innovation variance `s` of the last correction, zero before the first one.
    innovation_variance: T,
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
            innovation_variance: T::zero(),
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
    /// with one degree of freedom). `None`, the default, disables the gate.
    pub fn set_gate(&mut self, threshold: Option<T>) {
        self.gate = threshold;
    }

    /// Returns the normalized innovation squared `y²/s` of the last correction, with the innovation
    /// `y = z − h×x` and its variance `s = h×P×hᵀ + r`.
    ///
    /// For a consistent filter it averages to one. A [gated](Self::set_gate) correction also sets
    /// it. One whose `s` is not positive keeps the previous value. It is zero before the first
    /// correction.
    #[must_use]
    pub fn nis(&self) -> T {
        self.nis
    }

    /// Returns the Gaussian log-likelihood of the last measurement, `−½·(ln 2π + ln s + y²/s)`.
    ///
    /// The sum over all corrections of a run is the log-likelihood of the measurements under the
    /// model, which compares models of different size (see
    /// [Likelihood of a Model](crate#likelihood-of-a-model)). It is also set by a
    /// [gated](Self::set_gate) correction. It is `NaN` if the innovation variance was not positive,
    /// and before the first correction.
    ///
    /// Only for `f32` and `f64` with a float backend, see [`Logarithm`].
    #[must_use]
    pub fn log_likelihood(&self) -> T
    where
        T: Logarithm,
    {
        let variance = [self.innovation_variance];
        crate::observations::log_likelihood(&MatrixData::new_ref::<1, 1, T>(&variance), self.nis)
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
        self.innovation_variance = s;
        if s <= T::zero() || !is_finite(s) {
            return CorrectionStatus::NotPositiveDefinite;
        }

        self.nis = if T::SQUARE_ROOT_FREE_GAIN {
            y * (y / s)
        } else {
            // In fixed point, y/s can overflow although y²/s fits.
            let whitened = y * s.square_root().recip();
            whitened * whitened
        };
        if !is_number(self.nis) {
            return CorrectionStatus::NotPositiveDefinite;
        }

        if self.gate.is_some_and(|gate| self.nis > gate) {
            return CorrectionStatus::Gated;
        }

        self.apply_gain(y, s);
        CorrectionStatus::Applied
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
