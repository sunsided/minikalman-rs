//! The state at the time of a pending measurement, and how it stays correlated with the current
//! state.

use crate::kalman::{CorrectionTerms, EstimateCovarianceMatrix};
use crate::manifold::{Manifold, ResetColumns, ResetRows};
use crate::matrix::{
    AsMatrixMut, Matrix, MatrixDataMut, MatrixDataType, MatrixMut, RowMajorSequentialData,
    RowMajorSequentialDataMut,
};
use crate::observations::innovation_factor::InnovationFactor;
use crate::storage::layout::{EstimateCovarianceRef, StateVectorRef};

/// The buffers of a [`DelayedKalman`](super::DelayedKalman) for the state a pending measurement
/// belongs to. Build it from a [`SnapshotStorage`](super::SnapshotStorage).
///
/// Together with the filter, this is a Kalman filter of the joint state `(x, xₛ)` with the
/// covariance `[[P, Cᵀ], [C, Pₛ]]`, of which a prediction only moves `x`.
#[allow(non_snake_case)]
pub struct Snapshot<'a, const STATES: usize, T> {
    /// The state `xₛ` at the time of the measurement, given everything known now.
    pub(crate) x: StateVectorRef<'a, STATES, T>,

    /// The covariance `Pₛ` of `xₛ`.
    pub(crate) P: EstimateCovarianceRef<'a, STATES, T>,

    /// The cross-covariance `C = Cov(xₛ, x)`, with `xₛ` along the rows. Not symmetric after the
    /// first prediction.
    pub(crate) C: MatrixDataMut<'a, STATES, STATES, T>,
}

impl<const STATES: usize, T> Snapshot<'_, STATES, T>
where
    T: MatrixDataType,
{
    /// Copies the current state `x` and its covariance `P`. Both states are the same now, so
    /// `C = P`.
    #[allow(non_snake_case)]
    pub(super) fn capture(
        &mut self,
        x: &impl Matrix<STATES, 1, T>,
        P: &impl Matrix<STATES, STATES, T>,
    ) {
        x.copy_to(AsMatrixMut::as_matrix_mut(&mut self.x));
        P.copy_to(EstimateCovarianceMatrix::as_matrix_mut(&mut self.P));
        P.copy_to(&mut self.C);
    }

    /// Follows a prediction of the current state, `C ← C·Aᵀ`. The snapshot itself does not move,
    /// and the process noise is not correlated with it.
    ///
    /// `temp` is overwritten.
    #[allow(non_snake_case)]
    pub(super) fn follow_prediction(
        &mut self,
        A: &impl Matrix<STATES, STATES, T>,
        temp: &mut impl MatrixMut<STATES, STATES, T>,
    ) {
        self.C.mult_transb(A, temp);
        temp.copy_to(&mut self.C);
    }

    /// Follows an applied correction of the current state: corrects the snapshot through its
    /// correlation with it, then updates `C ← C − C·Hᵀ·Kᵀ`.
    ///
    /// Returns `false` if `S` is not positive definite. The snapshot then no longer matches the
    /// current state and must be released.
    #[must_use = "the snapshot must be released if this returns `false`"]
    #[allow(non_snake_case)]
    pub(super) fn follow_correction<const OBSERVATIONS: usize>(
        &mut self,
        terms: &CorrectionTerms<'_, STATES, OBSERVATIONS, T>,
    ) -> bool {
        let mut CHt = [[T::zero(); OBSERVATIONS]; STATES];
        self.C.mult_transb(
            &terms.H,
            &mut MatrixDataMut::<STATES, OBSERVATIONS, T>::new(CHt.as_flattened_mut()),
        );

        subtract_product_transposed(&CHt, terms.K.as_slice(), self.C.as_mut_slice());
        correct_correlated(
            terms,
            &CHt,
            AsMatrixMut::as_matrix_mut(&mut self.x),
            EstimateCovarianceMatrix::as_matrix_mut(&mut self.P),
        )
    }

    /// Moves the errors of a manifold filter into the nominal states after
    /// [`follow_correction`](Self::follow_correction): the one of the snapshot into `nominal`, and
    /// `delta` into the current state `current`, which the caller does itself afterwards.
    ///
    /// `C` follows both, `C ← Gₛ·C·Gᵀ`, and `Pₛ` the one of the snapshot, whose error is zero
    /// afterwards.
    pub(super) fn inject<N>(&mut self, nominal: &mut N, current: &N, delta: &[T; STATES])
    where
        N: Manifold<STATES, T>,
    {
        let x = AsMatrixMut::as_matrix_mut(&mut self.x);
        let own_delta: [T; STATES] = core::array::from_fn(|i| x.get_at(i, 0));
        x.set_zero();

        current.reset_covariance(delta, &mut ResetColumns(&mut self.C));
        nominal.reset_covariance(&own_delta, &mut ResetRows(&mut self.C));
        nominal.reset_covariance(
            &own_delta,
            EstimateCovarianceMatrix::as_matrix_mut(&mut self.P),
        );
        nominal.retract(&own_delta);
    }

    /// Corrects the current state `x` and its covariance `P` through their correlation with the
    /// snapshot, to which the measurement behind `terms` was applied.
    ///
    /// `C` is out of date afterwards, so the snapshot must not be used again. Returns `false`,
    /// leaving `x` and `P` unchanged, if `S` is not positive definite.
    #[must_use = "the current state was not corrected if this returns `false`"]
    #[allow(non_snake_case)]
    pub(super) fn correct_current<const OBSERVATIONS: usize>(
        &self,
        terms: &CorrectionTerms<'_, STATES, OBSERVATIONS, T>,
        x: &mut impl MatrixMut<STATES, 1, T>,
        P: &mut impl MatrixMut<STATES, STATES, T>,
    ) -> bool {
        let CtHt = transposed_product(self.C.as_slice(), terms.H.as_slice());
        correct_correlated(terms, &CtHt, x, P)
    }
}

/// Corrects an estimate `x`, `P` that was not measured itself but is correlated with one that was:
/// `x ← x + W·S⁻¹·y`, `P ← P − W·S⁻¹·Wᵀ`.
///
/// `W` is the covariance of `x` with the predicted measurement: `Cov(x, x_m)·Hᵀ` for the measured
/// state `x_m`. With `W = P·Hᵀ`, this is the ordinary correction. `P` is updated in its lower
/// triangle and mirrored, so it stays symmetric.
///
/// Returns `false`, leaving `x` and `P` unchanged, if `S` is not positive definite. The
/// observations of this crate rule that out, because they factored the same `S` to get the gain.
/// Other implementations of
/// [`KalmanFilterObservationCorrectionTerms`](crate::kalman::KalmanFilterObservationCorrectionTerms)
/// may not.
#[allow(non_snake_case)]
fn correct_correlated<const STATES: usize, const OBSERVATIONS: usize, T>(
    terms: &CorrectionTerms<'_, STATES, OBSERVATIONS, T>,
    W: &[[T; OBSERVATIONS]; STATES],
    x: &mut impl MatrixMut<STATES, 1, T>,
    P: &mut impl MatrixMut<STATES, STATES, T>,
) -> bool
where
    T: MatrixDataType,
{
    let mut scratch = [[T::zero(); OBSERVATIONS]; OBSERVATIONS];
    let mut scratch = MatrixDataMut::new(scratch.as_flattened_mut());
    let Some(factor) = InnovationFactor::new(&terms.S, &mut scratch) else {
        return false;
    };

    // Slices of the static length, so that the loops need no bounds checks.
    let x = &mut x.as_mut_slice()[..STATES];
    let p = &mut P.as_mut_slice()[..STATES * STATES];
    for i in 0..STATES {
        let mut gain = W[i];
        factor.solve_row(&mut gain, &scratch);
        x[i] += dot(&gain, terms.y.as_slice());

        for j in 0..=i {
            let value = p[i * STATES + j] - dot(&gain, &W[j]);
            p[i * STATES + j] = value;
            p[j * STATES + i] = value;
        }
    }

    true
}

/// Returns `Cᵀ·Hᵀ` for the row-major `C` (`STATES × STATES`) and `H` (`OBSERVATIONS × STATES`).
#[allow(non_snake_case)]
fn transposed_product<const STATES: usize, const OBSERVATIONS: usize, T>(
    C: &[T],
    H: &[T],
) -> [[T; OBSERVATIONS]; STATES]
where
    T: MatrixDataType,
{
    let mut product = [[T::zero(); OBSERVATIONS]; STATES];
    for (c_row, k) in C.chunks_exact(STATES).zip(0..STATES) {
        for (row, &c) in product.iter_mut().zip(c_row) {
            for (l, entry) in row.iter_mut().enumerate() {
                *entry += c * H[l * STATES + k];
            }
        }
    }

    product
}

/// Computes `C ← C − W·Kᵀ` for the row-major `K` (`STATES × OBSERVATIONS`) and `C`
/// (`STATES × STATES`).
#[allow(non_snake_case)]
fn subtract_product_transposed<const STATES: usize, const OBSERVATIONS: usize, T>(
    W: &[[T; OBSERVATIONS]; STATES],
    K: &[T],
    C: &mut [T],
) where
    T: MatrixDataType,
{
    for (c_row, w) in C.chunks_exact_mut(STATES).zip(W) {
        for (c, k) in c_row.iter_mut().zip(K.chunks_exact(OBSERVATIONS)) {
            *c -= dot(w, k);
        }
    }
}

/// Returns the dot product of two vectors of the same length.
#[inline(always)]
fn dot<T>(a: &[T], b: &[T]) -> T
where
    T: MatrixDataType,
{
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}

#[cfg(all(test, any(feature = "std", feature = "libm")))]
mod tests {
    use super::*;
    use crate::matrix::{MatrixData, MatrixDataRef};

    /// An `S` that is not positive definite leaves the estimate alone and is reported, for an
    /// observation that hands out other terms than it used.
    #[test]
    fn an_unusable_innovation_covariance_is_reported() {
        let terms = CorrectionTerms::<'_, 1, 1, f32> {
            H: MatrixDataRef::new(&[1.0]),
            y: MatrixDataRef::new(&[1.0]),
            S: MatrixDataRef::new(&[0.0]),
            K: MatrixDataRef::new(&[0.5]),
        };
        let (mut x, mut p) = ([2.0], [3.0]);

        let is_corrected = correct_correlated(
            &terms,
            &[[1.0]],
            &mut MatrixData::new_mut::<1, 1, f32>(&mut x),
            &mut MatrixData::new_mut::<1, 1, f32>(&mut p),
        );

        assert!(!is_corrected);
        assert_eq!((x, p), ([2.0], [3.0]));
    }
}
