//! The covariance reset after an injection, for a covariance and for either side of a
//! cross-covariance.

use super::dot;
use crate::matrix::{MatrixDataType, MatrixMut};

/// What [`Manifold::reset_covariance`](super::Manifold::reset_covariance) transforms when the error it belongs to is injected.
///
/// Every symmetric covariance matrix `P` is one, `P ← G·P·Gᵀ`. The filter implements it for
/// cross-covariances as well, where `G` acts on one side only, so that one implementation of
/// [`Manifold::reset_covariance`](super::Manifold::reset_covariance) serves both.
pub trait ResetTarget<const DOF: usize, T> {
    /// Applies the `G` that is the identity except for the block `g` at `(offset, offset)`.
    ///
    /// Same as [`reset_covariance_block`].
    ///
    /// ## Panics
    /// If the block does not fit, i.e. `offset + K > DOF`.
    fn reset_block<const K: usize>(&mut self, offset: usize, g: &[[T; K]; K]);
}

/// Replaces the symmetric `P` by `G·P·Gᵀ`, where `G` is the identity except for the `K × K`
/// block `g` at `(offset, offset)`. Call it from [`Manifold::reset_covariance`](super::Manifold::reset_covariance).
///
/// This is the covariance reset of a state with one curved part, such as the attitude in
/// `(position, velocity, attitude, bias)`. It costs about `2·K²·N` multiplications instead of
/// the `2·N³` of the full product, and the result is exactly symmetric if `p` is.
///
/// ## Arguments
/// * `p` - The covariance `P`, a symmetric matrix, or what the filter passes for it.
/// * `offset` - The index of the first error entry of the block.
/// * `g` - The block as rows.
///
/// ## Panics
/// If the block does not fit, i.e. `offset + K > N`.
///
/// ## Example
/// ```
/// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
/// use minikalman::manifold::reset_covariance_block;
/// use minikalman::prelude::*;
///
/// let mut p = MatrixData::new_array::<2, 2, 4, f32>([4.0, 1.0, 1.0, 2.0]);
/// reset_covariance_block(&mut p, 1, &[[0.5]]);
///
/// assert_eq!(p.as_slice(), &[4.0, 0.5, 0.5, 0.5]);
/// # }
/// ```
pub fn reset_covariance_block<const N: usize, const K: usize, T, P>(
    p: &mut P,
    offset: usize,
    g: &[[T; K]; K],
) where
    P: ResetTarget<N, T>,
{
    p.reset_block(offset, g);
}

impl<const N: usize, T, P> ResetTarget<N, T> for P
where
    T: MatrixDataType,
    P: MatrixMut<N, N, T>,
{
    fn reset_block<const K: usize>(&mut self, offset: usize, g: &[[T; K]; K]) {
        transform_rows(self, offset, g);

        // Columns outside the block: P is symmetric, so they mirror the rows just written.
        for r in (0..offset).chain(offset + K..N) {
            for c in offset..offset + K {
                self.set_at(r, c, self.get_at(c, r));
            }
        }

        reset_diagonal_block(self, offset, g);
    }
}

/// The rows of a cross-covariance `C`, for injecting the error along them: `C ← G·C`.
pub(crate) struct ResetRows<'a, M>(pub(crate) &'a mut M);

impl<const N: usize, T, M> ResetTarget<N, T> for ResetRows<'_, M>
where
    T: MatrixDataType,
    M: MatrixMut<N, N, T>,
{
    fn reset_block<const K: usize>(&mut self, offset: usize, g: &[[T; K]; K]) {
        transform_rows(self.0, offset, g);
    }
}

/// The columns of a cross-covariance `C`, for injecting the error along them: `C ← C·Gᵀ`.
pub(crate) struct ResetColumns<'a, M>(pub(crate) &'a mut M);

impl<const N: usize, T, M> ResetTarget<N, T> for ResetColumns<'_, M>
where
    T: MatrixDataType,
    M: MatrixMut<N, N, T>,
{
    fn reset_block<const K: usize>(&mut self, offset: usize, g: &[[T; K]; K]) {
        assert!(offset + K <= N, "the block must fit into P");

        for r in 0..N {
            let row: [T; K] = core::array::from_fn(|k| self.0.get_at(r, offset + k));
            for (c, g_row) in g.iter().enumerate() {
                self.0.set_at(r, offset + c, dot(g_row, &row));
            }
        }
    }
}

/// Replaces the `K` rows of `m` from `offset` by `g` times these rows.
///
/// ## Panics
/// If the block does not fit.
fn transform_rows<const N: usize, const K: usize, T, M>(m: &mut M, offset: usize, g: &[[T; K]; K])
where
    T: MatrixDataType,
    M: MatrixMut<N, N, T>,
{
    assert!(offset + K <= N, "the block must fit into P");

    for c in 0..N {
        let column: [T; K] = core::array::from_fn(|k| m.get_at(offset + k, c));
        for (r, row) in g.iter().enumerate() {
            m.set_at(offset + r, c, dot(row, &column));
        }
    }
}

/// Finishes [`reset_covariance_block`] for the block itself, `B ← B·gᵀ`.
///
/// Computes the lower triangle only and mirrors it, so rounding cannot make `P` asymmetric.
fn reset_diagonal_block<const N: usize, const K: usize, T, P>(
    p: &mut P,
    offset: usize,
    g: &[[T; K]; K],
) where
    T: MatrixDataType,
    P: MatrixMut<N, N, T>,
{
    let block: [[T; K]; K] =
        core::array::from_fn(|r| core::array::from_fn(|c| p.get_at(offset + r, offset + c)));

    for (r, row) in block.iter().enumerate() {
        for (c, g_row) in g.iter().enumerate().take(r + 1) {
            let value = dot(g_row, row);
            p.set_at(offset + r, offset + c, value);
            p.set_at(offset + c, offset + r, value);
        }
    }
}

#[cfg(all(test, any(feature = "std", feature = "libm", feature = "micromath")))]
mod tests {
    use super::*;
    use crate::matrix::{Matrix, MatrixData, RowMajorSequentialData};

    /// The block to insert, deliberately not symmetric.
    const BLOCK: [[f64; 2]; 2] = [[0.9, -0.2], [0.3, 1.1]];

    /// A symmetric positive definite 4×4 covariance.
    const COVARIANCE: [f64; 16] = [
        4.0, 0.5, -0.3, 0.2, //
        0.5, 3.0, 0.4, -0.1, //
        -0.3, 0.4, 2.0, 0.6, //
        0.2, -0.1, 0.6, 1.0,
    ];

    /// Returns the dense 4×4 `G` with [`BLOCK`] at `offset`.
    fn dense_g(offset: usize) -> [f64; 16] {
        let mut g = [0.0; 16];
        (0..4).for_each(|i| g[i * 5] = 1.0);
        for (r, row) in BLOCK.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                g[(offset + r) * 4 + offset + c] = *value;
            }
        }

        g
    }

    /// The block reset equals the dense `G·P·Gᵀ` at every offset and stays exactly symmetric.
    #[test]
    fn block_reset_matches_dense_product() {
        for offset in 0..=2 {
            let g = dense_g(offset);
            let g = MatrixData::new_ref::<4, 4, f64>(&g);
            let p = MatrixData::new_ref::<4, 4, f64>(&COVARIANCE);
            let mut gp = MatrixData::new_array::<4, 4, 16, f64>([0.0; 16]);
            let mut expected = MatrixData::new_array::<4, 4, 16, f64>([0.0; 16]);
            g.mult(&p, &mut gp);
            gp.mult_transb(&g, &mut expected);

            let mut actual = MatrixData::new_array::<4, 4, 16, f64>(COVARIANCE);
            reset_covariance_block(&mut actual, offset, &BLOCK);

            for r in 0..4 {
                for c in 0..4 {
                    assert!((actual.get_at(r, c) - expected.get_at(r, c)).abs() < 1e-12);
                    assert_eq!(actual.get_at(r, c), actual.get_at(c, r));
                }
            }
        }
    }

    /// A block that reaches past the last row is refused before anything is written.
    #[test]
    #[should_panic(expected = "the block must fit into P")]
    fn block_reset_rejects_an_offset_out_of_range() {
        let mut p = MatrixData::new_array::<4, 4, 16, f64>(COVARIANCE);
        reset_covariance_block(&mut p, 3, &BLOCK);
    }

    /// Resetting the rows and then the columns of a general matrix gives the dense `G·C·Gᵀ`.
    #[test]
    fn one_sided_resets_match_the_dense_product() {
        let values: [f64; 16] = core::array::from_fn(|i| (i * i % 7) as f64 - 2.5);
        for offset in 0..=2 {
            let g = dense_g(offset);
            let g = MatrixData::new_ref::<4, 4, f64>(&g);
            let c = MatrixData::new_ref::<4, 4, f64>(&values);
            let mut gc = MatrixData::new_array::<4, 4, 16, f64>([0.0; 16]);
            let mut gcg = MatrixData::new_array::<4, 4, 16, f64>([0.0; 16]);
            g.mult(&c, &mut gc);
            gc.mult_transb(&g, &mut gcg);

            let mut actual = MatrixData::new_array::<4, 4, 16, f64>(values);
            reset_covariance_block(&mut ResetRows(&mut actual), offset, &BLOCK);
            for (actual, expected) in actual.as_slice().iter().zip(gc.as_slice()) {
                assert!((actual - expected).abs() < 1e-12);
            }

            reset_covariance_block(&mut ResetColumns(&mut actual), offset, &BLOCK);
            for (actual, expected) in actual.as_slice().iter().zip(gcg.as_slice()) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}
