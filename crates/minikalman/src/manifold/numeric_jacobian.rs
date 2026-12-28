//! Jacobians by central differences, for models without a closed form.

use crate::manifold::Manifold;
use crate::matrix::{MatrixDataType, MatrixMut};

/// A state or measurement with a difference that is a vector of `DOF` entries, the counterpart of
/// [`Manifold::retract`].
///
/// [`numeric_jacobian`] needs it for what the model returns, and the
/// [unscented](crate::manifold::ManifoldKalman::unscented) filter for the state. Arrays, [`So2`] and [`So3`]
/// implement it. For a measurement that mixes a distance and a bearing, implement it on a struct
/// and subtract the bearing as [`So2`].
///
/// [`So2`]: crate::manifold::So2
/// [`So3`]: crate::manifold::So3
pub trait LocalDifference<const DOF: usize, T> {
    /// Returns the error `δ = self ⊟ origin` that moves `origin` to `self`, `origin ⊞ δ = self`.
    ///
    /// It must use the same convention as [`Manifold::retract`], e.g. `Log(origin⁻¹·self)` for
    /// an error applied on the right.
    #[must_use]
    fn difference(&self, origin: &Self) -> [T; DOF];
}

impl<const N: usize, T> LocalDifference<N, T> for [T; N]
where
    T: MatrixDataType,
{
    fn difference(&self, origin: &Self) -> [T; N] {
        core::array::from_fn(|i| self[i] - origin[i])
    }
}

/// Writes the Jacobian of `model` at `nominal` with respect to the error of the state, computed
/// with central differences.
///
/// This fills both Jacobians of a [`ManifoldKalman`](crate::manifold::ManifoldKalman) or an
/// [`ExtendedKalman`](crate::extended::ExtendedKalman) (with `[T; N]` as the state):
///
/// * `A`, if `model` returns the state after one step,
/// * `H`, if `model` returns the predicted measurement `h(X̂)`.
///
/// Use it to get a filter running, or to check a Jacobian derived by hand. Prefer the closed form
/// in production, for two reasons:
///
/// * **Cost.** It calls `model` twice per degree of freedom and once at `nominal`, i.e. 25 times for
///   a 12-state filter.
/// * **Accuracy.** The error is about `step²` from the curvature of the model plus `ε·|y|/step`
///   from rounding, where `ε` is the resolution of `T` and `y` the result of the model. For values
///   around one, that leaves about ten digits in `f64`, but only four in `f32`, and fewer if `y`
///   is large, such as a position in kilometres.
///
/// ## Arguments
/// * `nominal` - The state to linearize at. For `A`, this is the state before the prediction.
/// * `steps` - The step for each entry of the error, in its own unit. None may be zero. Good values
///   are `1e-5` in `f64` and `5e-3` in `f32`, times the size over which the model bends.
/// * `model` - The function to differentiate.
/// * `jacobian` - The result, one row per output and one column per entry of the error.
///
/// ## Example
/// ```
/// # #[cfg(any(feature = "std", feature = "libm"))] {
/// use minikalman::manifold::{numeric_jacobian, So2};
/// use minikalman::prelude::*;
///
/// // A robot at (x, y, heading) sees a beacon at the origin under this bearing.
/// let bearing = |x: &[f64; 3]| So2::new((-x[1]).atan2(-x[0]) - x[2]);
/// let mut h = MatrixData::new_array::<1, 3, 3, f64>([0.0; 3]);
/// numeric_jacobian(&[3.0, 4.0, 0.5], &[1e-5; 3], bearing, &mut h);
///
/// // Closed form: (-y, x) / (x² + y²), and -1 for the heading.
/// let expected = [-0.16, 0.12, -1.0];
/// assert!((0..3).all(|i| (h.get_at(0, i) - expected[i]).abs() < 1e-8));
/// # }
/// ```
///
/// The filter cannot lend its nominal state and its Jacobian at the same time, so copy the state
/// first:
///
/// ```
/// # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
/// use minikalman::extended::FilterStorage;
/// use minikalman::manifold::{numeric_jacobian, ManifoldKalman, So3};
/// use minikalman::prelude::*;
///
/// let mut storage = FilterStorage::<3, f64>::new(0.0);
/// let mut filter = ManifoldKalman::new(storage.build(), So3::identity());
///
/// // One step of a gyro that reads 0.02 rad about z.
/// let turn = So3::exp([0.0, 0.0, 0.02]);
/// let attitude = *filter.nominal();
/// filter
///     .state_transition_jacobian_mut()
///     .apply(|a| numeric_jacobian(&attitude, &[1e-2; 3], |q| q.compose(&turn), a));
/// filter.predict(|q| *q = q.compose(&turn));
///
/// // Closed form: the transposed rotation matrix of the step.
/// let a = filter.state_transition_jacobian();
/// assert!((a.get_at(0, 1) - turn.matrix()[1][0]).abs() < 1e-3);
/// # }
/// ```
pub fn numeric_jacobian<N, Y, const DOF: usize, const OUTPUTS: usize, T, J>(
    nominal: &N,
    steps: &[T; DOF],
    mut model: impl FnMut(&N) -> Y,
    jacobian: &mut J,
) where
    N: Manifold<DOF, T> + Clone,
    Y: LocalDifference<OUTPUTS, T>,
    T: MatrixDataType,
    J: MatrixMut<OUTPUTS, DOF, T>,
{
    // Both samples are measured from here. Their direct difference would be off by the order of
    // `step` for types where `a ⊟ b` is not `−(b ⊟ a)`, such as a pose with a separate heading.
    let center = model(nominal);
    let mut evaluate = |column: usize, step: T| {
        let mut delta = [T::zero(); DOF];
        delta[column] = step;
        let mut shifted = nominal.clone();
        shifted.retract(&delta);

        model(&shifted).difference(&center)
    };

    for (column, &step) in steps.iter().enumerate() {
        let (ahead, behind) = (evaluate(column, step), evaluate(column, -step));

        for (row, (ahead, behind)) in ahead.into_iter().zip(behind).enumerate() {
            jacobian.set_at(row, column, (ahead - behind) / (step + step));
        }
    }
}
