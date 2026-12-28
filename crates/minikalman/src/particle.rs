//! # Particle Filter
//!
//! [`ParticleFilter`] describes a belief with a set of weighted guesses, the particles, instead of a
//! mean and a covariance. It can hold several peaks at once, for example "left or right of the
//! beacons, I cannot tell yet". No other filter of this crate can do that.
//!
//! It allocates nothing: the particles and their weights live in slices that the caller provides.
//!
//! ## When to use it
//!
//! It is the most expensive filter here. A few hundred particles take kilobytes of memory, and every
//! step runs your models once per particle. The number of particles grows quickly with the number of
//! states. Try these first:
//!
//! - **One peak, nonlinear models:** [`UnscentedKalman`](crate::unscented::UnscentedKalman), or
//!   [`ManifoldKalman`](crate::manifold::ManifoldKalman) for rotations and poses.
//! - **A few known hypotheses:** one extended filter per hypothesis, weighted by likelihood, as in the
//!   `filter-bank` example.
//!
//! ## How it works
//!
//! | step | what you provide |
//! |---|---|
//! | [`predict`](ParticleFilter::predict) | moves one particle, with its own random process noise |
//! | [`correct`](ParticleFilter::correct) | the log-likelihood of the measurement for one particle |
//! | [`resample`](ParticleFilter::resample) | one random number |
//!
//! Resampling replaces unlikely particles by copies of likely ones. Without it, one particle ends up
//! with all the weight. Resampling after every measurement loses variety, so do it when the
//! [effective sample size](ParticleFilter::effective_sample_size) falls below half the particles.
//!
//! The filter has no random number source. You draw the numbers in your closures, from whatever
//! generator you have.
//!
//! A particle can be any type that is [`Clone`]. The copies of a particle are identical after a
//! resampling, and only the process noise in `predict` separates them. So give every state some noise, also those that are constant.
//!
//! ## Example
//!
//! A sensor measures the distance to a wall, but not on which side of the wall it is:
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "libm", feature = "micromath"))] {
//! use minikalman::particle::{ParticleFilter, workspace_len};
//!
//! const N: usize = 200;
//!
//! // Any guess between -10 and 10 is equally likely at first.
//! let mut particles = [0.0_f32; N];
//! for (i, position) in particles.iter_mut().enumerate() {
//!     *position = 0.1 * i as f32 - 9.95;
//! }
//!
//! let mut workspace = [0.0_f32; workspace_len(N)];
//! let mut filter = ParticleFilter::new(&mut particles, &mut workspace).expect("sizes match");
//!
//! // The distance is 4, with a standard deviation of 0.5.
//! let status = filter.correct(|position| {
//!     let error = (4.0 - position.abs()) / 0.5;
//!     -0.5 * error * error
//! });
//! assert!(status.is_applied());
//!
//! // Both sides have half of the weight.
//! let [right] = filter.mean(|position| [if *position > 0.0 { 1.0 } else { 0.0 }]);
//! assert!((right - 0.5).abs() < 0.01);
//!
//! // Most particles are far away from both peaks.
//! if filter.effective_sample_size() < 0.5 * N as f32 {
//!     filter.resample(0.3); // a random number from 0 to 1
//! }
//! assert!(filter.particles().iter().all(|position| (position.abs() - 4.0).abs() < 3.0));
//! # }
//! ```
//!
//! ## A Kalman filter in each particle
//!
//! Often, some states are linear once the others are known, for example a sensor offset for a given
//! position. Then sample only the other states, and let each particle carry the mean and covariance of a
//! Kalman filter for the linear ones. This is a Rao-Blackwellized particle filter. It needs far fewer
//! particles, because it has fewer states to guess.
//!
//! In the closure of [`correct`](ParticleFilter::correct), correct that Kalman filter and return its
//! [`log_likelihood`](crate::regular::RegularObservation::log_likelihood). All particles can share one
//! observation. The `rao-blackwellized` example does this for a robot with a wrong clock, and explains
//! which states qualify.
//!
//! ## Memory and time
//!
//! The filter needs one `S` and two `T` per particle. For a planar pose in `f32`, that is 20 bytes, or
//! 10 KB for 500 particles.
//!
//! Instructions on a Cortex-M4F at `opt-level = "s"`, for 500 such particles, `libm`, and the ranges to
//! two beacons:
//!
//! | operation | with models | the filter alone |
//! |---|---:|---:|
//! | `predict` | 1 261 000 | |
//! | `correct` | 159 000 | 52 000 |
//! | `effective_sample_size` | | 2 000 |
//! | `mean` of three values | | 22 000 |
//! | `resample` | | 47 000 |
//!
//! So your models decide the speed. Here, the sine and cosine from `libm` take most of the time, because
//! they compute in `f64`, which this core has no hardware for.
//!
//! ## Limits
//!
//! The weights need an [exponential function](Exponential), so `T` is `f32` or `f64`, not a
//! fixed-point type. The particles themselves may hold any type.

use crate::kalman::CorrectionStatus;
use crate::matrix::triangular::is_finite;
use crate::matrix::{Logarithm, MatrixDataType};
use crate::models::gauss_markov::Exponential;
use crate::observations::innovation_factor::is_number;

/// Returns the number of values a [`ParticleFilter`] with `particles` particles needs as its
/// workspace, `2·particles`.
///
/// This is a `const fn`, so it can size an array.
#[must_use]
pub const fn workspace_len(particles: usize) -> usize {
    2 * particles
}

/// A particle filter with particles of type `S` and weights of type `T`.
///
/// See the [module documentation](self) for when to use it.
pub struct ParticleFilter<'a, S, T> {
    /// The particles, at least one.
    particles: &'a mut [S],

    /// The weight of each particle. Not negative, and their sum is one up to rounding.
    weights: &'a mut [T],

    /// Scratch, one value per particle: log-likelihoods in a correction, copy counts in a resampling.
    scratch: &'a mut [T],

    /// The largest log-likelihood of the last correction. Zero before the first one.
    best: T,

    /// The weighted mean of the likelihoods of the last correction, divided by the largest one.
    relative_likelihood: T,
}

impl<'a, S, T> ParticleFilter<'a, S, T>
where
    T: MatrixDataType,
{
    /// Creates a filter from the initial `particles`, all with the same weight.
    ///
    /// Returns `None` if there are no particles or if `workspace` holds fewer than
    /// [`workspace_len(particles.len())`](workspace_len) values. Values beyond that are not touched.
    ///
    /// Draw the particles from what you know at the start, e.g. evenly over a map. Regions without a
    /// particle are only reached through the process noise.
    #[must_use]
    pub fn new(particles: &'a mut [S], workspace: &'a mut [T]) -> Option<Self> {
        let count = particles.len();
        if count == 0 || workspace.len() / 2 < count {
            return None;
        }

        let (weights, rest) = workspace.split_at_mut(count);
        let mut filter = Self {
            particles,
            weights,
            scratch: &mut rest[..count],
            best: T::zero(),
            relative_likelihood: T::zero(),
        };
        filter.reset_weights();

        Some(filter)
    }

    /// Returns the particles, in no particular order.
    #[must_use]
    pub fn particles(&self) -> &[S] {
        self.particles
    }

    /// Returns the particles for writing, e.g. to replace some by new random guesses.
    ///
    /// This keeps the weights. If you replace all particles, call
    /// [`reset_weights`](Self::reset_weights) too.
    pub fn particles_mut(&mut self) -> &mut [S] {
        self.particles
    }

    /// Returns the weights, in the order of [`particles`](Self::particles). Their sum is one.
    #[must_use]
    pub fn weights(&self) -> &[T] {
        self.weights
    }

    /// Gives all particles the same weight.
    pub fn reset_weights(&mut self) {
        let weight = T::one() / count::<T>(self.particles.len());
        self.weights.fill(weight);
    }

    /// Performs the time update: calls `transition` once for every particle.
    ///
    /// `transition` moves the particle through the process model, and must add process noise that it
    /// draws for this particle. Without noise, the copies from a [resampling](Self::resample) stay
    /// identical.
    pub fn predict(&mut self, transition: impl FnMut(&mut S)) {
        self.particles.iter_mut().for_each(transition);
    }

    /// Performs the measurement update: multiplies each weight by the likelihood of the measurement.
    ///
    /// `log_likelihood` returns the natural logarithm of `p(z | particle)`. For Gaussian noise with
    /// the standard deviation `σ`, that is `−½·((z − h)/σ)²`. You can leave out constant terms, unless
    /// you need the absolute value of [`log_likelihood`](Self::log_likelihood). For independent
    /// sensors, add their values, or call this once per sensor.
    ///
    /// A result of `NaN` or `−∞` means that the particle is impossible, and sets its weight to zero.
    ///
    /// `log_likelihood` may also change its particle, for example to correct a Kalman filter inside
    /// it. It runs for every particle, also for those with a weight of zero.
    ///
    /// Returns [`NoLikelihood`](CorrectionStatus::NoLikelihood) and keeps all weights if no particle
    /// with a weight can explain the measurement, or if a log-likelihood is `+∞`.
    pub fn correct(&mut self, mut log_likelihood: impl FnMut(&mut S) -> T) -> CorrectionStatus
    where
        T: Exponential,
    {
        let mut best: Option<T> = None;
        for ((particle, &weight), value) in self
            .particles
            .iter_mut()
            .zip(self.weights.iter())
            .zip(self.scratch.iter_mut())
        {
            *value = log_likelihood(particle);

            let better = is_number(*value) && best.is_none_or(|best| *value > best);
            if weight > T::zero() && better {
                best = Some(*value);
            }
        }

        let Some(best) = best.filter(|&best| is_finite(best)) else {
            return CorrectionStatus::NoLikelihood;
        };

        // Relative to the best particle, so that not all likelihoods underflow to zero. The sum is
        // positive, because the best particle keeps its weight.
        let mut sum = T::zero();
        for (weight, &value) in self.weights.iter_mut().zip(self.scratch.iter()) {
            *weight = if *weight > T::zero() && is_finite(value) {
                *weight * (value - best).exponential()
            } else {
                T::zero()
            };
            sum += *weight;
        }

        for weight in self.weights.iter_mut() {
            *weight = *weight / sum;
        }

        self.best = best;
        self.relative_likelihood = sum;
        CorrectionStatus::Applied
    }

    /// Returns the logarithm of the likelihood `p(z)` of the last applied measurement, given all
    /// measurements before it.
    ///
    /// The sum over a run compares models, as for the Kalman filters (see
    /// [Likelihood of a Model](crate#likelihood-of-a-model)). It is an estimate that varies with the
    /// random numbers. It only has the right absolute value if the closure for
    /// [`correct`](Self::correct) returned complete log-likelihoods, with all constant terms.
    ///
    /// It is `−∞` before the first correction, or a large negative number with `micromath`.
    #[must_use]
    pub fn log_likelihood(&self) -> T
    where
        T: Logarithm,
    {
        self.best + self.relative_likelihood.logarithm()
    }

    /// Returns the effective sample size `1/Σwᵢ²`, from one to the number of particles.
    ///
    /// It is the number of particles if all weights are equal, and one if a single particle has all
    /// the weight. [Resample](Self::resample) when it gets low, e.g. below half the particles.
    #[must_use]
    pub fn effective_sample_size(&self) -> T {
        let squares: T = self.weights.iter().map(|&weight| weight * weight).sum();
        T::one() / squares
    }

    /// Returns the weighted mean of `values` over all particles.
    ///
    /// `values` picks what to average, so this also gives other statistics:
    ///
    /// - The mean of an angle: average its sine and cosine, and take `atan2` of the result.
    /// - A variance: average the squared distance to a mean from an earlier call.
    /// - The probability of a region: average `1` inside and `0` outside.
    ///
    /// If the belief has several peaks, the mean can be a place where no particle is.
    #[must_use]
    pub fn mean<const VALUES: usize>(
        &self,
        mut values: impl FnMut(&S) -> [T; VALUES],
    ) -> [T; VALUES] {
        let mut mean = [T::zero(); VALUES];
        for (particle, &weight) in self.particles.iter().zip(self.weights.iter()) {
            for (total, value) in mean.iter_mut().zip(values(particle)) {
                *total += weight * value;
            }
        }

        mean
    }

    /// Draws a new set of particles from the current one, and gives all of them the same weight.
    ///
    /// This is a systematic resampling: a particle with the weight `w` gets `N·w` copies, rounded up
    /// or down. It needs only one random number `uniform` from `[0, 1)`, and its time grows linearly
    /// with the number of particles. A `uniform` outside of that range counts as `0.5`.
    ///
    /// A particle that survives keeps its place. The other places get the copies.
    pub fn resample(&mut self, uniform: T)
    where
        S: Clone,
    {
        let in_range = uniform >= T::zero() && uniform < T::one();
        let offset = if in_range {
            uniform
        } else {
            T::one() / (T::one() + T::one())
        };

        self.count_copies(offset);
        self.place_copies();
        self.reset_weights();
    }

    /// Writes the number of copies of each particle into the scratch. Their sum is the number of
    /// particles.
    ///
    /// The positions `offset`, `offset + 1`, … are spread over the sum of all weights, scaled to `N`.
    /// Each particle gets one copy per position in its part of that sum.
    fn count_copies(&mut self, offset: T) {
        let total = self.particles.len();
        let scale = count::<T>(total);

        let mut remaining = total;
        let mut position = offset;
        let mut sum = T::zero();
        let mut last = 0;

        for (i, (&weight, copies)) in self.weights.iter().zip(self.scratch.iter_mut()).enumerate() {
            *copies = T::zero();
            if weight > T::zero() {
                last = i;
            }

            sum += weight * scale;
            while remaining > 0 && position < sum {
                *copies += T::one();
                position += T::one();
                remaining -= 1;
            }
        }

        // The sum of the weights can be slightly less than one, which leaves positions at the end.
        self.scratch[last] += count::<T>(remaining);
    }

    /// Moves copies of the particles with more than one copy to the places of those with none.
    fn place_copies(&mut self)
    where
        S: Clone,
    {
        let mut free = 0;
        for i in 0..self.particles.len() {
            while self.scratch[i] > T::one() {
                // There is always a free place, because the counts add up to the number of particles.
                while self.scratch[free] > T::zero() {
                    free += 1;
                }

                self.particles[free] = self.particles[i].clone();
                self.scratch[free] = T::one();
                self.scratch[i] -= T::one();
            }
        }
    }
}

/// Converts a number of particles to `T`. Exact up to 2²⁴ particles in `f32`.
fn count<T: MatrixDataType>(particles: usize) -> T {
    T::from_usize(particles).expect("every float type can hold a rounded usize")
}
