//! Pose: a manifold filter next to a plain EKF, for a robot that starts with a wrong heading.
//!
//! A condensed port of the `se2-iekf` example. A robot drives a slalom, measures its speed and
//! turn rate at 10 Hz and gets a position fix every second. Nothing measures the heading, so
//! both filters have to infer it from how the fixes move. Both use the same readings, prior,
//! noise and motion model. The plain EKF estimates the vector `(x, y, θ)`. The
//! [`ManifoldKalman`] holds a [`Pose`] and estimates the error in the robot's own frame, which
//! makes its Jacobians independent of the (wrong) heading estimate.

use minikalman::angles::wrap_pi;
use minikalman::extended::{
    BorrowedKalman, BorrowedObservation, FilterStorage, ObservationStorage,
};
use minikalman::manifold::{Manifold, ManifoldKalman, ResetTarget, So2, reset_covariance_block};
use minikalman::prelude::*;

use crate::lab::{Noise, Trace, knob, record, rms};

/// Number of states: the pose `(x, y, θ)` or its error.
const STATES: usize = 3;

/// A 3×3 matrix, row-major.
type Mat3 = [[f32; 3]; 3];

/// A position fix over the pose.
type Fix<'a> = BorrowedObservation<'a, STATES, 2, f32>;

/// Number of odometry steps of a run (60 s).
const STEPS: usize = 600;

/// Odometry time step in seconds.
const DT: f32 = 0.1;

/// A position fix arrives every this many steps (1 Hz).
const FIX_EVERY: usize = 10;

/// Forward speed of the robot in m/s.
const SPEED: f32 = 1.0;

/// Standard deviation of the measured speed in m/s.
const SPEED_STD: f32 = 0.05;

/// Standard deviation of the measured turn rate in rad/s.
const TURN_STD: f32 = 0.02;

/// Modelled sideways slip in m/s. The robot never slips; this keeps `Q` positive definite.
const SLIP_STD: f32 = 0.01;

/// Prior standard deviation of the position in meters.
const PRIOR_POSITION_STD: f32 = 1.0;

/// Prior standard deviation of the heading in radians, wide enough for half a turn.
const PRIOR_HEADING_STD: f32 = core::f32::consts::PI;

/// A heading error below this many degrees counts as found.
const FOUND: f32 = 10.0;

/// The trace channels, in order.
pub mod channel {
    /// True x, y in meters and heading in degrees.
    pub const TRUTH: usize = 0;
    /// Manifold filter x, y and heading.
    pub const MANIFOLD: usize = 3;
    /// Plain EKF x, y and heading.
    pub const PLAIN: usize = 6;
    /// Position fix x, y; NaN between the fixes.
    pub const FIX: usize = 9;
    /// Absolute heading error in degrees of the manifold filter, then the plain EKF.
    pub const ERROR: usize = 11;
    /// Number of channels.
    pub const COUNT: usize = 13;
}

/// A planar pose in SE(2): the state of the manifold filter.
#[derive(Clone, Copy)]
struct Pose {
    /// Position in the world frame in meters.
    position: [f32; 2],
    /// Heading, counter-clockwise from the world x axis.
    heading: So2<f32>,
}

impl Pose {
    /// Returns the pose after driving the body-frame arc `(forward, left, turn)`, `Exp(τ)`.
    fn exp([forward, left, turn]: [f32; 3]) -> Self {
        let [alpha, beta] = arc_coefficients(turn);
        let (a, b) = (1.0 - turn * alpha, turn * beta);

        Self {
            position: [a * forward - b * left, b * forward + a * left],
            heading: So2::new(turn),
        }
    }

    /// Returns this pose followed by `step` in its own frame.
    fn compose(&self, step: &Self) -> Self {
        let [dx, dy] = self.heading.rotate(step.position);

        Self {
            position: [self.position[0] + dx, self.position[1] + dy],
            heading: self.heading.compose(&step.heading),
        }
    }

    /// Returns how an error before this step looks after it, `Ad⁻¹`.
    fn error_transition(&self) -> Mat3 {
        let [c, s] = self.heading.rotate([1.0, 0.0]);
        let [tx, ty] = self
            .heading
            .inverse_rotate([-self.position[1], self.position[0]]);

        [[c, s, tx], [-s, c, ty], [0.0, 0.0, 1.0]]
    }

    /// Returns `[x, y, θ]` with the heading in radians.
    fn to_array(self) -> [f32; 3] {
        [self.position[0], self.position[1], self.heading.angle()]
    }
}

/// All the filter needs to know about SE(2).
impl Manifold<STATES, f32> for Pose {
    fn retract(&mut self, delta: &[f32; STATES]) {
        *self = self.compose(&Self::exp(*delta));
    }

    fn reset_covariance<P>(&self, delta: &[f32; STATES], p: &mut P)
    where
        P: ResetTarget<STATES, f32>,
    {
        reset_covariance_block(p, 0, &right_jacobian(*delta));
    }
}

/// Returns `((θ − sin θ)/θ², (1 − cos θ)/θ²)`, as series where the quotients would cancel.
fn arc_coefficients(theta: f32) -> [f32; 2] {
    let squared = theta * theta;

    if theta.abs() < 0.1 {
        [
            theta / 6.0 * (1.0 - squared / 20.0),
            0.5 * (1.0 - squared / 12.0 * (1.0 - squared / 30.0)),
        ]
    } else {
        [
            (theta - theta.sin()) / squared,
            (1.0 - theta.cos()) / squared,
        ]
    }
}

/// Returns the right Jacobian of SE(2) (Solà et al., arXiv:1812.01537, eq. (163)).
fn right_jacobian([x, y, theta]: [f32; 3]) -> Mat3 {
    let [alpha, beta] = arc_coefficients(theta);
    let (a, b) = (1.0 - theta * alpha, theta * beta);

    [
        [a, b, x * alpha - y * beta],
        [-b, a, x * beta + y * alpha],
        [0.0, 0.0, 1.0],
    ]
}

/// The process noise variances `(forward, sideways, turn)` of one step in the robot's frame.
fn process_noise() -> [f32; 3] {
    [SPEED_STD, SLIP_STD, TURN_STD].map(|std| (std * DT) * (std * DT))
}

/// Writes the diagonal prior covariance.
fn write_prior(p: &mut impl MatrixMut<STATES, STATES, f32>) {
    for (i, std) in [PRIOR_POSITION_STD, PRIOR_POSITION_STD, PRIOR_HEADING_STD]
        .into_iter()
        .enumerate()
    {
        p.set(i, i, std * std);
    }
}

/// Sets `H = [I₂ 0]` and the noise of the fixes, which are the same for both filters.
fn configure_fix(fix: &mut Fix<'_>, sigma: f32) {
    fix.observation_jacobian_matrix_mut().apply(|h| {
        h.set(0, 0, 1.0);
        h.set(1, 1, 1.0);
    });
    fix.measurement_noise_covariance_mut()
        .make_scalar(sigma * sigma);
}

/// Writes a position fix into the measurement.
fn write_measurement(fix: &mut Fix<'_>, z: [f32; 2]) {
    fix.measurement_vector_mut().apply(|vec| {
        vec.set_row(0, z[0]);
        vec.set_row(1, z[1]);
    });
}

/// The manifold filter: a [`Pose`] and its error in the robot's frame.
struct OnManifold<'a> {
    /// The filter of the pose.
    filter: ManifoldKalman<Pose, BorrowedKalman<'a, STATES, f32>>,
    /// The position fix.
    fix: Fix<'a>,
}

impl<'a> OnManifold<'a> {
    /// Creates the filter at the initial guess. Its process noise is the same on every step.
    fn new(filter: BorrowedKalman<'a, STATES, f32>, fix: Fix<'a>, guess: Pose) -> Self {
        let mut filter = ManifoldKalman::new(filter, guess);
        filter.estimate_covariance_mut().apply(write_prior);
        filter.direct_process_noise_mut().apply(|q| {
            for (i, variance) in process_noise().into_iter().enumerate() {
                q.set(i, i, variance);
            }
        });

        Self { filter, fix }
    }

    /// Moves the pose by one odometry step. The Jacobian does not depend on the estimate.
    fn predict(&mut self, step: &Pose) {
        let transition = step.error_transition();
        self.filter.state_transition_jacobian_mut().apply(|a| {
            for (r, row) in transition.iter().enumerate() {
                for (c, &value) in row.iter().enumerate() {
                    a.set(r, c, value);
                }
            }
        });

        self.filter.predict(|pose| *pose = pose.compose(step));
    }

    /// Corrects with a position fix, with the innovation rotated into the robot's frame.
    fn correct(&mut self, z: [f32; 2]) {
        write_measurement(&mut self.fix, z);
        self.filter.correct_with(
            &mut self.fix,
            |pose, h| {
                h.set_row(0, pose.position[0]);
                h.set_row(1, pose.position[1]);
            },
            |pose, y| {
                let [x, left] = pose.heading.inverse_rotate([y[0], y[1]]);
                y[0] = x;
                y[1] = left;
            },
        );
    }
}

/// The plain EKF on the vector `(x, y, θ)` in the world frame.
struct Plain<'a> {
    /// The filter.
    filter: BorrowedKalman<'a, STATES, f32>,
    /// The position fix.
    fix: Fix<'a>,
}

impl<'a> Plain<'a> {
    /// Creates the filter at the initial guess.
    fn new(mut filter: BorrowedKalman<'a, STATES, f32>, fix: Fix<'a>, guess: Pose) -> Self {
        filter.state_vector_mut().apply(|x| {
            for (i, value) in guess.to_array().into_iter().enumerate() {
                x.set_row(i, value);
            }
        });
        filter.estimate_covariance_mut().apply(write_prior);

        Self { filter, fix }
    }

    /// Returns the estimate.
    fn pose(&self) -> Pose {
        let x = self.filter.state_vector();

        Pose {
            position: [x.get_row(0), x.get_row(1)],
            heading: So2::new(x.get_row(2)),
        }
    }

    /// Moves the estimate by one odometry step. Jacobian and noise use the estimated heading.
    fn predict(&mut self, step: &Pose) {
        let pose = self.pose();
        let moved = pose.compose(step);
        let [dx, dy] = pose.heading.rotate(step.position);
        self.filter.state_transition_jacobian_mut().apply(|a| {
            a.make_identity();
            a.set(0, 2, -dy);
            a.set(1, 2, dx);
        });

        let [forward, sideways, turn] = process_noise();
        let [c, s] = pose.heading.rotate([1.0, 0.0]);
        self.filter.direct_process_noise_mut().apply(|q| {
            q.set(0, 0, c * c * forward + s * s * sideways);
            q.set(0, 1, c * s * (forward - sideways));
            q.set(1, 0, c * s * (forward - sideways));
            q.set(1, 1, s * s * forward + c * c * sideways);
            q.set(2, 2, turn);
        });

        self.filter.predict_nonlinear(|_, next| {
            for (i, value) in moved.to_array().into_iter().enumerate() {
                next.set_row(i, value);
            }
        });
    }

    /// Corrects with a position fix and wraps the heading.
    fn correct(&mut self, z: [f32; 2]) {
        write_measurement(&mut self.fix, z);
        self.filter.correct_nonlinear(&mut self.fix, |x, h| {
            h.set_row(0, x.get_row(0));
            h.set_row(1, x.get_row(1));
        });

        self.filter
            .state_vector_mut()
            .apply(|x| x.set_row(2, wrap_pi(x.get_row(2))));
    }
}

/// The robot and its noisy sensors.
struct World {
    /// The true pose.
    truth: Pose,
    /// The noise source.
    noise: Noise,
    /// Standard deviation of a position fix per axis in meters.
    sigma: f32,
}

impl World {
    /// Returns a normal sample with the given standard deviation.
    #[allow(clippy::cast_possible_truncation)]
    fn gaussian(&mut self, std: f32) -> f32 {
        std * self.noise.gaussian() as f32
    }

    /// Drives one step of the slalom and returns it as the odometry measured it.
    #[allow(clippy::cast_precision_loss)]
    fn drive(&mut self, k: usize) -> Pose {
        let turn = 0.4 * (0.2 * k as f32 * DT).sin();
        let step = Pose::exp([SPEED * DT, 0.0, turn * DT]);
        self.truth = self.truth.compose(&step);

        let speed = SPEED + self.gaussian(SPEED_STD);
        let turn = turn + self.gaussian(TURN_STD);
        Pose::exp([speed * DT, 0.0, turn * DT])
    }

    /// Returns a position fix of the true pose.
    fn fix(&mut self) -> [f32; 2] {
        self.truth.position.map(|p| p + self.gaussian(self.sigma))
    }
}

/// Writes a pose to three channels, with the heading in degrees.
fn put(trace: &mut Trace<'_>, channel: usize, k: usize, pose: &Pose) {
    let [x, y, heading] = pose.to_array();
    for (i, value) in [x, y, heading.to_degrees()].into_iter().enumerate() {
        trace.set(channel + i, k, value);
    }
}

/// Returns the time in seconds after which the error in `channel` stays below [`FOUND`], or
/// NaN if it is still larger at the end of the run.
#[allow(clippy::cast_precision_loss)]
fn found_after(trace: &Trace<'_>, channel: usize) -> f32 {
    let last = (0..STEPS)
        .rev()
        .find(|&k| trace.get(channel, k) >= FOUND || trace.get(channel, k).is_nan());

    match last {
        None => 0.0,
        Some(k) if k + 1 == STEPS => f32::NAN,
        Some(k) => (k + 1) as f32 * DT,
    }
}

/// Simulates one run and writes it to the trace.
///
/// Channels: see [`channel`], one entry per odometry step (10 Hz), starting with the initial
/// guess. Summary, always the manifold filter first: `[time until the heading error stays
/// below 10° in s or NaN (2), RMS position error in m (2), RMS heading error over the last
/// 10 s in degrees (2)]`.
///
/// * `seed` - Noise seed.
/// * `offset` - Initial heading error of both filters in degrees, `-180..=180`.
/// * `sigma` - Standard deviation of a position fix per axis in m, `0.05..=5`.
#[cfg_attr(not(test), unsafe(no_mangle))]
pub extern "C" fn pose_run(seed: u32, offset: f32, sigma: f32) -> u32 {
    let offset = knob(offset, -180.0, 180.0).to_radians();
    let sigma = knob(sigma, 0.05, 5.0);

    let start = Pose::exp([0.0; 3]);
    let guess = Pose::exp([0.0, 0.0, offset]);
    let mut world = World {
        truth: start,
        noise: Noise::new(seed),
        sigma,
    };

    let mut filters = [const { FilterStorage::<STATES, f32>::new(0.0) }; 2];
    let mut fixes = [const { ObservationStorage::<STATES, 2, f32>::new(0.0) }; 2];
    let [manifold_filter, plain_filter] = filters.each_mut().map(FilterStorage::build);
    let [mut manifold_fix, mut plain_fix] = fixes.each_mut().map(ObservationStorage::build);
    configure_fix(&mut manifold_fix, sigma);
    configure_fix(&mut plain_fix, sigma);
    let mut manifold = OnManifold::new(manifold_filter, manifold_fix, guess);
    let mut plain = Plain::new(plain_filter, plain_fix, guess);

    record(channel::COUNT, STEPS, |trace, summary| {
        for k in 0..STEPS {
            let mut z = [f32::NAN; 2];
            if k > 0 {
                let step = world.drive(k);
                manifold.predict(&step);
                plain.predict(&step);
            }
            if k > 0 && k % FIX_EVERY == 0 {
                z = world.fix();
                manifold.correct(z);
                plain.correct(z);
            }

            put(trace, channel::TRUTH, k, &world.truth);
            trace.set(channel::FIX, k, z[0]);
            trace.set(channel::FIX + 1, k, z[1]);
            let estimates = [*manifold.filter.nominal(), plain.pose()];
            for (i, pose) in estimates.iter().enumerate() {
                put(trace, channel::MANIFOLD + 3 * i, k, pose);
                let error = wrap_pi(pose.heading.angle() - world.truth.heading.angle());
                trace.set(channel::ERROR + i, k, error.abs().to_degrees());
            }
        }

        summarize(trace, summary);
    })
}

/// Writes the summary of a recorded run, see [`pose_run`].
#[allow(clippy::cast_possible_truncation)]
fn summarize(trace: &Trace<'_>, summary: &mut [f32]) {
    for i in 0..2 {
        let estimate = channel::MANIFOLD + 3 * i;
        let offset = |c: usize, k: usize| {
            f64::from(trace.get(estimate + c, k) - trace.get(channel::TRUTH + c, k))
        };

        summary[i] = found_after(trace, channel::ERROR + i);
        summary[2 + i] = rms((0..STEPS).map(|k| offset(0, k).hypot(offset(1, k)))) as f32;
        summary[4 + i] =
            rms((STEPS - 100..STEPS).map(|k| f64::from(trace.get(channel::ERROR + i, k)))) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs 100 seeds and returns the median time to the heading (manifold, plain), with runs
    /// that never find it counted as the full run.
    fn median_times(offset: f32) -> [f32; 2] {
        let mut times = [const { Vec::new() }; 2];
        for seed in 1..=100 {
            pose_run(seed, offset, 0.5);
            let found: [f32; 2] = crate::lab::summary();
            for (times, t) in times.iter_mut().zip(found) {
                times.push(if t.is_nan() { 60.0 } else { t });
            }
        }

        times.map(|mut t| {
            t.sort_by(f32::total_cmp);
            t[50]
        })
    }

    #[test]
    fn the_manifold_filter_turns_around_sooner() {
        let [manifold, plain] = median_times(170.0);
        assert!(manifold < 0.5 * plain, "{manifold} s vs {plain} s");
    }

    #[test]
    fn both_agree_for_a_moderate_error() {
        let [manifold, plain] = median_times(45.0);
        assert!((manifold - plain).abs() <= 1.0, "{manifold} s vs {plain} s");
    }

    #[test]
    fn extreme_knobs_stay_finite() {
        for (seed, offset, sigma) in [(0, f32::NAN, 0.0), (u32::MAX, 999.0, 999.0)] {
            pose_run(seed, offset, sigma);
            let s: [f32; 6] = crate::lab::summary();
            assert!(s[2..].iter().all(|v| v.is_finite()), "{s:?}");
        }
    }

    /// Returns the error of `to` seen from `from`, to first order in the error.
    fn error(from: &Pose, to: &Pose) -> [f32; 3] {
        let difference = core::array::from_fn(|i| to.position[i] - from.position[i]);
        let [forward, left] = from.heading.inverse_rotate(difference);

        [
            forward,
            left,
            wrap_pi(to.heading.angle() - from.heading.angle()),
        ]
    }

    /// Asserts that `jacobian` maps the small error `delta` to `actual`.
    fn assert_maps(jacobian: &Mat3, delta: [f32; 3], actual: [f32; 3]) {
        for (row, actual) in jacobian.iter().zip(actual) {
            let expected: f32 = row.iter().zip(delta).map(|(a, b)| a * b).sum();
            assert!((expected - actual).abs() < 2e-4, "{expected} vs {actual}");
        }
    }

    #[test]
    fn jacobians_match_finite_differences() {
        let delta = [4e-3, -6e-3, 5e-3];
        for tau in [[0.3, -0.2, 1.1], [0.5, 0.4, 0.05], [-1.0, 2.0, -2.5]] {
            let step = Pose::exp(tau);

            let after = Pose::exp(delta).compose(&step);
            assert_maps(&step.error_transition(), delta, error(&step, &after));

            let shifted = Pose::exp(core::array::from_fn(|i| tau[i] + delta[i]));
            assert_maps(&right_jacobian(tau), delta, error(&step, &shifted));
        }
    }
}
