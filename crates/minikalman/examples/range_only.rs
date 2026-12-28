//! Tracks a point from its distance to one anchor, with the error in two kinds of coordinates.
//!
//! A robot knows its velocity well and measures its distance to a beacon at the origin. One distance
//! only says that the robot is somewhere on a circle. The direction follows from the motion, over many
//! measurements.
//!
//! ## Two coordinates for one state
//!
//! The state is the Cartesian position in both cases, and so is the motion. What differs is the error
//! that the filter estimates:
//!
//! - **Cartesian**: `p ← p + δ`. The motion is linear in `δ`, the distance is not. After a distance
//!   measurement, the possible positions form an arc, but a Gaussian in `δ` is a straight ellipse.
//! - **Polar**: `p ← e^δ₂ · Rot(δ₁) · p`. The distance only depends on `δ₂`, and a Gaussian in `δ`
//!   bends along the arc. Now the motion is nonlinear.
//!
//! The motion is known well and the start is not, so the measurement is the harder part. Scheiber et
//! al. ([arXiv:2612.26910](https://arxiv.org/abs/2612.26910)) recommend to choose the coordinates for
//! the measurement then.
//!
//! ## What to expect
//!
//! The coordinates matter more than the kind of filter. With the Cartesian error, the unscented filter
//! is better than the extended one, but both are far behind the polar error. With the polar error, both
//! filters are about equally good, because the motion per step is small against the distance. The
//! unscented filter then still saves the Jacobians.
//!
//! ## Output and bounds
//!
//! The example runs an extended and an unscented filter with each error on the same random runs. It
//! prints the root mean square position errors and fails unless both filters are better with the polar
//! error than any filter with the Cartesian one. The noise is seeded, so the output is the same on every run.
//!
//! Run with `cargo run --example range-only --features=std`.

#![forbid(unsafe_code)]

use minikalman::manifold::{LocalDifference, Manifold, ManifoldKalman, So2, numeric_jacobian};
use minikalman::prelude::*;
use minikalman::{extended, unscented};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

/// Number of random runs.
const RUNS: u64 = 500;

/// Steps per run.
const STEPS: usize = 60;

/// Time step in seconds.
const DT: f64 = 0.5;

/// The true position at the start, in meters.
const START: [f64; 2] = [10.0, 0.0];

/// The measured velocity, in meters per second.
const VELOCITY: [f64; 2] = [-0.1, 0.5];

/// Standard deviation of the velocity noise, in meters per second.
const VELOCITY_NOISE: f64 = 0.02;

/// Standard deviation of the distance noise, in meters.
const RANGE_NOISE: f64 = 0.3;

/// Standard deviation of the bearing of the start, in radians.
const PRIOR_BEARING: f64 = 0.6;

/// Standard deviation of the distance of the start, relative to the distance.
const PRIOR_RANGE: f64 = 0.03;

/// A position whose error is a rotation around the origin and the logarithm of a scale.
#[derive(Clone)]
struct PolarError([f64; 2]);

impl Manifold<2, f64> for PolarError {
    fn retract(&mut self, &[angle, log_scale]: &[f64; 2]) {
        let scale = log_scale.exp();
        self.0 = So2::new(angle).rotate(self.0).map(|v| v * scale);
    }
}

impl LocalDifference<2, f64> for PolarError {
    fn difference(&self, origin: &Self) -> [f64; 2] {
        let angle = So2::new(bearing(self.0)).difference(&So2::new(bearing(origin.0)));

        [angle[0], (range(self.0) / range(origin.0)).ln()]
    }
}

/// A state with a position, and the prior and the motion noise in the coordinates of its error.
trait Position: Manifold<2, f64> + LocalDifference<2, f64> + Clone {
    /// Creates the state from a position.
    fn new(position: [f64; 2]) -> Self;

    /// Returns the position.
    fn position(&self) -> [f64; 2];

    /// Returns the covariance of the error at the start.
    fn prior(&self) -> [f64; 4];

    /// Returns the variance of the motion noise in each entry of the error.
    fn motion_noise(&self) -> f64;

    /// Moves the state by one step.
    fn advance(&mut self) {
        let [x, y] = self.position();
        *self = Self::new([x + VELOCITY[0] * DT, y + VELOCITY[1] * DT]);
    }
}

impl Position for [f64; 2] {
    fn new(position: [f64; 2]) -> Self {
        position
    }

    fn position(&self) -> [f64; 2] {
        *self
    }

    /// The polar prior of the example, linearized at the position.
    fn prior(&self) -> [f64; 4] {
        let [x, y] = *self;
        let (b, r) = (PRIOR_BEARING * PRIOR_BEARING, PRIOR_RANGE * PRIOR_RANGE);
        let xy = (r - b) * x * y;

        [r * x * x + b * y * y, xy, xy, r * y * y + b * x * x]
    }

    fn motion_noise(&self) -> f64 {
        (VELOCITY_NOISE * DT).powi(2)
    }
}

impl Position for PolarError {
    fn new(position: [f64; 2]) -> Self {
        Self(position)
    }

    fn position(&self) -> [f64; 2] {
        self.0
    }

    fn prior(&self) -> [f64; 4] {
        [
            PRIOR_BEARING * PRIOR_BEARING,
            0.0,
            0.0,
            PRIOR_RANGE * PRIOR_RANGE,
        ]
    }

    /// An error of `d` meters is an angle or a relative distance of `d / r`.
    fn motion_noise(&self) -> f64 {
        (VELOCITY_NOISE * DT / range(self.0)).powi(2)
    }
}

/// One random run: what the robot starts with, what it measures, and where it is.
struct Run {
    /// The initial estimate.
    prior: [f64; 2],
    /// The measured distances.
    ranges: Vec<f64>,
    /// The true positions.
    truth: Vec<[f64; 2]>,
}

/// Runs a filter and returns the estimated positions.
type Filter = fn(&Run) -> Vec<[f64; 2]>;

fn main() {
    let runs: Vec<_> = (0..RUNS).map(generate).collect();
    let filters: [(&str, Filter); 4] = [
        ("extended, Cartesian error", extended::<[f64; 2]>),
        ("extended, polar error", extended::<PolarError>),
        ("unscented, Cartesian error", unscented::<[f64; 2]>),
        ("unscented, polar error", unscented::<PolarError>),
    ];

    println!("Position error (RMSE) in meters, {RUNS} runs:\n");
    println!("{:28} {:>10} {:>10}", "", "all steps", "last step");
    let errors = filters.map(|(name, filter)| {
        let (all, last) = position_errors(&runs, filter);
        println!("{name:28} {all:10.2} {last:10.2}");
        all
    });

    let [extended, extended_polar, unscented, unscented_polar] = errors;
    assert!(
        extended_polar.max(unscented_polar) < extended.min(unscented),
        "the polar error must be better with both filters"
    );
}

/// Returns the root mean square position error over all steps and over the last steps only.
fn position_errors(runs: &[Run], filter: Filter) -> (f64, f64) {
    let (mut all, mut last) = (0.0, 0.0);
    for run in runs {
        let squares = filter(run).into_iter().zip(&run.truth).map(|(p, t)| {
            let (dx, dy) = (p[0] - t[0], p[1] - t[1]);
            dx * dx + dy * dy
        });
        let squares: Vec<_> = squares.collect();
        all += squares.iter().sum::<f64>() / STEPS as f64;
        last += squares[STEPS - 1];
    }

    let count = runs.len() as f64;
    ((all / count).sqrt(), (last / count).sqrt())
}

/// Runs the extended filter on the state `N`, with numeric Jacobians.
fn extended<N: Position>(run: &Run) -> Vec<[f64; 2]> {
    let mut storage = extended::FilterStorage::<2, f64>::new(0.0);
    let mut range_storage = extended::ObservationStorage::<2, 1, f64>::new(0.0);
    let mut filter = ManifoldKalman::new(storage.build(), N::new(run.prior));
    let mut sensor = range_storage.build();
    let prior = filter.nominal().prior();
    filter
        .estimate_covariance_mut()
        .as_mut_slice()
        .copy_from_slice(&prior);
    sensor
        .measurement_noise_covariance_mut()
        .make_scalar(RANGE_NOISE * RANGE_NOISE);

    let step = |&z: &f64| {
        let before = filter.nominal().clone();
        let after = |state: &N| {
            let mut state = state.clone();
            state.advance();
            state
        };
        let a = filter.state_transition_jacobian_mut();
        numeric_jacobian(&before, &[1e-5; 2], after, a);
        let noise = before.motion_noise();
        filter.direct_process_noise_mut().make_scalar(noise);
        filter.predict(N::advance);

        let h = sensor.observation_jacobian_matrix_mut();
        let distance = |state: &N| [range(state.position())];
        numeric_jacobian(filter.nominal(), &[1e-5; 2], distance, h);
        sensor.measurement_vector_mut().set_row(0, z);
        let status = filter.correct(&mut sensor, |state, z| {
            z.set_row(0, range(state.position()));
        });
        assert!(status.is_applied());

        filter.nominal().position()
    };
    run.ranges.iter().map(step).collect()
}

/// Runs the unscented filter on the state `N`.
fn unscented<N: Position>(run: &Run) -> Vec<[f64; 2]> {
    let mut storage = unscented::FilterStorage::<2, 5, f64>::new(0.0);
    let mut range_storage = unscented::ObservationStorage::<2, 1, 5, f64>::new(0.0);
    let mut filter = ManifoldKalman::unscented(storage.build(1.0, 2.0, 1.0), N::new(run.prior));
    let mut sensor = range_storage.build();
    let prior = filter.nominal().prior();
    filter
        .estimate_covariance_mut()
        .as_mut_slice()
        .copy_from_slice(&prior);
    sensor
        .measurement_noise_covariance_mut()
        .make_scalar(RANGE_NOISE * RANGE_NOISE);

    let step = |&z: &f64| {
        let noise = filter.nominal().motion_noise();
        filter.direct_process_noise_mut().make_scalar(noise);
        filter.predict(N::advance);

        sensor.measurement_vector_mut().set_row(0, z);
        let status = filter.correct(&mut sensor, |state, z| z[0] = range(state.position()));
        assert!(status.is_applied());

        filter.nominal().position()
    };
    run.ranges.iter().map(step).collect()
}

/// Generates a run from its number.
fn generate(seed: u64) -> Run {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };

    let mut prior = PolarError(START);
    prior.retract(&[PRIOR_BEARING * normal(), PRIOR_RANGE * normal()]);

    let mut position = START;
    let (truth, ranges) = (0..STEPS)
        .map(|_| {
            position.advance();
            position = position.map(|p| p + VELOCITY_NOISE * DT * normal());
            (position, range(position) + RANGE_NOISE * normal())
        })
        .unzip();

    Run {
        prior: prior.0,
        ranges,
        truth,
    }
}

/// Returns the distance of `p` from the beacon.
fn range([x, y]: [f64; 2]) -> f64 {
    x.hypot(y)
}

/// Returns the direction of `p` from the beacon in radians.
fn bearing([x, y]: [f64; 2]) -> f64 {
    y.atan2(x)
}
