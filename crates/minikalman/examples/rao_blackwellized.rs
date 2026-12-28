//! Finds a robot whose clock is wrong, with a Kalman filter inside each particle.
//!
//! As in the `global-localization` example, a robot does not know its position or its heading, and
//! measures its distance to beacons on the center line `y = 0`. But here it measures the travel time of a
//! one-way radio signal, and its clock is not synchronized with those of the beacons. So all ranges are
//! too long by the same unknown offset, and that offset drifts.
//!
//! ## Five states, but only three to guess
//!
//! The state is `[x, y, θ]` and the clock with its offset and drift. A particle filter can sample all
//! five, but the number of particles it needs grows quickly with the number of states.
//!
//! The clock is a simple part, though. If you know the pose, the measured range minus the distance to the
//! beacon is the offset plus noise. That is a linear model with Gaussian noise, and a Kalman filter solves
//! it exactly. So each particle only guesses the pose, and carries a Kalman filter for the clock *given
//! that pose*. This is a Rao-Blackwellized particle filter.
//!
//! The Kalman filter also provides the weight of the particle: the likelihood of the measurement, which
//! `RegularObservation::log_likelihood` returns after the correction. All particles share one
//! `RegularObservation`, because only the mean and the covariance differ.
//!
//! ## When to use it
//!
//! - **Some states are linear if the others are known**, such as the offset of a sensor. Every state that
//!   moves into the Kalman filter is one less to guess.
//! - **These states must not move the others.** The clock does not change where the robot goes. A state
//!   that does, such as the bias of the odometry, needs a further step that this example does not show:
//!   the sampled motion is then a measurement of it.
//! - **It costs more per particle:** here 44 bytes instead of 28, and one correction with a 3 × 3
//!   innovation covariance. It needs far fewer particles in return.
//!
//! In this example, the covariance is the same in all particles, because neither the model nor the noise
//! depends on the pose. You could store it once. The example keeps it in the particle, which also works if
//! they differ.
//!
//! ## Output and bounds
//!
//! The example repeats the task from many random starts, and shows how often each filter finds the robot,
//! i.e. ends with a position error below 0.5 m. In some runs, neither filter finds it. More particles help
//! the Rao-Blackwellized filter only up to about 2000. The example fails unless 1000 particles with a
//! Kalman filter find the robot in at least 60 % of the runs, and three times as often as 1000 particles
//! without one.
//!
//! The noise is seeded, so the output is the same on every run.
//!
//! Run with `cargo run --example rao-blackwellized --features=std`.

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use minikalman::buffers::types::{EstimateCovarianceMatrixBuffer, StateVectorBuffer};
use minikalman::particle::{ParticleFilter, workspace_len};
use minikalman::prelude::*;
use minikalman::regular::ObservationStorage;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

/// The robot starts with `x` and `y` between minus and plus this value, in meters.
const START_AREA: f32 = 2.5;

/// The particles start with `x` and `y` between minus and plus this value, in meters.
const FIELD: f32 = 4.0;

/// Number of beacons.
const BEACONS: usize = 3;

/// Position of each beacon on the center line in meters.
const BEACON_X: [f32; BEACONS] = [-3.0, 0.0, 3.0];

/// Distance per second in meters.
const SPEED: f32 = 0.3;

/// Seconds before the robot starts to turn.
const STRAIGHT: usize = 10;

/// Seconds per run.
const SECONDS: usize = 30;

/// Turn per second in radians, after the straight part.
const TURN: f32 = 0.25;

/// Standard deviation of a measured range in meters.
const RANGE_SIGMA: f32 = 0.3;

/// Standard deviation of the measured distance per second in meters.
const DISTANCE_SIGMA: f32 = 0.03;

/// Standard deviation of the measured turn per second in radians.
const TURN_SIGMA: f32 = 0.03;

/// Standard deviation of the clock offset at the start, as a distance in meters.
const OFFSET_SIGMA: f32 = 5.0;

/// Standard deviation of the clock drift at the start in meters per second.
const DRIFT_SIGMA: f32 = 0.2;

/// Standard deviation of the change of the clock drift per second, in meters per second.
const DRIFT_NOISE: f32 = 0.01;

/// The position error in meters below which the robot counts as found.
const FOUND_BELOW: f32 = 0.5;

/// Number of random starts in the comparison.
const RUNS: u64 = 100;

/// Position and heading of the robot.
#[derive(Clone, Copy)]
struct Pose {
    /// Position `[x, y]` in meters.
    position: [f32; 2],
    /// Heading in radians.
    heading: f32,
}

impl Pose {
    /// Draws a pose with `x` and `y` between minus and plus `area`.
    fn random(area: f32, rng: &mut StdRng) -> Self {
        Self {
            position: [(); 2].map(|()| rng.gen_range(-area..area)),
            heading: rng.gen_range(-PI..PI),
        }
    }

    /// Turns the pose, then moves it ahead.
    fn advance(&mut self, distance: f32, turn: f32) {
        self.heading += turn;
        let (sin, cos) = self.heading.sin_cos();
        self.position[0] += distance * cos;
        self.position[1] += distance * sin;
    }

    /// Moves the pose by the measured odometry, with random noise.
    fn advance_noisy(&mut self, [distance, turn]: [f32; 2], rng: &mut StdRng) {
        // Twice the real noise, so that the copies of a particle spread and refine the estimate.
        self.advance(
            distance + normal(2.0 * DISTANCE_SIGMA).sample(rng),
            turn + normal(2.0 * TURN_SIGMA).sample(rng),
        );
    }

    /// Returns the true distance to each beacon.
    fn ranges(&self) -> [f32; BEACONS] {
        BEACON_X.map(|x| (self.position[0] - x).hypot(self.position[1]))
    }
}

/// A particle that samples the pose and the clock.
#[derive(Clone)]
struct Sampled {
    /// The guessed pose.
    pose: Pose,
    /// The guessed clock offset in meters and its drift in meters per second.
    clock: [f32; 2],
}

/// A particle that samples only the pose, and estimates the clock with a Kalman filter.
#[derive(Clone)]
struct Marginalized {
    /// The guessed pose.
    pose: Pose,
    /// Mean of the clock offset in meters and of its drift in meters per second, for this pose.
    clock: [f32; 2],
    /// Covariance of `clock`, row by row.
    covariance: [f32; 4],
}

impl Marginalized {
    /// Predicts the clock: the drift adds to the offset. `P ← A×P×Aᵀ + Q` with `A = [1 1; 0 1]`.
    fn predict_clock(&mut self) {
        self.clock[0] += self.clock[1];

        let [offset, cross, _, drift] = self.covariance;
        let cross_next = cross + drift;
        self.covariance = [
            offset + cross + cross_next,
            cross_next,
            cross_next,
            drift + DRIFT_NOISE * DRIFT_NOISE,
        ];
    }
}

/// What the robot measures in one second, and where it really is.
struct Second {
    /// Distance and turn from the odometry.
    odometry: [f32; 2],
    /// Range to each beacon, including the clock offset.
    ranges: [f32; BEACONS],
    /// The true position.
    truth: [f32; 2],
}

/// Returns the distance between two points.
fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Creates a normal distribution around zero.
fn normal(sigma: f32) -> Normal<f32> {
    Normal::new(0.0, sigma).expect("the standard deviations are finite")
}

/// Draws a clock offset and drift from what is known at the start.
fn random_clock(rng: &mut StdRng) -> [f32; 2] {
    [OFFSET_SIGMA, DRIFT_SIGMA].map(|sigma| normal(sigma).sample(rng))
}

/// Drives the robot from a random start and records the measurements.
fn simulate(rng: &mut StdRng) -> Vec<Second> {
    let mut robot = Pose::random(START_AREA, rng);
    let mut clock = random_clock(rng);

    (0..SECONDS)
        .map(|second| {
            let turn = if second < STRAIGHT { 0.0 } else { TURN };
            robot.advance(SPEED, turn);
            clock[0] += clock[1];
            clock[1] += normal(DRIFT_NOISE).sample(rng);

            Second {
                odometry: [
                    SPEED + normal(DISTANCE_SIGMA).sample(rng),
                    turn + normal(TURN_SIGMA).sample(rng),
                ],
                ranges: robot
                    .ranges()
                    .map(|range| range + clock[0] + normal(RANGE_SIGMA).sample(rng)),
                truth: robot.position,
            }
        })
        .collect()
}

/// Runs a particle filter over a recorded run and returns the final position error in meters.
fn run_filter<S: Clone>(
    mut particles: Vec<S>,
    run: &[Second],
    rng: &mut StdRng,
    mut predict: impl FnMut(&mut S, [f32; 2], &mut StdRng),
    mut log_likelihood: impl FnMut(&mut S, [f32; BEACONS]) -> f32,
    position: impl Fn(&S) -> [f32; 2],
) -> f32 {
    let count = particles.len();
    let mut workspace = vec![0.0_f32; workspace_len(count)];
    let mut filter = ParticleFilter::new(&mut particles, &mut workspace)
        .expect("there are particles, and the workspace is large enough");

    for second in run {
        filter.predict(|particle| predict(particle, second.odometry, rng));

        // If no particle fits, the filter keeps its weights and waits for the next measurement.
        let _ = filter.correct(|particle| log_likelihood(particle, second.ranges));

        if filter.effective_sample_size() < 0.5 * count as f32 {
            filter.resample(rng.r#gen());
        }
    }

    let last = run.last().expect("a run has several seconds");
    distance(filter.mean(position), last.truth)
}

/// Localizes the robot with particles that sample all five states.
fn sample_everything(count: usize, run: &[Second], rng: &mut StdRng) -> f32 {
    let particles = (0..count)
        .map(|_| Sampled {
            pose: Pose::random(FIELD, rng),
            clock: random_clock(rng),
        })
        .collect();

    run_filter(
        particles,
        run,
        rng,
        |particle: &mut Sampled, odometry, rng| {
            particle.pose.advance_noisy(odometry, rng);
            particle.clock[0] += particle.clock[1];
            particle.clock[1] += normal(DRIFT_NOISE).sample(rng);
        },
        |particle, measured| {
            let ranges = particle.pose.ranges();
            let squares = measured.iter().zip(ranges).map(|(measured, range)| {
                let error = (measured - range - particle.clock[0]) / RANGE_SIGMA;
                error * error
            });
            -0.5 * squares.sum::<f32>()
        },
        |particle| particle.pose.position,
    )
}

/// Localizes the robot with particles that sample the pose and carry a Kalman filter for the clock.
fn marginalize_clock(count: usize, run: &[Second], rng: &mut StdRng) -> f32 {
    let particles = (0..count)
        .map(|_| Marginalized {
            pose: Pose::random(FIELD, rng),
            clock: [0.0; 2],
            covariance: [
                OFFSET_SIGMA * OFFSET_SIGMA,
                0.0,
                0.0,
                DRIFT_SIGMA * DRIFT_SIGMA,
            ],
        })
        .collect();

    // All particles share the sensor: every range contains the offset once, and never the drift.
    let mut storage = ObservationStorage::<2, BEACONS, f32>::new(0.0);
    let mut sensor = storage.build();
    sensor.observation_matrix_mut().apply(|h| {
        for beacon in 0..BEACONS {
            h.set(beacon, 0, 1.0);
        }
    });
    sensor
        .measurement_noise_covariance_mut()
        .make_scalar(RANGE_SIGMA * RANGE_SIGMA);

    run_filter(
        particles,
        run,
        rng,
        |particle: &mut Marginalized, odometry, rng| {
            particle.pose.advance_noisy(odometry, rng);
            particle.predict_clock();
        },
        |particle, measured| {
            // What is left of the ranges at this pose measures the clock.
            let ranges = particle.pose.ranges();
            sensor.measurement_vector_mut().apply(|z| {
                for beacon in 0..BEACONS {
                    z.set_row(beacon, measured[beacon] - ranges[beacon]);
                }
            });

            let mut x = StateVectorBuffer::from(particle.clock.as_mut_slice());
            let mut p = EstimateCovarianceMatrixBuffer::from(particle.covariance.as_mut_slice());
            if sensor.correct(&mut x, &mut p).is_applied() {
                sensor.log_likelihood()
            } else {
                f32::NEG_INFINITY
            }
        },
        |particle| particle.pose.position,
    )
}

/// Returns the share of runs in which a filter finds the robot.
fn success_rate(filter: impl Fn(&[Second], &mut StdRng) -> f32) -> f32 {
    let found = (0..RUNS)
        .filter(|&seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            let run = simulate(&mut rng);
            filter(&run, &mut rng) < FOUND_BELOW
        })
        .count();

    found as f32 / RUNS as f32
}

/// Returns the memory for `count` particles of type `S` with their weights, in kilobytes.
fn kilobytes<S>(count: usize) -> f32 {
    (count * size_of::<S>() + workspace_len(count) * size_of::<f32>()) as f32 / 1000.0
}

/// Compares both filters with the same numbers of particles.
fn main() {
    println!("Robot found, in {RUNS} random starts:\n");
    println!("  particles   all states sampled    clock in a Kalman filter");

    for count in [200, 1000] {
        let sampled = success_rate(|run, rng| sample_everything(count, run, rng));
        let marginalized = success_rate(|run, rng| marginalize_clock(count, run, rng));
        println!(
            "  {count:9}   {:4.0} % ({:4.1} KB)      {:4.0} % ({:4.1} KB)",
            100.0 * sampled,
            kilobytes::<Sampled>(count),
            100.0 * marginalized,
            kilobytes::<Marginalized>(count),
        );

        assert!(
            count < 1000 || (marginalized >= 0.6 && marginalized >= 3.0 * sampled),
            "{count} particles: {marginalized} with and {sampled} without a Kalman filter"
        );
    }
}
