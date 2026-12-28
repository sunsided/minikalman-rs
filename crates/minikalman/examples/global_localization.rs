//! Finds a robot that knows neither its position nor its heading, with a particle filter.
//!
//! Once per second, a robot measures its distance to two beacons on the center line `y = 0`, and its
//! odometry reports the distance and the turn since the last second. Its state is `[x, y, θ]`.
//!
//! ## Why a Kalman filter is not enough
//!
//! The ranges are the same for a robot at `(x, y)` and at the mirrored position `(x, −y)`. While the
//! robot drives straight ahead, the mirrored path explains all measurements equally well. Only a turn
//! tells them apart: the odometry says "left", but the mirrored robot would have to turn right.
//!
//! So the belief has two peaks for some seconds, and at the start any heading is possible for both. One
//! Gaussian cannot describe that. A particle filter keeps both peaks until the turn decides.
//!
//! ## The start decides how many particles you need
//!
//! The first ranges place the particles: each one gets a position that fits them, on a random side, and
//! a random heading. The simpler way is to spread the particles evenly over the field. Then only a few of
//! them are near the robot, and one of the two peaks often dies out by chance.
//!
//! ## Output and bounds
//!
//! The example first shows one run: both sides of the center line stay possible until the robot turns,
//! and then the true side wins. Until then, the probability is not exactly one half, because each
//! resampling adds some randomness. With fewer particles, it varies more. Then the example repeats the
//! task from many random starts with different numbers of particles, and shows how often the filter
//! finds the robot.
//!
//! A run counts as found if the position error is below 0.5 m at the end. The example fails if 1000
//! particles find the robot in fewer than 95 % of the runs, or if one side wins too early in the first
//! run.
//!
//! The noise is seeded, so the output is the same on every run.
//!
//! Run with `cargo run --example global-localization --features=std`.

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use minikalman::particle::{ParticleFilter, workspace_len};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

/// The robot starts with `x` and `y` between minus and plus this value, in meters.
const START_AREA: f32 = 2.5;

/// Distance of each beacon from the origin in meters.
const BEACON_X: f32 = 3.0;

/// Positions of the two beacons in meters.
const BEACONS: [[f32; 2]; 2] = [[-BEACON_X, 0.0], [BEACON_X, 0.0]];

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

/// The position error in meters below which the robot counts as found.
const FOUND_BELOW: f32 = 0.5;

/// Number of particles in the shown run, and the largest number in the comparison.
const PARTICLES: usize = 1000;

/// Number of random starts in the comparison.
const RUNS: u64 = 200;

/// Position and heading of the robot. Each particle is one of these.
#[derive(Clone, Copy)]
struct Pose {
    /// Position `[x, y]` in meters.
    position: [f32; 2],
    /// Heading in radians.
    heading: f32,
}

impl Pose {
    /// Draws a start pose of the robot, away from the border of the field.
    fn random(rng: &mut StdRng) -> Self {
        Self {
            position: [(); 2].map(|()| rng.gen_range(-START_AREA..START_AREA)),
            heading: rng.gen_range(-PI..PI),
        }
    }

    /// Draws a guess that fits the measured ranges, on a random side and with any heading.
    fn from_ranges(ranges: [f32; 2], rng: &mut StdRng) -> Self {
        let [left, right] = ranges.map(|range| range + normal(RANGE_SIGMA).sample(rng));

        // Where the circles around the two beacons cross. If they do not, take the closest point.
        let x = (left * left - right * right) / (4.0 * BEACON_X);
        let y = (left * left - (x + BEACON_X).powi(2)).max(0.0).sqrt();
        Self {
            position: [x, if rng.r#gen() { y } else { -y }],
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

    /// Returns the distance to each beacon.
    fn ranges(&self) -> [f32; 2] {
        BEACONS.map(|beacon| distance(self.position, beacon))
    }
}

/// What the robot measures in one second, and where it really is.
struct Second {
    /// Distance and turn from the odometry.
    odometry: [f32; 2],
    /// Range to each beacon.
    ranges: [f32; 2],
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

/// Drives the robot from a random start and records the measurements.
fn simulate(rng: &mut StdRng) -> Vec<Second> {
    let mut robot = Pose::random(rng);

    (0..SECONDS)
        .map(|second| {
            let turn = if second < STRAIGHT { 0.0 } else { TURN };
            robot.advance(SPEED, turn);

            Second {
                odometry: [
                    SPEED + normal(DISTANCE_SIGMA).sample(rng),
                    turn + normal(TURN_SIGMA).sample(rng),
                ],
                ranges: robot
                    .ranges()
                    .map(|range| range + normal(RANGE_SIGMA).sample(rng)),
                truth: robot.position,
            }
        })
        .collect()
}

/// The estimate after one second.
struct Estimate {
    /// Error of the mean position in meters.
    error: f32,
    /// Probability of the side of the center line where the robot really is.
    true_side: f32,
}

/// Runs a filter with `count` particles over a recorded run. The first estimate is for second two.
fn localize(count: usize, run: &[Second], rng: &mut StdRng) -> Vec<Estimate> {
    // The first ranges place the particles, so the filter must not use them a second time.
    let (first, rest) = run.split_first().expect("a run has several seconds");
    let mut particles: Vec<Pose> = (0..count)
        .map(|_| Pose::from_ranges(first.ranges, rng))
        .collect();
    let mut workspace = vec![0.0_f32; workspace_len(count)];
    let mut filter = ParticleFilter::new(&mut particles, &mut workspace)
        .expect("there are particles, and the workspace is large enough");

    // Twice the real odometry noise, so that the copies of a particle spread and refine the estimate.
    let distance_noise = normal(2.0 * DISTANCE_SIGMA);
    let turn_noise = normal(2.0 * TURN_SIGMA);

    rest.iter()
        .map(|second| {
            let [moved, turned] = second.odometry;
            filter.predict(|pose| {
                pose.advance(
                    moved + distance_noise.sample(rng),
                    turned + turn_noise.sample(rng),
                );
            });

            // If no particle fits, the filter keeps its belief and waits for the next measurement.
            let _ = filter.correct(|pose| log_likelihood(pose, second.ranges));

            if filter.effective_sample_size() < 0.5 * count as f32 {
                filter.resample(rng.r#gen());
            }

            let [x, y, true_side] = filter.mean(|pose| {
                let [x, y] = pose.position;
                [x, y, f32::from(u8::from(y * second.truth[1] > 0.0))]
            });
            Estimate {
                error: distance([x, y], second.truth),
                true_side,
            }
        })
        .collect()
}

/// Returns the log-likelihood of the measured ranges at a pose, without the constant term.
fn log_likelihood(pose: &Pose, measured: [f32; 2]) -> f32 {
    pose.ranges()
        .iter()
        .zip(measured)
        .map(|(range, measured)| {
            let error = (measured - range) / RANGE_SIGMA;
            -0.5 * error * error
        })
        .sum()
}

/// Shows one run second by second and checks that both sides stay possible until the turn.
fn print_one_run() {
    let mut rng = StdRng::seed_from_u64(3);
    let run = simulate(&mut rng);
    let estimates = localize(PARTICLES, &run, &mut rng);

    println!("One run with {PARTICLES} particles; the robot turns after {STRAIGHT} s:\n");
    println!("  time   P(true side)   error of the mean");
    for (i, estimate) in estimates.iter().enumerate().step_by(2) {
        println!(
            "  {:2} s   {:12.2}   {:15.2} m",
            i + 2,
            estimate.true_side,
            estimate.error
        );
    }

    let before = estimates[STRAIGHT - 2].true_side;
    assert!(
        (0.2..0.8).contains(&before),
        "one side won before the turn: {before}"
    );
    let end = estimates[estimates.len() - 1].true_side;
    assert!(end > 0.99, "the turn did not decide: {end}");
}

/// Returns the share of runs in which `count` particles find the robot.
fn success_rate(count: usize) -> f32 {
    let found = (0..RUNS)
        .filter(|&seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            let run = simulate(&mut rng);
            let estimates = localize(count, &run, &mut rng);
            estimates[estimates.len() - 1].error < FOUND_BELOW
        })
        .count();

    found as f32 / RUNS as f32
}

/// Shows one run, then the success rate for different numbers of particles.
fn main() {
    print_one_run();

    println!("\n{RUNS} random starts:\n");
    println!("  particles   memory    found");
    for count in [100, 200, 500, PARTICLES] {
        let rate = success_rate(count);
        let bytes = count * size_of::<Pose>() + workspace_len(count) * size_of::<f32>();
        println!(
            "  {count:9}   {:4.1} KB   {:4.1} %",
            bytes as f32 / 1000.0,
            100.0 * rate
        );
        assert!(
            count < PARTICLES || rate >= 0.95,
            "{count} particles found only {rate}"
        );
    }
}
