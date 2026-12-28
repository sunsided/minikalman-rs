//! Particles: a robot with a wrong clock, found with and without a Kalman filter in each particle.
//!
//! A condensed port of the `rao-blackwellized` example. A robot knows neither where it is nor which
//! way it points. It measures its distance to three beacons on the line `y = 0`, but all distances
//! contain the same unknown clock offset, which drifts. Both filters are a [`ParticleFilter`] and get
//! the same readings, prior and noise. One samples the pose and the clock, five values. The other
//! samples only the pose, and each particle estimates the clock for its pose with a Kalman filter.

use core::f32::consts::PI;

use minikalman::buffers::types::{EstimateCovarianceMatrixBuffer, StateVectorBuffer};
use minikalman::particle::{ParticleFilter, workspace_len};
use minikalman::prelude::*;
use minikalman::regular::ObservationStorage;

use crate::lab::{Noise, Trace, knob, record};

/// Largest number of particles per filter.
const MAX_PARTICLES: usize = 2000;

/// Seconds per run, with one step per second.
const SECONDS: usize = 30;

/// Number of trace steps: the start and one per second.
const STEPS: usize = SECONDS + 1;

/// The robot starts with `x` and `y` between minus and plus this value in meters.
const START_AREA: f32 = 2.5;

/// The particles start with `x` and `y` between minus and plus this value in meters.
const FIELD: f32 = 4.0;

/// Number of beacons.
const BEACONS: usize = 3;

/// Position of each beacon on the line `y = 0` in meters.
const BEACON_X: [f32; BEACONS] = [-3.0, 0.0, 3.0];

/// Speed of the robot in m/s.
const SPEED: f32 = 0.3;

/// Seconds before the robot starts to turn.
const STRAIGHT: usize = 10;

/// Turn rate after the straight part in rad/s.
const TURN: f32 = 0.25;

/// Standard deviation of the measured distance per second in meters.
const DISTANCE_STD: f32 = 0.03;

/// Standard deviation of the measured turn per second in radians.
const TURN_STD: f32 = 0.03;

/// Standard deviation of the clock offset at the start, as a distance in meters.
const OFFSET_STD: f32 = 5.0;

/// Standard deviation of the clock drift at the start in m/s.
const DRIFT_STD: f32 = 0.2;

/// Standard deviation of the change of the clock drift per second in m/s.
const DRIFT_NOISE: f32 = 0.01;

/// A position error below this many meters counts as found.
const FOUND: f32 = 0.5;

/// The trace channels, in order. The filter that samples everything always comes first.
pub mod channel {
    /// True x, y in meters.
    pub const TRUTH: usize = 0;
    /// Estimated x, y of each filter.
    pub const ESTIMATE: usize = 2;
    /// Position error of each filter in meters.
    pub const ERROR: usize = 6;
    /// Number of dots per filter that show its belief.
    pub const DOTS: usize = 250;
    /// The x of all dots of the first filter, then their y, then the same for the second filter.
    pub const CLOUD: usize = 8;
    /// Number of channels.
    pub const COUNT: usize = CLOUD + 4 * DOTS;
}

/// Returns a normal sample with the given standard deviation.
#[allow(clippy::cast_possible_truncation)]
fn gaussian(noise: &mut Noise, std: f32) -> f32 {
    std * noise.gaussian() as f32
}

/// Returns a uniform sample between minus and plus `limit`.
#[allow(clippy::cast_possible_truncation)]
fn uniform(noise: &mut Noise, limit: f32) -> f32 {
    limit * (2.0 * noise.uniform() - 1.0) as f32
}

/// Draws a clock offset and drift from what is known at the start.
fn random_clock(noise: &mut Noise) -> [f32; 2] {
    [OFFSET_STD, DRIFT_STD].map(|std| gaussian(noise, std))
}

/// Position and heading of the robot.
#[derive(Clone, Copy)]
struct Pose {
    /// Position in meters.
    position: [f32; 2],
    /// Heading in radians.
    heading: f32,
}

impl Pose {
    /// Draws a pose with `x` and `y` between minus and plus `area`.
    fn random(area: f32, noise: &mut Noise) -> Self {
        Self {
            position: [(); 2].map(|()| uniform(noise, area)),
            heading: uniform(noise, PI),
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
    fn advance_noisy(&mut self, [distance, turn]: [f32; 2], noise: &mut Noise) {
        // Twice the real noise, so that the copies of a particle spread and refine the estimate.
        self.advance(
            distance + gaussian(noise, 2.0 * DISTANCE_STD),
            turn + gaussian(noise, 2.0 * TURN_STD),
        );
    }

    /// Returns the true distance to each beacon.
    fn ranges(&self) -> [f32; BEACONS] {
        BEACON_X.map(|x| (self.position[0] - x).hypot(self.position[1]))
    }
}

/// A guess of one filter.
trait Particle: Clone {
    /// What all particles share to weigh a measurement.
    type Sensor<'a>;

    /// Draws a particle from what is known at the start.
    fn random(noise: &mut Noise) -> Self;

    /// Returns the guessed pose.
    fn pose(&self) -> &Pose;

    /// Moves the particle by one second.
    fn predict(&mut self, odometry: [f32; 2], noise: &mut Noise);

    /// Returns the log-likelihood of the measured ranges.
    fn correct(&mut self, ranges: [f32; BEACONS], sensor: &mut Self::Sensor<'_>) -> f32;
}

/// A particle that samples the pose and the clock.
#[derive(Clone)]
struct Sampled {
    /// The guessed pose.
    pose: Pose,
    /// The guessed clock offset in meters and its drift in m/s.
    clock: [f32; 2],
}

impl Particle for Sampled {
    /// The standard deviation of a range in meters.
    type Sensor<'a> = f32;

    fn random(noise: &mut Noise) -> Self {
        Self {
            pose: Pose::random(FIELD, noise),
            clock: random_clock(noise),
        }
    }

    fn pose(&self) -> &Pose {
        &self.pose
    }

    fn predict(&mut self, odometry: [f32; 2], noise: &mut Noise) {
        self.pose.advance_noisy(odometry, noise);
        self.clock[0] += self.clock[1];
        self.clock[1] += gaussian(noise, DRIFT_NOISE);
    }

    fn correct(&mut self, measured: [f32; BEACONS], sigma: &mut f32) -> f32 {
        let squares = measured.iter().zip(self.pose.ranges()).map(|(z, range)| {
            let error = (z - range - self.clock[0]) / *sigma;
            error * error
        });

        -0.5 * squares.sum::<f32>()
    }
}

/// A particle that samples only the pose, and estimates the clock with a Kalman filter.
#[derive(Clone)]
struct Marginalized {
    /// The guessed pose.
    pose: Pose,
    /// Mean of the clock offset in meters and of its drift in m/s, for this pose.
    clock: [f32; 2],
    /// Covariance of `clock`, row by row.
    covariance: [f32; 4],
}

impl Particle for Marginalized {
    /// The ranges, which all contain the clock offset once and never the drift.
    type Sensor<'a> = minikalman::regular::BorrowedObservation<'a, 2, BEACONS, f32>;

    fn random(noise: &mut Noise) -> Self {
        Self {
            pose: Pose::random(FIELD, noise),
            clock: [0.0; 2],
            covariance: [OFFSET_STD * OFFSET_STD, 0.0, 0.0, DRIFT_STD * DRIFT_STD],
        }
    }

    fn pose(&self) -> &Pose {
        &self.pose
    }

    /// The drift adds to the offset: `P ← A×P×Aᵀ + Q` with `A = [1 1; 0 1]`.
    fn predict(&mut self, odometry: [f32; 2], noise: &mut Noise) {
        self.pose.advance_noisy(odometry, noise);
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

    fn correct(&mut self, measured: [f32; BEACONS], sensor: &mut Self::Sensor<'_>) -> f32 {
        // What is left of the ranges at this pose measures the clock.
        let ranges = self.pose.ranges();
        sensor.measurement_vector_mut().apply(|z| {
            for beacon in 0..BEACONS {
                z.set_row(beacon, measured[beacon] - ranges[beacon]);
            }
        });

        let mut x = StateVectorBuffer::from(self.clock.as_mut_slice());
        let mut p = EstimateCovarianceMatrixBuffer::from(self.covariance.as_mut_slice());
        if sensor.correct(&mut x, &mut p).is_applied() {
            sensor.log_likelihood()
        } else {
            f32::NEG_INFINITY
        }
    }
}

/// What the robot measures in one second, and where it really is.
#[derive(Clone, Copy)]
struct Second {
    /// Distance and turn from the odometry.
    odometry: [f32; 2],
    /// Range to each beacon, including the clock offset.
    ranges: [f32; BEACONS],
    /// The true position.
    truth: [f32; 2],
}

/// Drives the robot from a random start. The first entry is the start, which has no measurements.
fn simulate(noise: &mut Noise, sigma: f32) -> [Second; STEPS] {
    let mut robot = Pose::random(START_AREA, noise);
    let mut clock = random_clock(noise);

    core::array::from_fn(|k| {
        if k == 0 {
            return Second {
                odometry: [0.0; 2],
                ranges: [0.0; BEACONS],
                truth: robot.position,
            };
        }

        let turn = if k <= STRAIGHT { 0.0 } else { TURN };
        robot.advance(SPEED, turn);
        clock[0] += clock[1];
        clock[1] += gaussian(noise, DRIFT_NOISE);

        Second {
            odometry: [
                SPEED + gaussian(noise, DISTANCE_STD),
                turn + gaussian(noise, TURN_STD),
            ],
            ranges: robot
                .ranges()
                .map(|range| range + clock[0] + gaussian(noise, sigma)),
            truth: robot.position,
        }
    })
}

/// Runs a filter with `count` particles over a recorded run and writes it to the trace as the filter
/// with this `index`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn run_filter<P: Particle>(
    index: usize,
    count: usize,
    run: &[Second; STEPS],
    noise: &mut Noise,
    sensor: &mut P::Sensor<'_>,
    trace: &mut Trace<'_>,
) {
    let mut particles: [P; MAX_PARTICLES] = core::array::from_fn(|_| P::random(noise));
    let mut workspace = [0.0_f32; workspace_len(MAX_PARTICLES)];
    let mut filter = ParticleFilter::new(&mut particles[..count], &mut workspace)
        .expect("there are particles, and the workspace is large enough");

    for (k, second) in run.iter().enumerate() {
        if k > 0 {
            filter.predict(|particle| particle.predict(second.odometry, noise));

            // If no particle fits, the filter keeps its weights and waits for the next measurement.
            let _ = filter.correct(|particle| particle.correct(second.ranges, sensor));
        }

        let estimate = filter.mean(|particle| particle.pose().position);
        let error = (estimate[0] - second.truth[0]).hypot(estimate[1] - second.truth[1]);
        trace.set(channel::ERROR + index, k, error);
        for (axis, value) in estimate.into_iter().enumerate() {
            trace.set(channel::ESTIMATE + 2 * index + axis, k, value);
        }
        put_cloud(trace, index, k, &filter);

        if filter.effective_sample_size() < 0.5 * count as f32 {
            filter.resample(noise.uniform() as f32);
        }
    }
}

/// Writes dots that show the belief. A particle gets as many dots as its weight is worth, so many dots
/// in one place mean a high probability.
#[allow(clippy::cast_precision_loss)]
fn put_cloud<P: Particle>(
    trace: &mut Trace<'_>,
    index: usize,
    k: usize,
    filter: &ParticleFilter<'_, P, f32>,
) {
    let mut last = 0;
    let mut total = filter.weights()[0];

    for dot in 0..channel::DOTS {
        let position = (dot as f32 + 0.5) / channel::DOTS as f32;
        while total < position && last + 1 < filter.weights().len() {
            last += 1;
            total += filter.weights()[last];
        }

        let [x, y] = filter.particles()[last].pose().position;
        let base = channel::CLOUD + 2 * channel::DOTS * index + dot;
        trace.set(base, k, x);
        trace.set(base + channel::DOTS, k, y);
    }
}

/// Returns the time in seconds after which the error in `channel` stays below [`FOUND`], or NaN if it
/// is still larger at the end of the run.
#[allow(clippy::cast_precision_loss)]
fn found_after(trace: &Trace<'_>, channel: usize) -> f32 {
    let last = (0..STEPS)
        .rev()
        .find(|&k| trace.get(channel, k) >= FOUND || trace.get(channel, k).is_nan());

    match last {
        None => 0.0,
        Some(k) if k + 1 == STEPS => f32::NAN,
        Some(k) => (k + 1) as f32,
    }
}

/// Simulates one run and writes it to the trace.
///
/// Channels: see [`channel`], one entry per second, starting with what the filters know before the
/// first measurement. Summary, always the filter that samples everything first: `[time until the
/// position error stays below 0.5 m in s or NaN (2), position error at the end in m (2)]`.
///
/// * `seed` - Noise seed, which also sets the start of the robot and its clock.
/// * `particles` - Number of particles per filter, `10..=2000`.
/// * `sigma` - Standard deviation of a measured range in m, `0.1..=2`.
#[cfg_attr(not(test), unsafe(no_mangle))]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub extern "C" fn particles_run(seed: u32, particles: f32, sigma: f32) -> u32 {
    let count = knob(particles, 10.0, MAX_PARTICLES as f32) as usize;
    let mut sigma = knob(sigma, 0.1, 2.0);

    let mut noise = Noise::new(seed);
    let run = simulate(&mut noise, sigma);

    let mut storage = ObservationStorage::<2, BEACONS, f32>::new(0.0);
    let mut sensor = storage.build();
    sensor.observation_matrix_mut().apply(|h| {
        for beacon in 0..BEACONS {
            h.set(beacon, 0, 1.0);
        }
    });
    sensor
        .measurement_noise_covariance_mut()
        .make_scalar(sigma * sigma);

    record(channel::COUNT, STEPS, |trace, summary| {
        for (k, second) in run.iter().enumerate() {
            trace.set(channel::TRUTH, k, second.truth[0]);
            trace.set(channel::TRUTH + 1, k, second.truth[1]);
        }

        run_filter::<Sampled>(0, count, &run, &mut noise, &mut sigma, trace);
        run_filter::<Marginalized>(1, count, &run, &mut noise, &mut sensor, trace);

        for i in 0..2 {
            summary[i] = found_after(trace, channel::ERROR + i);
            summary[2 + i] = trace.get(channel::ERROR + i, STEPS - 1);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns in how many of `runs` seeds each filter ends within [`FOUND`] of the robot.
    fn found(runs: u32, particles: f32) -> [u32; 2] {
        let mut found = [0; 2];
        for seed in 1..=runs {
            particles_run(seed, particles, 0.3);
            let s: [f32; 4] = crate::lab::summary();
            for (found, error) in found.iter_mut().zip(&s[2..]) {
                *found += u32::from(*error < FOUND);
            }
        }

        found
    }

    #[test]
    fn the_kalman_filter_finds_the_robot_more_often() {
        let [sampled, marginalized] = found(50, 1000.0);
        assert!(
            marginalized >= 30 && marginalized >= 3 * sampled,
            "{marginalized} with and {sampled} without a Kalman filter"
        );
    }

    #[test]
    fn the_dots_start_in_the_field_and_end_at_the_estimate() {
        particles_run(1, 1000.0, 0.3);
        for filter in 0..2 {
            let base = channel::CLOUD + 2 * channel::DOTS * filter;
            for axis in 0..2 {
                let dots = |k| {
                    (0..channel::DOTS).map(move |dot| {
                        crate::lab::trace_value(STEPS, base + axis * channel::DOTS + dot, k)
                    })
                };
                assert!(dots(0).all(|v| v.abs() <= FIELD));

                let mean = dots(SECONDS).sum::<f32>() / channel::DOTS as f32;
                let channel = channel::ESTIMATE + 2 * filter + axis;
                let estimate = crate::lab::trace_value(STEPS, channel, SECONDS);
                assert!((mean - estimate).abs() < 0.1, "{mean} vs {estimate}");
            }
        }
    }

    #[test]
    fn extreme_knobs_stay_finite() {
        for (seed, particles, sigma) in [(0, f32::NAN, 0.0), (u32::MAX, 1e9, 999.0)] {
            particles_run(seed, particles, sigma);
            let s: [f32; 4] = crate::lab::summary();
            assert!(s[2..].iter().all(|v| v.is_finite()), "{s:?}");
        }
    }
}
