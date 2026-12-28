//! A particle filter that localizes a planar pose with ranges to two beacons (#219).
//!
//! The models are those of `crates/minikalman/examples/global_localization.rs`, with uniform instead of
//! Gaussian noise. The rows `particle/…` include them, and show what a real step costs. The rows
//! `particle-core/…` use closures that do almost nothing, and show the share of the filter itself.

use core::hint::black_box;

use minikalman::particle::{ParticleFilter, workspace_len};

use crate::{Noise, measure};

/// Number of particles.
const PARTICLES: usize = 500;

/// Measured iterations per operation.
const ITERATIONS: usize = 4;

/// Positions of the two beacons in meters.
const BEACONS: [[f32; 2]; 2] = [[-3.0, 0.0], [3.0, 0.0]];

/// The measured ranges in meters.
const RANGES: [f32; 2] = [4.5, 2.5];

/// Position `x`, `y` in meters and heading in radians.
type Pose = [f32; 3];

/// Moves a pose by 0.3 m and a turn of 0.25 rad, both with noise.
fn advance(pose: &mut Pose, noise: &mut Noise) {
    pose[2] += 0.25 + 0.2 * noise.next();
    let (sin, cos) = libm::sincosf(pose[2]);
    let distance = 0.3 + 0.2 * noise.next();
    pose[0] += distance * cos;
    pose[1] += distance * sin;
}

/// Returns the log-likelihood of [`RANGES`] at a pose, for a standard deviation of 0.3 m.
fn log_likelihood(pose: &Pose) -> f32 {
    let mut sum = 0.0;
    for ([x, y], measured) in BEACONS.into_iter().zip(RANGES) {
        let (dx, dy) = (pose[0] - x, pose[1] - y);
        let error = (measured - libm::sqrtf(dx * dx + dy * dy)) / 0.3;
        sum -= 0.5 * error * error;
    }

    sum
}

/// Measures all operations. The particles and the workspace are on the stack.
pub fn run() {
    let mut noise = Noise(0x2545_F491);
    let mut particles: [Pose; PARTICLES] = [[0.0; 3]; PARTICLES];
    for pose in &mut particles {
        *pose = [10.0 * noise.next(), 10.0 * noise.next(), 6.0 * noise.next()];
    }

    let mut workspace = [0.0_f32; workspace_len(PARTICLES)];
    let Some(mut filter) = ParticleFilter::new(&mut particles, &mut workspace) else {
        crate::mk_fail()
    };
    let filter = black_box(&mut filter);

    for _ in 0..ITERATIONS {
        measure("particle/predict", || {
            filter.predict(|pose| advance(pose, &mut noise));
            true
        });
        measure("particle/correct", || {
            filter.correct(|pose| log_likelihood(pose)).is_applied()
        });
        measure("particle-core/effective_sample_size", || {
            black_box(filter.effective_sample_size()) > 0.0
        });
        measure("particle-core/mean_3", || {
            black_box(filter.mean(|pose| *pose))[0].is_finite()
        });
        let uniform = noise.next() + 0.5;
        measure("particle-core/resample", || {
            filter.resample(uniform);
            true
        });
        measure("particle-core/correct", || {
            filter.correct(|pose| pose[0]).is_applied()
        });
        filter.reset_weights();
    }
}
