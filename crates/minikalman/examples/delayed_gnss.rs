//! Fuses GNSS fixes that arrive 150 ms late, in the 400 Hz loop of a flight controller.
//!
//! A GNSS receiver needs time to compute a fix. When the fix arrives, the aircraft is somewhere else: at
//! 12 m/s and 150 ms, by 1.8 m. That is more than the noise of the fix. A filter that takes the fix as
//! the current position lags behind, and blames the error on its other sensors.
//!
//! [`DelayedKalman`] applies the fix to the moment it was taken. The receiver marks that moment with a time
//! pulse, so the loop looks like this:
//!
//! ```text
//! every IMU sample    predict with the measured acceleration
//! on the time pulse   capture(): keep a copy of the state
//! when a fix arrives  correct_delayed(): compare the fix with the copy, correct the current state
//! ```
//!
//! No measurement is stored or replayed, so the memory does not depend on the delay.
//!
//! ## The model
//!
//! One horizontal axis, with the state `[p, v, b]`: position, velocity and the bias of the accelerometer.
//! A fix measures position and velocity. The aircraft flies back and forth with up to 12 m/s. The
//! `gnss-ins` example has the full 12-state filter for three axes, but without a delay. The same wrapper
//! fits around its `ManifoldKalman`.
//!
//! ## Output and bounds
//!
//! Three filters with the same settings run on the same data:
//!
//! - **no delay:** gets each fix at once. This is not possible in reality, and shows the best case.
//! - **ignored:** takes each fix as current when it arrives.
//! - **handled:** uses `DelayedKalman`.
//!
//! The mean NIS shows how well the fixes agree with the filter. It is about 2 if all is well, because a
//! fix has two values.
//!
//! The example fails unless the handled delay gives the same estimate as no delay after each fix has
//! arrived, up to 1 cm, and unless its position error is at most a quarter of the one with an ignored
//! delay.
//!
//! The noise is seeded, so the output is the same on every run.
//!
//! Run with `cargo run --example delayed-gnss --features=std`.

#![forbid(unsafe_code)]

use minikalman::delayed::{DelayedKalman, SnapshotStorage};
use minikalman::prelude::*;
use minikalman::regular::{ControlStorage, FilterStorage, ObservationStorage};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// Number of states: position, velocity and accelerometer bias.
const STATES: usize = 3;

/// Number of values of a fix: position and velocity.
const OBSERVATIONS: usize = 2;

/// Time between two IMU samples in seconds.
const DELTA_T: f32 = 1.0 / 400.0;

/// IMU samples between two fixes: 5 fixes per second.
const STEPS_PER_FIX: usize = 80;

/// IMU samples between the moment of a fix and its arrival: 150 ms.
const DELAY: usize = 60;

/// IMU samples per run: two minutes.
const STEPS: usize = 48_000;

/// IMU samples before the errors count: ten seconds.
const SETTLE: usize = 4_000;

/// Largest true speed in m/s.
const SPEED: f32 = 12.0;

/// Angular frequency of the flight back and forth in rad/s.
const FREQUENCY: f32 = 0.3;

/// Standard deviation of one accelerometer sample in m/s².
const ACCELERATION_SIGMA: f32 = 0.5;

/// True bias of the accelerometer in m/s².
const BIAS: f32 = 0.2;

/// Standard deviation of the position of a fix in meters.
const POSITION_SIGMA: f32 = 0.5;

/// Standard deviation of the velocity of a fix in m/s.
const VELOCITY_SIGMA: f32 = 0.1;

/// When a filter gets a fix, and what it does with it.
#[derive(Clone, Copy)]
enum Timing {
    /// The fix arrives at once.
    NoDelay,
    /// The fix arrives late, and the filter takes it as current.
    Ignored,
    /// The fix arrives late, and the filter applies it to the moment it was taken.
    Handled,
}

/// One recorded IMU interval, and the truth at its end.
struct Sample {
    /// The measured acceleration in m/s².
    acceleration: f32,
    /// The fix taken at the end of this interval, if any: position in meters and velocity in m/s.
    fix: Option<[f32; OBSERVATIONS]>,
    /// The true position in meters and velocity in m/s.
    truth: [f32; 2],
}

/// The result of one filter.
struct Outcome {
    /// RMS error of the position in meters.
    position_rms: f32,
    /// RMS error of the velocity in m/s.
    velocity_rms: f32,
    /// Mean normalized innovation squared of the fixes.
    mean_nis: f32,
    /// The estimated position each time a late fix has just arrived, or would have.
    after_arrival: Vec<f32>,
}

/// Creates a normal distribution around zero.
fn normal(sigma: f32) -> Normal<f32> {
    Normal::new(0.0, sigma).expect("the standard deviations are finite")
}

/// Records the flight. The acceleration is constant during each IMU interval, as in the filter.
fn simulate() -> Vec<Sample> {
    let mut rng = StdRng::seed_from_u64(1);
    let (mut position, mut velocity) = (0.0, 0.0);

    (1..=STEPS)
        .map(|step| {
            let phase = FREQUENCY * DELTA_T * step as f32;
            let acceleration = SPEED * FREQUENCY * phase.cos();
            position += DELTA_T * (velocity + 0.5 * DELTA_T * acceleration);
            velocity += DELTA_T * acceleration;

            Sample {
                acceleration: acceleration + BIAS + normal(ACCELERATION_SIGMA).sample(&mut rng),
                fix: (step % STEPS_PER_FIX == 0).then(|| {
                    [
                        position + normal(POSITION_SIGMA).sample(&mut rng),
                        velocity + normal(VELOCITY_SIGMA).sample(&mut rng),
                    ]
                }),
                truth: [position, velocity],
            }
        })
        .collect()
}

/// Runs one filter over the recorded flight.
fn run(flight: &[Sample], timing: Timing) -> Outcome {
    let mut filter_storage = FilterStorage::<STATES, f32>::new(0.0);
    let mut snapshot_storage = SnapshotStorage::<STATES, f32>::new(0.0);
    let mut gnss_storage = ObservationStorage::<STATES, OBSERVATIONS, f32>::new(0.0);
    let mut control_storage = ControlStorage::<STATES, 1, f32>::new(0.0);

    // The measured acceleration `a` includes the bias: p += (a − b)·Δt²/2 and v += (a − b)·Δt.
    let input = [0.5 * DELTA_T * DELTA_T, DELTA_T];
    let mut filter = filter_storage.build();
    filter.state_transition_mut().apply(|a| {
        a.make_identity();
        a.set(0, 1, DELTA_T);
        a.set(0, 2, -input[0]);
        a.set(1, 2, -input[1]);
    });
    filter.estimate_covariance_mut().make_identity();

    let mut accelerometer = control_storage.build();
    accelerometer.control_matrix_mut().apply(|b| {
        b.set(0, 0, input[0]);
        b.set(1, 0, input[1]);
    });
    accelerometer
        .process_noise_covariance_mut()
        .make_scalar(ACCELERATION_SIGMA.powi(2));

    let mut gnss = gnss_storage.build();
    gnss.observation_matrix_mut().apply(|h| {
        h.set(0, 0, 1.0);
        h.set(1, 1, 1.0);
    });
    gnss.measurement_noise_covariance_mut().apply(|r| {
        r.set(0, 0, POSITION_SIGMA.powi(2));
        r.set(1, 1, VELOCITY_SIGMA.powi(2));
    });

    let mut filter = DelayedKalman::new(filter, snapshot_storage.build());
    let mut on_the_way = None;
    let mut squares = [0.0; 2];
    let mut nis = 0.0;
    let mut fixes = 0;
    let mut after_arrival = Vec::new();

    for (step, sample) in flight.iter().enumerate() {
        accelerometer
            .control_vector_mut()
            .set_row(0, sample.acceleration);
        filter.predict().control(&mut accelerometer);

        if let Some(fix) = sample.fix {
            // The time pulse. The values of the fix are not known yet.
            if matches!(timing, Timing::Handled) {
                filter.capture();
            }

            on_the_way = Some((step + DELAY, fix));
        }

        // The filter without a delay gets the fix right away, the others when it arrives.
        if let Some((arrival, fix)) = on_the_way {
            let due = match timing {
                Timing::NoDelay => arrival - DELAY,
                Timing::Ignored | Timing::Handled => arrival,
            };
            if step == due {
                gnss.measurement_vector_mut()
                    .as_mut_slice()
                    .copy_from_slice(&fix);
                let status = match timing {
                    Timing::NoDelay | Timing::Ignored => filter.correct(&mut gnss),
                    Timing::Handled => filter.correct_delayed(&mut gnss),
                };
                assert!(status.is_applied(), "a fix was not applied: {status:?}");
                nis += gnss.nis();
                fixes += 1;
            }

            if step == arrival {
                after_arrival.push(filter.state_vector().get_row(0));
                on_the_way = None;
            }
        }

        if step >= SETTLE {
            for (i, square) in squares.iter_mut().enumerate() {
                *square += (filter.state_vector().get_row(i) - sample.truth[i]).powi(2);
            }
        }
    }

    let [position_rms, velocity_rms] =
        squares.map(|square| (square / (STEPS - SETTLE) as f32).sqrt());
    Outcome {
        position_rms,
        velocity_rms,
        mean_nis: nis / fixes as f32,
        after_arrival,
    }
}

/// Runs the three filters, prints their errors and checks the bounds.
fn main() {
    let flight = simulate();
    let no_delay = run(&flight, Timing::NoDelay);
    let ignored = run(&flight, Timing::Ignored);
    let handled = run(&flight, Timing::Handled);

    println!("  delay      position RMS   velocity RMS   mean NIS (2 expected)");
    for (name, outcome) in [
        ("no delay", &no_delay),
        ("ignored", &ignored),
        ("handled", &handled),
    ] {
        println!(
            "  {name:8}   {:10.3} m   {:8.3} m/s   {:8.2}",
            outcome.position_rms, outcome.velocity_rms, outcome.mean_nis
        );
    }

    let difference = no_delay
        .after_arrival
        .iter()
        .zip(&handled.after_arrival)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    println!(
        "\nLargest difference between `handled` and `no delay` after an arrival: {difference:.4} m"
    );

    assert!(difference < 0.01, "the late correction is not equivalent");
    assert!(
        handled.position_rms < 0.25 * ignored.position_rms,
        "handling the delay did not pay off"
    );
}
