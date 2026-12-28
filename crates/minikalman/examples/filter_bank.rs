//! A bank of extended Kalman filters, weighted by likelihood, for a heading nobody knows at first.
//!
//! A ground robot has wheel odometry (speed and yaw rate) and a position fix once per second, but
//! no compass. Its state is `[x, y, θ]`. The fixes tell the heading `θ` only through the motion,
//! so at the start every heading is equally likely.
//!
//! ## Why one filter is not enough
//!
//! An extended filter describes its belief with one Gaussian and linearizes the model at the mean.
//! "Any heading" is not a Gaussian, and the direction of travel `(cos θ, sin θ)` is not linear over
//! a full turn. If the first guess points the wrong way, the Jacobian does too. Most runs recover
//! anyway, but some take many fixes, and a few are still off by 10° to more than 90° at the end.
//!
//! ## The bank
//!
//! Run several filters side by side, each starting at another heading, so that one of them is
//! always close enough for the linearization to hold. All get the same odometry and the same fixes.
//! Bayes' rule says how likely each one is: its probability is multiplied with the likelihood of
//! every measurement under that filter's own prediction. In logarithms that is a sum,
//!
//! ```text
//! log wᵢ ← log wᵢ + log N(yᵢ; 0, Sᵢ)
//! ```
//!
//! and `ExtendedObservation::log_likelihood` provides the second term after each correction. Subtracting the largest
//! `log w` from all of them afterwards keeps the numbers small and needs no `exp`. The estimate is
//! the one of the filter with the largest weight. Averaging the states instead would be wrong while
//! the filters disagree: the mean of "left" and "right" is "straight ahead".
//!
//! The bank costs one filter per hypothesis in memory and time, both fixed at compile time. The
//! sensor is shared, because `H`, `R` and `z` are the same for all.
//!
//! ## When to use it
//!
//! - **It fits** a few distinct hypotheses that a single Gaussian cannot cover: an unknown start
//!   heading, a mirrored solution from two range beacons, one of several mounting positions.
//! - **Try a better first guess before.** If the robot may drive a few meters first, the direction
//!   between two fixes gives the heading, and one filter that starts there is enough. The bank
//!   provides an estimate from the first fix on and needs no rule for when to start.
//! - **Once the filters agree**, the bank has done its work. Continue with the best one alone.
//! - **The hypotheses must not switch.** If the truth can change from one to the other during the
//!   run, as with motion modes, the weights have to be mixed by transition probabilities in each
//!   step (IMM), which this example does not do.
//! - **Too many hypotheses**, such as a position anywhere on a map, need a particle
//!   filter, as in the `global-localization` example.
//!
//! ## Output and bounds
//!
//! The example first shows the bank on one run, then compares it with a single filter from the same
//! first guess, for true headings all around the circle and several noise sequences each. A run
//! counts as settled when the heading error falls below 10° for the rest of it. The example fails
//! unless the bank settles in every run, and by the 15th fix.
//!
//! The noise is seeded, so the output is the same on every run.
//!
//! Run with `cargo run --example filter-bank --features=std`.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

use minikalman::angles::wrap_pi;
use minikalman::extended::{FilterStorage, ObservationStorage};
use minikalman::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// Number of states: position `x`, `y` in meters and heading `θ` in radians.
const STATES: usize = 3;

/// Number of measurements of a fix: position `x` and `y`.
const OBSERVATIONS: usize = 2;

/// Number of filters in the bank, i.e. one for every 72°.
const HYPOTHESES: usize = 5;

/// Time between two odometry samples in seconds.
const DELTA_T: f32 = 0.1;

/// Number of odometry samples per position fix.
const STEPS_PER_FIX: usize = 10;

/// Number of position fixes, i.e. seconds, per run.
const FIXES: usize = 40;

/// True speed in m/s.
const SPEED: f32 = 1.0;

/// True yaw rate in rad/s: a gentle curve.
const YAW_RATE: f32 = 0.05;

/// Standard deviation of the measured speed in m/s.
const SPEED_SIGMA: f32 = 0.05;

/// Standard deviation of the measured yaw rate in rad/s.
const YAW_RATE_SIGMA: f32 = 0.02;

/// Standard deviation of a position fix in meters, per axis.
const FIX_SIGMA: f32 = 0.5;

/// The heading error in radians below which a run counts as settled.
const SETTLED_BELOW: f32 = 10.0 * PI / 180.0;

/// The latest fix at which the bank may settle.
const SETTLE_BOUND: usize = 15;

/// Number of true start headings in the comparison, spread evenly over the circle.
const HEADINGS: usize = 36;

/// Number of noise sequences per start heading.
const SEEDS: usize = 20;

/// The measured motion over one step.
#[derive(Clone, Copy)]
struct Odometry {
    /// Speed in m/s.
    speed: f32,
    /// Yaw rate in rad/s.
    yaw_rate: f32,
}

/// One second of a recorded run.
struct Second {
    /// The odometry samples up to the fix.
    odometry: [Odometry; STEPS_PER_FIX],
    /// The measured position at the end.
    fix: [f32; OBSERVATIONS],
    /// The true heading at the end.
    heading: f32,
}

/// A recorded run.
struct Run {
    /// The first fix, at which the filters start.
    start: [f32; OBSERVATIONS],
    /// Everything after it.
    seconds: Vec<Second>,
}

/// One filter and how well it has explained the fixes so far.
struct Hypothesis {
    /// The buffers of the filter: `A`, `x`, `P`, `Q` and temporaries.
    filter: FilterStorage<STATES, f32>,
    /// Logarithm of the probability, relative to the best hypothesis. Never positive.
    log_weight: f32,
}

impl Hypothesis {
    /// Creates a filter at the position `start` that believes in the heading `heading` with the
    /// standard deviation `sigma`.
    fn new(start: [f32; OBSERVATIONS], heading: f32, sigma: f32) -> Self {
        let mut hypothesis = Self {
            filter: FilterStorage::new(0.0),
            log_weight: 0.0,
        };

        let mut filter = hypothesis.filter.build();
        filter.state_vector_mut().apply(|x| {
            x.set_row(0, start[0]);
            x.set_row(1, start[1]);
            x.set_row(2, heading);
        });
        filter.estimate_covariance_mut().apply(|p| {
            p.set_at(0, 0, FIX_SIGMA * FIX_SIGMA);
            p.set_at(1, 1, FIX_SIGMA * FIX_SIGMA);
            p.set_at(2, 2, sigma * sigma);
        });
        filter.direct_process_noise_mut().apply(|q| {
            q.set_at(0, 0, (SPEED_SIGMA * DELTA_T).powi(2));
            q.set_at(1, 1, (SPEED_SIGMA * DELTA_T).powi(2));
            q.set_at(2, 2, (YAW_RATE_SIGMA * DELTA_T).powi(2));
        });

        hypothesis
    }

    /// Returns the estimated heading, not wrapped.
    fn heading(&mut self) -> f32 {
        self.filter.build().state_vector().get_row(2)
    }

    /// Moves the filter by one odometry sample.
    fn predict(&mut self, odometry: Odometry) {
        let mut filter = self.filter.build();
        let distance = odometry.speed * DELTA_T;
        let (sin, cos) = filter.state_vector().get_row(2).sin_cos();

        filter.state_transition_jacobian_mut().apply(|a| {
            a.make_identity();
            a.set_at(0, 2, -distance * sin);
            a.set_at(1, 2, distance * cos);
        });
        filter.predict_nonlinear(|x, next| {
            next[0] = x[0] + distance * cos;
            next[1] = x[1] + distance * sin;
            next[2] = x[2] + odometry.yaw_rate * DELTA_T;
        });
    }

    /// Corrects the filter with the fix in `sensor` and weighs it by how well it predicted it.
    fn correct(&mut self, sensor: &mut ObservationStorage<STATES, OBSERVATIONS, f32>) {
        let mut fix = sensor.build();
        let status = self.filter.build().correct_nonlinear(&mut fix, |x, z| {
            z[0] = x[0];
            z[1] = x[1];
        });

        assert!(status.is_applied(), "S contains R and is positive definite");
        self.log_weight += fix.log_likelihood();
    }
}

/// `N` filters that differ in their first guess of the heading.
struct Bank<const N: usize> {
    /// The filters with their weights.
    hypotheses: [Hypothesis; N],
    /// The position fix. One is enough, since `H`, `R` and `z` are the same for every filter.
    sensor: ObservationStorage<STATES, OBSERVATIONS, f32>,
}

impl<const N: usize> Bank<N> {
    /// Creates filters at the position `start` with headings spread evenly over the circle, the
    /// first one at zero, each with the standard deviation `sigma`.
    fn new(start: [f32; OBSERVATIONS], sigma: f32) -> Self {
        let mut sensor = ObservationStorage::new(0.0);
        let mut fix = sensor.build();
        fix.observation_jacobian_matrix_mut().apply(|h| {
            h.set_at(0, 0, 1.0);
            h.set_at(1, 1, 1.0);
        });
        fix.measurement_noise_covariance_mut()
            .make_scalar(FIX_SIGMA * FIX_SIGMA);

        Self {
            hypotheses: core::array::from_fn(|i| {
                Hypothesis::new(start, i as f32 * TAU / N as f32, sigma)
            }),
            sensor,
        }
    }

    /// Runs all filters over one second: the odometry, then the fix.
    fn step(&mut self, second: &Second) {
        self.sensor.build().measurement_vector_mut().apply(|z| {
            z.set_row(0, second.fix[0]);
            z.set_row(1, second.fix[1]);
        });

        for hypothesis in &mut self.hypotheses {
            for odometry in second.odometry {
                hypothesis.predict(odometry);
            }

            hypothesis.correct(&mut self.sensor);
        }

        self.rescale();
    }

    /// Shifts the weights so that the best is zero. Only their differences matter, and without
    /// this they would fall forever and lose precision.
    fn rescale(&mut self) {
        let best = self
            .hypotheses
            .iter()
            .fold(f32::NEG_INFINITY, |best, h| best.max(h.log_weight));
        for hypothesis in &mut self.hypotheses {
            hypothesis.log_weight -= best;
        }
    }

    /// Returns the heading of the most likely filter.
    fn heading(&mut self) -> f32 {
        self.hypotheses
            .iter_mut()
            .max_by(|a, b| a.log_weight.total_cmp(&b.log_weight))
            .expect("the bank is not empty")
            .heading()
    }

    /// Returns the probability of each filter.
    fn probabilities(&self) -> [f32; N] {
        let weights = core::array::from_fn(|i| self.hypotheses[i].log_weight.exp());
        let total: f32 = weights.iter().sum();
        weights.map(|w| w / total)
    }
}

/// Creates the bank of the example. Half the spacing as the standard deviation lets neighbors
/// overlap, so no heading falls between two filters.
fn bank(start: [f32; OBSERVATIONS]) -> Bank<HYPOTHESES> {
    Bank::new(start, TAU / HYPOTHESES as f32 / 2.0)
}

/// Creates the single filter to compare with. Its variance is the one of a uniformly distributed
/// heading, the most honest Gaussian for "unknown".
fn single(start: [f32; OBSERVATIONS]) -> Bank<1> {
    Bank::new(start, PI / 3.0_f32.sqrt())
}

/// Simulates the robot from the true heading `heading` at the origin.
fn simulate(mut heading: f32, seed: u64) -> Run {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut noise = |sigma: f32| {
        Normal::new(0.0, sigma)
            .expect("valid sigma")
            .sample(&mut rng)
    };
    let mut position = [0.0_f32; OBSERVATIONS];
    let start = position.map(|p| p + noise(FIX_SIGMA));

    let seconds = (0..FIXES)
        .map(|_| {
            let odometry = core::array::from_fn(|_| {
                position[0] += SPEED * DELTA_T * heading.cos();
                position[1] += SPEED * DELTA_T * heading.sin();
                heading += YAW_RATE * DELTA_T;

                Odometry {
                    speed: SPEED + noise(SPEED_SIGMA),
                    yaw_rate: YAW_RATE + noise(YAW_RATE_SIGMA),
                }
            });

            Second {
                odometry,
                fix: position.map(|p| p + noise(FIX_SIGMA)),
                heading,
            }
        })
        .collect();

    Run { start, seconds }
}

/// Returns the distance of two headings in radians, at most `π`.
fn heading_error(a: f32, b: f32) -> f32 {
    wrap_pi(a - b).abs()
}

/// Returns the fix from which on the heading error stays below [`SETTLED_BELOW`], or `None` if it
/// is still larger at the end.
fn settles_at<const N: usize>(mut bank: Bank<N>, run: &Run) -> Option<usize> {
    let mut settled = None;
    for (k, second) in run.seconds.iter().enumerate() {
        bank.step(second);
        if heading_error(bank.heading(), second.heading) >= SETTLED_BELOW {
            settled = None;
        } else if settled.is_none() {
            settled = Some(k + 1);
        }
    }

    settled
}

/// Prints how the probabilities move to one filter during the first seconds of a run.
fn print_one_run() {
    let start_heading = 200.0_f32;
    let run = simulate(start_heading.to_radians(), 1);
    let mut bank = bank(run.start);

    println!("One run, true start heading {start_heading}°. Probability of each filter:");
    print!("  fix");
    for i in 0..HYPOTHESES {
        print!("  {:>4}°", 360 / HYPOTHESES * i);
    }
    println!("   heading error");

    for (k, second) in run.seconds.iter().take(10).enumerate() {
        bank.step(second);
        print!("  {:>3}", k + 1);
        for probability in bank.probabilities() {
            print!("  {probability:>5.2}");
        }
        let error = heading_error(bank.heading(), second.heading).to_degrees();
        println!("  {error:>13.1}°");
    }
}

/// Prints how many runs settled and how long that took. Returns the fixes at which they did.
fn print_summary(name: &str, bytes: usize, runs: &[Option<usize>]) -> Vec<usize> {
    let mut settled: Vec<usize> = runs.iter().flatten().copied().collect();
    settled.sort_unstable();

    println!(
        "  {name:<14} {:>4} of {}  {:>6}  {:>5}  {:>5}  {bytes:>6} B",
        settled.len(),
        runs.len(),
        settled[settled.len() / 2],
        settled[settled.len() * 95 / 100],
        settled[settled.len() - 1],
    );

    settled
}

fn main() {
    print_one_run();

    let runs: Vec<Run> = (0..HEADINGS * SEEDS)
        .map(|i| {
            let heading = (i % HEADINGS) as f32 * TAU / HEADINGS as f32;
            simulate(heading, i as u64)
        })
        .collect();
    let of_single: Vec<_> = runs
        .iter()
        .map(|r| settles_at(single(r.start), r))
        .collect();
    let of_bank: Vec<_> = runs.iter().map(|r| settles_at(bank(r.start), r)).collect();

    println!();
    println!("All start headings. Fix at which the heading error stays below 10°, of {FIXES}:");
    println!("                    settled  median   95 %    max   memory");
    print_summary("single filter", size_of::<Bank<1>>(), &of_single);
    let settled = print_summary("bank", size_of::<Bank<HYPOTHESES>>(), &of_bank);

    assert_eq!(settled.len(), runs.len(), "the bank must always settle");
    assert!(
        settled.iter().all(|&fix| fix <= SETTLE_BOUND),
        "the bank must settle within {SETTLE_BOUND} fixes"
    );
}
