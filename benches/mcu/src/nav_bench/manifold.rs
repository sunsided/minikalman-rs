//! The navigation workloads on `ManifoldKalman` with `So3`, next to the hand-written filters.
//!
//! Same model, data, noise and gates as the parent module. The filter owns the nominal state and
//! injects the error itself, so a correction here compares with `correct_*` plus `reset` there.

use minikalman::manifold::{Manifold, ManifoldKalman, ResetTarget, So3, reset_covariance_block};

use super::*;

/// The nominal state of the attitude filter, with the error `(δθ, δb_g)`.
struct Imu {
    /// Attitude `q̂`, body to world.
    attitude: So3<f32>,
    /// Gyro bias `b̂` in rad/s.
    bias: Vec3,
}

impl Manifold<ATT_N, f32> for Imu {
    fn retract(&mut self, &[x, y, z, bx, by, bz]: &[f32; ATT_N]) {
        self.attitude.retract(&[x, y, z]);
        self.bias.retract(&[bx, by, bz]);
    }

    fn reset_covariance<P>(&self, &[x, y, z, ..]: &[f32; ATT_N], p: &mut P)
    where
        P: ResetTarget<ATT_N, f32>,
    {
        reset_covariance_block(p, ATT_ATTITUDE, &So3::reset_jacobian([x, y, z]));
    }
}

/// The nominal state of the GNSS/INS filter, with the error `(δp, δv, δθ, δb_g)`.
struct Navigation {
    /// Position in m.
    position: Vec3,
    /// Velocity in m/s.
    velocity: Vec3,
    /// Attitude `q̂`, body to world.
    attitude: So3<f32>,
    /// Gyro bias `b̂` in rad/s.
    bias: Vec3,
}

impl Manifold<INS_N, f32> for Navigation {
    fn retract(&mut self, delta: &[f32; INS_N]) {
        let part = |offset: usize| -> Vec3 { core::array::from_fn(|i| delta[offset + i]) };
        self.position.retract(&part(INS_POSITION));
        self.velocity.retract(&part(INS_VELOCITY));
        self.attitude.retract(&part(INS_ATTITUDE));
        self.bias.retract(&part(INS_BIAS));
    }

    fn reset_covariance<P>(&self, delta: &[f32; INS_N], p: &mut P)
    where
        P: ResetTarget<INS_N, f32>,
    {
        let dtheta = core::array::from_fn(|i| delta[INS_ATTITUDE + i]);
        reset_covariance_block(p, INS_ATTITUDE, &So3::reset_jacobian(dtheta));
    }
}

/// The attitude filter of the parent module on [`ManifoldKalman`].
struct AttitudeFilter<'a> {
    /// The filter of [`Imu`] and its error.
    filter: ManifoldKalman<Imu, BorrowedKalman<'a, ATT_N, f32>>,
    /// The accelerometer tilt update.
    accel: BorrowedObservation<'a, ATT_N, 3, f32>,
}

impl AttitudeFilter<'_> {
    /// Gyro prediction: writes `F` and `Q`, moves `q̂` and propagates `P`.
    fn predict(&mut self, gyro: Vec3, dt: f32) {
        let bias = self.filter.nominal().bias;
        let u: Vec3 = core::array::from_fn(|i| (gyro[i] - bias[i]) * dt);

        let rotation = So3::exp(u).inverse().matrix();
        self.filter.state_transition_jacobian_mut().apply(|f| {
            f.make_identity();
            write_block(f, ATT_ATTITUDE, ATT_ATTITUDE, &rotation);
            (0..3).for_each(|i| f.set_at(ATT_ATTITUDE + i, ATT_BIAS + i, -dt));
        });

        let (qa, qb) = (
            GYRO_NOISE * GYRO_NOISE * dt,
            GYRO_BIAS_WALK * GYRO_BIAS_WALK * dt,
        );
        self.filter.direct_process_noise_mut().apply(|q| {
            write_diagonal(q, ATT_ATTITUDE, qa);
            write_diagonal(q, ATT_BIAS, qb);
        });

        self.filter.predict(|imu| imu.attitude.retract(&u));
    }

    /// Tilt update from a body-frame specific force, including the injection.
    fn correct_accel(&mut self, f: Vec3) -> bool {
        let predicted = transpose_mul(
            &self.filter.nominal().attitude.matrix(),
            [0.0, 0.0, GRAVITY],
        );
        let jacobian = gravity_jacobian(predicted);
        self.accel
            .observation_jacobian_matrix_mut()
            .apply(|h| write_block(h, 0, ATT_ATTITUDE, &jacobian));
        self.accel
            .measurement_vector_mut()
            .apply(|z| (0..3).for_each(|i| z.set_row(i, f[i])));

        self.filter
            .correct(&mut self.accel, |_, h| {
                (0..3).for_each(|i| h.set_row(i, predicted[i]));
            })
            .is_applied()
    }

    /// One 400 Hz cycle: gyro prediction and accelerometer update.
    fn step(&mut self, s: &Sample) -> bool {
        self.predict(s.gyro, s.dt);
        self.correct_accel(s.accel)
    }
}

/// The GNSS/INS filter of the parent module on [`ManifoldKalman`].
struct InsFilter<'a> {
    /// The filter of [`Navigation`] and its error.
    filter: ManifoldKalman<Navigation, BorrowedKalman<'a, INS_N, f32>>,
    /// The GNSS position and velocity update.
    gnss: BorrowedObservation<'a, INS_N, GNSS_M, f32>,
}

impl InsFilter<'_> {
    /// One IMU cycle: writes `F` and `Q`, integrates the nominal state and propagates `P`.
    fn imu_step(&mut self, s: &Sample) -> bool {
        let (accel, dt) = (s.accel, s.dt);
        let nominal = self.filter.nominal();
        let r = nominal.attitude.matrix();
        let u: Vec3 = core::array::from_fn(|i| (s.gyro[i] - nominal.bias[i]) * dt);

        let rotation = So3::exp(u).inverse().matrix();
        let velocity_attitude = velocity_attitude_transition(&r, accel, dt);
        self.filter.state_transition_jacobian_mut().apply(|f| {
            f.make_identity();
            (0..3).for_each(|i| {
                f.set_at(INS_POSITION + i, INS_VELOCITY + i, dt);
                f.set_at(INS_ATTITUDE + i, INS_BIAS + i, -dt);
            });
            write_block(f, INS_VELOCITY, INS_ATTITUDE, &velocity_attitude);
            write_block(f, INS_ATTITUDE, INS_ATTITUDE, &rotation);
        });

        let qv = ACCEL_NOISE * ACCEL_NOISE * dt;
        let (qa, qb) = (
            GYRO_NOISE * GYRO_NOISE * dt,
            GYRO_BIAS_WALK * GYRO_BIAS_WALK * dt,
        );
        self.filter.direct_process_noise_mut().apply(|q| {
            write_diagonal(q, INS_VELOCITY, qv);
            write_diagonal(q, INS_ATTITUDE, qa);
            write_diagonal(q, INS_BIAS, qb);
        });

        self.filter.predict(|n| {
            let specific = mat_mul(&r, accel);
            let a: Vec3 = [specific[0], specific[1], specific[2] - GRAVITY];
            n.position =
                core::array::from_fn(|i| n.position[i] + n.velocity[i] * dt + 0.5 * a[i] * dt * dt);
            n.velocity = core::array::from_fn(|i| n.velocity[i] + a[i] * dt);
            n.attitude.retract(&u);
        });
        true
    }

    /// GNSS update with horizontal position and velocity, including the injection.
    fn correct_gnss(&mut self, z: &[f32; GNSS_M]) -> bool {
        self.gnss
            .measurement_vector_mut()
            .apply(|m| (0..GNSS_M).for_each(|i| m.set_row(i, z[i])));

        self.filter
            .correct(&mut self.gnss, |n, h| {
                let predicted = [
                    n.position[0],
                    n.position[1],
                    n.velocity[0],
                    n.velocity[1],
                    n.velocity[2],
                ];
                (0..GNSS_M).for_each(|i| h.set_row(i, predicted[i]));
            })
            .is_applied()
    }
}

/// Measures the attitude filter's whole step, then checks it against the truth.
#[inline(never)]
pub fn attitude() {
    let mut fs = FilterStorage::<ATT_N, f32>::new(0.0);
    let mut accel = ObservationStorage::<ATT_N, 3, f32>::new(0.0);
    let mut yaw = ObservationStorage::<ATT_N, 1, f32>::new(0.0);
    let Attitude { filter, accel, .. } = build_attitude(&mut fs, &mut accel, &mut yaw);
    let nominal = Imu {
        attitude: So3::identity(),
        bias: [0.0; 3],
    };
    let filter = ManifoldKalman::new(filter, nominal);
    let mut f = AttitudeFilter { filter, accel };
    let mut sim = Simulation::new(0x2545_F491);

    for _ in 0..WARMUP {
        assert!(f.step(&sim.next()));
    }

    let f = black_box(&mut f);
    for _ in 0..ITERATIONS {
        let s = sim.next();
        measure(label!("att_6x3/manifold_step"), || f.step(&s));
    }

    // No heading update here, so only the tilt is observed.
    let up = f.filter.nominal().attitude.inverse_rotate([0.0, 0.0, 1.0]);
    let true_up = transpose_mul(&sim.attitude.rotation(), [0.0, 0.0, 1.0]);
    assert!(norm(cross(up, true_up)) < MAX_ATTITUDE_ERROR);
}

/// Measures the GNSS/INS filter's prediction and GNSS update, then checks it against the truth.
#[inline(never)]
pub fn gnss_ins() {
    let mut fs = FilterStorage::<INS_N, f32>::new(0.0);
    let mut gnss = ObservationStorage::<INS_N, GNSS_M, f32>::new(0.0);
    let mut baro = ObservationStorage::<INS_N, 1, f32>::new(0.0);
    let mut heading = ObservationStorage::<INS_N, 1, f32>::new(0.0);
    let Ins { filter, gnss, .. } = build_ins(&mut fs, &mut gnss, &mut baro, &mut heading);
    let nominal = Navigation {
        position: [0.0; 3],
        velocity: TRUE_VELOCITY,
        attitude: So3::identity(),
        bias: [0.0; 3],
    };
    let filter = ManifoldKalman::new(filter, nominal);
    let mut f = InsFilter { filter, gnss };
    let mut sim = Simulation::new(0x9E37_79B9);

    for _ in 0..WARMUP {
        let s = sim.next();
        assert!(f.imu_step(&s) && f.correct_gnss(&s.gnss));
    }

    let f = black_box(&mut f);
    for _ in 0..ITERATIONS {
        let s = sim.next();
        measure(label!("ins_12x5/manifold_imu_step"), || f.imu_step(&s));
        measure(label!("ins_12x5/manifold_correct_gnss"), || {
            f.correct_gnss(&s.gnss)
        });
    }

    let n = f.filter.nominal();
    assert!((0..2).all(|i| (n.position[i] - sim.position[i]).abs() < 1.0));
    assert!((0..3).all(|i| (n.velocity[i] - TRUE_VELOCITY[i]).abs() < 0.3));
}
