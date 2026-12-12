//! The GNSS/INS covariance workload on `DelayedKalman`, with the GNSS fix arriving late.
//!
//! Same `F`, `Q`, observations and gates as the parent module, but `F` is written once and the
//! error is not injected: these rows measure what the snapshot adds, not a working INS.

use minikalman::delayed::{DelayedKalman, SnapshotStorage};

use super::*;

/// The GNSS/INS filter of the parent module with a pending or delayed GNSS update.
struct DelayedIns<'a> {
    /// The filter and its snapshot.
    filter: DelayedKalman<'a, INS_N, f32, BorrowedKalman<'a, INS_N, f32>>,
    /// The GNSS position and velocity update, which arrives late.
    gnss: BorrowedObservation<'a, INS_N, GNSS_M, f32>,
    /// The barometric altitude update, which is in time.
    baro: BorrowedObservation<'a, INS_N, 1, f32>,
}

impl DelayedIns<'_> {
    /// `P ← F·P·Fᵀ + Q` and, while a fix is pending, `C ← C·Fᵀ`; the error stays zero.
    fn predict(&mut self) -> bool {
        self.filter
            .predict_nonlinear(|_, next| (0..INS_N).for_each(|i| next.set_row(i, 0.0)));
        true
    }

    /// Copies the state for a later fix.
    fn capture(&mut self) -> bool {
        self.filter.capture();
        true
    }

    /// Barometric altitude update, which the snapshot follows while a fix is pending.
    fn correct_baro(&mut self) -> bool {
        self.filter
            .correct_nonlinear(&mut self.baro, |x, h| h.set_row(0, x[INS_POSITION + 2]))
            .is_applied()
    }

    /// GNSS update of the snapshot, carried over to the current state.
    fn correct_gnss_delayed(&mut self) -> bool {
        self.filter
            .correct_nonlinear_delayed(&mut self.gnss, |x, h| {
                (0..2).for_each(|i| h.set_row(i, x[INS_POSITION + i]));
                (0..3).for_each(|i| h.set_row(2 + i, x[INS_VELOCITY + i]));
            })
            .is_applied()
    }
}

/// Measures the operations with and without a pending fix, then the stack and the storage.
#[inline(never)]
pub fn gnss_ins() {
    let mut fs = FilterStorage::<INS_N, f32>::new(0.0);
    let mut snapshot = SnapshotStorage::<INS_N, f32>::new(0.0);
    let mut gnss = ObservationStorage::<INS_N, GNSS_M, f32>::new(0.0);
    let mut baro = ObservationStorage::<INS_N, 1, f32>::new(0.0);
    let mut heading = ObservationStorage::<INS_N, 1, f32>::new(0.0);
    let mut ins = build_ins(&mut fs, &mut gnss, &mut baro, &mut heading);
    let s = Simulation::new(0x9E37_79B9).next();
    ins.predict_glue(s.gyro, s.accel, s.dt);

    let Ins {
        filter,
        mut gnss,
        mut baro,
        ..
    } = ins;
    gnss.measurement_vector_mut()
        .apply(|z| (0..GNSS_M).for_each(|i| z.set_row(i, 0.013 * (i + 1) as f32)));
    baro.measurement_vector_mut().apply(|z| z.set_row(0, 0.021));
    let mut f = DelayedIns {
        filter: DelayedKalman::new(filter, snapshot.build()),
        gnss,
        baro,
    };

    for _ in 0..WARMUP {
        assert!(f.capture() && f.predict() && f.correct_baro() && f.correct_gnss_delayed());
    }

    let f = black_box(&mut f);
    repaint_stack();
    let top = stack_pointer();
    gnss_ins_loop(f);
    note(
        label!("ins_12x5/delayed_stack_per_op"),
        top - deepest_stack(),
    );
    note(
        label!("ins_12x5/SnapshotStorage<12>"),
        size_of::<SnapshotStorage<INS_N, f32>>(),
    );
}

/// The measured iterations, in a frame of their own for the stack measurement.
#[inline(never)]
fn gnss_ins_loop(f: &mut DelayedIns<'_>) {
    for _ in 0..ITERATIONS {
        measure(label!("ins_12x5/idle_predict"), || f.predict());
        measure(label!("ins_12x1/idle_correct_baro"), || f.correct_baro());
        measure(label!("ins_12x5/capture"), || f.capture());
        measure(label!("ins_12x5/pending_predict"), || f.predict());
        measure(label!("ins_12x1/pending_correct_baro"), || f.correct_baro());
        measure(label!("ins_12x5/correct_gnss_delayed"), || {
            f.correct_gnss_delayed()
        });
    }
}
