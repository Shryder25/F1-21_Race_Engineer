//! The lap-by-lap core of ai_engineer/race_sim.py (`RaceSimulator._simulate_numpy`), in Rust.
//!
//! The numpy version is the reference: change both together. tests/test_sim_core.py plays the
//! same races through each and compares every car's time. Every random number is drawn in
//! Python and every named tuning constant is passed in from there.

use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Output<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>);

/// Tuning constants, by the names `RaceSimulator._simulate` passes them under.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Constants {
    never: i64,
    inter: i64,
    wet: i64,
    sc_pit_window_laps: i64,
    wrong_tyre_s: f64,
    wet_tyre_dry_deg_mult: f64,
    cliff_rate: f64,
    out_lap_warmup_s: f64,
    fuel_effect_s_per_kg: f64,
    sc_lap_factor: f64,
    vsc_lap_factor: f64,
    dirty_air_gap_s: f64,
    dirty_air_s: f64,
    sc_gap_s: f64,
    sc_pit_factor: f64,
    vsc_pit_factor: f64,
    min_gap_s: f64,
    pass_scale_s: f64,
    pass_cost_s: f64,
    defend_cost_s: f64,
}

/// Scalars read from the RaceSimulator object.
#[derive(FromPyObject)]
struct Scalars {
    player_slot: usize,
    pit_loss_mean: f64,
    base_ref: f64,
    thr: f64,
    player_deg: Option<(f64, f64)>,
    laps: Vec<i64>,
}

/// The simulator's arrays, all C-contiguous. R runs, N cars, L laps, S stop slots.
struct Arrays<'a> {
    stop_lap: &'a [i64],       // R, N, S
    stop_comp: &'a [i64],      // R, N, S
    dry_choice: &'a [i64],     // L
    fam_idx: &'a [i64],        // C
    comp0: &'a [i64],          // N
    gap0: &'a [f64],           // N
    age0: &'a [f64],           // N
    fuel0: &'a [f64],          // N
    base: &'a [f64],           // N
    slope_mult: &'a [f64],     // N
    life_mult: &'a [f64],      // N
    offset: &'a [f64],         // C
    slope_mu: &'a [f64],       // C
    slope_sd: &'a [f64],       // C
    life_mu: &'a [f64],        // C
    life_rel_sd: &'a [f64],    // C
    form: &'a [f64],           // R, N
    burn: &'a [f64],           // R, N
    react_thr: &'a [f64],      // R, N
    noise: &'a [f64],          // R, L, N
    pit_loss: &'a [f64],       // R, L, N
    u_pass: &'a [f64],         // R, L, N, 2
    z_slope: &'a [f64],        // R, N, K
    z_life: &'a [f64],         // R, N, K
    pen: &'a [f64],            // 3, R, L
    wetness: &'a [f64],        // R, L
    status: &'a [i8],          // R, L
    player_reacts: &'a [bool], // R, L
}

struct Dims {
    runs: usize,
    cars: usize,
    laps: usize,
    stops: usize,
    draws: usize, // K
}

/// Car indices from the front of the race to the back; tied cars keep their slot order.
fn sort_by_time(order: &mut [usize], times: &[f64]) {
    for (i, o) in order.iter_mut().enumerate() {
        *o = i;
    }
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
}

fn run_races(
    a: &Arrays,
    c: &Constants,
    s: &Scalars,
    d: &Dims,
    total_laps: i64,
    safety_car: i8,
) -> (Vec<f64>, Vec<i64>) {
    let (n, stops) = (d.cars, d.stops);
    let mut out_t = Vec::with_capacity(d.runs * n);
    let mut out_comp = Vec::with_capacity(d.runs * n);
    let mut t_new = vec![0.0; n];
    let mut order = vec![0usize; n];
    let mut gap_ahead = vec![0.0; n];
    let mut pit = vec![false; n];
    let mut cond = vec![false; n];
    let mut new_comp = vec![0i64; n];
    let last_lap = s.laps.last().copied().unwrap_or(0);

    for r in 0..d.runs {
        let mut t = a.gap0.to_vec();
        let mut age = a.age0.to_vec();
        let mut comp = a.comp0.to_vec();
        let mut fuel = a.fuel0.to_vec();
        let mut stint = vec![0usize; n];
        let mut nxt = vec![0usize; n];
        let mut out_lap = vec![false; n];
        let mut prev_status = safety_car;

        for (li, &lap) in s.laps.iter().enumerate() {
            let rl = r * d.laps + li;
            let status = a.status[rl];
            let (sc, vsc) = (status == 1, status == 2);
            let neutral = sc || vsc;
            let new_neutral = neutral && prev_status == 0;
            prev_status = status;
            let pen = [0, 1, 2].map(|f| a.pen[(f * d.runs + r) * d.laps + li]);
            let mut best_f = 0;
            for f in 1..3 {
                if pen[f] < pen[best_f] {
                    best_f = f;
                }
            }
            let best_pen = pen[best_f];
            let laps_left = total_laps - lap;
            let cond_comp = [a.dry_choice[li], c.inter, c.wet][best_f];
            let wetness = a.wetness[rl];

            sort_by_time(&mut order, &t);
            gap_ahead[order[0]] = f64::INFINITY;
            for w in order.windows(2) {
                gap_ahead[w[1]] = t[w[1]] - t[w[0]];
            }

            for k in 0..n {
                let rk = r * n + k;
                let ck = comp[k] as usize;
                let fam = a.fam_idx[ck];
                let cur_pen = pen[fam as usize];

                // Who boxes at the end of this lap.
                let slot = rk * stops + nxt[k].min(stops - 1);
                let pending = if nxt[k] < stops {
                    a.stop_lap[slot]
                } else {
                    c.never
                };
                let early = new_neutral
                    && pending > lap
                    && pending - lap <= c.sc_pit_window_laps
                    && lap < last_lap;
                let gain = cur_pen - best_pen;
                let adapts = k != s.player_slot || a.player_reacts[rl];
                cond[k] = adapts
                    && gain >= a.react_thr[rk]
                    && gain * laps_left as f64 > s.pit_loss_mean
                    && laps_left >= 2
                    && !out_lap[k];
                pit[k] = (pending == lap || early || cond[k]) && lap < total_laps;
                let next_set = a.stop_comp[slot];
                let wrong = pen[a.fam_idx[next_set as usize] as usize] - best_pen > c.wrong_tyre_s;
                new_comp[k] = if cond[k] || (pit[k] && wrong && adapts) {
                    cond_comp
                } else {
                    next_set
                };

                // Lap time.
                let lt = if neutral {
                    s.base_ref
                        * if sc {
                            c.sc_lap_factor
                        } else {
                            c.vsc_lap_factor
                        }
                } else {
                    let z = rk * d.draws + stint[k].min(d.draws - 1);
                    let mut slope = match s.player_deg {
                        Some((mid, sd)) if k == s.player_slot && stint[k] == 0 => {
                            mid + sd * a.z_slope[z]
                        }
                        _ => a.slope_mu[ck] + a.slope_sd[ck] * a.z_slope[z],
                    };
                    slope = slope.max(0.0) * a.slope_mult[k];
                    if (fam == 1 && wetness < 0.15) || (fam == 2 && wetness < 0.35) {
                        slope *= c.wet_tyre_dry_deg_mult;
                    }
                    let life =
                        a.life_mu[ck] * a.life_mult[k] * (a.life_rel_sd[ck] * a.z_life[z]).exp();
                    let past = (age[k] - life).max(0.0);
                    let warmup = if out_lap[k] { c.out_lap_warmup_s } else { 0.0 };
                    let tyre = a.offset[ck] + slope * age[k] + c.cliff_rate * past * past + warmup;
                    let dirty = if !pit[k] && gap_ahead[k] < c.dirty_air_gap_s {
                        c.dirty_air_s * (1.0 - gap_ahead[k] / c.dirty_air_gap_s)
                    } else {
                        0.0
                    };
                    a.base[k]
                        + a.form[rk]
                        + tyre
                        + c.fuel_effect_s_per_kg * fuel[k]
                        + a.noise[rl * n + k]
                        + cur_pen
                        + dirty
                };
                t_new[k] = t[k] + lt;
            }

            if !neutral {
                let u_pass = &a.u_pass[rl * n * 2..(rl + 1) * n * 2];
                resolve_traffic(&t, &mut t_new, &order, &pit, u_pass, c, s.thr);
            }
            if sc {
                // The field bunches up behind the Safety Car (instant).
                sort_by_time(&mut order, &t_new);
                let lead = t_new[order[0]];
                for (pos, &k) in order.iter().enumerate() {
                    t_new[k] = lead + c.sc_gap_s * pos as f64;
                }
            }

            let factor = if sc {
                c.sc_pit_factor
            } else if vsc {
                c.vsc_pit_factor
            } else {
                1.0
            };
            for k in 0..n {
                t[k] = t_new[k];
                if pit[k] {
                    t[k] += a.pit_loss[rl * n + k] * factor;
                    // A tyre-type change replaces the dry stop plan.
                    nxt[k] = if cond[k] { stops } else { nxt[k] + 1 };
                    comp[k] = new_comp[k];
                    stint[k] += 1;
                    age[k] = 0.0;
                } else {
                    age[k] += 1.0;
                }
                out_lap[k] = pit[k];
                fuel[k] = (fuel[k] - a.burn[r * n + k]).max(0.0);
            }
        }
        out_t.extend_from_slice(&t);
        out_comp.extend_from_slice(&comp);
    }
    (out_t, out_comp)
}

/// Walk the field front to back; each car stays behind the car ahead or passes it, and a car
/// that gets by may take one more the same lap. See `RaceSimulator._resolve_traffic`.
fn resolve_traffic(
    t: &[f64],
    t_new: &mut [f64],
    order: &[usize],
    pit: &[bool],
    u_pass: &[f64],
    c: &Constants,
    thr: f64,
) {
    let passes = |adv: f64, u: f64| u < 1.0 / (1.0 + (-(adv - thr) / c.pass_scale_s).exp());
    // The nearest two on-track cars ahead.
    let (mut b1, mut b2): (Option<usize>, Option<usize>) = (None, None);
    for &k in order {
        if pit[k] {
            continue; // in the pit lane for the crossing: neither blocks nor gets blocked
        }
        let mut tk = t_new[k];
        let lt = tk - t[k];
        let (mut passed, mut passed2) = (false, false);
        if let Some(j) = b1 {
            let tj = t_new[j];
            if tk < tj + c.min_gap_s {
                passed = passes((tj - t[j]) - lt, u_pass[2 * k]);
                if passed {
                    tk = (tk + c.pass_cost_s).min(tj - 0.1);
                    t_new[j] += c.defend_cost_s;
                } else {
                    tk = tj + c.min_gap_s;
                }
            }
        }
        if let (true, Some(j)) = (passed, b2) {
            let tj = t_new[j];
            if tk < tj + c.min_gap_s {
                passed2 = passes((tj - t[j]) - lt, u_pass[2 * k + 1]);
                if passed2 {
                    tk = (tk + c.pass_cost_s).min(tj - 0.1);
                    t_new[j] += c.defend_cost_s;
                } else {
                    tk = tj + c.min_gap_s;
                }
            }
        }
        t_new[k] = tk;
        (b1, b2) = match (passed, passed2) {
            (false, _) => (Some(k), b1),
            (true, false) => (b1, Some(k)),
            (true, true) => (b1, b2),
        };
    }
}

fn check_indices(name: &str, values: &[i64], limit: usize) -> PyResult<()> {
    if values.iter().all(|&v| v >= 0 && (v as usize) < limit) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name}: values must be 0 to {}",
        limit - 1
    )))
}

/// Play one plan through every run. Returns (race times, final compounds), both (runs, cars).
#[pyfunction]
fn simulate<'py>(
    py: Python<'py>,
    sim: &Bound<'py, PyAny>,
    constants: &Bound<'py, PyDict>,
    stop_lap: PyReadonlyArrayDyn<'py, i64>,
    stop_comp: PyReadonlyArrayDyn<'py, i64>,
    dry_choice: PyReadonlyArrayDyn<'py, i64>,
    fam_idx: PyReadonlyArrayDyn<'py, i64>,
) -> PyResult<Output<'py>> {
    let c: Constants = constants.extract()?;
    let s: Scalars = sim.extract()?;
    let state = sim.getattr("state")?;
    let total_laps: i64 = state.getattr("total_laps")?.extract()?;
    let safety_car = match state.getattr("safety_car")?.extract::<i64>()? {
        1 => 1,
        2 => 2,
        _ => 0,
    };

    let &[runs, cars, stops] = stop_lap.shape() else {
        return Err(PyValueError::new_err(
            "stop_lap must be (runs, cars, stops)",
        ));
    };
    let laps = s.laps.len();
    let compounds = fam_idx.len();
    let z_slope: PyReadonlyArrayDyn<f64> = sim.getattr("z_slope")?.extract()?;
    let draws = z_slope.shape().last().copied().unwrap_or(0);
    if cars == 0 || stops == 0 || draws == 0 || compounds == 0 || s.player_slot >= cars {
        return Err(PyValueError::new_err(
            "empty field, stop slots or tyre draws, or no player car",
        ));
    }

    // Borrow each array, refusing any whose shape would put an index out of range.
    macro_rules! view {
        ($array:ident, $name:expr, $shape:expr) => {
            if $array.shape() != $shape.as_slice() {
                let (got, want) = ($array.shape(), $shape);
                return Err(PyValueError::new_err(format!(
                    "{}: shape {got:?}, expected {want:?}",
                    $name
                )));
            }
            if !$array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{}: must be C-contiguous",
                    $name
                )));
            }
            let $array = $array
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("{}: {e}", $name)))?;
        };
    }
    macro_rules! load {
        ($($field:ident: $ty:ty = $name:literal $shape:expr;)*) => {$(
            let $field: PyReadonlyArrayDyn<$ty> = sim.getattr($name)?.extract()?;
            view!($field, $name, $shape);
        )*};
    }
    view!(stop_lap, "stop_lap", [runs, cars, stops]);
    view!(stop_comp, "stop_comp", [runs, cars, stops]);
    view!(dry_choice, "dry_choice", [laps]);
    view!(fam_idx, "fam_idx", [compounds]);
    view!(z_slope, "z_slope", [runs, cars, draws]);
    load! {
        z_life: f64 = "z_life" [runs, cars, draws];
        comp0: i64 = "comp0" [cars];
        gap0: f64 = "gap0" [cars];
        age0: f64 = "age0" [cars];
        fuel0: f64 = "fuel0" [cars];
        base: f64 = "base" [cars];
        slope_mult: f64 = "slope_mult" [cars];
        life_mult: f64 = "life_mult" [cars];
        offset: f64 = "offset" [compounds];
        slope_mu: f64 = "slope_mu" [compounds];
        slope_sd: f64 = "slope_sd" [compounds];
        life_mu: f64 = "life_mu" [compounds];
        life_rel_sd: f64 = "life_rel_sd" [compounds];
        form: f64 = "form" [runs, cars];
        burn: f64 = "burn" [runs, cars];
        react_thr: f64 = "react_thr" [runs, cars];
        noise: f64 = "noise" [runs, laps, cars];
        pit_loss: f64 = "pit_loss" [runs, laps, cars];
        u_pass: f64 = "u_pass" [runs, laps, cars, 2];
        pen: f64 = "pen" [3, runs, laps];
        wetness: f64 = "W" [runs, laps];
        status: i8 = "status" [runs, laps];
        player_reacts: bool = "player_reacts" [runs, laps];
    }
    check_indices("fam_idx", fam_idx, 3)?;
    check_indices("comp0", comp0, compounds)?;
    check_indices("stop_comp", stop_comp, compounds)?;
    check_indices("dry_choice", dry_choice, compounds)?;
    check_indices("inter/wet", &[c.inter, c.wet], compounds)?;

    let arrays = Arrays {
        stop_lap,
        stop_comp,
        dry_choice,
        fam_idx,
        comp0,
        gap0,
        age0,
        fuel0,
        base,
        slope_mult,
        life_mult,
        offset,
        slope_mu,
        slope_sd,
        life_mu,
        life_rel_sd,
        form,
        burn,
        react_thr,
        noise,
        pit_loss,
        u_pass,
        z_slope,
        z_life,
        pen,
        wetness,
        status,
        player_reacts,
    };
    let dims = Dims {
        runs,
        cars,
        laps,
        stops,
        draws,
    };
    // Without the interpreter lock, so the telemetry thread keeps running meanwhile.
    let (times, comps) = py.detach(|| run_races(&arrays, &c, &s, &dims, total_laps, safety_car));
    Ok((
        times.into_pyarray(py).reshape([runs, cars])?,
        comps.into_pyarray(py).reshape([runs, cars])?,
    ))
}

#[pymodule]
fn f1_sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate, m)?)
}
