//! Physics-informed smoothing of the topic trajectory.
//!
//! [`crate::infogeom`] treats each window independently: it projects, measures
//! distances, finds the cuts. But a lecture is not a bag of windows — it is a
//! **curve** `t ↦ p(t)` on the statistical manifold, and curves have dynamics.
//! This module fits that curve with the physics of the manifold as a
//! constraint, which buys two things the per-window view cannot give:
//!
//! * **Denoising that respects the geometry.** A moving average over
//!   probabilities drags the curve towards the uniform distribution (the
//!   Euclidean centre), which is a different point of the manifold entirely.
//!   Smoothing *along geodesics* does not.
//! * **Where the speaker dwells.** The curve slows down when a concept is
//!   being developed and accelerates when the subject changes. The local
//!   minima of the speed are therefore the passages worth quoting in a course,
//!   and the maxima are the chapter breaks — the same boundaries
//!   [`crate::infogeom::detect_boundaries`] finds by a different route, which
//!   makes them a useful cross-check on each other.
//!
//! # The physics
//!
//! Under the isometry `p ↦ u = √p` the simplex becomes the positive orthant of
//! the unit sphere, where the geodesic equation is
//!
//! ```text
//!     ü + |u̇|² u = 0 ,      |u| = 1
//! ```
//!
//! — a curve is a geodesic exactly when its acceleration is purely normal to
//! the sphere. We fit `û` by minimising, over the node values of the curve,
//!
//! ```text
//!     L = Σ_i ‖û(tᵢ) − uᵢ‖²                       (data misfit)
//!       + λ_phys Σ_j ‖ü(τⱼ) + |u̇(τⱼ)|² û(τⱼ)‖²   (geodesic residual)
//!       + λ_norm Σ_j (‖û(τⱼ)‖² − 1)²              (stay on the manifold)
//! ```
//!
//! which is the standard physics-informed objective — data term, equation
//! residual at collocation points, constraint term — solved by gradient
//! descent with analytic gradients.
//!
//! **What this is not.** The curve is parameterised by its values at the
//! sample times, not by a neural network: there is no hidden layer and nothing
//! is learned across videos. It is a PINN-style *collocation solve* on a node
//! basis, and calling it anything more would be decorative. The objective, the
//! residual and the constraint are exactly those of the PINN formulation; the
//! trial function is simply the simplest one that fits the problem size (a few
//! dozen windows), and it keeps the module dependency-free and deterministic.

// The numeric kernels index several parallel arrays (`u`, `grad`, `r`) by the
// same coordinate, so range loops read closer to the equations they implement
// than zipped iterators would.
#![allow(clippy::needless_range_loop)]

use crate::infogeom;

/// Knobs for the fit.
#[derive(Debug, Clone)]
pub struct GeodesicConfig {
    /// Weight of the geodesic residual. Higher ⇒ straighter (more geodesic)
    /// curve, further from the raw observations.
    pub lambda_physics: f32,
    /// Weight of the `‖u‖ = 1` constraint. Kept high: leaving the sphere is
    /// not a trade-off, it is leaving the model.
    pub lambda_norm: f32,
    /// Gradient-descent steps.
    pub iterations: usize,
    /// Step size.
    pub learning_rate: f32,
}

impl Default for GeodesicConfig {
    fn default() -> Self {
        Self {
            // 0.05 keeps the fit visibly anchored to the data: a lecture is
            // not a geodesic, it only behaves like one between breaks, and a
            // large weight here would erase the breaks we are trying to find.
            lambda_physics: 0.05,
            lambda_norm: 10.0,
            iterations: 300,
            learning_rate: 0.05,
        }
    }
}

/// The fitted trajectory and what it says about the video.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GeodesicFit {
    /// Smoothed topic distributions, one per input window.
    pub smoothed: Vec<Vec<f32>>,
    /// Fisher–Rao speed `|u̇|` (radians per second) at each window.
    pub speed: Vec<f32>,
    /// Norm of the tangential acceleration — how hard the curve is turning,
    /// i.e. how much the speaker is *changing the direction* of the argument
    /// rather than merely moving along it.
    pub curvature: Vec<f32>,
    /// Mean geodesic residual after fitting. Near zero means the video moves
    /// between its topics in straight lines on the manifold; a large value
    /// means it keeps doubling back.
    pub residual: f32,
    /// Mean squared distance between the fit and the raw projections.
    pub data_loss: f32,
    pub iterations: usize,
}

impl GeodesicFit {
    /// Indices where the curve slows to a local minimum: the passages where a
    /// concept is being developed rather than introduced or left behind.
    ///
    /// These are what a course should quote. A transcript window picked by
    /// attention alone can be a transition sentence ("so much for X, now
    /// Y…"), which scores well on topical similarity and teaches nothing.
    pub fn dwell_points(&self) -> Vec<usize> {
        local_extrema(&self.speed, false)
    }

    /// Indices where the curve is fastest: candidate chapter breaks, to be
    /// cross-checked against [`crate::infogeom::detect_boundaries`].
    pub fn transitions(&self) -> Vec<usize> {
        local_extrema(&self.speed, true)
    }

    /// Agreement between the two boundary detectors, as a fraction of the
    /// Fisher–Rao boundaries that the dynamics also calls a transition.
    ///
    /// Reported rather than used: when the two disagree the segmentation is
    /// worth a human glance, and silently preferring one would hide that.
    pub fn agreement_with(&self, boundaries: &[infogeom::Boundary], tolerance: usize) -> f32 {
        if boundaries.is_empty() {
            return 1.0;
        }
        let transitions = self.transitions();
        let hit = boundaries
            .iter()
            .filter(|b| transitions.iter().any(|t| t.abs_diff(b.index) <= tolerance))
            .count();
        hit as f32 / boundaries.len() as f32
    }
}

/// Fit the trajectory.
///
/// `points` are simplex points (as [`crate::infogeom::Anchors::project`]
/// returns them) and `times` their positions on the timeline, in seconds.
pub fn fit(points: &[Vec<f32>], times: &[f32], config: &GeodesicConfig) -> GeodesicFit {
    let n = points.len();
    if n < 3 {
        // Nothing to smooth: hand back the input and an honest zero.
        return GeodesicFit {
            smoothed: points.to_vec(),
            speed: vec![0.0; n],
            curvature: vec![0.0; n],
            residual: 0.0,
            data_loss: 0.0,
            iterations: 0,
        };
    }
    let k = points[0].len();

    // Observations on the sphere.
    let obs: Vec<Vec<f64>> = points
        .iter()
        .map(|p| p.iter().map(|x| (*x as f64).max(0.0).sqrt()).collect())
        .collect();
    let mut u = obs.clone();

    // Uniform parameterisation by arc index with the real Δt kept for the
    // physical speed: the residual is computed in the curve's own parameter,
    // which is what makes it a statement about shape rather than about pacing.
    let dt: Vec<f64> = (0..n.saturating_sub(1))
        .map(|i| ((times[i + 1] - times[i]) as f64).max(1e-3))
        .collect();

    let (lp, ln, lr) = (
        config.lambda_physics as f64,
        config.lambda_norm as f64,
        config.learning_rate as f64,
    );

    for _ in 0..config.iterations {
        let mut grad = vec![vec![0.0f64; k]; n];

        // Data term: 2 (u - obs)
        for i in 0..n {
            for j in 0..k {
                grad[i][j] += 2.0 * (u[i][j] - obs[i][j]);
            }
        }

        // Geodesic residual at the interior collocation points.
        // r_i = u_{i-1} - 2 u_i + u_{i+1} + |u̇_i|² u_i
        for i in 1..n - 1 {
            let mut speed2 = 0.0f64;
            for j in 0..k {
                let d = 0.5 * (u[i + 1][j] - u[i - 1][j]);
                speed2 += d * d;
            }
            let mut r = vec![0.0f64; k];
            for j in 0..k {
                r[j] = u[i - 1][j] - 2.0 * u[i][j] + u[i + 1][j] + speed2 * u[i][j];
            }
            // ∂L/∂u for the three nodes the residual touches. The |u̇|² factor
            // also depends on u_{i±1}; that coupling is kept, dropping it
            // would bias the fit towards artificially slow curves.
            let mut r_dot_u = 0.0f64;
            for j in 0..k {
                r_dot_u += r[j] * u[i][j];
            }
            for j in 0..k {
                let d = 0.5 * (u[i + 1][j] - u[i - 1][j]);
                grad[i][j] += 2.0 * lp * r[j] * (speed2 - 2.0);
                grad[i - 1][j] += 2.0 * lp * (r[j] - r_dot_u * d);
                grad[i + 1][j] += 2.0 * lp * (r[j] + r_dot_u * d);
            }
        }

        // Normalisation constraint: (‖u‖² − 1)²
        for i in 0..n {
            let norm2: f64 = u[i].iter().map(|x| x * x).sum();
            let c = 4.0 * ln * (norm2 - 1.0);
            for j in 0..k {
                grad[i][j] += c * u[i][j];
            }
        }

        // Descend, then project back: non-negative orthant, unit norm.
        for i in 0..n {
            for j in 0..k {
                u[i][j] -= lr * grad[i][j];
                if u[i][j] < 0.0 {
                    u[i][j] = 0.0;
                }
            }
            let norm: f64 = u[i].iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-9 {
                for j in 0..k {
                    u[i][j] /= norm;
                }
            } else {
                let v = 1.0 / (k as f64).sqrt();
                for x in u[i].iter_mut() {
                    *x = v;
                }
            }
        }
    }

    // Diagnostics.
    let mut residual = 0.0f64;
    let mut curvature = vec![0.0f32; n];
    for i in 1..n - 1 {
        let mut speed2 = 0.0f64;
        for j in 0..k {
            let d = 0.5 * (u[i + 1][j] - u[i - 1][j]);
            speed2 += d * d;
        }
        // Acceleration, its geodesic residual, and — separately — its
        // tangential part. The residual measures "is this a geodesic"; the
        // tangential acceleration measures "how hard is the curve turning
        // *within* the manifold", which is the quantity a reader cares about
        // and is obtained by removing the component along `u` (the part that
        // merely keeps the curve on the sphere).
        let acc: Vec<f64> = (0..k)
            .map(|j| u[i - 1][j] - 2.0 * u[i][j] + u[i + 1][j])
            .collect();
        let acc_dot_u: f64 = (0..k).map(|j| acc[j] * u[i][j]).sum();
        let mut r2 = 0.0f64;
        let mut tang2 = 0.0f64;
        for j in 0..k {
            r2 += (acc[j] + speed2 * u[i][j]).powi(2);
            tang2 += (acc[j] - acc_dot_u * u[i][j]).powi(2);
        }
        residual += r2.sqrt();
        curvature[i] = tang2.sqrt() as f32;
    }
    residual /= (n - 2).max(1) as f64;
    if n >= 3 {
        curvature[0] = curvature[1];
        curvature[n - 1] = curvature[n - 2];
    }

    let smoothed: Vec<Vec<f32>> = u
        .iter()
        .map(|ui| infogeom::normalise(&ui.iter().map(|x| (x * x) as f32).collect::<Vec<f32>>()))
        .collect();

    let mut speed = Vec::with_capacity(n);
    for i in 0..n - 1 {
        speed.push(infogeom::fisher_rao(&smoothed[i], &smoothed[i + 1]) / dt[i] as f32);
    }
    speed.push(*speed.last().unwrap_or(&0.0));

    let data_loss = (0..n)
        .map(|i| (0..k).map(|j| (u[i][j] - obs[i][j]).powi(2)).sum::<f64>())
        .sum::<f64>()
        / n as f64;

    GeodesicFit {
        smoothed,
        speed,
        curvature,
        residual: residual as f32,
        data_loss: data_loss as f32,
        iterations: config.iterations,
    }
}

/// Interior local maxima (`maxima = true`) or minima of a series.
fn local_extrema(v: &[f32], maxima: bool) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 1..v.len().saturating_sub(1) {
        let is = if maxima {
            v[i] >= v[i - 1] && v[i] > v[i + 1]
        } else {
            v[i] <= v[i - 1] && v[i] < v[i + 1]
        };
        if is {
            out.push(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(p: &[f32]) -> Vec<f32> {
        infogeom::normalise(p)
    }

    /// A curve that is already a geodesic must come back essentially unchanged
    /// and with a small residual: the physics term has nothing to correct.
    #[test]
    fn a_great_circle_is_a_fixed_point_of_the_fit() {
        // Rotate in the (0,1) plane of the sphere: u(t) = (cos θ, sin θ, 0).
        let n = 24;
        let points: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let theta = 0.02 + (i as f32) * (1.2 / n as f32);
                point(&[theta.cos().powi(2), theta.sin().powi(2), 0.0])
            })
            .collect();
        let times: Vec<f32> = (0..n).map(|i| i as f32 * 10.0).collect();

        let f = fit(&points, &times, &GeodesicConfig::default());
        assert!(f.residual < 0.2, "residual {} on a geodesic", f.residual);
        let moved: f32 = points
            .iter()
            .zip(f.smoothed.iter())
            .map(|(a, b)| infogeom::fisher_rao(a, b))
            .fold(0.0, f32::max);
        assert!(moved < 0.35, "geodesic was displaced by {moved} rad");
    }

    /// On a noisy plateau the fit must reduce the jitter of the speed — that
    /// is the whole point of smoothing along the manifold.
    #[test]
    fn fitting_reduces_the_jitter_of_a_noisy_plateau() {
        let n = 30;
        let mut rng = infogeom::Rng::new(7);
        let points: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                let a = 0.70 + 0.18 * (rng.next_f32() - 0.5);
                let b = 0.20 + 0.18 * (rng.next_f32() - 0.5);
                point(&[a, b, 0.10])
            })
            .collect();
        let times: Vec<f32> = (0..n).map(|i| i as f32 * 10.0).collect();

        let raw = infogeom::semantic_speed(&points, &times);
        let f = fit(&points, &times, &GeodesicConfig::default());

        let var = |v: &[f32]| {
            let m = v.iter().sum::<f32>() / v.len() as f32;
            v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32
        };
        assert!(
            var(&f.speed) < var(&raw),
            "smoothed variance {} not below raw {}",
            var(&f.speed),
            var(&raw)
        );
    }

    /// The dynamics must put a transition where the subject actually changes,
    /// and dwell points inside the stable stretches.
    #[test]
    fn transitions_and_dwell_points_land_where_expected() {
        let mut points = Vec::new();
        for _ in 0..12 {
            points.push(point(&[0.90, 0.05, 0.05]));
        }
        for _ in 0..12 {
            points.push(point(&[0.05, 0.90, 0.05]));
        }
        let times: Vec<f32> = (0..24).map(|i| i as f32 * 10.0).collect();

        let f = fit(&points, &times, &GeodesicConfig::default());

        let transitions = f.transitions();
        assert!(!transitions.is_empty(), "no transition on a hard cut");
        let nearest = transitions.iter().map(|t| t.abs_diff(12)).min().unwrap();
        assert!(
            nearest <= 3,
            "transitions {transitions:?} miss the cut at 12"
        );

        let dwell = f.dwell_points();
        assert!(
            dwell.iter().any(|d| *d < 10) || dwell.iter().any(|d| *d > 14),
            "no dwell point inside a stable stretch: {dwell:?}"
        );
    }

    /// Curvature must measure turning *inside* the manifold, not the geodesic
    /// residual — the two were the same expression once, which made the field
    /// silently redundant.
    #[test]
    fn curvature_is_small_on_a_geodesic_and_large_at_a_corner() {
        let n = 24;
        let straight: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let theta = 0.02 + (i as f32) * (1.2 / n as f32);
                point(&[theta.cos().powi(2), theta.sin().powi(2), 0.0])
            })
            .collect();
        let times: Vec<f32> = (0..n).map(|i| i as f32 * 10.0).collect();
        let fs = fit(&straight, &times, &GeodesicConfig::default());
        let mean_straight = fs.curvature.iter().sum::<f32>() / fs.curvature.len() as f32;

        let mut cornered = Vec::new();
        for _ in 0..12 {
            cornered.push(point(&[0.90, 0.05, 0.05]));
        }
        for _ in 0..12 {
            cornered.push(point(&[0.05, 0.05, 0.90]));
        }
        let fc = fit(&cornered, &times, &GeodesicConfig::default());
        let peak = fc.curvature.iter().cloned().fold(0.0f32, f32::max);

        assert!(
            peak > mean_straight,
            "corner curvature {peak} should exceed the geodesic mean {mean_straight}"
        );
    }

    #[test]
    fn smoothed_points_are_probability_distributions() {
        let points: Vec<Vec<f32>> = (0..10)
            .map(|i| point(&[i as f32 + 1.0, 2.0, 3.0]))
            .collect();
        let times: Vec<f32> = (0..10).map(|i| i as f32 * 5.0).collect();
        let f = fit(&points, &times, &GeodesicConfig::default());
        for p in &f.smoothed {
            let s: f32 = p.iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "sums to {s}");
            assert!(p.iter().all(|x| *x >= 0.0));
        }
    }

    #[test]
    fn too_short_a_trajectory_is_returned_untouched() {
        let points = vec![point(&[0.5, 0.5]), point(&[0.4, 0.6])];
        let times = vec![0.0, 10.0];
        let f = fit(&points, &times, &GeodesicConfig::default());
        assert_eq!(f.smoothed, points);
        assert_eq!(f.iterations, 0);
        assert_eq!(f.residual, 0.0);
    }

    #[test]
    fn the_fit_is_deterministic() {
        let points: Vec<Vec<f32>> = (0..15)
            .map(|i| point(&[(i % 4) as f32 + 1.0, 2.0, (i % 3) as f32 + 1.0]))
            .collect();
        let times: Vec<f32> = (0..15).map(|i| i as f32 * 7.0).collect();
        let a = fit(&points, &times, &GeodesicConfig::default());
        let b = fit(&points, &times, &GeodesicConfig::default());
        assert_eq!(a.smoothed, b.smoothed);
        assert_eq!(a.speed, b.speed);
    }

    #[test]
    fn agreement_is_one_when_there_are_no_boundaries() {
        let points: Vec<Vec<f32>> = (0..6).map(|_| point(&[0.6, 0.4])).collect();
        let times: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let f = fit(&points, &times, &GeodesicConfig::default());
        assert_eq!(f.agreement_with(&[], 2), 1.0);
    }
}
