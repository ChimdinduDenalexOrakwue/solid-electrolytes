//! Fast disorder-aware 3D Bond-Valence Site Energy (BVSE), exact periodic 1D/2D/3D
//! percolation barrier, exact 1D/2D/3D ionic bottleneck radius, and damped-Wolf
//! Madelung electrostatic site-energy engine for crystalline solid electrolytes.
//!
//! Physics:
//! - Adams & Rao softBV Morse (Li+ - anion) + screened Coulomb (Li+ - framework cation)
//!   potentials weighted by true crystallographic fractional site occupancies w_j in (0, 1].
//! - Exact periodic Union-Find with integer 3D lattice winding-vector basis (Z^3 rank 1/2/3)
//!   on a 26-connected periodic 3D mesh: yields exact 1D, 2D, and 3D percolation barriers
//!   and exact 1D, 2D, and 3D geometric bottleneck sphere radii in a single O(N log N) sweep.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter};

const KE_EV_ANG: f64 = 14.399645;
const SCREEN_F: f64 = 0.74;
const LI_CHARGE: f64 = 1.0;
const LI_QUANTUM_N: f64 = 2.0;

#[derive(Deserialize)]
struct FrameworkSite {
    frac: [f64; 3],
    occ: f64,
    charge: f64,
    r_min: f64,
    alpha: f64,
    d0: f64,
    r0: f64,
    quantum_n: f64,
    r_cov: f64,
    r_ionic: f64,
    is_anion: bool,
    has_morse: bool,
}

#[derive(Deserialize)]
struct LiSite {
    frac: [f64; 3],
    occ: f64,
}

#[derive(Deserialize)]
struct CrystalInput {
    id: String,
    /// Row-major 3x3 lattice matrix: rows are a, b, c vectors in Angstrom
    lattice: [[f64; 3]; 3],
    li_r_cov: f64,
    resolution: f64,
    r_cut: f64,
    framework: Vec<FrameworkSite>,
    li_sites: Vec<LiSite>,
}

#[derive(Serialize)]
struct CrystalOutput {
    id: String,
    grid_nx: usize,
    grid_ny: usize,
    grid_nz: usize,
    bvse_emin_ev: f64,
    bvse_ea_1d_ev: f64,
    bvse_ea_2d_ev: f64,
    bvse_ea_3d_ev: f64,
    bvse_anisotropy_3d_1d_ev: f64,
    bvse_acc_vol_0p3ev: f64,
    bvse_acc_vol_0p5ev: f64,
    bvse_acc_vol_0p8ev: f64,
    bvse_acc_vol_1p0ev: f64,
    bvse_acc_vol_1p5ev: f64,
    bvse_perc_dim_0p5ev: u8,
    bvse_perc_dim_1p0ev: u8,
    bvse_landscape_std_low5ev: f64,
    bvse_energy_at_li_mean: f64,
    bvse_energy_at_li_std: f64,
    bvse_energy_at_li_minus_emin: f64,
    bvs_at_li_mean: f64,
    bvs_at_li_std: f64,
    bvs_mismatch_abs: f64,
    bvs_ideal_vol_frac: f64,
    bottleneck_r_1d_a: f64,
    bottleneck_r_2d_a: f64,
    bottleneck_r_3d_a: f64,
    cavity_r_max_a: f64,
    void_vol_frac_gt_0p5a: f64,
    void_vol_frac_gt_0p7a: f64,
    madelung_li_mean: f64,
    madelung_li_std: f64,
    madelung_li_range: f64,
}

#[inline]
fn erfc_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    if x < 0.0 {
        return 2.0 - erfc_approx(-x);
    }
    if x > 6.5 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    poly * (-x * x).exp()
}

#[inline]
fn frac_to_cart(lat: &[[f64; 3]; 3], f: [f64; 3]) -> [f64; 3] {
    [
        f[0] * lat[0][0] + f[1] * lat[1][0] + f[2] * lat[2][0],
        f[0] * lat[0][1] + f[1] * lat[1][1] + f[2] * lat[2][1],
        f[0] * lat[0][2] + f[1] * lat[1][2] + f[2] * lat[2][2],
    ]
}

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Compute minimum number of periodic images along a, b, c to guarantee full coverage of r_cut.
fn periodic_image_bounds(lat: &[[f64; 3]; 3], r_cut: f64) -> [i32; 3] {
    let a = lat[0];
    let b = lat[1];
    let c = lat[2];
    let vol = dot(a, cross(b, c)).abs().max(1e-6);
    // Perpendicular heights h_a = V / |b x c|, etc.
    let ha = vol / vec_norm(cross(b, c)).max(1e-6);
    let hb = vol / vec_norm(cross(c, a)).max(1e-6);
    let hc = vol / vec_norm(cross(a, b)).max(1e-6);
    let na = ((r_cut / ha).ceil() as i32 + 1).clamp(1, 6);
    let nb = ((r_cut / hb).ceil() as i32 + 1).clamp(1, 6);
    let nc = ((r_cut / hc).ceil() as i32 + 1).clamp(1, 6);
    [na, nb, nc]
}

struct ImageAtom {
    pos: [f64; 3],
    occ: f64,
    r_min: f64,
    alpha: f64,
    d0: f64,
    r0: f64,
    coul_pref: f64,
    inv_screen_len: f64,
    r_ionic: f64,
    is_anion: bool,
    has_morse: bool,
}

fn build_periodic_images(
    lat: &[[f64; 3]; 3],
    framework: &[FrameworkSite],
    li_r_cov: f64,
    r_cut: f64,
) -> Vec<ImageAtom> {
    let [na, nb, nc] = periodic_image_bounds(lat, r_cut);
    let mut images = Vec::with_capacity(
        framework.len() * ((2 * na + 1) * (2 * nb + 1) * (2 * nc + 1)) as usize,
    );

    // Precompute bounding box of unit cell [0,1]^3 + r_cut margin to prune distant images
    let mut cmin = [f64::INFINITY; 3];
    let mut cmax = [f64::NEG_INFINITY; 3];
    for ix in 0..=1 {
        for iy in 0..=1 {
            for iz in 0..=1 {
                let p = frac_to_cart(lat, [ix as f64, iy as f64, iz as f64]);
                for k in 0..3 {
                    if p[k] < cmin[k] {
                        cmin[k] = p[k];
                    }
                    if p[k] > cmax[k] {
                        cmax[k] = p[k];
                    }
                }
            }
        }
    }
    for k in 0..3 {
        cmin[k] -= r_cut + 0.05;
        cmax[k] += r_cut + 0.05;
    }

    for s in framework {
        if s.occ <= 1e-6 {
            continue;
        }
        let fx = s.frac[0].rem_euclid(1.0);
        let fy = s.frac[1].rem_euclid(1.0);
        let fz = s.frac[2].rem_euclid(1.0);

        let coul_pref = if !s.is_anion && s.charge > 0.0 {
            s.occ * KE_EV_ANG * (LI_CHARGE * s.charge) / (LI_QUANTUM_N * s.quantum_n.max(1.0)).sqrt()
        } else {
            0.0
        };
        let inv_screen_len = 1.0 / (SCREEN_F * (li_r_cov + s.r_cov).max(0.5));

        for ia in -na..=na {
            for ib in -nb..=nb {
                for ic in -nc..=nc {
                    let p = frac_to_cart(lat, [fx + ia as f64, fy + ib as f64, fz + ic as f64]);
                    if p[0] < cmin[0]
                        || p[0] > cmax[0]
                        || p[1] < cmin[1]
                        || p[1] > cmax[1]
                        || p[2] < cmin[2]
                        || p[2] > cmax[2]
                    {
                        continue;
                    }
                    images.push(ImageAtom {
                        pos: p,
                        occ: s.occ,
                        r_min: s.r_min,
                        alpha: s.alpha,
                        d0: s.d0,
                        r0: s.r0,
                        coul_pref,
                        inv_screen_len,
                        r_ionic: s.r_ionic,
                        is_anion: s.is_anion,
                        has_morse: s.has_morse,
                    });
                }
            }
        }
    }
    images
}

/// Evaluate BVSE energy (eV), BVS, and hard-sphere free radius d_free (Angstrom) at Cartesian point p.
#[inline]
fn eval_point(p: [f64; 3], images: &[ImageAtom], r_cut_sq: f64) -> (f64, f64, f64) {
    let mut e_total = 0.0_f64;
    let mut bvs = 0.0_f64;
    let mut d_free = f64::INFINITY;

    for a in images {
        let dx = p[0] - a.pos[0];
        let dy = p[1] - a.pos[1];
        let dz = p[2] - a.pos[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > r_cut_sq {
            continue;
        }
        let r = r2.sqrt().max(0.20);
        if a.occ >= 0.05 {
            let df = r - a.r_ionic;
            if df < d_free {
                d_free = df;
            }
        }
        if a.is_anion && a.has_morse {
            let arg = (a.alpha * (a.r_min - r)).clamp(-40.0, 12.0);
            let ex = arg.exp();
            let diff = ex - 1.0;
            e_total += a.occ * 0.5 * a.d0 * (diff * diff - 1.0);

            let bvs_arg = (a.alpha * (a.r0 - r)).clamp(-40.0, 12.0);
            bvs += a.occ * bvs_arg.exp();
        } else if a.coul_pref > 0.0 {
            let x = r * a.inv_screen_len;
            e_total += a.coul_pref * (1.0 / r) * erfc_approx(x);
        }
    }

    if !d_free.is_finite() {
        d_free = 0.0;
    }
    (e_total.min(500.0), bvs.min(50.0), d_free)
}

/// Integer 3D cycle basis (up to 3 linearly independent lattice winding vectors in Z^3).
#[derive(Clone, Copy)]
struct WindingBasis {
    rank: u8,
    vecs: [[i64; 3]; 3],
}

impl WindingBasis {
    fn new() -> Self {
        Self {
            rank: 0,
            vecs: [[0; 3]; 3],
        }
    }

    #[inline]
    fn insert(&mut self, v: [i64; 3]) -> u8 {
        if self.rank == 3 || (v[0] == 0 && v[1] == 0 && v[2] == 0) {
            return self.rank;
        }
        match self.rank {
            0 => {
                self.vecs[0] = v;
                self.rank = 1;
            }
            1 => {
                let a = self.vecs[0];
                let cx = a[1] * v[2] - a[2] * v[1];
                let cy = a[2] * v[0] - a[0] * v[2];
                let cz = a[0] * v[1] - a[1] * v[0];
                if cx != 0 || cy != 0 || cz != 0 {
                    self.vecs[1] = v;
                    self.rank = 2;
                }
            }
            2 => {
                let a = self.vecs[0];
                let b = self.vecs[1];
                let cx = a[1] * b[2] - a[2] * b[1];
                let cy = a[2] * b[0] - a[0] * b[2];
                let cz = a[0] * b[1] - a[1] * b[0];
                let det = cx * v[0] + cy * v[1] + cz * v[2];
                if det != 0 {
                    self.vecs[2] = v;
                    self.rank = 3;
                }
            }
            _ => {}
        }
        self.rank
    }

    fn merge_from(&mut self, other: &WindingBasis) -> u8 {
        for i in 0..(other.rank as usize) {
            self.insert(other.vecs[i]);
            if self.rank == 3 {
                break;
            }
        }
        self.rank
    }
}

struct PeriodicUnionFind {
    parent: Vec<usize>,
    size: Vec<u32>,
    /// Integer lattice displacement from node i to parent[i]
    shift: Vec<[i64; 3]>,
    basis: Vec<WindingBasis>,
    active: Vec<bool>,
}

impl PeriodicUnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            shift: vec![[0, 0, 0]; n],
            basis: vec![WindingBasis::new(); n],
            active: vec![false; n],
        }
    }

    fn find(&mut self, mut x: usize) -> (usize, [i64; 3]) {
        // Iterative path compression maintaining exact shift from x to root
        let mut stack: Vec<usize> = Vec::new();
        while self.parent[x] != x {
            stack.push(x);
            x = self.parent[x];
        }
        let root = x;
        let mut acc = [0_i64; 3];
        for &node in stack.iter().rev() {
            acc[0] += self.shift[node][0];
            acc[1] += self.shift[node][1];
            acc[2] += self.shift[node][2];
            self.parent[node] = root;
            self.shift[node] = acc;
        }
        (root, acc)
    }

    /// Connect u -> v with lattice wrap w = [wx, wy, wz] meaning v is located in image +w relative to u.
    /// Returns updated percolation rank of the resulting component.
    fn union_edge(&mut self, u: usize, v: usize, w: [i64; 3]) -> u8 {
        let (ru, su) = self.find(u);
        let (rv, sv) = self.find(v);
        if ru == rv {
            // Cycle displacement: root -> u (-su), u -> v (+w), v -> root (+sv) => sv + w - su
            let cyc = [sv[0] + w[0] - su[0], sv[1] + w[1] - su[1], sv[2] + w[2] - su[2]];
            return self.basis[ru].insert(cyc);
        }
        // Attach smaller tree under larger tree
        if self.size[ru] >= self.size[rv] {
            // Need shift[rv] = disp(rv -> ru) so that disp(v -> ru) = sv + shift[rv] = su - w  => Wait:
            // Convention: shift[node] = disp(node -> parent[node]).
            // Edge u -> v has disp(u -> v) = w, so disp(v -> u) = -w.
            // disp(rv -> ru) = disp(rv -> v) + disp(v -> u) + disp(u -> ru) = -sv - w + su.
            self.parent[rv] = ru;
            self.shift[rv] = [su[0] - w[0] - sv[0], su[1] - w[1] - sv[1], su[2] - w[2] - sv[2]];
            self.size[ru] += self.size[rv];
            let b_rv = self.basis[rv];
            self.basis[ru].merge_from(&b_rv)
        } else {
            // disp(ru -> rv) = -su + w + sv
            self.parent[ru] = rv;
            self.shift[ru] = [sv[0] + w[0] - su[0], sv[1] + w[1] - su[1], sv[2] + w[2] - su[2]];
            self.size[rv] += self.size[ru];
            let b_ru = self.basis[ru];
            self.basis[rv].merge_from(&b_ru)
        }
    }
}

/// Run exact Kruskal periodic percolation sweep over 26-connected 3D grid.
/// `order` is indices sorted from easiest-to-traverse to hardest-to-traverse.
/// Returns (thresh_1d, thresh_2d, thresh_3d, dim_at_probe1, dim_at_probe2).
fn periodic_percolation_sweep(
    values: &[f64],
    order: &[usize],
    nx: usize,
    ny: usize,
    nz: usize,
    probe1: Option<f64>,
    probe2: Option<f64>,
    ascending: bool,
) -> (f64, f64, f64, u8, u8) {
    let n = values.len();
    let mut uf = PeriodicUnionFind::new(n);
    let mut t1 = f64::NAN;
    let mut t2 = f64::NAN;
    let mut t3 = f64::NAN;
    let mut max_rank: u8 = 0;
    let mut dim_p1: u8 = 0;
    let mut dim_p2: u8 = 0;
    let mut p1_done = probe1.is_none();
    let mut p2_done = probe2.is_none();

    let nyz = ny * nz;
    let nxi = nx as isize;
    let nyi = ny as isize;
    let nzi = nz as isize;

    for &u in order {
        let val = values[u];
        if !p1_done {
            let p1 = probe1.unwrap();
            if (ascending && val > p1) || (!ascending && val < p1) {
                dim_p1 = max_rank;
                p1_done = true;
            }
        }
        if !p2_done {
            let p2 = probe2.unwrap();
            if (ascending && val > p2) || (!ascending && val < p2) {
                dim_p2 = max_rank;
                p2_done = true;
            }
        }

        uf.active[u] = true;
        let ix = (u / nyz) as isize;
        let rem = u % nyz;
        let iy = (rem / nz) as isize;
        let iz = (rem % nz) as isize;

        // 26-connectivity in 3D periodic grid
        for dx in -1_isize..=1 {
            let mut jx = ix + dx;
            let mut wx = 0_i64;
            if jx < 0 {
                jx += nxi;
                wx = -1;
            } else if jx >= nxi {
                jx -= nxi;
                wx = 1;
            }
            for dy in -1_isize..=1 {
                let mut jy = iy + dy;
                let mut wy = 0_i64;
                if jy < 0 {
                    jy += nyi;
                    wy = -1;
                } else if jy >= nyi {
                    jy -= nyi;
                    wy = 1;
                }
                for dz in -1_isize..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let mut jz = iz + dz;
                    let mut wz = 0_i64;
                    if jz < 0 {
                        jz += nzi;
                        wz = -1;
                    } else if jz >= nzi {
                        jz -= nzi;
                        wz = 1;
                    }
                    let v = (jx as usize) * nyz + (jy as usize) * nz + (jz as usize);
                    if !uf.active[v] {
                        continue;
                    }
                    let r = uf.union_edge(u, v, [wx, wy, wz]);
                    if r > max_rank {
                        if max_rank < 1 && r >= 1 && t1.is_nan() {
                            t1 = val;
                        }
                        if max_rank < 2 && r >= 2 && t2.is_nan() {
                            t2 = val;
                        }
                        if max_rank < 3 && r >= 3 && t3.is_nan() {
                            t3 = val;
                        }
                        max_rank = r;
                    }
                }
            }
        }

        if max_rank == 3 && p1_done && p2_done {
            break;
        }
    }

    if !p1_done {
        dim_p1 = max_rank;
    }
    if !p2_done {
        dim_p2 = max_rank;
    }
    let fallback = values[*order.last().unwrap()];
    if t1.is_nan() {
        t1 = fallback;
    }
    if t2.is_nan() {
        t2 = fallback;
    }
    if t3.is_nan() {
        t3 = fallback;
    }
    (t1, t2, t3, dim_p1, dim_p2)
}

/// Damped Wolf summation for Madelung electrostatic potential (V/e) at Li sites.
fn compute_madelung_at_li(
    lat: &[[f64; 3]; 3],
    framework: &[FrameworkSite],
    li_sites: &[LiSite],
) -> (f64, f64, f64) {
    if li_sites.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let r_cut = 10.0_f64;
    let r_cut_sq = r_cut * r_cut;
    let wolf_alpha = 0.20_f64;
    let shift_val = erfc_approx(wolf_alpha * r_cut) / r_cut;

    let [na, nb, nc] = periodic_image_bounds(lat, r_cut);
    // Collect all charged sites (framework + Li)
    let mut charged: Vec<([f64; 3], f64)> = Vec::new();
    for s in framework {
        if s.occ <= 1e-6 || s.charge.abs() < 1e-6 {
            continue;
        }
        let fx = s.frac[0].rem_euclid(1.0);
        let fy = s.frac[1].rem_euclid(1.0);
        let fz = s.frac[2].rem_euclid(1.0);
        let q_eff = s.occ * s.charge;
        for ia in -na..=na {
            for ib in -nb..=nb {
                for ic in -nc..=nc {
                    let p = frac_to_cart(lat, [fx + ia as f64, fy + ib as f64, fz + ic as f64]);
                    charged.push((p, q_eff));
                }
            }
        }
    }
    for s in li_sites {
        if s.occ <= 1e-6 {
            continue;
        }
        let fx = s.frac[0].rem_euclid(1.0);
        let fy = s.frac[1].rem_euclid(1.0);
        let fz = s.frac[2].rem_euclid(1.0);
        let q_eff = s.occ * LI_CHARGE;
        for ia in -na..=na {
            for ib in -nb..=nb {
                for ic in -nc..=nc {
                    let p = frac_to_cart(lat, [fx + ia as f64, fy + ib as f64, fz + ic as f64]);
                    charged.push((p, q_eff));
                }
            }
        }
    }

    let mut potentials = Vec::with_capacity(li_sites.len());
    let mut weights = Vec::with_capacity(li_sites.len());
    for li in li_sites {
        let p0 = frac_to_cart(
            lat,
            [
                li.frac[0].rem_euclid(1.0),
                li.frac[1].rem_euclid(1.0),
                li.frac[2].rem_euclid(1.0),
            ],
        );
        let mut pot = 0.0_f64;
        for &(pj, qj) in &charged {
            let dx = p0[0] - pj[0];
            let dy = p0[1] - pj[1];
            let dz = p0[2] - pj[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < 0.25 || r2 > r_cut_sq {
                continue;
            }
            let r = r2.sqrt();
            pot += qj * (erfc_approx(wolf_alpha * r) / r - shift_val);
        }
        potentials.push(KE_EV_ANG * pot);
        weights.push(li.occ.max(1e-3));
    }

    let wsum: f64 = weights.iter().sum();
    let mean: f64 = potentials
        .iter()
        .zip(weights.iter())
        .map(|(v, w)| v * w)
        .sum::<f64>()
        / wsum;
    let var: f64 = potentials
        .iter()
        .zip(weights.iter())
        .map(|(v, w)| w * (v - mean) * (v - mean))
        .sum::<f64>()
        / wsum;
    let vmin = potentials.iter().cloned().fold(f64::INFINITY, f64::min);
    let vmax = potentials.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (mean, var.sqrt(), vmax - vmin)
}

fn process_crystal(inp: &CrystalInput) -> CrystalOutput {
    let lat = &inp.lattice;
    let la = vec_norm(lat[0]);
    let lb = vec_norm(lat[1]);
    let lc = vec_norm(lat[2]);
    let res = inp.resolution.max(0.12);
    // Keep grid resolution near target (~0.20 A), capped so huge supercells stay fast (~<= 350k voxels)
    let mut nx = ((la / res).round() as usize).clamp(14, 72);
    let mut ny = ((lb / res).round() as usize).clamp(14, 72);
    let mut nz = ((lc / res).round() as usize).clamp(14, 72);
    while nx * ny * nz > 260_000 {
        nx = (nx * 4 / 5).max(14);
        ny = (ny * 4 / 5).max(14);
        nz = (nz * 4 / 5).max(14);
    }

    let r_cut = inp.r_cut.max(6.0);
    let r_cut_sq = r_cut * r_cut;
    let images = build_periodic_images(lat, &inp.framework, inp.li_r_cov, r_cut);

    let n_vox = nx * ny * nz;
    let mut energies = vec![0.0_f64; n_vox];
    let mut bvs_grid = vec![0.0_f64; n_vox];
    let mut dfree_grid = vec![0.0_f64; n_vox];

    let inv_nx = 1.0 / nx as f64;
    let inv_ny = 1.0 / ny as f64;
    let inv_nz = 1.0 / nz as f64;

    let mut idx = 0;
    for ix in 0..nx {
        let fx = ix as f64 * inv_nx;
        for iy in 0..ny {
            let fy = iy as f64 * inv_ny;
            for iz in 0..nz {
                let fz = iz as f64 * inv_nz;
                let p = frac_to_cart(lat, [fx, fy, fz]);
                let (e, bvs, df) = eval_point(p, &images, r_cut_sq);
                energies[idx] = e;
                bvs_grid[idx] = bvs;
                dfree_grid[idx] = df;
                idx += 1;
            }
        }
    }

    let emin = energies.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut acc_0p3 = 0usize;
    let mut acc_0p5 = 0usize;
    let mut acc_0p8 = 0usize;
    let mut acc_1p0 = 0usize;
    let mut acc_1p5 = 0usize;
    let mut bvs_ideal = 0usize;
    let mut void_0p5 = 0usize;
    let mut void_0p7 = 0usize;
    let mut low5_sum = 0.0_f64;
    let mut low5_sq = 0.0_f64;
    let mut low5_n = 0usize;

    for i in 0..n_vox {
        let de = energies[i] - emin;
        if de <= 0.3 {
            acc_0p3 += 1;
        }
        if de <= 0.5 {
            acc_0p5 += 1;
        }
        if de <= 0.8 {
            acc_0p8 += 1;
        }
        if de <= 1.0 {
            acc_1p0 += 1;
        }
        if de <= 1.5 {
            acc_1p5 += 1;
        }
        if de <= 5.0 {
            low5_sum += de;
            low5_sq += de * de;
            low5_n += 1;
        }
        if (bvs_grid[i] - 1.0).abs() <= 0.25 {
            bvs_ideal += 1;
        }
        if dfree_grid[i] >= 0.5 {
            void_0p5 += 1;
        }
        if dfree_grid[i] >= 0.7 {
            void_0p7 += 1;
        }
    }
    let nf = n_vox as f64;
    let low5_std = if low5_n > 1 {
        let m = low5_sum / low5_n as f64;
        ((low5_sq / low5_n as f64) - m * m).max(0.0).sqrt()
    } else {
        0.0
    };

    // BVSE percolation sweep (ascending energy)
    let mut e_order: Vec<usize> = (0..n_vox).collect();
    e_order.sort_unstable_by(|&a, &b| energies[a].total_cmp(&energies[b]));
    let (ep1, ep2, ep3, dim05, dim10) = periodic_percolation_sweep(
        &energies,
        &e_order,
        nx,
        ny,
        nz,
        Some(emin + 0.5),
        Some(emin + 1.0),
        true,
    );
    let ea1 = (ep1 - emin).max(0.0);
    let ea2 = (ep2 - emin).max(0.0);
    let ea3 = (ep3 - emin).max(0.0);

    // Bottleneck free-radius sweep (descending d_free)
    let mut r_order: Vec<usize> = (0..n_vox).collect();
    r_order.sort_unstable_by(|&a, &b| dfree_grid[b].total_cmp(&dfree_grid[a]));
    let cavity_rmax = dfree_grid[r_order[0]];
    let (rb1, rb2, rb3, _, _) = periodic_percolation_sweep(
        &dfree_grid,
        &r_order,
        nx,
        ny,
        nz,
        None,
        None,
        false,
    );

    // Evaluate BVSE & BVS directly at experimental Li sites
    let (e_li_mean, e_li_std, e_li_minus_emin, bvs_li_mean, bvs_li_std, bvs_mis) =
        if !inp.li_sites.is_empty() {
            let mut es = Vec::with_capacity(inp.li_sites.len());
            let mut bs = Vec::with_capacity(inp.li_sites.len());
            let mut ws = Vec::with_capacity(inp.li_sites.len());
            for li in &inp.li_sites {
                let p = frac_to_cart(
                    lat,
                    [
                        li.frac[0].rem_euclid(1.0),
                        li.frac[1].rem_euclid(1.0),
                        li.frac[2].rem_euclid(1.0),
                    ],
                );
                let (e, bvs, _) = eval_point(p, &images, r_cut_sq);
                es.push(e);
                bs.push(bvs);
                ws.push(li.occ.max(1e-3));
            }
            let wsum: f64 = ws.iter().sum();
            let em = es.iter().zip(ws.iter()).map(|(v, w)| v * w).sum::<f64>() / wsum;
            let ev = es
                .iter()
                .zip(ws.iter())
                .map(|(v, w)| w * (v - em) * (v - em))
                .sum::<f64>()
                / wsum;
            let bm = bs.iter().zip(ws.iter()).map(|(v, w)| v * w).sum::<f64>() / wsum;
            let bv = bs
                .iter()
                .zip(ws.iter())
                .map(|(v, w)| w * (v - bm) * (v - bm))
                .sum::<f64>()
                / wsum;
            let mis = bs
                .iter()
                .zip(ws.iter())
                .map(|(v, w)| w * (v - 1.0).abs())
                .sum::<f64>()
                / wsum;
            (em, ev.sqrt(), (em - emin).max(0.0), bm, bv.sqrt(), mis)
        } else {
            (emin, 0.0, 0.0, 1.0, 0.0, 0.0)
        };

    let (mad_mean, mad_std, mad_range) = compute_madelung_at_li(lat, &inp.framework, &inp.li_sites);

    CrystalOutput {
        id: inp.id.clone(),
        grid_nx: nx,
        grid_ny: ny,
        grid_nz: nz,
        bvse_emin_ev: emin,
        bvse_ea_1d_ev: ea1,
        bvse_ea_2d_ev: ea2,
        bvse_ea_3d_ev: ea3,
        bvse_anisotropy_3d_1d_ev: (ea3 - ea1).max(0.0),
        bvse_acc_vol_0p3ev: acc_0p3 as f64 / nf,
        bvse_acc_vol_0p5ev: acc_0p5 as f64 / nf,
        bvse_acc_vol_0p8ev: acc_0p8 as f64 / nf,
        bvse_acc_vol_1p0ev: acc_1p0 as f64 / nf,
        bvse_acc_vol_1p5ev: acc_1p5 as f64 / nf,
        bvse_perc_dim_0p5ev: dim05,
        bvse_perc_dim_1p0ev: dim10,
        bvse_landscape_std_low5ev: low5_std,
        bvse_energy_at_li_mean: e_li_mean,
        bvse_energy_at_li_std: e_li_std,
        bvse_energy_at_li_minus_emin: e_li_minus_emin,
        bvs_at_li_mean: bvs_li_mean,
        bvs_at_li_std: bvs_li_std,
        bvs_mismatch_abs: bvs_mis,
        bvs_ideal_vol_frac: bvs_ideal as f64 / nf,
        bottleneck_r_1d_a: rb1,
        bottleneck_r_2d_a: rb2,
        bottleneck_r_3d_a: rb3,
        cavity_r_max_a: cavity_rmax,
        void_vol_frac_gt_0p5a: void_0p5 as f64 / nf,
        void_vol_frac_gt_0p7a: void_0p7 as f64 / nf,
        madelung_li_mean: mad_mean,
        madelung_li_std: mad_std,
        madelung_li_range: mad_range,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: rust_bvse <input.json> <output.json> [max_threads<=4]");
        std::process::exit(1);
    }
    let in_path = &args[1];
    let out_path = &args[2];
    let max_threads: usize = args
        .get(3)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 4);

    rayon::ThreadPoolBuilder::new()
        .num_threads(max_threads)
        .build_global()
        .expect("Failed to configure rayon thread pool");

    let reader = BufReader::new(File::open(in_path).expect("Cannot open input JSON"));
    let inputs: Vec<CrystalInput> =
        serde_json::from_reader(reader).expect("Failed to parse input JSON");

    let outputs: Vec<CrystalOutput> = inputs.par_iter().map(process_crystal).collect();

    let writer = BufWriter::new(File::create(out_path).expect("Cannot create output JSON"));
    serde_json::to_writer_pretty(writer, &outputs).expect("Failed to write output JSON");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_erfc_approx_accuracy_and_symmetry() {
        assert!((erfc_approx(0.0) - 1.0).abs() < 1e-6);
        assert!((erfc_approx(1.0) - 0.157299207).abs() < 1e-6);
        assert!((erfc_approx(2.0) - 0.004677735).abs() < 1e-6);
        assert!((erfc_approx(1.0) + erfc_approx(-1.0) - 2.0).abs() < 1e-6);
        assert_eq!(erfc_approx(7.0), 0.0);
    }

    #[test]
    fn test_winding_basis_linear_independence_in_z3() {
        let mut b = WindingBasis::new();
        assert_eq!(b.insert([0, 0, 0]), 0);
        assert_eq!(b.insert([1, 0, 0]), 1);
        // Collinear vector must not increase rank
        assert_eq!(b.insert([-3, 0, 0]), 1);
        assert_eq!(b.insert([1, 1, 0]), 2);
        // Coplanar vector in xy-plane must not increase rank
        assert_eq!(b.insert([4, -2, 0]), 2);
        // Out-of-plane vector reaches full 3D rank
        assert_eq!(b.insert([0, 0, 1]), 3);

        let mut b1 = WindingBasis::new();
        b1.insert([1, 0, 0]);
        let mut b2 = WindingBasis::new();
        b2.insert([0, 1, 0]);
        b2.insert([0, 0, 1]);
        assert_eq!(b1.merge_from(&b2), 3);
    }

    #[test]
    fn test_periodic_union_find_exact_winding_cycle() {
        // 4-node ring along x that wraps once across periodic boundary
        let mut uf = PeriodicUnionFind::new(4);
        assert_eq!(uf.union_edge(0, 1, [0, 0, 0]), 0);
        assert_eq!(uf.union_edge(1, 2, [0, 0, 0]), 0);
        assert_eq!(uf.union_edge(2, 3, [0, 0, 0]), 0);
        // Closing 3 -> 0 with wrap [+1, 0, 0] yields a rank-1 cycle
        assert_eq!(uf.union_edge(3, 0, [1, 0, 0]), 1);
        // A second cycle with wrap [0, 1, 0] raises rank to 2
        assert_eq!(uf.union_edge(0, 2, [0, 1, 0]), 2);
        // A third linearly independent cycle along z raises rank to 3
        assert_eq!(uf.union_edge(1, 3, [0, 0, -1]), 3);
    }

    #[test]
    fn test_periodic_percolation_sweep_1d_2d_3d_thresholds() {
        // Construct a 6x6x6 periodic grid with exact known 1D, 2D, and 3D barriers:
        // - 1D channel along x at (iy=0, iz=0): energy = 0.10 eV
        // - 2D sheet in xy at iz=0 (remaining cells): energy = 0.40 eV
        // - 3D pillar along z at (ix=0, iy=0): energy = 0.90 eV
        // - Background everywhere else: energy = 5.00 eV
        let (nx, ny, nz) = (6usize, 6usize, 6usize);
        let n = nx * ny * nz;
        let mut vals = vec![5.0_f64; n];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let idx = ix * (ny * nz) + iy * nz + iz;
                    if iz == 0 && iy == 0 {
                        vals[idx] = 0.10;
                    } else if iz == 0 {
                        vals[idx] = 0.40;
                    } else if ix == 0 && iy == 0 {
                        vals[idx] = 0.90;
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        let (t1, t2, t3, dim05, dim10) =
            periodic_percolation_sweep(&vals, &order, nx, ny, nz, Some(0.50), Some(1.00), true);
        assert!((t1 - 0.10).abs() < 1e-12, "Expected 1D threshold 0.10, got {t1}");
        assert!((t2 - 0.40).abs() < 1e-12, "Expected 2D threshold 0.40, got {t2}");
        assert!((t3 - 0.90).abs() < 1e-12, "Expected 3D threshold 0.90, got {t3}");
        assert_eq!(dim05, 2, "Expected 2D percolation at 0.50 eV");
        assert_eq!(dim10, 3, "Expected 3D percolation at 1.00 eV");
    }

    #[test]
    fn test_process_crystal_disorder_and_monotonicity_invariants() {
        // Synthetic cubic framework with fractional-occupancy Cl- anions + partial-occupancy Li+ sites
        let inp = CrystalInput {
            id: "synthetic_licl_disordered".to_string(),
            lattice: [[5.14, 0.0, 0.0], [0.0, 5.14, 0.0], [0.0, 0.0, 5.14]],
            li_r_cov: 1.28,
            resolution: 0.30,
            r_cut: 7.5,
            framework: vec![
                FrameworkSite {
                    frac: [0.0, 0.0, 0.0],
                    occ: 1.0,
                    charge: -1.0,
                    r_min: 2.38,
                    alpha: 1.44,
                    d0: 0.72,
                    r0: 1.908,
                    quantum_n: 3.0,
                    r_cov: 1.02,
                    r_ionic: 1.81,
                    is_anion: true,
                    has_morse: true,
                },
                FrameworkSite {
                    frac: [0.5, 0.5, 0.0],
                    occ: 0.8,
                    charge: -1.0,
                    r_min: 2.38,
                    alpha: 1.44,
                    d0: 0.72,
                    r0: 1.908,
                    quantum_n: 3.0,
                    r_cov: 1.02,
                    r_ionic: 1.81,
                    is_anion: true,
                    has_morse: true,
                },
                FrameworkSite {
                    frac: [0.5, 0.0, 0.5],
                    occ: 1.0,
                    charge: -1.0,
                    r_min: 2.38,
                    alpha: 1.44,
                    d0: 0.72,
                    r0: 1.908,
                    quantum_n: 3.0,
                    r_cov: 1.02,
                    r_ionic: 1.81,
                    is_anion: true,
                    has_morse: true,
                },
                FrameworkSite {
                    frac: [0.0, 0.5, 0.5],
                    occ: 1.0,
                    charge: -1.0,
                    r_min: 2.38,
                    alpha: 1.44,
                    d0: 0.72,
                    r0: 1.908,
                    quantum_n: 3.0,
                    r_cov: 1.02,
                    r_ionic: 1.81,
                    is_anion: true,
                    has_morse: true,
                },
            ],
            li_sites: vec![
                LiSite {
                    frac: [0.5, 0.0, 0.0],
                    occ: 0.75,
                },
                LiSite {
                    frac: [0.0, 0.5, 0.0],
                    occ: 0.50,
                },
            ],
        };
        let out = process_crystal(&inp);
        assert!(out.bvse_ea_1d_ev.is_finite());
        assert!(out.bvse_ea_1d_ev >= 0.0);
        assert!(out.bvse_ea_1d_ev <= out.bvse_ea_2d_ev + 1e-12);
        assert!(out.bvse_ea_2d_ev <= out.bvse_ea_3d_ev + 1e-12);
        assert!(out.bottleneck_r_3d_a <= out.bottleneck_r_2d_a + 1e-12);
        assert!(out.bottleneck_r_2d_a <= out.bottleneck_r_1d_a + 1e-12);
        assert!(out.bottleneck_r_1d_a <= out.cavity_r_max_a + 1e-12);
        assert!(out.bvse_acc_vol_0p3ev <= out.bvse_acc_vol_0p5ev + 1e-12);
        assert!(out.bvse_acc_vol_0p5ev <= out.bvse_acc_vol_1p0ev + 1e-12);
        assert!(out.madelung_li_mean.is_finite());
    }
}
