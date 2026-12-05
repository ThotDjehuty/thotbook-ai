//! Small dense helpers: deterministic Gaussian draws, Gram–Schmidt on a
//! row-major tall matrix, Jacobi eigen-decomposition of a small symmetric one.

/// xorshift64* + Box–Muller; deterministic for a given seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.uniform(), self.uniform());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

pub fn normalize(a: &mut [f32]) {
    let n = norm(a);
    if n > 0.0 {
        a.iter_mut().for_each(|x| *x /= n);
    }
}

/// Orthonormalise the `cols` columns of a row-major `rows × cols` matrix in
/// place (modified Gram–Schmidt, applied twice for stability). Columns that
/// collapse to zero are left at zero.
pub fn orthonormalize_columns(m: &mut [f32], rows: usize, cols: usize) {
    // Work column-major for contiguous access, then write back.
    let mut c: Vec<Vec<f64>> = (0..cols)
        .map(|j| (0..rows).map(|i| m[i * cols + j] as f64).collect())
        .collect();
    for _pass in 0..2 {
        for j in 0..cols {
            for p in 0..j {
                let (left, right) = c.split_at_mut(j);
                let q = &left[p];
                let v = &mut right[0];
                let r: f64 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(q).for_each(|(x, y)| *x -= r * y);
            }
            let n: f64 = c[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 1e-12 {
                c[j].iter_mut().for_each(|x| *x /= n);
            } else {
                c[j].iter_mut().for_each(|x| *x = 0.0);
            }
        }
    }
    for j in 0..cols {
        for i in 0..rows {
            m[i * cols + j] = c[j][i] as f32;
        }
    }
}

/// Eigen-decomposition of a symmetric `n × n` row-major matrix by cyclic
/// Jacobi rotations. Returns eigenvalues in descending order and the matching
/// eigenvectors as columns of a row-major `n × n` matrix.
pub fn sym_eig(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j] * m[i * n + j])
            .sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| m[y * n + y].partial_cmp(&m[x * n + x]).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<f64> = order.iter().map(|&i| m[i * n + i]).collect();
    let mut vecs = vec![0.0; n * n];
    for (newj, &oldj) in order.iter().enumerate() {
        for i in 0..n {
            vecs[i * n + newj] = v[i * n + oldj];
        }
    }
    (vals, vecs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eig_of_diag_plus_offdiag() {
        // [[2,1],[1,2]] → eigenvalues 3, 1
        let (vals, vecs) = sym_eig(&[2.0, 1.0, 1.0, 2.0], 2);
        assert!((vals[0] - 3.0).abs() < 1e-9 && (vals[1] - 1.0).abs() < 1e-9);
        let (a, b) = (vecs[0], vecs[2]);
        assert!((a.abs() - b.abs()).abs() < 1e-9);
    }

    #[test]
    fn gram_schmidt_is_orthonormal() {
        let mut rng = Rng::new(3);
        let (r, c) = (50, 4);
        let mut m: Vec<f32> = (0..r * c).map(|_| rng.gauss()).collect();
        orthonormalize_columns(&mut m, r, c);
        for a in 0..c {
            for b in 0..c {
                let d: f32 = (0..r).map(|i| m[i * c + a] * m[i * c + b]).sum();
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((d - want).abs() < 1e-4, "{a},{b}: {d}");
            }
        }
    }
}
