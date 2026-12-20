//! Trace the high points of a surface response along a single dominant axis.
//! The graph has a node for each local peak. Links favor similar depths with
//! large margins to the next peak. A component can visit a ray only once.
use std::collections::HashSet;

#[derive(Clone, Copy)]
struct Node {
    ray: usize,
    y: i32,
    val: i32,
    score: i32,
}
struct Strip {
    points: Vec<Node>,
    offsets: Vec<usize>,
    width: usize,
}
const Q: i32 = 16;
const LIMIT: usize = 64;
impl Strip {
    fn detect(a: &[u8], n: usize, threshold: i32) -> Self {
        let mut points = Vec::with_capacity(n * n * 12);
        let mut offsets = Vec::with_capacity(n * n + 1);
        let mut sm = vec![0; n];
        for (ray, b) in a.chunks_exact(n).enumerate() {
            offsets.push(points.len());
            for i in 1..n - 1 {
                sm[i] = (b[i - 1] as i32 + 2 * b[i] as i32 + b[i + 1] as i32 + 2) / 4;
            }
            let mut start = 2;
            while start < n - 2 {
                let y = start;
                start += 1;
                let v = sm[y];
                if v < threshold
                    || sm[y - 1] >= v
                    || sm[y + 1] > v
                    || sm[y - 2] >= v
                    || sm[y + 2] > v
                {
                    continue;
                }
                let lo = y.saturating_sub(3);
                let hi = (y + 4).min(n);
                let mut indices = lo..hi;
                if indices.any(|j| sm[j] > v || (j < y && sm[j] == v)) {
                    continue;
                }
                let mut num = 0;
                let mut den = 0;
                for i in lo..hi {
                    let w = (sm[i] - v / 3).max(0);
                    num += w * (i as i32);
                    den += w;
                }
                let center = (num * Q + den / 2) / den;
                let s1 = sm[y.saturating_sub(4)];
                let s2 = sm[(y + 4).min(n - 1)];
                let contrast = (v - s1.max(s2)).max(0);
                if contrast < 5 && v < 180 {
                    continue;
                }
                let score = (2 * v + contrast) / 3;
                points.push(Node {
                    ray,
                    y: center,
                    val: v,
                    score,
                });
                start = y + 4;
            }
        }
        offsets.push(points.len());
        Strip {
            points,
            offsets,
            width: n,
        }
    }
    fn margin(&self, i: usize, depth: i32) -> i32 {
        let r = self.points[i].ray;
        let mut gap = 999;
        if i > self.offsets[r] {
            gap = (self.points[i - 1].y - depth).abs()
        }
        if i + 1 < self.offsets[r + 1] {
            gap = gap.min((self.points[i + 1].y - depth).abs())
        }
        gap
    }
    fn pairs(&self, slope: [i32; 2]) -> [Vec<(u32, u32)>; LIMIT] {
        let mut by_cost: [Vec<(u32, u32)>; LIMIT] = std::array::from_fn(|_| Vec::new());
        let n = self.width;
        for u in 0..n * n {
            for (step, rise) in [(1, slope[1]), (n, slope[0])] {
                let v = u + step;
                if v >= n * n || (step == 1 && v % n == 0) {
                    continue;
                }
                let mut i = self.offsets[u];
                let mut j = self.offsets[v];
                while i < self.offsets[u + 1] && j < self.offsets[v + 1] {
                    let a = self.points[i];
                    let b = self.points[j];
                    let delta = b.y - a.y - rise;
                    let dist = delta.abs();
                    if dist <= 27 && (b.y - a.y).abs() <= 41 {
                        let gap = self.margin(i, b.y - rise).min(self.margin(j, a.y + rise)) - dist;
                        if gap >= 12 {
                            let cost = (3 * dist / 4
                                + (240 - a.score.min(b.score)) / 11
                                + (a.val - b.val).abs() / 14
                                + (48 - gap).max(0) / 3)
                                .clamp(0, 63);
                            by_cost[cost as usize].push((i as u32, j as u32));
                            i += 1;
                            j += 1;
                            continue;
                        }
                    }
                    if delta > 0 {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
            }
        }
        by_cost
    }
}
struct Forest {
    p: Vec<i32>,
    next: Vec<u32>,
    skip: HashSet<(usize, usize)>,
}
impl Forest {
    fn init(n: usize) -> Self {
        Self {
            p: vec![-1; n],
            next: (0..n as u32).collect(),
            skip: HashSet::new(),
        }
    }
    #[inline]
    fn top(&mut self, k: usize) -> usize {
        let mut a = k;
        while self.p[a] >= 0 {
            a = self.p[a] as usize;
        }
        if a != k {
            self.p[k] = a as i32;
        }
        a
    }
    fn merge(&mut self, s: &Strip, i: usize, j: usize) {
        let mut a = self.top(i);
        let mut b = self.top(j);
        if a == b {
            return;
        }
        if self.p[b] < self.p[a] {
            std::mem::swap(&mut a, &mut b);
        }
        let big = self.p[b] <= -20;
        let key = (a.min(b), a.max(b));
        if big && self.skip.contains(&key) {
            return;
        }
        let mut u = b;
        loop {
            let pt = s.points[u];
            let ray = pt.ray;
            if self.p[a] >= -26 {
                let mut v = a;
                loop {
                    let other = s.points[v];
                    let r = other.ray;
                    if r == ray
                        || ((r.abs_diff(ray) == s.width
                            || (r.abs_diff(ray) == 1 && r / s.width == ray / s.width))
                            && (pt.y - other.y).abs() > 42)
                    {
                        if big {
                            self.skip.insert(key);
                        }
                        return;
                    }
                    v = self.next[v] as usize;
                    if v == a {
                        break;
                    }
                }
            } else {
                let n = s.width;
                for r in [
                    ray,
                    ray.wrapping_sub(1),
                    ray + 1,
                    ray.wrapping_sub(n),
                    ray + n,
                ] {
                    if r >= n * n || (r.abs_diff(ray) == 1 && r / n != ray / n) {
                        continue;
                    }
                    for v in s.offsets[r]..s.offsets[r + 1] {
                        if v == u || (r != ray && (pt.y - s.points[v].y).abs() <= 42) {
                            continue;
                        }
                        if self.top(v) == a {
                            if big {
                                self.skip.insert(key);
                            }
                            return;
                        }
                    }
                }
            }
            u = self.next[u] as usize;
            if u == b {
                break;
            }
        }
        self.p[a] += self.p[b];
        self.p[b] = a as i32;
        self.next.swap(a, b);
    }
}
fn label(
    buf: &[u8],
    n: usize,
    th: i32,
    lo: u8,
    minsize: i32,
    cap: usize,
    slope: [i32; 2],
    out: &mut [i32],
) -> i32 {
    let s = Strip::detect(buf, n, th);
    let mut cc = Forest::init(s.points.len());
    let bins = s.pairs(slope);
    for links in bins.into_iter().take(cap + 1) {
        for (i, j) in links {
            cc.merge(&s, i as usize, j as usize);
        }
    }
    let mut groups = 0;
    let mut owners = vec![0; s.points.len()];
    for i in 0..s.points.len() {
        if cc.p[i] <= -minsize {
            groups += 1;
            owners[i] = groups;
        }
    }
    out.fill(0);
    for (j, p) in s.points.iter().enumerate() {
        let id = owners[cc.top(j)];
        if id == 0 {
            continue;
        }
        let row = p.ray * n;
        let mut first = ((p.y - 3 * Q + Q - 1) / Q).max(0) as usize;
        let mut last = (((p.y + 3 * Q) / Q + 1) as usize).min(n);
        if j > s.offsets[p.ray] {
            first = first.max(((s.points[j - 1].y + p.y) / (2 * Q) + 1) as usize)
        }
        if j + 1 < s.offsets[p.ray + 1] {
            last = last.min(((s.points[j + 1].y + p.y) / (2 * Q) + 1) as usize)
        }
        for v in first..last {
            if buf[row + v] >= lo {
                out[row + v] = id;
            }
        }
    }
    groups
}

/// Trace sheets and write one owner per voxel into the caller's output array.
///
/// Returns the number of nonempty components, or a negative status on failure.
///
/// # Safety
///
/// Provide disjoint contiguous arrays of exactly n^3 elements, aligned and valid
/// for the duration of this call. Only the output buffer may be mutated.
/// The Python wrapper checks the shapes and owns both arrays.
#[no_mangle]
pub unsafe extern "C" fn trace_band(
    raw: *const u8,
    output: *mut i32,
    n: usize,
    th: i32,
    lo: u8,
    minsize: i32,
    cap: usize,
    s0: i32,
    s1: i32,
) -> i32 {
    if raw.is_null()
        || output.is_null()
        || !(16..=256).contains(&n)
        || !(1..=255).contains(&th)
        || minsize < 1
        || cap > 63
        || !(-32..=32).contains(&s0)
        || !(-32..=32).contains(&s1)
    {
        return -1;
    }
    let a = unsafe { std::slice::from_raw_parts(raw, n * n * n) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, n * n * n) };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        label(a, n, th, lo, minsize, cap, [s0, s1], out)
    }))
    .unwrap_or(-2)
}
