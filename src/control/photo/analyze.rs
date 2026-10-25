//! analyze_scene: depth, the camera (from the floor) and regions for any
//! picture; set_regions: the calling agent fixes the regions by eye.
//!
//! Segmentation runs on a shrunken grid (long side WORK px): a graph
//! segmentation into small pieces, then merging neighbors by color, depth
//! steps and surface direction, never across kinds (sky / ground / other).
//! Labels are then scaled back to the picture's pixels.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{Mat3, Vec3};
use serde_json::{Value, json};

use super::{PhotoCam, Region, RegionKind, State, load_photo};
use crate::control::surface::{Image, oklab};
use crate::control::view::draw::{Canvas, Rgb, text_size};
use crate::control::{Ctx, get, int, num, string, text, tool};

/// Long side of the working grid, pixels.
const WORK: usize = 320;
/// Default number of regions.
const MAX_REGIONS: usize = 24;

pub fn tools() -> Vec<Value> {
    let kind = json!({ "type": "string", "enum": ["object", "ground", "sky", "backdrop"],
        "description": "object: a thing built as its own part (character, prop, building, rock, tree); ground: the floor/terrain everything stands on; sky: empty background, not built; backdrop: far scenery, built as a thin relief" });
    vec![
        tool(
            "analyze_scene",
            "FIRST STEP to turn any picture (photo, render, AI art; a whole scene or one subject) into a voxel scene. Estimates depth (local model), the camera (fits the visible floor to get pitch/roll so the floor is level, and picks the depth range that makes walls and objects square to it) and splits the picture into numbered regions, each classed object / ground / sky / backdrop, with glowing areas (lava, crystals, lamps) flagged. \
             Returns the picture with numbered region outlines (the horizon line shows the camera's estimate), a depth view with the fitted floor grid (it should follow the real floor), and a report: camera with confidence, then per region its box, area, depth, photo-space position/size (x right, y away from the camera, z up) and colors. \
             NEXT: look at the overlay and fix the regions with set_regions: merge pieces of one thing (merge [[3, 7, 9]]), name every region you want built (rename [{id, name}] e.g. \"knight\", \"left_arch\", \"lava\"), fix kinds, or outline a thing the segmentation missed with a polygon. Then build_scene_from_image. If the floor grid doesn't match the picture, rerun with pitch / fov / range.",
            json!({
                "path": { "type": "string", "description": "PNG or JPEG" },
                "fov": { "type": "number", "description": "Vertical field of view in degrees (default 50; phone photos ~55-65, telephoto/isometric-looking renders 20-35)" },
                "pitch": { "type": "number", "description": "Degrees the camera looks down (negative: up); default: from the floor" },
                "range": { "type": "number", "description": "Ratio of the farthest to the nearest visible depth (1.5-100); default: estimated" },
                "max_regions": { "type": "integer", "description": "Upper bound on regions (default 24)" },
                "detail": { "type": "number", "description": "Segmentation detail, 0.25-4 (default 1): higher splits more (separate cape / armor / sword), lower merges more" },
            }),
            &["path"],
        ),
        tool(
            "set_regions",
            "Fix analyze_scene's regions by eye. Applied in this order: clear (true: drop every region; or a list of ids to unassign, i.e. not build), merge (each list of ids becomes its first id), split (each id becomes one region per connected piece), polygon (pixels inside the outline become that region, taken from others; a polygon whose name matches an existing region adds to it), rename (name and/or kind per id). \
             Ids stay stable; new regions get new ids. Name every region you want built; unnamed objects are built with generic names. Returns the updated overlay and region list; then build_scene_from_image.",
            json!({
                "merge": { "type": "array", "items": { "type": "array", "items": { "type": "integer" } }, "description": "Lists of region ids to join, e.g. [[3, 7, 9], [4, 5]]" },
                "rename": { "type": "array", "items": { "type": "object", "properties": {
                    "id": { "type": "integer" }, "name": { "type": "string" }, "kind": kind.clone() }, "required": ["id"] },
                    "description": "Name and/or reclass regions: [{id, name, kind?}]" },
                "polygon": { "type": "array", "items": { "type": "object", "properties": {
                    "name": { "type": "string" }, "kind": kind,
                    "points": { "type": "array", "items": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 }, "description": "Outline in picture pixels [[x, y], ...] (the original picture's pixels, not the overlay's), at least 3 points" } },
                    "required": ["name", "points"] },
                    "description": "Outline regions by hand: [{name, kind (default object), points}]" },
                "split": { "type": "array", "items": { "type": "integer" }, "description": "Region ids to split into their connected pieces" },
                "clear": { "type": ["boolean", "array"], "items": { "type": "integer" }, "description": "true: remove every region (then define them with polygons); or ids to unassign" },
            }),
            &[],
        ),
    ]
}

pub fn dispatch(ctx: &mut Ctx, name: &str, args: &Value) -> Option<Result<Vec<Value>>> {
    Some(match name {
        "analyze_scene" => analyze_scene(ctx, args),
        "set_regions" => set_regions(ctx, args),
        _ => return None,
    })
}

// ---------------------------------------------------------------- color

fn lab_dist(a: Vec3, b: Vec3) -> f32 {
    let d = a - b;
    (d.x * d.x + 2.0 * (d.y * d.y + d.z * d.z)).sqrt()
}

fn chroma(c: Vec3) -> f32 {
    (c.y * c.y + c.z * c.z).sqrt()
}

/// Looks lit from within: bright, saturated and well above the picture's
/// typical lightness (lava, crystals, lamps, glowing eyes).
fn glows(c: Vec3, median_l: f32) -> bool {
    let ch = chroma(c);
    c.x > 0.6 && ch > 0.085 && c.x - median_l > 0.25 && (ch > 0.12 || c.x > 0.78)
}

fn hex3(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

// ---------------------------------------------------------------- grid

/// The picture shrunk to the working resolution.
struct Grid {
    w: usize,
    h: usize,
    /// Picture pixels per grid pixel, per axis.
    sx: f32,
    sy: f32,
    lab: Vec<Vec3>,
    disp: Vec<f32>,
    alpha: Vec<f32>,
    median_l: f32,
}

impl Grid {
    fn new(img: &Image, disp: &[f32], max_side: usize) -> Grid {
        let s = (img.w.max(img.h) as f32 / max_side as f32).max(1.0);
        let (w, h) = (((img.w as f32 / s).round() as usize).max(1), ((img.h as f32 / s).round() as usize).max(1));
        let mut acc = vec![[0f32; 6]; w * h];
        for y in 0..img.h {
            let gy = y * h / img.h;
            for x in 0..img.w {
                let gx = x * w / img.w;
                let p = img.px[y * img.w + x];
                let a = &mut acc[gy * w + gx];
                for k in 0..3 {
                    a[k] += p[k] as f32;
                }
                a[3] += p[3] as f32 / 255.0;
                a[4] += disp[y * img.w + x];
                a[5] += 1.0;
            }
        }
        let mut lab = Vec::with_capacity(w * h);
        let (mut dsp, mut alpha) = (Vec::with_capacity(w * h), Vec::with_capacity(w * h));
        for a in &acc {
            let n = a[5].max(1.0);
            lab.push(oklab([(a[0] / n) as u8, (a[1] / n) as u8, (a[2] / n) as u8, 255]));
            alpha.push(a[3] / n);
            dsp.push(a[4] / n);
        }
        let mut ls: Vec<f32> = lab.iter().zip(&alpha).filter(|(_, a)| **a > 0.5).map(|(l, _)| l.x).collect();
        ls.sort_by(f32::total_cmp);
        let median_l = ls.get(ls.len() / 2).copied().unwrap_or(0.5);
        Grid { w, h, sx: img.w as f32 / w as f32, sy: img.h as f32 / h as f32, lab, disp: dsp, alpha, median_l }
    }

    /// Picture-pixel position of a grid pixel's center.
    fn uv(&self, i: usize) -> (f32, f32) {
        (((i % self.w) as f32 + 0.5) * self.sx, ((i / self.w) as f32 + 0.5) * self.sy)
    }

    /// Photo-space points seen by `cam`.
    fn points(&self, cam: &PhotoCam) -> Vec<Vec3> {
        (0..self.w * self.h)
            .map(|i| {
                let (u, v) = self.uv(i);
                cam.unproject(u, v, self.disp[i])
            })
            .collect()
    }
}

/// Surface normals from neighboring points (facing the camera), None at
/// depth steps, transparent pixels and the border.
fn normals(g: &Grid, pts: &[Vec3], r: usize) -> Vec<Option<Vec3>> {
    let (w, h) = (g.w, g.h);
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if x < r || y < r || x + r >= w || y + r >= h || g.alpha[i] < 0.5 {
                return None;
            }
            let (l, rr, u, d) = (pts[i - r], pts[i + r], pts[i - r * w], pts[i + r * w]);
            let step = |a: Vec3, b: Vec3| (a.length() / b.length().max(1e-6)).ln().abs();
            let lim = 0.04 * r as f32;
            if step(l, rr) > lim || step(u, d) > lim {
                return None;
            }
            let n = (rr - l).cross(u - d);
            let n = n.try_normalize()?;
            Some(if n.dot(pts[i]) > 0.0 { -n } else { n })
        })
        .collect()
}

// ---------------------------------------------------------------- camera

/// A plane n.p + d = 0 with the camera (origin) on its positive side.
#[derive(Clone, Copy, Debug)]
struct Plane {
    n: Vec3,
    d: f32,
}

impl Plane {
    fn dist(&self, p: Vec3) -> f32 {
        self.n.dot(p) + self.d
    }
}

/// Small deterministic random numbers.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

/// Is a point on the plane: within `tol` of its distance from the camera,
/// and (if known) facing the same way.
fn on_plane(pl: &Plane, p: Vec3, n: Option<Vec3>, tol: f32) -> bool {
    pl.dist(p).abs() < tol * p.length() && n.is_none_or(|n| n.dot(pl.n) > 0.8)
}

/// Least-squares plane through points not passing through the origin.
fn refit(pts: &[Vec3]) -> Option<Plane> {
    let mut m = Mat3::ZERO;
    let mut b = Vec3::ZERO;
    for p in pts {
        m += Mat3::from_cols(*p * p.x, *p * p.y, *p * p.z);
        b += *p;
    }
    if m.determinant().abs() < 1e-9 {
        return None;
    }
    // a.p = 1 for points on the plane.
    let a = m.inverse() * b;
    let len = a.length();
    (len > 1e-9).then(|| Plane { n: -a / len, d: 1.0 / len }).map(|p| if p.d < 0.0 { Plane { n: -p.n, d: -p.d } } else { p })
}

/// RANSAC for an up-facing plane below the camera (camera space: z up,
/// looking +y) among the points `idx`. Returns the plane and its inliers.
fn fit_floor(pts: &[Vec3], nrm: &[Option<Vec3>], idx: &[usize], tol: f32) -> Option<(Plane, usize)> {
    if idx.len() < 30 {
        return None;
    }
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let count = |pl: &Plane| idx.iter().filter(|&&i| on_plane(pl, pts[i], nrm[i], tol)).count();
    let upright = |pl: &Plane| pl.n.z > 0.25 && pl.n.z > pl.n.x.abs() && pl.n.y < 0.2;
    let mut best: Option<(Plane, usize)> = None;
    for _ in 0..300 {
        let (a, b, c) = (pts[idx[rng.below(idx.len())]], pts[idx[rng.below(idx.len())]], pts[idx[rng.below(idx.len())]]);
        let Some(n) = (b - a).cross(c - a).try_normalize() else { continue };
        let d = -n.dot(a);
        let pl = if d < 0.0 { Plane { n: -n, d: -d } } else { Plane { n, d } };
        if !upright(&pl) {
            continue;
        }
        let k = count(&pl);
        if best.is_none_or(|(_, bk)| k > bk) {
            best = Some((pl, k));
        }
    }
    let (mut pl, mut k) = best?;
    for _ in 0..2 {
        let inl: Vec<Vec3> = idx.iter().filter(|&&i| on_plane(&pl, pts[i], nrm[i], tol)).map(|&i| pts[i]).collect();
        let Some(p2) = refit(&inl).filter(upright) else { break };
        let k2 = count(&p2);
        if k2 + k2 / 20 < k {
            break;
        }
        (pl, k) = (p2, k2);
    }
    Some((pl, k))
}

/// Pitch (down positive) and roll, degrees, that make camera-space `n` the
/// photo-space up (+z) under PhotoCam::rotation.
fn level(n: Vec3) -> (f32, f32) {
    let roll = (-n.x).atan2(n.z);
    let nz = (n.x * n.x + n.z * n.z).sqrt();
    let pitch = (-n.y).atan2(nz);
    (pitch.to_degrees(), roll.to_degrees())
}

/// How well surfaces line up with the floor: the share of normals
/// parallel or perpendicular to `up` (soft, about 12 degrees).
fn squareness(nrm: &[Option<Vec3>], up: Vec3, stride: usize) -> f32 {
    let (mut s, mut n) = (0.0, 0usize);
    for v in nrm.iter().step_by(stride).flatten() {
        let a = v.dot(up).abs().clamp(0.0, 1.0).acos();
        let par = (-(a / 0.21).powi(2)).exp();
        let perp = (-((std::f32::consts::FRAC_PI_2 - a) / 0.21).powi(2)).exp();
        s += par.max(perp);
        n += 1;
    }
    if n == 0 { 0.0 } else { s / n as f32 }
}

/// The estimated camera.
struct CamFit {
    cam: PhotoCam,
    /// The floor in photo space (under `cam`), if one was found.
    floor: Option<Plane>,
    /// 0..1.
    confidence: f32,
    how: String,
}

const FLOOR_TOL: f32 = 0.02;

/// Disparity below which depth is too far to tell shape (sky, haze).
const FAR: f32 = 0.05;

fn estimate_camera(g: &Grid, w: usize, h: usize, fov: Option<f32>, pitch: Option<f32>, range: Option<f32>) -> CamFit {
    let fovs: Vec<f32> = fov.map_or(vec![50.0], |f| vec![f.clamp(5.0, 140.0)]);
    let ranges: Vec<f32> = range.map_or(vec![2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 24.0], |r| vec![r.clamp(1.05, 1000.0)]);
    // Floor candidates: the lower 60% of the picture, opaque.
    // The farthest depths are flat for any sky or haze, so they aren't floor evidence.
    let lower: Vec<usize> = (0..g.w * g.h).filter(|&i| i / g.w >= g.h * 2 / 5 && g.alpha[i] > 0.5 && g.disp[i] > FAR).step_by(2).collect();
    let stride = ((g.w * g.h) / 6000).max(1);
    let mut best: Option<(f32, PhotoCam, Plane, f32)> = None;
    let mut tried = Vec::new();
    for &f in &fovs {
        for &r in &ranges {
            let flat = PhotoCam { w, h, fov_y: f, pitch: 0.0, roll: 0.0, range: r };
            let pts = g.points(&flat);
            let nrm = normals(g, &pts, 2);
            let Some((pl, k)) = fit_floor(&pts, &nrm, &lower, FLOOR_TOL) else { continue };
            let share = k as f32 / lower.len().max(1) as f32;
            // Squareness of the nearer surfaces (far depth is too vague).
            let near: Vec<Option<Vec3>> = (0..g.w * g.h).map(|i| if g.disp[i] > 0.2 { nrm[i] } else { None }).collect();
            let sq = squareness(&near, pl.n, stride);
            let (p, _) = level(pl.n);
            // Prefer moderate ranges and pitches when the evidence is flat.
            let score = sq + 0.25 * share - 0.06 * (r / 4.0).ln().powi(2) - 0.05 * ((p - 20.0) / 30.0).powi(2);
            tried.push(format!("range {r}: pitch {p:.0}, floor {:.0}%, square {:.2}", share * 100.0, sq));
            if share > 0.08 && best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, flat, pl, share));
            }
        }
    }
    log::debug!("camera candidates: {}", tried.join("; "));
    let Some((_, flat, pl, share)) = best else {
        let mut cam = PhotoCam::new(w, h);
        cam.fov_y = fovs[0];
        cam.range = range.unwrap_or(6.0);
        if let Some(p) = pitch {
            cam.pitch = p;
        }
        return CamFit { cam, floor: None, confidence: 0.1, how: "no floor found: default camera (pitch 15, range 6); treat positions as rough and pass pitch/range if you know better".to_string() };
    };
    let (p, roll) = level(pl.n);
    // Weak floor evidence tilts the horizon more often than photos do.
    let cam = PhotoCam { pitch: pitch.unwrap_or(p), roll: if roll.abs() > 20.0 || (share < 0.15 && roll.abs() > 4.0) { 0.0 } else { roll }, ..flat };
    let rot = cam.rotation();
    let floor = Plane { n: rot * pl.n, d: pl.d };
    let conf = (share * 2.0).clamp(0.0, 1.0) * if range.is_some() { 1.0 } else { 0.8 };
    let how = format!(
        "floor plane fit to {:.0}% of the lower picture{}; range {}{}",
        share * 100.0,
        if pitch.is_some() { format!(" (pitch given; the floor says {p:.0})") } else { String::new() },
        cam.range,
        if range.is_some() { " (given)" } else { " (chosen so surfaces sit square to the floor)" }
    );
    CamFit { cam, floor: Some(floor), confidence: conf, how }
}

// ---------------------------------------------------------------- segmentation

struct Dsu {
    parent: Vec<u32>,
    size: Vec<u32>,
    inner: Vec<f32>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Dsu { parent: (0..n as u32).collect(), size: vec![1; n], inner: vec![0.0; n] }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = p;
            x = p;
        }
        x
    }

    fn join(&mut self, a: u32, b: u32, w: f32) -> u32 {
        let (a, b) = if self.size[a as usize] < self.size[b as usize] { (b, a) } else { (a, b) };
        self.parent[b as usize] = a;
        self.size[a as usize] += self.size[b as usize];
        self.inner[a as usize] = self.inner[a as usize].max(self.inner[b as usize]).max(w);
        a
    }
}

/// Felzenszwalb-Huttenlocher graph segmentation over 8-connected pixels;
/// returns a label per pixel, 0..n.
fn graph_segment(w: usize, h: usize, weight: &dyn Fn(usize, usize) -> f32, k: f32, min: usize) -> (Vec<u32>, usize) {
    let mut edges: Vec<(f32, u32, u32)> = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut add = |j: usize| edges.push((weight(i, j), i as u32, j as u32));
            if x + 1 < w {
                add(i + 1);
            }
            if y + 1 < h {
                add(i + w);
                if x + 1 < w {
                    add(i + w + 1);
                }
                if x > 0 {
                    add(i + w - 1);
                }
            }
        }
    }
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut u = Dsu::new(w * h);
    for &(wt, a, b) in &edges {
        let (ra, rb) = (u.find(a), u.find(b));
        if ra == rb {
            continue;
        }
        let ta = u.inner[ra as usize] + k / u.size[ra as usize] as f32;
        let tb = u.inner[rb as usize] + k / u.size[rb as usize] as f32;
        if wt <= ta.min(tb) {
            u.join(ra, rb, wt);
        }
    }
    for &(_, a, b) in &edges {
        let (ra, rb) = (u.find(a), u.find(b));
        if ra != rb && (u.size[ra as usize] < min as u32 || u.size[rb as usize] < min as u32) {
            u.join(ra, rb, 0.0);
        }
    }
    let mut map = HashMap::new();
    let labels = (0..(w * h) as u32)
        .map(|i| {
            let r = u.find(i);
            let n = map.len() as u32;
            *map.entry(r).or_insert(n)
        })
        .collect();
    (labels, map.len())
}

/// Pre-merge class: merging never crosses classes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Sky,
    Ground,
    Other,
}

/// A segment's running statistics (grid pixels).
#[derive(Clone)]
struct Seg {
    n: f32,
    lab: Vec3,
    l2: f32,
    disp: f32,
    nrm: Vec3,
    ground: f32,
    glow: f32,
    sky: f32,
    /// Sums of the distance to the floor (relative to the distance from
    /// the camera) and of its square.
    fd: f32,
    fd2: f32,
    bbox: [usize; 4],
    /// Islands grouped into it (caption letters, studs).
    islands: usize,
    class: Class,
    alive: bool,
}

impl Seg {
    fn mean(&self) -> Vec3 {
        self.lab / self.n
    }

    fn absorb(&mut self, o: &Seg) {
        self.n += o.n;
        self.lab += o.lab;
        self.l2 += o.l2;
        self.disp += o.disp;
        self.nrm += o.nrm;
        self.ground += o.ground;
        self.glow += o.glow;
        self.sky += o.sky;
        self.fd += o.fd;
        self.fd2 += o.fd2;
        self.bbox = [self.bbox[0].min(o.bbox[0]), self.bbox[1].min(o.bbox[1]), self.bbox[2].max(o.bbox[2]), self.bbox[3].max(o.bbox[3])];
    }

    fn glowing(&self) -> bool {
        self.glow > 0.5 * self.n
    }

    /// Lies flat on the floor (lava, a rug, a puddle).
    fn on_floor(&self) -> bool {
        let m = self.fd / self.n;
        m.abs() < 0.06 && (self.fd2 / self.n - m * m).max(0.0).sqrt() < 0.03
    }
}

/// The boundary between two segments.
#[derive(Clone, Copy, Default)]
struct Edge {
    n: f32,
    /// Sum of |log depth ratio| and of color steps across it.
    jump: f32,
    step: f32,
}

/// Per-pixel inputs to segmentation.
struct Cues<'a> {
    g: &'a Grid,
    /// log depth.
    ld: Vec<f32>,
    nrm: Vec<Option<Vec3>>,
    ground: Vec<bool>,
    glow: Vec<bool>,
    sky: Vec<bool>,
    /// Distance to the floor relative to the distance from the camera.
    fd: Vec<f32>,
}

struct Merger {
    segs: Vec<Seg>,
    edges: HashMap<(u32, u32), Edge>,
    adj: Vec<HashSet<u32>>,
    labels: Vec<u32>,
    total: f32,
}

fn key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

impl Merger {
    fn new(c: &Cues, labels: Vec<u32>, n: usize) -> Merger {
        let g = c.g;
        let blank = Seg { n: 0.0, lab: Vec3::ZERO, l2: 0.0, disp: 0.0, nrm: Vec3::ZERO, ground: 0.0, glow: 0.0, sky: 0.0, fd: 0.0, fd2: 0.0, bbox: [usize::MAX, usize::MAX, 0, 0], islands: 0, class: Class::Other, alive: true };
        let mut segs = vec![blank; n];
        for i in 0..g.w * g.h {
            let s = &mut segs[labels[i] as usize];
            let (x, y) = (i % g.w, i / g.w);
            s.n += 1.0;
            s.lab += g.lab[i];
            s.l2 += g.lab[i].x * g.lab[i].x;
            s.disp += g.disp[i];
            s.nrm += c.nrm[i].unwrap_or(Vec3::ZERO);
            s.ground += c.ground[i] as u8 as f32;
            s.glow += c.glow[i] as u8 as f32;
            s.sky += c.sky[i] as u8 as f32;
            s.fd += c.fd[i];
            s.fd2 += c.fd[i] * c.fd[i];
            s.bbox = [s.bbox[0].min(x), s.bbox[1].min(y), s.bbox[2].max(x), s.bbox[3].max(y)];
        }
        for s in &mut segs {
            s.class = if s.sky > 0.5 * s.n {
                Class::Sky
            } else if s.ground > 0.5 * s.n {
                Class::Ground
            } else {
                Class::Other
            };
        }
        let mut edges: HashMap<(u32, u32), Edge> = HashMap::new();
        let mut adj = vec![HashSet::new(); n];
        for i in 0..g.w * g.h {
            let (x, y) = (i % g.w, i / g.w);
            for j in [(x + 1 < g.w).then(|| i + 1), (y + 1 < g.h).then(|| i + g.w)].into_iter().flatten() {
                let (a, b) = (labels[i], labels[j]);
                if a == b {
                    continue;
                }
                let e = edges.entry(key(a, b)).or_default();
                e.n += 1.0;
                e.jump += (c.ld[i] - c.ld[j]).abs();
                e.step += lab_dist(g.lab[i], g.lab[j]);
                adj[a as usize].insert(b);
                adj[b as usize].insert(a);
            }
        }
        Merger { segs, edges, adj, labels, total: (g.w * g.h) as f32 }
    }

    /// The cost of joining two neighbors: color, the color and depth step
    /// along their boundary, surface direction and glow.
    fn cost(&self, a: u32, b: u32, e: &Edge) -> f32 {
        let (sa, sb) = (&self.segs[a as usize], &self.segs[b as usize]);
        let color = lab_dist(sa.mean(), sb.mean());
        if sa.class == Class::Sky && sb.class == Class::Sky {
            return 0.3 * color;
        }
        let step = e.step / e.n;
        let jump = e.jump / e.n;
        let turn = match (sa.nrm.try_normalize(), sb.nrm.try_normalize()) {
            (Some(x), Some(y)) => (1.0 - x.dot(y)).max(0.0),
            _ => 0.0,
        };
        let glow = if sa.glowing() != sb.glowing() { 0.25 } else { 0.0 };
        // Small pieces and long shared boundaries join first.
        let small = (sa.n.min(sb.n) / (self.total * 0.01)).powf(0.3).clamp(0.35, 1.0);
        let shared = (e.n / sa.n.min(sb.n).sqrt().max(1.0)).clamp(0.5, 2.0);
        (0.2 * color + 0.15 * step + 2.5 * jump + 0.12 * turn + glow) * small / shared.sqrt()
    }

    fn join(&mut self, a: u32, b: u32) {
        let sb = self.segs[b as usize].clone();
        self.segs[a as usize].absorb(&sb);
        self.segs[b as usize].alive = false;
        self.edges.remove(&key(a, b));
        let nb: Vec<u32> = self.adj[b as usize].drain().collect();
        for c in nb {
            self.adj[c as usize].remove(&b);
            if c == a {
                continue;
            }
            let e = self.edges.remove(&key(b, c)).unwrap_or_default();
            let t = self.edges.entry(key(a, c)).or_default();
            t.n += e.n;
            t.jump += e.jump;
            t.step += e.step;
            self.adj[a as usize].insert(c);
            self.adj[c as usize].insert(a);
        }
        self.adj[a as usize].remove(&b);
        for l in &mut self.labels {
            if *l == b {
                *l = a;
            }
        }
    }

    fn cheapest(&self, allow: &dyn Fn(&Seg, &Seg) -> bool) -> Option<(f32, u32, u32)> {
        let mut best: Option<(f32, u32, u32)> = None;
        for (&(a, b), e) in &self.edges {
            if !allow(&self.segs[a as usize], &self.segs[b as usize]) {
                continue;
            }
            let c = self.cost(a, b, e);
            if best.is_none_or(|x| c < x.0) {
                best = Some((c, a, b));
            }
        }
        best
    }

    /// Join two segments, keeping the larger one's index.
    fn join_pair(&mut self, a: u32, b: u32) {
        if self.segs[a as usize].n >= self.segs[b as usize].n { self.join(a, b) } else { self.join(b, a) }
    }

    /// Mostly surrounded by one segment of another class (a letter on a
    /// backdrop, a stud on a wall).
    fn island(&self, a: u32) -> bool {
        let total: f32 = self.adj[a as usize].iter().map(|&b| self.edges[&key(a, b)].n).sum();
        let top = self.adj[a as usize].iter().max_by(|&&x, &&y| self.edges[&key(a, x)].n.total_cmp(&self.edges[&key(a, y)].n));
        top.is_some_and(|&b| self.segs[b as usize].class != self.segs[a as usize].class && self.edges[&key(a, b)].n >= 0.6 * total)
    }

    fn alive(&self) -> impl Iterator<Item = (usize, &Seg)> {
        self.segs.iter().enumerate().filter(|(_, s)| s.alive)
    }
}

/// Segment the grid into at most about `max` regions (plus caption-like
/// groups). Returns grid labels (0..n) and the segments, indexed by label.
fn segment(c: &Cues, max: usize, detail: f32) -> (Vec<u32>, Vec<Seg>) {
    let g = c.g;
    let weight = |i: usize, j: usize| {
        let mut wt = lab_dist(g.lab[i], g.lab[j]) + 1.5 * (c.ld[i] - c.ld[j]).abs() + (g.alpha[i] - g.alpha[j]).abs();
        if c.sky[i] != c.sky[j] || c.ground[i] != c.ground[j] {
            wt += 0.05;
        }
        wt
    };
    let (labels, n) = graph_segment(g.w, g.h, &weight, 0.4, 6);
    let mut m = Merger::new(c, labels, n);
    let min_area = m.total * 0.0025;
    let stop = 0.14 / detail.clamp(0.25, 4.0);
    let same = |a: &Seg, b: &Seg| a.class == b.class;
    // 1. Merge the cheapest same-class neighbors while too many or cheap.
    loop {
        let big = m.alive().filter(|(_, s)| s.n >= min_area).count();
        let Some((cost, a, b)) = m.cheapest(&same) else { break };
        if big <= max && cost > stop {
            break;
        }
        m.join_pair(a, b);
    }
    // 2. Group small islands lined up in rows (caption text, studs, rubble).
    loop {
        let small: Vec<usize> = m.alive().filter(|&(i, s)| s.n < min_area && s.class != Class::Sky && m.island(i as u32)).map(|(i, _)| i).collect();
        let mut found = None;
        'outer: for (k, &a) in small.iter().enumerate() {
            for &b in &small[k + 1..] {
                let (sa, sb) = (&m.segs[a], &m.segs[b]);
                let (ha, hb) = ((sa.bbox[3] - sa.bbox[1] + 1) as f32, (sb.bbox[3] - sb.bbox[1] + 1) as f32);
                let overlap = sa.bbox[3].min(sb.bbox[3]) as f32 - sa.bbox[1].max(sb.bbox[1]) as f32 + 1.0;
                let gap = sa.bbox[0].max(sb.bbox[0]) as f32 - sa.bbox[2].min(sb.bbox[2]) as f32;
                if overlap >= 0.5 * ha.min(hb) && gap <= 1.2 * ha.max(hb) && lab_dist(sa.mean(), sb.mean()) < 0.15 {
                    found = Some((a as u32, b as u32));
                    break 'outer;
                }
            }
        }
        let Some((a, b)) = found else { break };
        let isl = m.segs[a as usize].islands.max(1) + m.segs[b as usize].islands.max(1);
        m.join_pair(a, b);
        for k in [a, b] {
            if m.segs[k as usize].alive {
                m.segs[k as usize].islands = isl;
                m.segs[k as usize].class = Class::Other;
            }
        }
    }
    // 3. Fold what is still small into its cheapest neighbor, any class.
    loop {
        let smallest = m.alive().filter(|(_, s)| s.n < min_area && !(s.islands >= 3 && s.n >= min_area * 0.3)).min_by(|a, b| a.1.n.total_cmp(&b.1.n)).map(|(i, _)| i as u32);
        let Some(a) = smallest else { break };
        let best = m.adj[a as usize].iter().map(|&b| (m.cost(a, b, &m.edges[&key(a, b)]), b)).min_by(|x, y| x.0.total_cmp(&y.0));
        let Some((_, b)) = best else { break };
        let (big, small) = if m.segs[b as usize].n >= m.segs[a as usize].n { (b, a) } else { (a, b) };
        m.join(big, small);
    }
    // Renumber 0..n.
    let mut map = HashMap::new();
    let mut segs = Vec::new();
    for (i, s) in m.alive() {
        map.insert(i as u32, segs.len() as u32);
        segs.push(s.clone());
    }
    let labels = m.labels.iter().map(|l| map[l]).collect();
    (labels, segs)
}

/// Grid pixels flood-filled from the border through a plain, smooth
/// background (studio backdrops, sheets), and its typical color; nothing
/// when the border is busy.
fn plain_backdrop(g: &Grid) -> (Vec<bool>, Option<Vec3>) {
    let (w, h) = (g.w, g.h);
    let mut border: Vec<usize> = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1])).collect();
    border.retain(|&i| g.alpha[i] > 0.5);
    let mut out = vec![false; w * h];
    if border.len() < 8 {
        return (out, None);
    }
    let mut ls: Vec<Vec3> = border.iter().map(|&i| g.lab[i]).collect();
    ls.sort_by(|a, b| a.x.total_cmp(&b.x));
    let med = ls[ls.len() / 2];
    let near = border.iter().filter(|&&i| lab_dist(g.lab[i], med) < 0.06).count();
    if (near as f32) < 0.7 * border.len() as f32 {
        return (out, None);
    }
    let mut stack: Vec<usize> = border.into_iter().filter(|&i| lab_dist(g.lab[i], med) < 0.06).collect();
    for &i in &stack {
        out[i] = true;
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
            let (c, m) = (g.lab[j], med);
            let like = lab_dist(c, m) < 0.08 || ((c.x - m.x).abs() < 0.3 && lab_dist(Vec3::new(0.0, c.y, c.z), Vec3::new(0.0, m.y, m.z)) < 0.03);
            if !out[j] && g.alpha[j] > 0.5 && like && lab_dist(c, g.lab[i]) < 0.02 && (g.disp[j] - g.disp[i]).abs() < 0.02 {
                out[j] = true;
                stack.push(j);
            }
        }
    }
    (out, Some(med))
}

// ---------------------------------------------------------------- analyze

fn analyze_scene(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let path = string(a, "path").context("missing `path`")?.to_string();
    let max = int(a, "max_regions").unwrap_or(MAX_REGIONS as i64).clamp(2, 64) as usize;
    let detail = num(a, "detail").unwrap_or(1.0);
    let st = &mut ctx.ed.tools.photo;
    let t0 = std::time::Instant::now();
    let photo = load_photo(st, Path::new(&path))?;
    let t_depth = t0.elapsed();
    let (img, depth) = (&photo.img, &photo.depth);
    let g = Grid::new(img, &depth.disp, WORK);
    let n = g.w * g.h;
    let (backdrop, bg) = plain_backdrop(&g);
    let plain = backdrop.iter().filter(|&&b| b).count() > n / 5;
    let bg = bg.filter(|_| plain);
    let transparent = g.alpha.iter().filter(|&&a| a < 0.5).count() > n / 20;
    let (fov, pitch, range) = (num(a, "fov"), num(a, "pitch"), num(a, "range"));
    let mut fit = estimate_camera(&g, img.w, img.h, fov, pitch, range);
    // Segmentation cues come from the fitted camera, floor or not.
    let pts = g.points(&fit.cam);
    let nrm = normals(&g, &pts, 2);
    let ground: Vec<bool> = match &fit.floor {
        Some(pl) => (0..n).map(|i| g.alpha[i] > 0.5 && pl.dist(pts[i]).abs() < 0.035 * pts[i].length() && nrm[i].is_none_or(|v| v.dot(pl.n) > 0.6)).collect(),
        None => vec![false; n],
    };
    let studio = plain || g.alpha.iter().filter(|&&a| a < 0.5).count() > n * 3 / 10;
    let floor = fit.floor.filter(|_| !studio);
    let cam = if studio {
        // The "floor" of a backdrop or cutout says little: assume a near
        // level studio camera.
        fit.confidence = 0.2;
        fit.how = "plain or transparent background, so no floor to fit: assumed a near-level studio camera (pass pitch / range if the subject is seen from above)".to_string();
        PhotoCam { w: img.w, h: img.h, fov_y: fov.unwrap_or(50.0).clamp(5.0, 140.0), pitch: pitch.unwrap_or(5.0), roll: 0.0, range: range.unwrap_or(4.0).clamp(1.05, 1000.0) }
    } else {
        fit.cam
    };
    let sky: Vec<bool> = (0..n).map(|i| g.alpha[i] < 0.5 || backdrop[i]).collect();
    // A plain backdrop isn't a floor to build on.
    let ground: Vec<bool> = (0..n).map(|i| ground[i] && !sky[i] && !plain && g.disp[i] > FAR).collect();
    let fd = match &fit.floor {
        Some(pl) => pts.iter().map(|p| pl.dist(*p) / p.length().max(1e-6)).collect(),
        _ => vec![1.0; n],
    };
    let cues = Cues { g: &g, ld: pts.iter().map(|p| p.length().max(1e-6).ln()).collect(), nrm, ground, glow: g.lab.iter().map(|&c| glows(c, g.median_l)).collect(), sky, fd };
    let (glabels, segs) = segment(&cues, max, detail);
    // Final kinds.
    let kinds: Vec<RegionKind> = segs
        .iter()
        .map(|s| {
            let (y0, y1) = (s.bbox[1] as f32 / g.h as f32, s.bbox[3] as f32 / g.h as f32);
            let mean_disp = s.disp / s.n;
            let l_std = (s.l2 / s.n - (s.lab.x / s.n).powi(2)).max(0.0).sqrt();
            let full = [(s.bbox[0] as f32 * g.sx) as usize, (s.bbox[1] as f32 * g.sy) as usize, (((s.bbox[2] + 1) as f32 * g.sx) as usize).min(img.w) - 1, (((s.bbox[3] + 1) as f32 * g.sy) as usize).min(img.h) - 1];
            // On a plain backdrop: leftover background (between legs) and
            // shadows on its floor.
            let text = s.on_floor() && textish(img, full, (s.n * g.sx * g.sy) as usize);
            let backdrop_like = bg.is_some_and(|c| lab_dist(s.mean(), c) < 0.08 || (s.on_floor() && !text));
            match s.class {
                Class::Sky => RegionKind::Sky,
                Class::Other if backdrop_like => RegionKind::Sky,
                Class::Other if plain => RegionKind::Object,
                // Smooth and as far as it gets: open sky, even between towers.
                Class::Ground | Class::Other if mean_disp < FAR && l_std < 0.06 && y0 < 0.6 => RegionKind::Sky,
                // Depth models put the sky at zero disparity; a region there
                // reaching the top edge is sky even with a gradient.
                Class::Ground | Class::Other if mean_disp < 0.02 && y0 < 0.02 => RegionKind::Sky,
                Class::Ground if mean_disp < FAR => RegionKind::Backdrop,
                Class::Ground => RegionKind::Ground,
                Class::Other if s.islands < 3 && (s.ground > 0.35 * s.n || s.on_floor()) => RegionKind::Ground,
                Class::Other if mean_disp < 0.08 && y0 < 0.05 && (y0 + y1) < 1.0 && l_std < 0.06 && s.n > 0.02 * n as f32 => RegionKind::Sky,
                Class::Other if mean_disp < 0.12 => RegionKind::Backdrop,
                _ => RegionKind::Object,
            }
        })
        .collect();
    // Number objects first, then backdrop, ground, sky; larger first.
    let rank = |k: RegionKind| match k {
        RegionKind::Object => 0,
        RegionKind::Backdrop => 1,
        RegionKind::Ground => 2,
        RegionKind::Sky => 3,
    };
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by(|&x, &y| rank(kinds[x]).cmp(&rank(kinds[y])).then(segs[y].n.total_cmp(&segs[x].n)));
    // Every sky piece is one region (it isn't built).
    let mut id_of = vec![0u16; segs.len()];
    let mut next = 0u16;
    let mut sky_id = None;
    for &s in &order {
        id_of[s] = match (kinds[s], sky_id) {
            (RegionKind::Sky, Some(id)) => id,
            _ => {
                next += 1;
                if kinds[s] == RegionKind::Sky {
                    sky_id = Some(next);
                }
                next
            }
        };
    }
    order.dedup_by_key(|s| id_of[*s]);
    // Back to picture pixels.
    let mut labels = vec![0u16; img.w * img.h];
    for y in 0..img.h {
        let gy = y * g.h / img.h;
        for x in 0..img.w {
            labels[y * img.w + x] = id_of[glabels[gy * g.w + x * g.w / img.w] as usize];
        }
    }
    let regions: Vec<Region> = order.iter().map(|&s| Region { id: id_of[s], name: None, kind: kinds[s], bbox: [0; 4], pixels: 0 }).collect();
    st.cam = Some(cam);
    st.labels = labels;
    st.regions = regions;
    st.floor_z = None;
    recount(st);
    let stats = region_stats(st);
    st.glow = stats.iter().filter(|s| s.glow > 0.4).map(|s| s.id).collect();
    let photo = st.photo.as_ref().expect("loaded");
    let text_like: Vec<u16> = st.regions.iter().filter(|r| textish(&photo.img, r.bbox, r.pixels)).map(|r| r.id).collect();
    st.floor_z = floor.and_then(|pl| (pl.n.z > 0.95).then(|| -pl.d / pl.n.z));
    st.place = None;
    st.parts.clear();
    let elapsed = t0.elapsed();

    let photo = st.photo.as_ref().expect("loaded");
    let file = Path::new(&path).file_name().map_or(path.clone(), |f| f.to_string_lossy().into_owned());
    let mut out = vec![format!(
        "{file}: {}x{} px; depth {:.1}s, analysis {:.1}s.",
        photo.img.w,
        photo.img.h,
        t_depth.as_secs_f32(),
        (elapsed - t_depth).as_secs_f32()
    )];
    let conf = if fit.confidence > 0.6 {
        "high"
    } else if fit.confidence > 0.3 {
        "medium"
    } else {
        "low"
    };
    out.push(format!(
        "Camera ({conf} confidence): fov {:.0}, pitch {:.1} (down), roll {:.1}, range {:.1}; {}.",
        cam.fov_y, cam.pitch, cam.roll, cam.range, fit.how
    ));
    let floor_at = st.floor_z.map_or(String::new(), |z| format!("; the floor is at z = {z:.2}"));
    out.push(format!("Photo space: camera at the origin, x right, y away, z up{floor_at}; the nearest surface ~1 unit away, the farthest ~{:.0}.", cam.range));
    if plain {
        out.push("Plain background (studio backdrop / sheet): it is sky, not built; subjects are the objects. For a turnaround sheet of one subject, analyze_image + set_reference may fit better.".to_string());
    }
    if transparent {
        out.push("Transparent pixels are sky.".to_string());
    }
    out.push(String::new());
    out.push(format!("{} regions (box = [x0, y0, x1, y1] picture px; pos/size in photo units, size = 10-90% extent w x d x h):", st.regions.len()));
    for s in &stats {
        let r = st.region(s.id).expect("region");
        let mut flags = s.flags.clone();
        if text_like.contains(&s.id) && r.kind != RegionKind::Sky {
            flags.push("text-like (caption? clear it)".to_string());
        }
        out.push(region_line(r, s, &flags));
    }
    out.push(String::new());
    out.push(
        "Next: compare the overlay with the picture. set_regions: merge the pieces of each thing (merge [[a, b, ...]]), give every region to build a name (rename [{id, name, kind?}]), fix wrong kinds, \
         outline missed things with polygon [{name, kind, points}], clear captions/junk. Then build_scene_from_image. If the floor grid in the depth view doesn't follow the floor, rerun with pitch/fov/range."
            .to_string(),
    );
    let over = overlay(st, Some(&cam));
    let dv = depth_view(photo, &cam, st.floor_z);
    Ok(vec![crate::control::image(over.w, over.h, &over.px)?, crate::control::image(dv.w, dv.h, &dv.px)?, text(out.join("\n"))])
}

/// Looks like a line of caption text: a short, wide box whose middle rows
/// cross many separate strokes of a color that stands out from the box's
/// edge.
fn textish(img: &Image, [x0, y0, x1, y1]: [usize; 4], pixels: usize) -> bool {
    let (bw, bh) = (x1 + 1 - x0.min(x1), y1 + 1 - y0.min(y1));
    if bw < 2 * bh || bh * 12 > img.h || pixels * 50 > img.w * img.h || bh < 5 {
        return false;
    }
    let l = |x: usize, y: usize| oklab(img.px[y * img.w + x]).x;
    let mut edge: Vec<f32> = (x0..=x1).flat_map(|x| [l(x, y0), l(x, y1)]).collect();
    edge.sort_by(f32::total_cmp);
    let bg = edge[edge.len() / 2];
    let mut runs: Vec<usize> = [0.35, 0.5, 0.65]
        .iter()
        .map(|f| {
            let y = y0 + (bh as f32 * f) as usize;
            let mut n = 0;
            let mut ink = false;
            for x in x0..=x1 {
                let now = (l(x, y) - bg).abs() > 0.25;
                n += (now && !ink) as usize;
                ink = now;
            }
            n
        })
        .collect();
    runs.sort();
    runs[1] >= 4 && runs[1] as f32 >= 1.2 * bw as f32 / bh as f32
}

// ---------------------------------------------------------------- stats

/// What the report says about a region (picture pixels).
struct Stats {
    id: u16,
    area: f32,
    disp: f32,
    center: Vec3,
    size: Vec3,
    colors: Vec<([u8; 3], f32)>,
    /// Share of glowing pixels.
    glow: f32,
    flags: Vec<String>,
}

/// Refresh every region's box and pixel count from the labels, dropping
/// empty regions.
fn recount(st: &mut State) {
    let Some(p) = &st.photo else { return };
    let w = p.img.w;
    let mut acc: HashMap<u16, ([usize; 4], usize)> = HashMap::new();
    for (i, &l) in st.labels.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let e = acc.entry(l).or_insert(([x, y, x, y], 0));
        e.0 = [e.0[0].min(x), e.0[1].min(y), e.0[2].max(x), e.0[3].max(y)];
        e.1 += 1;
    }
    st.regions.retain_mut(|r| match acc.get(&r.id) {
        Some(&(bbox, n)) => {
            r.bbox = bbox;
            r.pixels = n;
            true
        }
        None => false,
    });
    st.glow.retain(|g| acc.contains_key(g));
}

fn region_stats(st: &State) -> Vec<Stats> {
    let Some(p) = &st.photo else { return Vec::new() };
    let cam = st.cam.unwrap_or_else(|| PhotoCam::new(p.img.w, p.img.h));
    let total = (p.img.w * p.img.h) as f32;
    let mut l_all: Vec<f32> = p.img.px.iter().step_by(7).filter(|c| c[3] > 127).map(|&c| oklab(c).x).collect();
    l_all.sort_by(f32::total_cmp);
    let median_l = l_all.get(l_all.len() / 2).copied().unwrap_or(0.5);
    st.regions
        .iter()
        .map(|r| {
            let [x0, y0, x1, y1] = r.bbox;
            // About 4000 samples per region.
            let step = ((r.pixels as f32 / 4000.0).sqrt() as usize).max(1);
            let (mut xs, mut ys, mut zs) = (Vec::new(), Vec::new(), Vec::new());
            let (mut disp, mut glow, mut n, mut l1, mut l2) = (0.0, 0usize, 0usize, 0.0, 0.0);
            let mut cols = Vec::new();
            for y in (y0..=y1).step_by(step) {
                for x in (x0..=x1).step_by(step) {
                    let i = y * p.img.w + x;
                    if st.labels[i] != r.id {
                        continue;
                    }
                    let c = p.img.px[i];
                    let lab = oklab(c);
                    let d = p.depth.disp[i];
                    let q = cam.unproject(x as f32 + 0.5, y as f32 + 0.5, d);
                    xs.push(q.x);
                    ys.push(q.y);
                    zs.push(q.z);
                    disp += d;
                    n += 1;
                    l1 += lab.x;
                    l2 += lab.x * lab.x;
                    glow += glows(lab, median_l) as usize;
                    cols.push(([c[0], c[1], c[2]], lab));
                }
            }
            let nf = n.max(1) as f32;
            let pct = |v: &mut Vec<f32>, f: f32| {
                v.sort_by(f32::total_cmp);
                v.get(((v.len() as f32 - 1.0) * f).round() as usize).copied().unwrap_or(0.0)
            };
            let (cx, cy, cz) = (pct(&mut xs, 0.5), pct(&mut ys, 0.5), pct(&mut zs, 0.5));
            let size = Vec3::new(pct(&mut xs, 0.9) - pct(&mut xs, 0.1), pct(&mut ys, 0.9) - pct(&mut ys, 0.1), pct(&mut zs, 0.9) - pct(&mut zs, 0.1));
            let l_std = (l2 / nf - (l1 / nf) * (l1 / nf)).max(0.0).sqrt();
            let glow = glow as f32 / nf;
            let mut flags = Vec::new();
            if glow > 0.4 {
                flags.push("GLOW (emissive)".to_string());
            } else if glow > 0.01 {
                flags.push(format!("glowing bits {:.0}%", glow * 100.0));
            }
            if l_std > 0.09 {
                flags.push("textured".to_string());
            } else if l_std < 0.025 {
                flags.push("flat color".to_string());
            }
            Stats { id: r.id, area: r.pixels as f32 / total, disp: disp / nf, center: Vec3::new(cx, cy, cz), size, colors: dominant(&cols, 3), glow, flags }
        })
        .collect()
}

/// Dominant colors by k-means in OKLab, with shares, largest first.
fn dominant(cols: &[([u8; 3], Vec3)], k: usize) -> Vec<([u8; 3], f32)> {
    if cols.is_empty() {
        return Vec::new();
    }
    // Farthest-point seeds.
    let mut centers = vec![cols[cols.len() / 2].1];
    while centers.len() < k {
        let far = cols.iter().map(|c| centers.iter().map(|m| lab_dist(c.1, *m)).fold(f32::MAX, f32::min)).enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        match far {
            Some((i, d)) if d > 0.04 => centers.push(cols[i].1),
            _ => break,
        }
    }
    let mut assign = vec![0usize; cols.len()];
    for _ in 0..8 {
        for (i, c) in cols.iter().enumerate() {
            assign[i] = (0..centers.len()).min_by(|&a, &b| lab_dist(c.1, centers[a]).total_cmp(&lab_dist(c.1, centers[b]))).unwrap_or(0);
        }
        for (j, m) in centers.iter_mut().enumerate() {
            let (s, n) = cols.iter().zip(&assign).filter(|(_, a)| **a == j).fold((Vec3::ZERO, 0), |(s, n), (c, _)| (s + c.1, n + 1));
            if n > 0 {
                *m = s / n as f32;
            }
        }
    }
    let mut out: Vec<([u8; 3], f32)> = (0..centers.len())
        .filter_map(|j| {
            let members: Vec<&([u8; 3], Vec3)> = cols.iter().zip(&assign).filter(|(_, a)| **a == j).map(|(c, _)| c).collect();
            if members.is_empty() {
                return None;
            }
            // The member nearest the center: a color actually in the picture.
            let rep = members.iter().min_by(|a, b| lab_dist(a.1, centers[j]).total_cmp(&lab_dist(b.1, centers[j]))).expect("nonempty");
            Some((rep.0, members.len() as f32 / cols.len() as f32))
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn region_line(r: &Region, s: &Stats, flags: &[String]) -> String {
    let near = if s.disp > 0.66 {
        "near"
    } else if s.disp > 0.33 {
        "mid"
    } else if s.disp > 0.12 {
        "far"
    } else {
        "farthest"
    };
    let name = r.name.as_deref().map_or(String::new(), |n| format!(" \"{n}\""));
    let colors: Vec<String> = s.colors.iter().map(|(c, f)| format!("{} {:.0}%", hex3(*c), f * 100.0)).collect();
    let flags = if flags.is_empty() { String::new() } else { format!("; {}", flags.join(", ")) };
    let geo = if matches!(r.kind, RegionKind::Sky) {
        String::new()
    } else {
        format!("; pos ({:.2}, {:.2}, {:.2}) size {:.2} x {:.2} x {:.2}", s.center.x, s.center.y, s.center.z, s.size.x, s.size.y, s.size.z)
    };
    format!(
        "  {} {}{name}: box [{}, {}, {}, {}], {:.1}%, {near} (disp {:.2}){geo}; colors {}{flags}",
        r.id,
        r.kind.key(),
        r.bbox[0],
        r.bbox[1],
        r.bbox[2],
        r.bbox[3],
        s.area * 100.0,
        s.disp,
        colors.join(", ")
    )
}

// ---------------------------------------------------------------- set_regions

fn ids(v: &Value, what: &str) -> Result<Vec<u16>> {
    v.as_array()
        .with_context(|| format!("`{what}` must be a list of region ids"))?
        .iter()
        .map(|x| x.as_u64().filter(|&n| n > 0 && n < u16::MAX as u64).map(|n| n as u16).with_context(|| format!("`{what}`: {x} isn't a region id")))
        .collect()
}

fn set_regions(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let st = &mut ctx.ed.tools.photo;
    let Some(photo) = &st.photo else { bail!("no picture yet: run analyze_scene first") };
    let (w, h) = (photo.img.w, photo.img.h);
    if st.labels.len() != w * h {
        st.labels = vec![0; w * h];
    }
    // All or nothing: a bad step leaves the regions as they were.
    let before = (st.labels.clone(), st.regions.clone());
    let done = match edit_regions(st, a, w, h) {
        Ok(d) => d,
        Err(e) => {
            (st.labels, st.regions) = before;
            return Err(e);
        }
    };
    region_report(st, done)
}

fn edit_regions(st: &mut State, a: &Value, w: usize, h: usize) -> Result<Vec<String>> {
    let mut done = Vec::new();
    let check = |st: &State, id: u16| -> Result<()> {
        if st.region(id).is_none() {
            bail!("no region {id}; regions are {:?}", st.regions.iter().map(|r| r.id).collect::<Vec<_>>());
        }
        Ok(())
    };
    match get(a, "clear") {
        Some(Value::Bool(true)) => {
            st.labels.iter_mut().for_each(|l| *l = 0);
            st.regions.clear();
            done.push("cleared every region".to_string());
        }
        Some(Value::Bool(false)) | None => {}
        Some(v) => {
            let list = ids(v, "clear")?;
            for &id in &list {
                check(st, id)?;
            }
            clear_ids(&mut st.labels, &list);
            done.push(format!("cleared {list:?}"));
        }
    }
    if let Some(v) = get(a, "merge") {
        let groups = v.as_array().context("`merge` must be a list of id lists")?;
        for grp in groups {
            let list = ids(grp, "merge")?;
            for &id in &list {
                check(st, id)?;
            }
            if list.len() > 1 {
                merge_ids(&mut st.labels, &list);
                done.push(format!("merged {:?} into {}", &list[1..], list[0]));
            }
        }
    }
    if let Some(v) = get(a, "split") {
        for id in ids(v, "split")? {
            check(st, id)?;
            let kind = st.region(id).expect("checked").kind;
            let mut next = next_id(st);
            let new = split_id(&mut st.labels, w, h, id, &mut next);
            for &n in &new {
                st.regions.push(Region { id: n, name: None, kind, bbox: [0; 4], pixels: 0 });
            }
            done.push(if new.is_empty() { format!("{id} is one piece") } else { format!("split {id}: new {new:?}") });
        }
    }
    if let Some(v) = get(a, "polygon") {
        for p in v.as_array().context("`polygon` must be a list of {name, kind, points}")? {
            let name = string(p, "name").context("polygon needs a `name`")?.to_string();
            let kind = match string(p, "kind") {
                Some(k) => RegionKind::parse(k).with_context(|| format!("unknown kind {k:?}"))?,
                None => RegionKind::Object,
            };
            let pts: Vec<[f32; 2]> = get(p, "points")
                .and_then(Value::as_array)
                .context("polygon needs `points` [[x, y], ...]")?
                .iter()
                .map(|q| {
                    let q = q.as_array().filter(|q| q.len() == 2).context("each point is [x, y]")?;
                    Ok([q[0].as_f64().context("numbers")? as f32, q[1].as_f64().context("numbers")? as f32])
                })
                .collect::<Result<_>>()?;
            if pts.len() < 3 {
                bail!("polygon {name:?} needs at least 3 points");
            }
            let id = match st.regions.iter_mut().find(|r| r.name.as_deref() == Some(name.as_str())) {
                Some(r) => {
                    r.kind = kind;
                    r.id
                }
                None => {
                    let id = next_id(st);
                    st.regions.push(Region { id, name: Some(name.clone()), kind, bbox: [0; 4], pixels: 0 });
                    id
                }
            };
            let n = fill_polygon(&mut st.labels, w, h, &pts, id);
            done.push(format!("polygon \"{name}\" -> region {id} ({n} px)"));
        }
    }
    if let Some(v) = get(a, "rename") {
        for r in v.as_array().context("`rename` must be a list of {id, name, kind}")? {
            let id = int(r, "id").context("rename needs an `id`")? as u16;
            check(st, id)?;
            let kind = string(r, "kind").map(|k| RegionKind::parse(k).with_context(|| format!("unknown kind {k:?}"))).transpose()?;
            let reg = st.regions.iter_mut().find(|x| x.id == id).expect("checked");
            if let Some(n) = string(r, "name") {
                reg.name = Some(n.to_string());
            }
            if let Some(k) = kind {
                reg.kind = k;
            }
            done.push(format!("{id} -> {} {}", reg.kind.key(), reg.name.as_deref().unwrap_or("(unnamed)")));
        }
    }
    if done.is_empty() {
        done.push("no changes".to_string());
    }
    Ok(done)
}

/// The region list and overlay after set_regions.
fn region_report(st: &mut State, done: Vec<String>) -> Result<Vec<Value>> {
    let (w, h) = st.photo.as_ref().map_or((1, 1), |p| (p.img.w, p.img.h));
    recount(st);
    let stats = region_stats(st);
    st.glow = stats.iter().filter(|s| s.glow > 0.4).map(|s| s.id).collect();
    let unassigned = st.labels.iter().filter(|&&l| l == 0).count();
    let mut out = vec![format!("{}.", done.join("; "))];
    out.push(format!("{} regions{}:", st.regions.len(), if unassigned > 0 { format!(" ({:.1}% of the picture unassigned, not built)", unassigned as f32 * 100.0 / (w * h) as f32) } else { String::new() }));
    for s in &stats {
        out.push(region_line(st.region(s.id).expect("region"), s, &s.flags));
    }
    let unnamed = st.regions.iter().filter(|r| r.name.is_none() && matches!(r.kind, RegionKind::Object)).count();
    out.push(String::new());
    out.push(if unnamed > 0 {
        format!("{unnamed} object region(s) still unnamed. Name what you want built, merge pieces of one thing, then build_scene_from_image.")
    } else {
        "Next: build_scene_from_image.".to_string()
    });
    let over = overlay(st, st.cam.as_ref());
    Ok(vec![crate::control::image(over.w, over.h, &over.px)?, text(out.join("\n"))])
}

fn next_id(st: &State) -> u16 {
    st.regions.iter().map(|r| r.id).max().unwrap_or(0) + 1
}

fn clear_ids(labels: &mut [u16], ids: &[u16]) {
    for l in labels.iter_mut() {
        if ids.contains(l) {
            *l = 0;
        }
    }
}

/// Relabel every id in `ids` as the first one.
fn merge_ids(labels: &mut [u16], ids: &[u16]) {
    let Some((&to, rest)) = ids.split_first() else { return };
    for l in labels.iter_mut() {
        if rest.contains(l) {
            *l = to;
        }
    }
}

/// Split region `id` into 4-connected pieces: the largest keeps the id,
/// others of at least 0.05% of the picture get new ids from `next`; specks
/// stay with the largest. Returns the new ids.
fn split_id(labels: &mut [u16], w: usize, h: usize, id: u16, next: &mut u16) -> Vec<u16> {
    let mask: Vec<bool> = labels.iter().map(|&l| l == id).collect();
    let mut comp = vec![0u32; w * h];
    let mut sizes = vec![0usize];
    let mut stack = Vec::new();
    for s in 0..w * h {
        if !mask[s] || comp[s] != 0 {
            continue;
        }
        let c = sizes.len() as u32;
        sizes.push(0);
        comp[s] = c;
        stack.push(s);
        while let Some(i) = stack.pop() {
            sizes[c as usize] += 1;
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                if mask[j] && comp[j] == 0 {
                    comp[j] = c;
                    stack.push(j);
                }
            }
        }
    }
    let Some(largest) = (1..sizes.len()).max_by_key(|&c| sizes[c]) else { return Vec::new() };
    let min = ((w * h) / 2000).max(4);
    let mut map = vec![id; sizes.len()];
    let mut new = Vec::new();
    for c in 1..sizes.len() {
        if c != largest && sizes[c] >= min && *next < u16::MAX {
            map[c] = *next;
            new.push(*next);
            *next += 1;
        }
    }
    for i in 0..w * h {
        if comp[i] != 0 {
            labels[i] = map[comp[i] as usize];
        }
    }
    new
}

/// Set the pixels whose centers are inside the polygon (even-odd rule) to
/// `id`; returns how many.
fn fill_polygon(labels: &mut [u16], w: usize, h: usize, pts: &[[f32; 2]], id: u16) -> usize {
    let (lo, hi) = pts.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
    let (y0, y1) = ((lo - 0.5).floor().max(0.0) as usize, ((hi - 0.5).ceil().max(0.0) as usize).min(h.saturating_sub(1)));
    let mut n = 0;
    let mut xs = Vec::new();
    for y in y0..=y1 {
        let cy = y as f32 + 0.5;
        xs.clear();
        for k in 0..pts.len() {
            let (a, b) = (pts[k], pts[(k + 1) % pts.len()]);
            if (a[1] <= cy) != (b[1] <= cy) {
                xs.push(a[0] + (cy - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
            }
        }
        xs.sort_by(f32::total_cmp);
        for pair in xs.chunks_exact(2) {
            // Centers x + 0.5 in [pair[0], pair[1]).
            let xa = (pair[0] - 0.5).ceil().max(0.0) as usize;
            let xb = (pair[1] - 0.5).ceil().min(w as f32).max(0.0) as usize;
            for x in xa..xb {
                labels[y * w + x] = id;
                n += 1;
            }
        }
    }
    n
}

// ---------------------------------------------------------------- images

const COLORS: [Rgb; 12] = [
    [255, 80, 80],
    [80, 200, 255],
    [255, 210, 60],
    [120, 255, 120],
    [255, 120, 230],
    [255, 150, 60],
    [160, 130, 255],
    [60, 255, 210],
    [230, 255, 100],
    [255, 255, 255],
    [255, 90, 160],
    [100, 160, 255],
];

/// The picture scaled to fit `max`.
fn shrunk(img: &Image, max: usize) -> (Canvas, f32) {
    let s = (max as f32 / img.w.max(img.h) as f32).min(1.0);
    let (w, h) = (((img.w as f32 * s) as u32).max(1), ((img.h as f32 * s) as u32).max(1));
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = (((x as f32 + 0.5) / s) as usize, ((y as f32 + 0.5) / s) as usize);
            let p = img.px[sy.min(img.h - 1) * img.w + sx.min(img.w - 1)];
            let a = p[3] as f32 / 255.0;
            px.extend((0..3).map(|k| (p[k] as f32 * a + 40.0 * (1.0 - a)) as u8));
            px.push(255);
        }
    }
    (Canvas::new(w, h, px), s)
}

fn short(k: RegionKind) -> &'static str {
    match k {
        RegionKind::Object => "",
        RegionKind::Ground => " GROUND",
        RegionKind::Sky => " SKY",
        RegionKind::Backdrop => " BACKDROP",
    }
}

/// The picture with tinted, outlined, numbered regions and the horizon.
fn overlay(st: &State, cam: Option<&PhotoCam>) -> Canvas {
    let photo = st.photo.as_ref().expect("photo");
    let img = &photo.img;
    let (mut cv, s) = shrunk(img, 1024);
    let (w, h) = (cv.w as usize, cv.h as usize);
    let lab: Vec<u16> = (0..w * h)
        .map(|i| {
            let (x, y) = ((((i % w) as f32 + 0.5) / s) as usize, (((i / w) as f32 + 0.5) / s) as usize);
            st.labels.get(y.min(img.h - 1) * img.w + x.min(img.w - 1)).copied().unwrap_or(0)
        })
        .collect();
    let color = |id: u16| COLORS[(id as usize + COLORS.len() - 1) % COLORS.len()];
    let kind = |id: u16| st.region(id).map(|r| r.kind);
    for i in 0..w * h {
        let l = lab[i];
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        if l == 0 {
            cv.blend(x, y, [0, 0, 0], 0.55);
            continue;
        }
        let edge = (x as usize + 1 < w && lab[i + 1] != l) || (y as usize + 1 < h && lab[i + w] != l) || (x > 0 && lab[i - 1] != l) || (y > 0 && lab[i - w] != l);
        if edge {
            cv.blend(x, y, color(l), 1.0);
        } else {
            let a = match kind(l) {
                Some(RegionKind::Sky) => 0.35,
                Some(RegionKind::Ground) => 0.18,
                _ => 0.12,
            };
            let c = if kind(l) == Some(RegionKind::Sky) { [70, 110, 200] } else { color(l) };
            cv.blend(x, y, c, a);
        }
    }
    if let Some(cam) = cam {
        // The horizon: where level directions far away land.
        let pts: Vec<(f32, f32)> = (-60..=60)
            .filter_map(|k| {
                let a = (k as f32 * 0.025).atan();
                cam.project(Vec3::new(a.sin() * 1e4, a.cos() * 1e4, 0.0)).map(|(u, v, _)| (u * s, v * s))
            })
            .collect();
        for p in pts.windows(2) {
            cv.line(p[0], p[1], 1.0, [0, 255, 255], 0.8);
        }
        if let Some(p) = pts.iter().find(|p| p.0 >= 4.0 && p.1 > 0.0 && p.1 < h as f32 - 12.0) {
            cv.text(p.0 as i32, p.1 as i32 + 3, "HORIZON", 1, [0, 255, 255]);
        }
    }
    // The fitted floor's grid over ground regions: it should follow the
    // floor's lines.
    if let (Some(cam), Some(z)) = (cam, st.floor_z) {
        let ground: HashSet<u16> = st.regions.iter().filter(|r| r.kind == RegionKind::Ground).map(|r| r.id).collect();
        for line in floor_grid(cam, z, s) {
            for p in line.windows(2) {
                let steps = (p[1].0 - p[0].0).abs().max((p[1].1 - p[0].1).abs()).ceil().clamp(1.0, 4000.0) as i32;
                for k in 0..=steps {
                    let t = k as f32 / steps as f32;
                    let (x, y) = ((p[0].0 + (p[1].0 - p[0].0) * t) as i32, (p[0].1 + (p[1].1 - p[0].1) * t) as i32);
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && ground.contains(&lab[y as usize * w + x as usize]) {
                        cv.blend(x, y, [0, 255, 120], 0.5);
                    }
                }
            }
        }
    }
    // Labels at each region's most inside point.
    let dist = inside_distance(&lab, w, h);
    let mut best: HashMap<u16, (u32, usize)> = HashMap::new();
    for i in 0..w * h {
        if lab[i] != 0 {
            let e = best.entry(lab[i]).or_insert((0, i));
            if dist[i] > e.0 {
                *e = (dist[i], i);
            }
        }
    }
    let sc = if w >= 600 { 2 } else { 1 };
    for r in &st.regions {
        let Some(&(_, i)) = best.get(&r.id) else { continue };
        let label = format!("{}{}{}", r.id, r.name.as_deref().map_or(String::new(), |n| format!(" {n}")), short(r.kind));
        let (lw, lh) = text_size(&label, sc);
        let lx = ((i % w) as i32 - lw / 2).clamp(1, (w as i32 - lw - 1).max(1));
        let ly = ((i / w) as i32 - lh / 2).clamp(1, (h as i32 - lh - 1).max(1));
        cv.rect(lx - 2, ly - 2, lw + 4, lh + 4, [0, 0, 0], 0.65);
        cv.text(lx, ly, &label, sc, color(r.id));
    }
    cv
}

/// Chamfer distance (in steps) from each pixel to the nearest pixel of
/// another label or the border.
fn inside_distance(lab: &[u16], w: usize, h: usize) -> Vec<u32> {
    let mut d = vec![u32::MAX / 2; w * h];
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        if x == 0 || y == 0 || x + 1 == w || y + 1 == h || lab[i - 1] != lab[i] || lab[i + 1] != lab[i] || lab[i - w] != lab[i] || lab[i + w] != lab[i] {
            d[i] = 0;
        }
    }
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        if x > 0 && y > 0 {
            d[i] = d[i].min(d[i - 1] + 3).min(d[i - w] + 3).min(d[i - w - 1] + 4);
            if x + 1 < w {
                d[i] = d[i].min(d[i - w + 1] + 4);
            }
        }
    }
    for i in (0..w * h).rev() {
        let (x, y) = (i % w, i / w);
        if x + 1 < w && y + 1 < h {
            d[i] = d[i].min(d[i + 1] + 3).min(d[i + w] + 3).min(d[i + w + 1] + 4);
            if x > 0 {
                d[i] = d[i].min(d[i + w - 1] + 4);
            }
        }
    }
    d
}

/// The floor's grid lines as screen polylines (picture pixels times `s`):
/// 25 lines each way, spaced to reach the far depth.
fn floor_grid(cam: &PhotoCam, z: f32, s: f32) -> Vec<Vec<(f32, f32)>> {
    let far = cam.range.min(60.0);
    let step = (far / 12.0).max(0.05);
    let n = 12;
    let line = |a: Vec3, b: Vec3| -> Vec<(f32, f32)> { (0..=80).filter_map(|k| cam.project(a + (b - a) * (k as f32 / 80.0))).map(|(u, v, _)| (u * s, v * s)).collect() };
    let mut out = Vec::new();
    for i in -n..=n {
        let x = i as f32 * step;
        out.push(line(Vec3::new(x, 0.3, z), Vec3::new(x, far, z)));
    }
    for j in 1..=n {
        let y = j as f32 * step;
        out.push(line(Vec3::new(-n as f32 * step, y, z), Vec3::new(n as f32 * step, y, z)));
    }
    out
}

/// Depth as color (near bright), with the fitted floor's grid drawn on it.
fn depth_view(photo: &super::Photo, cam: &PhotoCam, floor_z: Option<f32>) -> Canvas {
    let (img, depth) = (&photo.img, &photo.depth);
    let s = (512.0 / img.w.max(img.h) as f32).min(1.0);
    let (w, h) = (((img.w as f32 * s) as u32).max(1), ((img.h as f32 * s) as u32).max(1));
    const STOPS: [[f32; 3]; 5] = [[10.0, 8.0, 40.0], [90.0, 20.0, 120.0], [200.0, 60.0, 90.0], [250.0, 160.0, 50.0], [255.0, 250.0, 200.0]];
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let d = depth.sample((x as f32 + 0.5) / s, (y as f32 + 0.5) / s).clamp(0.0, 1.0) * 4.0;
            let k = (d as usize).min(3);
            let t = d - k as f32;
            px.extend((0..3).map(|c| (STOPS[k][c] * (1.0 - t) + STOPS[k + 1][c] * t) as u8));
            px.push(255);
        }
    }
    let mut cv = Canvas::new(w, h, px);
    if let Some(z) = floor_z {
        for line in floor_grid(cam, z, s) {
            for p in line.windows(2) {
                cv.line(p[0], p[1], 1.0, [0, 255, 120], 0.7);
            }
        }
    }
    cv.text(4, 4, if floor_z.is_some() { "DEPTH (NEAR BRIGHT), FLOOR GRID" } else { "DEPTH (NEAR BRIGHT)" }, 1, [255, 255, 255]);
    cv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_makes_the_floor_normal_up() {
        for &(pitch, roll) in &[(20.0f32, 0.0f32), (35.0, 4.0), (-10.0, -6.0), (60.0, 2.0)] {
            let cam = PhotoCam { w: 100, h: 100, fov_y: 50.0, pitch, roll, range: 5.0 };
            // The world up seen from the camera.
            let n = cam.rotation().transpose() * Vec3::Z;
            let (p, r) = level(n);
            assert!((p - pitch).abs() < 0.01 && (r - roll).abs() < 0.01, "{pitch},{roll} -> {p},{r}");
        }
    }

    /// A synthetic picture of a floor seen by a known camera: the fit
    /// recovers the pitch and the floor height.
    #[test]
    fn floor_fit_recovers_pitch() {
        let truth = PhotoCam { w: 160, h: 120, fov_y: 50.0, pitch: 28.0, roll: 3.0, range: 6.0 };
        let floor_z = -1.0;
        let flat = PhotoCam { pitch: 0.0, roll: 0.0, ..truth };
        // Disparity along each ray to the floor (sky at 0 above the horizon).
        let mut disp = vec![0.0f32; 160 * 120];
        for y in 0..120 {
            for x in 0..160 {
                let r = truth.ray(x as f32 + 0.5, y as f32 + 0.5);
                if r.z < -1e-3 {
                    let depth = floor_z / r.z;
                    // Invert PhotoCam::depth.
                    let far = truth.range;
                    let d = ((1.0 / depth) - 1.0 / far) / (1.0 - 1.0 / far);
                    disp[y * 160 + x] = d.clamp(0.0, 1.0);
                }
            }
        }
        let img = Image { w: 160, h: 120, px: vec![[128, 128, 128, 255]; 160 * 120] };
        let g = Grid::new(&img, &disp, 160);
        let pts = g.points(&flat);
        let nrm = normals(&g, &pts, 2);
        let lower: Vec<usize> = (0..160 * 120).filter(|&i| i / 160 >= 48 && disp[i] > 0.02 && disp[i] < 0.999).collect();
        let (pl, k) = fit_floor(&pts, &nrm, &lower, FLOOR_TOL).expect("a floor");
        assert!(k as f32 > 0.8 * lower.len() as f32, "{k} of {}", lower.len());
        let (p, r) = level(pl.n);
        assert!((p - 28.0).abs() < 1.0 && (r - 3.0).abs() < 1.0, "pitch {p} roll {r}");
        assert!((pl.d - 1.0).abs() < 0.05, "height {}", pl.d);
        // The whole estimate, range given.
        let fit = estimate_camera(&g, 160, 120, Some(50.0), None, Some(6.0));
        assert!((fit.cam.pitch - 28.0).abs() < 1.0, "{}", fit.cam.pitch);
        let fl = fit.floor.expect("floor");
        assert!(fl.n.z > 0.999 && (fl.d / fl.n.z - 1.0).abs() < 0.05);
    }

    #[test]
    fn polygon_fills_pixel_centers_inside() {
        let (w, h) = (10, 8);
        let mut l = vec![0u16; w * h];
        // A 4x3 box covering pixel centers x 2..6, y 1..4.
        let n = fill_polygon(&mut l, w, h, &[[2.0, 1.0], [6.0, 1.0], [6.0, 4.0], [2.0, 4.0]], 5);
        assert_eq!(n, 12);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(l[y * w + x] == 5, (2..6).contains(&x) && (1..4).contains(&y), "{x},{y}");
            }
        }
        // A triangle partly outside the picture doesn't panic and stays inside.
        let mut l = vec![0u16; w * h];
        let n = fill_polygon(&mut l, w, h, &[[-5.0, -5.0], [20.0, 4.0], [-5.0, 30.0]], 1);
        assert!(n > 0 && n <= w * h);
        assert_eq!(fill_polygon(&mut vec![0u16; w * h], w, h, &[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], 1), 0);
    }

    #[test]
    fn merge_split_and_clear() {
        let (w, h) = (6, 2);
        #[rustfmt::skip]
        let mut l: Vec<u16> = vec![
            1, 1, 2, 2, 3, 3,
            1, 1, 2, 2, 3, 3,
        ];
        merge_ids(&mut l, &[3, 1]);
        assert_eq!(l, vec![3, 3, 2, 2, 3, 3, 3, 3, 2, 2, 3, 3]);
        let mut next = 7;
        let new = split_id(&mut l, w, h, 3, &mut next);
        assert_eq!(new, vec![7]);
        assert_eq!(l.iter().filter(|&&x| x == 3).count(), 4);
        assert_eq!(l.iter().filter(|&&x| x == 7).count(), 4);
        clear_ids(&mut l, &[2]);
        assert!(!l.contains(&2));
    }

    #[test]
    fn graph_segment_separates_two_halves() {
        let (w, h) = (20, 10);
        let v: Vec<f32> = (0..w * h).map(|i| if i % w < 10 { 0.0 } else { 1.0 }).collect();
        let (labels, n) = graph_segment(w, h, &|i, j| (v[i] - v[j]).abs(), 0.3, 4);
        assert_eq!(n, 2);
        assert_ne!(labels[0], labels[w - 1]);
    }
}
