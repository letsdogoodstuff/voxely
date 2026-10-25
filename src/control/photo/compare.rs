//! Measuring the voxel scene from the photo's own camera, and painting it
//! from the photo: a CPU perspective raycaster over the scene composite,
//! per-region silhouette / color / depth agreement with a diff image, and
//! pointing the renderer through the photo's camera.
//!
//! Pictures are measured on a grid (the photo downscaled so the long side
//! is about 400): one ray per grid pixel through the photo camera, voxel
//! DDA over the flattened scene, first voxel wins.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use glam::{IVec3, Vec3};
use serde_json::{Value, json};

use super::{DepthMap, PhotoCam, Placement, Region, RegionKind, load_photo};
use crate::control::surface::{Image, load_image, oklab};
use crate::control::view::draw::{Canvas, Rgb, text_size};
use crate::control::{Ctx, get, int, num, string, text, tool};
use crate::scene::Volume;

// ---------------------------------------------------------------- raycasting

/// The first voxel a ray meets.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Cell index in the volume.
    pub cell: u32,
    pub color: u8,
    /// Model node id that owns the voxel.
    pub owner: u32,
    /// Distance along the photo camera's optical axis, in photo-space units.
    pub t: f32,
    /// The face the ray entered through: axis * 2, +1 when the ray travels
    /// toward + on that axis (so the voxel's inside is that way).
    pub face: u8,
}

impl Hit {
    pub fn axis(&self) -> usize {
        (self.face / 2) as usize
    }

    /// One cell deeper into the surface, away from the camera.
    pub fn inward(&self) -> IVec3 {
        let mut d = IVec3::ZERO;
        d[self.axis()] = if self.face & 1 == 1 { 1 } else { -1 };
        d
    }
}

/// A picture of the scene through the photo camera: one hit per pixel.
pub struct Shot {
    pub hits: Vec<Option<Hit>>,
}

/// March a ray through the volume (voxel DDA, clipped to its box). `o` and
/// `dir` are in the volume's cells (cell p spans [p, p+1)); hits report t
/// in multiples of `dir`. With `only`, voxels of other owners are passed
/// through.
pub fn cast(vol: &Volume, owners: &[u32], o: Vec3, dir: Vec3, only: Option<u32>) -> Option<Hit> {
    let dims = vol.dims;
    let size = dims.as_vec3();
    let (mut t0, mut t1, mut axis0) = (0.0f32, f32::INFINITY, 3usize);
    for k in 0..3 {
        if dir[k].abs() < 1e-12 {
            if o[k] < 0.0 || o[k] >= size[k] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / dir[k];
        let (a, b) = ((0.0 - o[k]) * inv, (size[k] - o[k]) * inv);
        let (a, b) = (a.min(b), a.max(b));
        if a > t0 {
            t0 = a;
            axis0 = k;
        }
        t1 = t1.min(b);
    }
    if t0 >= t1 {
        return None;
    }
    let step = IVec3::new(sign(dir.x), sign(dir.y), sign(dir.z));
    let p = o + dir * t0;
    let mut cell = IVec3::ZERO;
    for k in 0..3 {
        cell[k] = if k == axis0 {
            if step[k] > 0 { 0 } else { dims[k] - 1 }
        } else {
            (p[k].floor() as i32).clamp(0, dims[k] - 1)
        };
    }
    let mut tmax = Vec3::splat(f32::INFINITY);
    let mut tdelta = Vec3::splat(f32::INFINITY);
    for k in 0..3 {
        if step[k] != 0 {
            let edge = if step[k] > 0 { cell[k] + 1 } else { cell[k] } as f32;
            tmax[k] = (edge - o[k]) / dir[k];
            tdelta[k] = 1.0 / dir[k].abs();
        }
    }
    let mut axis = if axis0 < 3 { axis0 } else { dir.abs().max_position() };
    let mut t = t0;
    let (sx, sxy) = (dims.x as usize, (dims.x * dims.y) as usize);
    loop {
        let i = cell.x as usize + cell.y as usize * sx + cell.z as usize * sxy;
        let c = vol.cells[i];
        if c != 0 && only.is_none_or(|w| owners[i] == w) {
            return Some(Hit { cell: i as u32, color: c, owner: owners[i], t, face: (axis * 2 + (step[axis] > 0) as usize) as u8 });
        }
        let k = if tmax.x <= tmax.y && tmax.x <= tmax.z {
            0
        } else if tmax.y <= tmax.z {
            1
        } else {
            2
        };
        t = tmax[k];
        axis = k;
        cell[k] += step[k];
        if cell[k] < 0 || cell[k] >= dims[k] {
            return None;
        }
        tmax[k] += tdelta[k];
    }
}

fn sign(v: f32) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// The ray through grid pixel `i` of `cam`, in the volume's cells, as
/// (origin, direction) with t = photo-space depth.
pub fn pixel_ray(cam: &PhotoCam, place: &Placement, origin: IVec3, i: usize) -> (Vec3, Vec3) {
    let (x, y) = (i % cam.w, i / cam.w);
    let d = cam.ray(x as f32 + 0.5, y as f32 + 0.5);
    (place.offset - origin.as_vec3(), d * place.scale)
}

/// Render the volume (cell 0 at world `origin`, `owners` per cell) through
/// `cam` (sized as the wanted grid) placed in the world by `place`.
pub fn raycast(vol: &Volume, owners: &[u32], origin: IVec3, cam: &PhotoCam, place: &Placement) -> Shot {
    let (w, h) = (cam.w, cam.h);
    let mut hits = vec![None; w * h];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let rows = h.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in hits.chunks_mut(rows * w).enumerate() {
            s.spawn(move || {
                for (j, out) in chunk.iter_mut().enumerate() {
                    let (o, d) = pixel_ray(cam, place, origin, ci * rows * w + j);
                    *out = cast(vol, owners, o, d, None);
                }
            });
        }
    });
    Shot { hits }
}

// ---------------------------------------------------------------- the photo on the grid

/// The photo resampled to the measuring grid.
pub struct Pic {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<[u8; 3]>,
    pub lab: Vec<Vec3>,
    /// Region id per pixel (0 = none).
    pub label: Vec<u16>,
    /// Normalized disparity (1 near, 0 far), when depth is known.
    pub disp: Option<Vec<f32>>,
    /// Pixels of the scene to build: not sky, background or transparent.
    pub on: Vec<bool>,
    /// Sky / background pixels.
    pub sky: Vec<bool>,
    /// Whether region labels were available.
    pub labeled: bool,
}

impl Pic {
    /// Average each grid cell's photo pixels (those sharing the cell
    /// center's region). `labels` is ignored unless it matches the image.
    pub fn new(img: &Image, depth: Option<&DepthMap>, labels: &[u16], sky_ids: &[u16], w: usize, h: usize) -> Pic {
        let labeled = labels.len() == img.w * img.h && labels.iter().any(|&l| l != 0);
        let n = w * h;
        let (mut rgb, mut lab, mut label) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut on, mut sky) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut any_clear = false;
        for y in 0..h {
            let (y0, y1) = (y * img.h / h, ((y + 1) * img.h / h).max(y * img.h / h + 1).min(img.h));
            for x in 0..w {
                let (x0, x1) = (x * img.w / w, ((x + 1) * img.w / w).max(x * img.w / w + 1).min(img.w));
                let (cx, cy) = (((x0 + x1) / 2).min(img.w - 1), ((y0 + y1) / 2).min(img.h - 1));
                let l = if labeled { labels[cy * img.w + cx] } else { 0 };
                let (mut sum, mut sum_rgb, mut k) = (Vec3::ZERO, [0u32; 3], 0u32);
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let j = yy * img.w + xx;
                        let p = img.px[j];
                        if p[3] < 128 || (labeled && labels[j] != l) {
                            continue;
                        }
                        sum += oklab(p);
                        (0..3).for_each(|c| sum_rgb[c] += p[c] as u32);
                        k += 1;
                    }
                }
                let center = img.px[cy * img.w + cx];
                if k == 0 {
                    sum = oklab(center);
                    sum_rgb = [center[0] as u32, center[1] as u32, center[2] as u32];
                    k = 1;
                }
                rgb.push(sum_rgb.map(|c| (c / k) as u8));
                lab.push(sum / k as f32);
                label.push(l);
                let clear = center[3] < 128;
                any_clear |= clear;
                let is_sky = labeled && sky_ids.contains(&l);
                on.push(!clear && (!labeled || (l != 0 && !is_sky)));
                sky.push(clear || is_sky);
            }
        }
        let disp = depth.map(|d| {
            (0..n)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    d.sample((x as f32 + 0.5) * d.w as f32 / w as f32, (y as f32 + 0.5) * d.h as f32 / h as f32)
                })
                .collect()
        });
        let mut pic = Pic { w, h, rgb, lab, label, disp, on, sky, labeled };
        if !labeled && !any_clear {
            pic.flood_background();
        }
        pic
    }

    /// Without regions or alpha: a uniform border color flooded inward is
    /// background (a studio backdrop or plain sky); busy borders mean the
    /// scene fills the frame and everything counts.
    fn flood_background(&mut self) {
        let (w, h) = (self.w, self.h);
        let border: Vec<usize> = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1])).collect();
        let mut ls: Vec<Vec3> = border.iter().map(|&i| self.lab[i]).collect();
        let med = |f: fn(&Vec3) -> f32, ls: &mut Vec<Vec3>| {
            ls.sort_by(|a, b| f(a).total_cmp(&f(b)));
            f(&ls[ls.len() / 2])
        };
        let m = Vec3::new(med(|v| v.x, &mut ls), med(|v| v.y, &mut ls), med(|v| v.z, &mut ls));
        let near = |c: Vec3| delta_e(c, m) < 6.0;
        // Every side must be plain: a scene running off the bottom edge
        // (floor, lava) is not a backdrop.
        let sides: [Vec<usize>; 4] = [(0..w).collect(), (0..w).map(|x| (h - 1) * w + x).collect(), (0..h).map(|y| y * w).collect(), (0..h).map(|y| y * w + w - 1).collect()];
        if sides.iter().any(|side| side.iter().filter(|&&i| near(self.lab[i])).count() * 10 < side.len() * 8) {
            return;
        }
        let mut stack: Vec<usize> = border.into_iter().filter(|&i| near(self.lab[i])).collect();
        let mut seen = vec![false; w * h];
        while let Some(i) = stack.pop() {
            if seen[i] || !near(self.lab[i]) {
                continue;
            }
            seen[i] = true;
            self.on[i] = false;
            self.sky[i] = true;
            let (x, y) = (i % w, i / w);
            if x > 0 {
                stack.push(i - 1);
            }
            if x + 1 < w {
                stack.push(i + 1);
            }
            if y > 0 {
                stack.push(i - w);
            }
            if y + 1 < h {
                stack.push(i + w);
            }
        }
    }
}

/// Color difference x100 in OKLab with lightness counted half: the photo is
/// lit and shaded, palette colors are flat.
pub fn delta_e(a: Vec3, b: Vec3) -> f32 {
    let d = a - b;
    ((0.5 * d.x).powi(2) + d.y * d.y + d.z * d.z).sqrt() * 100.0
}

fn agreement_of(de: f32) -> f32 {
    (1.0 - de / 25.0).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------- measuring

/// Something to measure: a part and the photo regions it was built from
/// (no part: a region nobody built; no regions: a part with no region).
#[derive(Clone, Debug)]
pub struct Subject {
    pub name: String,
    pub part: Option<(u32, String)>,
    pub regions: Vec<u16>,
}

pub struct Stats {
    pub name: String,
    pub part: Option<String>,
    /// Share of the picture its photo region covers.
    pub share: f32,
    pub photo_px: usize,
    pub both: usize,
    pub iou: f32,
    pub precision: f32,
    pub recall: f32,
    pub mean_de: f32,
    pub agreement: f32,
    /// Share of shared pixels whose depth agrees (relative to the scene).
    pub depth_ok: Option<f32>,
    pub score: f32,
    pub findings: Vec<String>,
}

pub struct Measure {
    pub both: usize,
    pub model_only: usize,
    pub photo_only: usize,
    /// Voxels showing where the photo has sky or background.
    pub sky_hits: usize,
    pub iou: f32,
    pub precision: f32,
    pub recall: f32,
    pub mean_de: f32,
    pub agreement: f32,
    /// Pixel pairs in the same near/far order as the photo's depth.
    pub order: Option<f32>,
    pub score: f32,
    /// Worst first.
    pub subjects: Vec<Stats>,
}

/// What measuring needs besides the subjects.
pub struct Env<'a> {
    pub pic: &'a Pic,
    pub shot: &'a Shot,
    pub palette: &'a [[u8; 4]],
    /// The photo camera sized to the grid.
    pub cam: &'a PhotoCam,
    pub place: &'a Placement,
    /// Model node id to part name.
    pub names: &'a HashMap<u32, String>,
    pub region_names: &'a HashMap<u16, String>,
    /// Photo pixels per grid pixel.
    pub ds: f32,
    /// Whether `owner` has voxels somewhere behind grid pixel `i`'s first hit.
    pub behind: &'a dyn Fn(usize, u32) -> bool,
}

fn ratio(a: usize, b: usize) -> f32 {
    if b == 0 { 0.0 } else { a as f32 / b as f32 }
}

fn pct(f: f32) -> String {
    format!("{:.0}%", f * 100.0)
}

fn median(v: &mut [f32]) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    Some(v[v.len() / 2])
}

/// The world axis a camera direction mostly runs along, as "+x".
fn axis_dir(v: Vec3) -> String {
    let k = v.abs().max_position();
    format!("{}{}", if v[k] >= 0.0 { "+" } else { "-" }, ["x", "y", "z"][k])
}

/// Robust pixel box of a set: 2nd..98th percentile of x and y, as
/// [left, top, right, bottom] in grid pixels.
fn extent(idx: &[usize], w: usize) -> Option<[f32; 4]> {
    if idx.is_empty() {
        return None;
    }
    let mut xs: Vec<f32> = idx.iter().map(|&i| (i % w) as f32).collect();
    let mut ys: Vec<f32> = idx.iter().map(|&i| (i / w) as f32).collect();
    xs.sort_by(f32::total_cmp);
    ys.sort_by(f32::total_cmp);
    let q = |v: &[f32], f: f32| v[((v.len() - 1) as f32 * f).round() as usize];
    Some([q(&xs, 0.02), q(&ys, 0.02), q(&xs, 0.98) + 1.0, q(&ys, 0.98) + 1.0])
}

fn hex3(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Mean OKLab back to an sRGB hex (rough, for reports).
fn lab_hex(lab: Vec3) -> String {
    let l = lab.x + 0.396_337_78 * lab.y + 0.215_803_76 * lab.z;
    let m = lab.x - 0.105_561_346 * lab.y - 0.063_854_17 * lab.z;
    let s = lab.x - 0.089_484_18 * lab.y - 1.291_485_5 * lab.z;
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    let lin = [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ];
    hex3(lin.map(|v| {
        let v = v.clamp(0.0, 1.0);
        let e = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (e * 255.0).round() as u8
    }))
}

/// Per pixel: the photo depth along the optical axis, if known.
fn photo_depth(env: &Env, i: usize) -> Option<f32> {
    env.pic.disp.as_ref().map(|d| env.cam.depth(d[i]))
}

pub fn measure(env: &Env, subjects: &[Subject]) -> Measure {
    let (pic, shot) = (env.pic, env.shot);
    let n = pic.w * pic.h;
    let pal_lab: Vec<Vec3> = env.palette.iter().map(|&c| oklab(c)).collect();
    let (mut both, mut mo, mut po, mut sky_hits) = (0, 0, 0, 0);
    let (mut de_sum, mut agree) = (0.0, 0.0);
    // Model depth over photo depth: the scene's overall scale between the two.
    let mut ratios = Vec::new();
    for i in 0..n {
        match (pic.on[i], shot.hits[i]) {
            (true, Some(h)) => {
                both += 1;
                let de = delta_e(pal_lab[h.color as usize], pic.lab[i]);
                de_sum += de;
                agree += agreement_of(de);
                if let Some(pd) = photo_depth(env, i) {
                    ratios.push(h.t / pd);
                }
            }
            (false, Some(_)) => {
                mo += 1;
                sky_hits += pic.sky[i] as usize;
            }
            (true, None) => po += 1,
            _ => {}
        }
    }
    let global = median(&mut ratios);
    // Depth order: deterministic pixel pairs among shared pixels.
    let order = pic.disp.as_ref().and_then(|disp| {
        let shared: Vec<usize> = (0..n).filter(|&i| pic.on[i] && shot.hits[i].is_some()).collect();
        if shared.len() < 20 {
            return None;
        }
        let (mut seed, mut same, mut total) = (0x9e37_79b9_7f4a_7c15u64, 0usize, 0usize);
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize
        };
        for _ in 0..40_000 {
            let (a, b) = (shared[next() % shared.len()], shared[next() % shared.len()]);
            let (ta, tb) = (shot.hits[a].unwrap().t, shot.hits[b].unwrap().t);
            if (disp[a] - disp[b]).abs() < 0.08 || (ta - tb).abs() < 0.02 * ta.max(tb) {
                continue;
            }
            total += 1;
            same += ((disp[a] > disp[b]) == (ta < tb)) as usize;
        }
        (total >= 50).then(|| same as f32 / total as f32)
    });
    let iou = ratio(both, both + mo + po);
    let agreement = if both == 0 { 0.0 } else { agree / both as f32 };
    let mut stats: Vec<Stats> = subjects.iter().map(|s| subject_stats(env, s, global, &pal_lab)).collect();
    stats.sort_by(|a, b| a.score.total_cmp(&b.score));
    Measure {
        both,
        model_only: mo,
        photo_only: po,
        sky_hits,
        iou,
        precision: ratio(both, both + mo),
        recall: ratio(both, both + po),
        mean_de: if both == 0 { 0.0 } else { de_sum / both as f32 },
        agreement,
        order,
        score: 100.0 * (0.75 * iou + 0.25 * agreement),
        subjects: stats,
    }
}

fn subject_stats(env: &Env, s: &Subject, global: Option<f32>, pal_lab: &[Vec3]) -> Stats {
    let (pic, shot) = (env.pic, env.shot);
    let n = pic.w * pic.h;
    let w = pic.w;
    let part = s.part.as_ref().map(|p| p.0);
    let in_a = |i: usize| !s.regions.is_empty() && s.regions.contains(&pic.label[i]);
    let in_b = |i: usize| part.is_some_and(|p| shot.hits[i].is_some_and(|h| h.owner == p));
    let a: Vec<usize> = (0..n).filter(|&i| in_a(i)).collect();
    let b: Vec<usize> = (0..n).filter(|&i| in_b(i)).collect();
    let regionless = s.regions.is_empty();
    // Shared pixels: the region and the part, or for a part with no region,
    // where it lands on the scene.
    let shared: Vec<usize> = if regionless { b.iter().copied().filter(|&i| pic.on[i]).collect() } else { a.iter().copied().filter(|&i| in_b(i)).collect() };
    let mut findings = Vec::new();
    let names = env.names;
    let name_of = |o: u32| names.get(&o).cloned().unwrap_or_else(|| format!("model {o}"));
    let region_of = |l: u16| env.region_names.get(&l).cloned().unwrap_or_else(|| if l == 0 { "unlabeled".into() } else { format!("region {l}") });

    // Screen directions in the world, and voxels per grid pixel at a depth.
    let rot = env.cam.rotation();
    let (right, up, fwd) = (axis_dir(rot * Vec3::X), axis_dir(rot * Vec3::Z), axis_dir(rot * Vec3::Y));
    let (left, down, back) = (axis_dir(-(rot * Vec3::X)), axis_dir(-(rot * Vec3::Z)), axis_dir(-(rot * Vec3::Y)));
    let mut ts: Vec<f32> = b.iter().map(|&i| shot.hits[i].unwrap().t).collect();
    let t_med = median(&mut ts).or_else(|| {
        let g = global?;
        let mut d: Vec<f32> = a.iter().filter_map(|&i| photo_depth(env, i)).collect();
        median(&mut d).map(|d| d * g)
    });
    let vox = |px: f32| t_med.map(|t| px * t * env.place.scale / env.cam.focal());
    let px_txt = |px: f32| {
        let photo_px = (px * env.ds).round();
        match vox(px) {
            Some(v) => format!("{photo_px:.0} px (~{:.0} voxels)", v.max(0.0)),
            None => format!("{photo_px:.0} px"),
        }
    };

    // Shape.
    let both = shared.len();
    let (photo_px, model_px) = (a.len(), b.len());
    let (iou, precision, recall) = if regionless {
        (ratio(both, model_px), ratio(both, model_px), 1.0)
    } else {
        (ratio(both, photo_px + model_px - both), ratio(both, model_px), ratio(both, photo_px))
    };
    if s.part.is_none() {
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        for &i in &a {
            *seen.entry(shot.hits[i].map_or("nothing".into(), |h| format!("`{}`", name_of(h.owner)))).or_default() += 1;
        }
        let mut seen: Vec<(String, usize)> = seen.into_iter().collect();
        seen.sort_by_key(|x| std::cmp::Reverse(x.1));
        let shows: Vec<String> = seen.iter().take(3).map(|(k, c)| format!("{k} {}", pct(ratio(*c, photo_px)))).collect();
        findings.push(format!("not built: no part was made from it; its pixels show {}", shows.join(", ")));
    } else if regionless {
        if model_px == 0 {
            findings.push("not visible from the photo camera (hidden, or outside the picture)".to_string());
        } else {
            let off = model_px - both;
            if off * 10 > model_px {
                let mut on: BTreeMap<u16, usize> = BTreeMap::new();
                for &i in b.iter().filter(|&&i| !pic.on[i]) {
                    *on.entry(pic.label[i]).or_default() += 1;
                }
                let sky = b.iter().filter(|&&i| pic.sky[i]).count();
                findings.push(format!("{} of its pixels land where the photo has no scene ({} on sky/background)", pct(ratio(off, model_px)), pct(ratio(sky, model_px))));
            }
        }
    } else {
        // Coverage.
        let diff = model_px as f32 / photo_px.max(1) as f32 - 1.0;
        if diff.abs() >= 0.05 {
            findings.push(format!("part covers {} {} pixels than the photo region (IoU {})", pct(diff.abs()), if diff < 0.0 { "fewer" } else { "more" }, pct(iou)));
        }
        if model_px == 0 {
            findings.push("the part doesn't show at all from the photo camera: outside the view, or hidden behind other parts".to_string());
        }
        // Edges (positive: the model falls short of the photo on that side),
        // of the part's whole outline including where other parts hide it.
        let mut outline = b.clone();
        if let (Some(p), Some(ea), Some(eb)) = (part, extent(&a, w), extent(&b, w)) {
            let m = (ea[2] - ea[0]).max(ea[3] - ea[1]) * 0.25;
            let (x0, y0) = ((ea[0].min(eb[0]) - m).max(0.0) as usize, (ea[1].min(eb[1]) - m).max(0.0) as usize);
            let (x1, y1) = (((ea[2].max(eb[2]) + m) as usize).min(w), ((ea[3].max(eb[3]) + m) as usize).min(pic.h));
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    if shot.hits[i].is_some_and(|h| h.owner != p) && (env.behind)(i, p) {
                        outline.push(i);
                    }
                }
            }
        }
        if let (Some(ea), Some(eb)) = (extent(&a, w), extent(&outline, w)) {
            let (aw, ah) = (ea[2] - ea[0], ea[3] - ea[1]);
            let (dl, dt, dr, db) = (eb[0] - ea[0], eb[1] - ea[1], ea[2] - eb[2], ea[3] - eb[3]);
            let tx = (aw * 0.05).max(2.0);
            let ty = (ah * 0.05).max(2.0);
            let mut edges = Vec::new();
            // Shifts read better than two opposite edge errors.
            if dl.abs() > tx && dr.abs() > tx && dl.signum() != dr.signum() && (dl + dr).abs() < (dl.abs().max(dr.abs())) * 0.5 {
                let m = (dl.abs() + dr.abs()) * 0.5;
                let (side, to) = if dl > 0.0 { ("right", &left) } else { ("left", &right) };
                edges.push(format!("shifted {} {side} of the photo: move it toward {to}", px_txt(m)));
            } else {
                if dl > tx && dr > tx {
                    edges.push(format!("too narrow: {} short on the left and {} on the right", px_txt(dl), px_txt(dr)));
                } else if dl < -tx && dr < -tx {
                    edges.push(format!("too wide: {} too far out on the left and {} on the right", px_txt(-dl), px_txt(-dr)));
                } else {
                    if dl > tx {
                        edges.push(format!("left edge {} inside the photo's: too narrow on the left ({left})", px_txt(dl)));
                    } else if dl < -tx {
                        edges.push(format!("left edge {} past the photo's: too wide on the left ({left})", px_txt(-dl)));
                    }
                    if dr > tx {
                        edges.push(format!("right edge {} inside the photo's: too narrow on the right ({right})", px_txt(dr)));
                    } else if dr < -tx {
                        edges.push(format!("right edge {} past the photo's: too wide on the right ({right})", px_txt(-dr)));
                    }
                }
            }
            if dt.abs() > ty && db.abs() > ty && dt.signum() != db.signum() && (dt + db).abs() < (dt.abs().max(db.abs())) * 0.5 {
                let m = (dt.abs() + db.abs()) * 0.5;
                let (side, to) = if dt > 0.0 { ("lower than", &up) } else { ("higher than", &down) };
                edges.push(format!("sits {} {side} the photo: move it toward {to}", px_txt(m)));
            } else {
                if dt > ty {
                    edges.push(format!("top {} below the photo's: too short, extend it up ({up})", px_txt(dt)));
                } else if dt < -ty {
                    edges.push(format!("top {} above the photo's: too tall", px_txt(-dt)));
                }
                if db > ty {
                    edges.push(format!("bottom {} above the photo's: doesn't reach down far enough ({down})", px_txt(db)));
                } else if db < -ty {
                    edges.push(format!("bottom reaches {} below the photo's", px_txt(-db)));
                }
            }
            findings.extend(edges);
        }
        // What shows instead where the photo has this region.
        let missing: Vec<usize> = a.iter().copied().filter(|&i| !in_b(i)).collect();
        let mut instead: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
        let mut empty = 0;
        for &i in &missing {
            match shot.hits[i] {
                Some(h) => {
                    let e = instead.entry(h.owner).or_default();
                    e.0 += 1;
                    if let Some(p) = part
                        && (env.behind)(i, p)
                    {
                        e.1 += 1;
                    }
                }
                None => empty += 1,
            }
        }
        let mut instead: Vec<(u32, (usize, usize))> = instead.into_iter().collect();
        instead.sort_by_key(|x| std::cmp::Reverse(x.1.0));
        for (o, (cnt, hidden)) in instead.into_iter().take(2) {
            if cnt * 10 < photo_px.max(1) {
                break;
            }
            let why = if hidden * 2 >= cnt { "it is behind that part there: move it toward the camera or bring the other part back/down" } else { "the part doesn't reach there" };
            findings.push(format!("{} of its photo pixels show `{}` instead ({why})", pct(ratio(cnt, photo_px)), name_of(o)));
        }
        if empty * 10 >= photo_px.max(1) && model_px > 0 {
            findings.push(format!("{} of its photo pixels show no voxels at all", pct(ratio(empty, photo_px))));
        }
        // Where the part spills onto other regions.
        let spill: Vec<usize> = b.iter().copied().filter(|&i| !in_a(i)).collect();
        if spill.len() * 10 >= model_px.max(1) && !spill.is_empty() {
            let mut on: BTreeMap<u16, usize> = BTreeMap::new();
            for &i in &spill {
                *on.entry(pic.label[i]).or_default() += 1;
            }
            let mut on: Vec<(u16, usize)> = on.into_iter().collect();
            on.sort_by_key(|x| std::cmp::Reverse(x.1));
            let list: Vec<String> = on.iter().take(3).map(|(l, c)| format!("`{}` {}", region_of(*l), pct(ratio(*c, model_px)))).collect();
            findings.push(format!("{} of its rendered pixels cover other regions of the photo: {}", pct(ratio(spill.len(), model_px)), list.join(", ")));
        }
    }

    // Color over shared pixels.
    let (mut de_sum, mut agree, mut photo_sum, mut model_sum) = (0.0, 0.0, Vec3::ZERO, Vec3::ZERO);
    let mut counts: HashMap<u8, usize> = HashMap::new();
    for &i in &shared {
        let h = shot.hits[i].unwrap();
        let ml = pal_lab[h.color as usize];
        let de = delta_e(ml, pic.lab[i]);
        de_sum += de;
        agree += agreement_of(de);
        photo_sum += pic.lab[i];
        model_sum += ml;
        *counts.entry(h.color).or_default() += 1;
    }
    let (mean_de, agreement) = if both == 0 { (0.0, 0.0) } else { (de_sum / both as f32, agree / both as f32) };
    if both > 0 {
        let (pm, mm) = (photo_sum / both as f32, model_sum / both as f32);
        let (pc, mc) = (pm.y.hypot(pm.z), mm.y.hypot(mm.z));
        let mut what = Vec::new();
        if mm.x - pm.x < -0.08 {
            what.push(format!("too dark (lightness {:.2} vs photo {:.2})", mm.x, pm.x));
        } else if mm.x - pm.x > 0.08 {
            what.push(format!("too light (lightness {:.2} vs photo {:.2})", mm.x, pm.x));
        }
        if pc > 0.03 && mc < pc * 0.6 {
            what.push("too gray".to_string());
        } else if mc > 0.04 && mc > pc * 1.7 + 0.01 {
            what.push("too saturated".to_string());
        }
        if pc > 0.03 && mc > 0.03 {
            let dh = (mm.z.atan2(mm.y) - pm.z.atan2(pm.y)).to_degrees();
            let dh = (dh + 540.0) % 360.0 - 180.0;
            if dh.abs() > 30.0 {
                what.push(format!("hue off by {:.0} degrees", dh.abs()));
            }
        }
        if mean_de > 12.0 || !what.is_empty() {
            let mode = counts.iter().max_by_key(|x| x.1).map(|x| *x.0).unwrap_or(1);
            let lead = if what.is_empty() { "colors differ".to_string() } else { format!("colors {}", what.join(", ")) };
            findings.push(format!(
                "{lead}: model mostly {} vs photo ~{} (mean dE {mean_de:.0}); paint_from_image repaints it",
                crate::control::hex(env.palette[mode as usize]),
                lab_hex(pm)
            ));
        }
    }

    // Depth relative to the whole scene.
    let depth_ok = global.and_then(|g| {
        let mut rel: Vec<f32> = shared.iter().filter_map(|&i| Some(shot.hits[i].unwrap().t / photo_depth(env, i)? / g)).collect();
        if rel.len() < 4 {
            return None;
        }
        let ok = rel.iter().filter(|&&r| (0.8..=1.25).contains(&r)).count() as f32 / rel.len() as f32;
        let m = median(&mut rel)?;
        if !(0.83..=1.2).contains(&m) {
            let far = m > 1.0;
            let dist = t_med.map(|t| (t - t / m).abs() * env.place.scale).unwrap_or(0.0);
            findings.push(format!(
                "sits ~{:.0}% {} the camera than the photo's depth suggests (relative to the rest of the scene): move it {} ({}) ~{dist:.0} voxels, keeping its size in the picture",
                (m - 1.0).abs() * 100.0,
                if far { "farther from" } else { "nearer to" },
                if far { "toward the camera" } else { "away from the camera" },
                if far { &back } else { &fwd },
            ));
        }
        Some(ok)
    });

    let score = if s.part.is_none() {
        0.0
    } else {
        100.0
            * match depth_ok {
                Some(d) => 0.7 * iou + 0.2 * agreement + 0.1 * d,
                None => 0.75 * iou + 0.25 * agreement,
            }
    };
    Stats {
        name: s.name.clone(),
        part: s.part.as_ref().map(|p| p.1.clone()),
        share: ratio(photo_px.max(if regionless { model_px } else { 0 }), n),
        photo_px,
        both,
        iou,
        precision,
        recall,
        mean_de,
        agreement,
        depth_ok,
        score,
        findings,
    }
}

// ---------------------------------------------------------------- images

const PANEL_BG: Rgb = [30, 30, 34];
const MAGENTA: Rgb = [235, 50, 210];
const LIME: Rgb = [60, 210, 90];
const BOTH: Rgb = [215, 215, 215];
const ORANGE: Rgb = [255, 150, 30];
const INK: Rgb = [235, 235, 235];
const YELLOW: Rgb = [255, 230, 90];

/// Shade a palette color by the face it shows, so shapes read.
fn shade(c: [u8; 4], h: &Hit) -> Rgb {
    let f = match h.axis() {
        2 => 1.0,
        1 => 0.84,
        _ => 0.7,
    };
    [(c[0] as f32 * f) as u8, (c[1] as f32 * f) as u8, (c[2] as f32 * f) as u8]
}

/// Photo | voxels through the photo camera | overlay, with region names.
pub fn diff_image(env: &Env, m: &Measure, subjects: &[Subject]) -> Canvas {
    let (pic, shot) = (env.pic, env.shot);
    let (w, h) = (pic.w as i32, pic.h as i32);
    let k = (360 / w.max(h)).max(1);
    let (pw, ph) = (w * k, h * k);
    let sc = 1;
    let gap = 8;
    let top = 7 * sc + 10;
    let stats = format!("IOU {:.2}  SCORE {:.0}", m.iou, m.score);
    let keys = [("WHITE BOTH", BOTH), ("ORANGE OTHER PART", ORANGE), ("MAGENTA MODEL ONLY", MAGENTA), ("GREEN PHOTO ONLY", LIME)];
    let legend_w = keys.iter().map(|k| text_size(k.0, sc).0 + 14).sum::<i32>() + text_size(&stats, sc).0;
    let cw = (3 * pw + 4 * gap).max(legend_w + 2 * gap);
    let chh = top + ph + 8 + 7 * sc + 8;
    let mut cv = Canvas::new(cw as u32, chh as u32, [18, 18, 20, 255].repeat((cw * chh) as usize));
    let region_part: HashMap<u16, u32> = subjects.iter().filter_map(|s| s.part.as_ref().map(|p| (s, p.0))).flat_map(|(s, p)| s.regions.iter().map(move |&r| (r, p))).collect();
    for (p, title) in ["PHOTO", "VOXELS FROM THE PHOTO CAMERA", "OVERLAY"].iter().enumerate() {
        let x0 = gap + p as i32 * (pw + gap);
        cv.rect(x0, top, pw, ph, PANEL_BG, 1.0);
        cv.text(x0, 5, title, sc, INK);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let hit = shot.hits[i];
                let color = match p {
                    0 => Some(pic.rgb[i]),
                    1 => hit.map(|hh| shade(env.palette[hh.color as usize], &hh)),
                    _ => {
                        let edge = pic.labeled && ((x + 1 < w && pic.label[i + 1] != pic.label[i]) || (y + 1 < h && pic.label[i + w as usize] != pic.label[i]));
                        let c = match (pic.on[i], hit) {
                            (true, Some(hh)) => match region_part.get(&pic.label[i]) {
                                Some(&want) if want != hh.owner => ORANGE,
                                _ => BOTH,
                            },
                            (false, Some(_)) => MAGENTA,
                            (true, None) => LIME,
                            _ => pic.rgb[i].map(|v| v / 4),
                        };
                        Some(if edge { c.map(|v| (v as f32 * 0.45) as u8) } else { c })
                    }
                };
                if let Some(c) = color {
                    cv.rect(x0 + x * k, top + y * k, k, k, c, 1.0);
                }
            }
        }
    }
    // Region names at their centroids on the overlay.
    let x0 = gap + 2 * (pw + gap);
    for s in subjects.iter().filter(|s| !s.regions.is_empty()) {
        let (mut sx, mut sy, mut c) = (0usize, 0usize, 0usize);
        for (i, l) in pic.label.iter().enumerate() {
            if s.regions.contains(l) {
                sx += i % pic.w;
                sy += i / pic.w;
                c += 1;
            }
        }
        if c == 0 {
            continue;
        }
        let label = s.name.to_uppercase();
        let (tw, th) = text_size(&label, sc);
        let (cx, cy) = ((sx / c) as i32 * k, (sy / c) as i32 * k);
        cv.text((x0 + cx - tw / 2).clamp(x0, x0 + pw - tw), (top + cy - th / 2).clamp(top, top + ph - th), &label, sc, YELLOW);
    }
    let mut x = gap;
    let y = top + ph + 8;
    for (label, color) in keys {
        cv.text(x, y, label, sc, color);
        x += text_size(label, sc).0 + 14;
    }
    cv.text(x, y, &stats, sc, INK);
    cv
}

// ---------------------------------------------------------------- painting

pub struct PaintOpts {
    pub allowed: Vec<u8>,
    pub keep: Vec<u8>,
    pub only: Option<Vec<u8>>,
    pub parts: Option<Vec<u32>>,
    /// Part to the regions it was built from: it takes colors only there.
    pub part_regions: HashMap<u32, Vec<u16>>,
    pub depth: i32,
    pub clean: u32,
}

/// What painting from the photo would change: per part, world cells and
/// their new colors; plus the visible voxels considered.
pub fn plan_paint(vol: &Volume, owners: &[u32], origin: IVec3, shot: &Shot, pic: &Pic, palette: &[[u8; 4]], o: &PaintOpts) -> (BTreeMap<u32, Vec<(IVec3, u8)>>, usize) {
    // The commonest palette color among the pixels each visible voxel
    // covers (not the mean: a voxel straddling two picture blocks takes one
    // block's color instead of a blend of both, so voxel art stays crisp).
    let labs: Vec<(u8, Vec3)> = o.allowed.iter().map(|&c| (c, oklab(palette[c as usize]))).collect();
    let nearest = |want: Vec3| labs.iter().min_by(|x, y| delta_e(x.1, want).total_cmp(&delta_e(y.1, want))).map(|b| b.0).unwrap_or(1);
    let mut acc: HashMap<u32, (HashMap<u8, f32>, Hit)> = HashMap::new();
    for (i, hit) in shot.hits.iter().enumerate() {
        let Some(h) = hit else { continue };
        if o.parts.as_ref().is_some_and(|l| !l.contains(&h.owner)) {
            continue;
        }
        let ok = match o.part_regions.get(&h.owner) {
            Some(rs) => rs.contains(&pic.label[i]),
            None => pic.on[i],
        };
        if !ok {
            continue;
        }
        let e = acc.entry(h.cell).or_insert_with(|| (HashMap::new(), *h));
        *e.0.entry(nearest(pic.lab[i])).or_default() += 1.0;
    }
    let mut chosen: HashMap<u32, u8> = acc.iter().map(|(&c, v)| (c, v.0.iter().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0))).map_or(1, |x| *x.0))).collect();
    // Majority filter over neighbouring painted voxels of the same part.
    for _ in 0..o.clean {
        let prev = chosen.clone();
        for (&cell, out) in chosen.iter_mut() {
            let p = vol.position(cell as usize);
            let owner = owners[cell as usize];
            let mut count: HashMap<u8, u32> = HashMap::new();
            let mut total = 0;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let q = p + IVec3::new(dx, dy, dz);
                        if !vol.contains(q) {
                            continue;
                        }
                        let j = vol.index(q) as u32;
                        if owners[j as usize] != owner {
                            continue;
                        }
                        if let Some(&c) = prev.get(&j) {
                            *count.entry(c).or_default() += 1;
                            total += 1;
                        }
                    }
                }
            }
            if let Some((&best, &cnt)) = count.iter().max_by_key(|x| (*x.1, std::cmp::Reverse(*x.0))) {
                if cnt >= 5 && cnt * 2 > total {
                    *out = best;
                }
            }
        }
    }
    let mut edits: BTreeMap<u32, Vec<(IVec3, u8)>> = BTreeMap::new();
    for (&cell, &best) in &chosen {
        let hit = acc[&cell].1;
        let owner = hit.owner;
        let mut p = vol.position(cell as usize);
        for _ in 0..o.depth {
            if !vol.contains(p) {
                break;
            }
            let i = vol.index(p);
            let c = vol.cells[i];
            if c == 0 || owners[i] != owner {
                break;
            }
            let skip = o.keep.contains(&c) || o.only.as_ref().is_some_and(|l| !l.contains(&c));
            if !skip && c != best {
                edits.entry(owner).or_default().push((origin + p, best));
            }
            p += hit.inward();
        }
    }
    (edits, chosen.len())
}

// ---------------------------------------------------------------- tools

pub fn tools() -> Vec<Value> {
    let camera = json!({
        "type": "object",
        "description": "Only for scenes built by hand without analyze_scene: the photo's camera. fov = vertical field of view in degrees (default 50), pitch = degrees it looks down (default 15), roll = degrees the picture is turned clockwise (default 0), range = farthest/nearest depth ratio for the depth map (default 6). Remembered for later photo tools.",
        "properties": { "fov": { "type": "number" }, "pitch": { "type": "number" }, "roll": { "type": "number" }, "range": { "type": "number" } },
    });
    let placement = json!({
        "type": "object",
        "description": "Only for scenes built by hand: where the photo camera sits in the world. offset = the camera's eye position in world voxel coordinates (it looks along +y, tilted down by pitch, so the scene should lie toward +y of it); scale = voxels per photo-space unit (the nearest depth in the photo is 1 unit; for a hand-built scene any value works, depth is compared relative to the scene). Remembered for later photo tools.",
        "properties": { "scale": { "type": "number" }, "offset": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 } },
        "required": ["offset"],
    });
    let regions = json!({ "type": "array", "items": { "type": ["string", "integer"] }, "description": "Only these regions (names or ids from analyze_scene) or parts (names); default: all" });
    vec![
        tool(
            "compare_to_image",
            "Measure the voxel scene against the photo FROM THE PHOTO'S OWN CAMERA (after analyze_scene and build_scene_from_image, or with explicit camera/placement for a hand-built scene). Raycasts every visible part through the photo camera (exact, no GPU) and lays the result over the picture. \
             Reports: the scene silhouette IoU (photo pixels that are scene, i.e. not sky/background, vs pixels where voxels show) with precision/recall and how much shows over sky; color agreement (OKLab dE, lightness counted half since photos are shaded); depth order agreement (pixel pairs in the same near/far order as the photo's depth map); and a score = 75% IoU + 25% color. \
             Then PER REGION, worst first: IoU of the region's photo pixels vs the pixels where the part built from it is the first voxel hit, color, depth relative to the scene, score = 70% IoU + 20% color + 10% depth, and concrete findings with directions in world axes and sizes in photo pixels and voxels: edges too short/wide, shifted, which part shows in front of it instead, spill onto other regions, colors too dark/gray/saturated, sitting too far/near. Regions never built and parts with no region are listed too. \
             The image is photo | flat voxel render from the photo camera | overlay (white both, orange: voxels there but from another part than the region's, magenta model only, green photo only; region names in yellow). Fix the worst region, then compare again.",
            json!({
                "regions": regions.clone(),
                "downscale": { "type": "integer", "minimum": 1, "description": "Measure at 1/downscale of the photo's size (default: long side about 400 pixels)" },
                "path": { "type": "string", "description": "Picture to compare with (default: the analyzed photo). A new picture replaces the current photo (its regions are dropped)" },
                "camera": camera.clone(),
                "placement": placement.clone(),
            }),
            &[],
        ),
        tool(
            "paint_from_image",
            "Color the scene from the photo through the photo's own camera (the perspective version of paint_from_reference): every voxel visible from the photo camera takes the commonest allowed palette color among the pixels it covers (OKLab, lightness counted half), so voxel-art blocks stay crisp; `clean` adds a majority filter for noisy photos. \
             A part built from a region takes colors only from that region's pixels, so edges don't pick up the background. Only what the camera sees is painted (use depth to paint a few voxels into the surface); hidden sides keep their colors. Each part changed is one undo step. Then compare_to_image to check.",
            json!({
                "regions": regions,
                "parts": { "type": "array", "items": { "type": ["string", "integer"] }, "description": "Only paint these parts (names or ids); default: every visible part" },
                "colors": { "type": "array", "items": { "type": ["integer", "string"] }, "description": "Palette colors to choose from (indices or \"#rrggbb\"); default: the colors the scene already uses" },
                "palette_range": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2, "description": "Or [first, last] palette indices to choose from" },
                "keep": { "type": "array", "items": { "type": ["integer", "string"] }, "description": "Colors never painted over (e.g. emissive eyes, lava you placed by hand)" },
                "only_color": { "type": "array", "items": { "type": ["integer", "string"] }, "description": "Paint only voxels that currently have one of these colors" },
                "depth": { "type": "integer", "minimum": 1, "maximum": 8, "description": "Voxels deep to paint from the visible surface, within the same part (default 1)" },
                "clean": { "type": "integer", "minimum": 0, "maximum": 4, "description": "Majority-filter passes over the chosen colors (default 0: each voxel already takes the commonest color of its pixels; 1+ smooths noisy photos)" },
                "camera": camera.clone(),
                "placement": placement.clone(),
            }),
            &[],
        ),
        tool(
            "view_from_image",
            "Point the window's camera through the photo's camera (perspective, the photo's field of view), so screenshot (default single view) and render (without frame/views) show the scene as the photo does. Use an image of the photo's aspect ratio; the reply gives width/height values. Roll can't be shown by the renderer (compare_to_image measures it exactly).",
            json!({ "camera": camera, "placement": placement }),
            &[],
        ),
    ]
}

pub fn dispatch(ctx: &mut Ctx, name: &str, args: &Value) -> Option<Result<Vec<Value>>> {
    Some(match name {
        "compare_to_image" => compare_to_image(ctx, args),
        "paint_from_image" => paint_from_image(ctx, args),
        "view_from_image" => view_from_image(ctx, args),
        _ => return None,
    })
}

/// The photo, its camera and placement, and its regions, resolved from the
/// shared state and the arguments.
struct Setup {
    path: PathBuf,
    img: Image,
    depth: Option<DepthMap>,
    notes: Vec<String>,
    cam: PhotoCam,
    place: Placement,
    labels: Vec<u16>,
    regions: Vec<Region>,
    parts: Vec<(u16, String)>,
}

const NEED: &str = "run analyze_scene and build_scene_from_image first, or pass camera {fov, pitch, roll, range} and placement {scale, offset} for a scene built by hand";

fn setup(ctx: &mut Ctx, a: &Value, need_photo: bool) -> Result<Setup> {
    let st = &mut ctx.ed.tools.photo;
    let mut notes = Vec::new();
    let mut loaded: Option<(PathBuf, Image, Option<DepthMap>)> = None;
    if let Some(p) = string(a, "path") {
        let path = PathBuf::from(p);
        if let Err(e) = load_photo(st, &path) {
            // Measure without depth rather than not at all.
            let img = load_image(&path)?;
            notes.push(format!("No depth for this picture ({e:#}); depth isn't compared."));
            st.cam = st.cam.filter(|c| c.w == img.w && c.h == img.h);
            loaded = Some((path, img, None));
        }
    }
    let (path, img, depth) = match loaded {
        Some(l) => l,
        None => match &st.photo {
            Some(ph) => (
                ph.path.clone(),
                Image { w: ph.img.w, h: ph.img.h, px: ph.img.px.clone() },
                Some(DepthMap { w: ph.depth.w, h: ph.depth.h, disp: ph.depth.disp.clone() }),
            ),
            None if need_photo => bail!("no photo yet: {NEED} (with `path` to the picture)"),
            None => (PathBuf::new(), Image { w: 0, h: 0, px: Vec::new() }, None),
        },
    };
    let (w, h) = match (&st.cam, img.w) {
        (_, w) if w > 0 => (w, img.h),
        (Some(c), _) => (c.w, c.h),
        _ => bail!("no photo yet: {NEED} (with `path` to the picture)"),
    };
    let cam = match get(a, "camera") {
        Some(c) => {
            let base = st.cam.filter(|c| c.w == w && c.h == h).unwrap_or_else(|| PhotoCam::new(w, h));
            let f = |k: &str, d: f32| num(c, k).unwrap_or(d);
            PhotoCam { w, h, fov_y: f("fov", base.fov_y).clamp(5.0, 150.0), pitch: f("pitch", base.pitch).clamp(-89.0, 89.0), roll: f("roll", base.roll), range: f("range", base.range).max(1.01) }
        }
        None => st.cam.ok_or_else(|| anyhow!("no photo camera: {NEED}"))?,
    };
    let place = match get(a, "placement") {
        Some(p) => {
            let o = get(p, "offset").and_then(Value::as_array).filter(|o| o.len() == 3).ok_or_else(|| anyhow!("placement needs offset [x, y, z]: the camera's position in world voxels"))?;
            let f = |i: usize| o[i].as_f64().unwrap_or(0.0) as f32;
            Placement { scale: num(p, "scale").unwrap_or_else(|| st.place.map_or(10.0, |p| p.scale)).max(1e-3), offset: Vec3::new(f(0), f(1), f(2)) }
        }
        None => st.place.ok_or_else(|| anyhow!("the scene isn't placed in the photo yet: {NEED}"))?,
    };
    st.cam = Some(cam);
    st.place = Some(place);
    if cam.w != img.w || cam.h != img.h {
        if need_photo {
            bail!("the photo camera is {}x{} but the picture is {}x{}; run analyze_scene again", cam.w, cam.h, img.w, img.h);
        }
    }
    let labels = if st.labels.len() == img.w * img.h { st.labels.clone() } else { Vec::new() };
    Ok(Setup { path, img, depth, notes, cam, place, labels, regions: st.regions.clone(), parts: st.parts.clone() })
}

fn region_name(r: &Region) -> String {
    r.name.clone().unwrap_or_else(|| format!("region {}", r.id))
}

/// The subjects to measure and the part to region map: parts built from
/// regions, regions not built (sky aside), and other visible parts.
fn subjects(ctx: &Ctx, s: &Setup, names: &HashMap<u32, String>, notes: &mut Vec<String>) -> (Vec<Subject>, HashMap<u32, Vec<u16>>) {
    let mut out: Vec<Subject> = Vec::new();
    let mut part_regions: HashMap<u32, Vec<u16>> = HashMap::new();
    let labeled = !s.labels.is_empty();
    if labeled {
        let mut by_part: BTreeMap<String, Vec<u16>> = BTreeMap::new();
        for (r, p) in &s.parts {
            by_part.entry(p.clone()).or_default().push(*r);
        }
        for (pname, rs) in by_part {
            let rname = rs.iter().filter_map(|&r| s.regions.iter().find(|x| x.id == r)).map(region_name).collect::<Vec<_>>().join("+");
            let name = if rname.is_empty() { pname.clone() } else { rname };
            match crate::control::find_part(ctx.scene, Some(&json!(pname))) {
                Ok(id) => {
                    part_regions.insert(id as u32, rs.clone());
                    out.push(Subject { name, part: Some((id as u32, pname)), regions: rs });
                }
                Err(_) => {
                    notes.push(format!("Part `{pname}` (built from {name}) no longer exists."));
                    out.push(Subject { name, part: None, regions: rs });
                }
            }
        }
        for r in &s.regions {
            if r.kind != RegionKind::Sky && !s.parts.iter().any(|p| p.0 == r.id) {
                out.push(Subject { name: region_name(r), part: None, regions: vec![r.id] });
            }
        }
    }
    for (&id, n) in names {
        if !part_regions.contains_key(&id) {
            out.push(Subject { name: n.clone(), part: Some((id, n.clone())), regions: Vec::new() });
        }
    }
    (out, part_regions)
}

/// Keep subjects matching the `regions` argument.
fn filter_subjects(subjects: &mut Vec<Subject>, s: &Setup, a: &Value) -> Result<()> {
    let Some(list) = get(a, "regions").and_then(Value::as_array) else { return Ok(()) };
    let mut ids: Vec<u16> = Vec::new();
    let mut words: Vec<String> = Vec::new();
    for v in list {
        match (v.as_u64(), v.as_str()) {
            (Some(n), _) => ids.push(n as u16),
            (_, Some(w)) => {
                words.push(w.to_string());
                ids.extend(s.regions.iter().filter(|r| r.name.as_deref() == Some(w)).map(|r| r.id));
            }
            _ => bail!("`regions` holds region names or ids, or part names"),
        }
    }
    subjects.retain(|x| x.regions.iter().any(|r| ids.contains(r)) || words.contains(&x.name) || x.part.as_ref().is_some_and(|p| words.contains(&p.1)));
    if subjects.is_empty() {
        bail!("no region or part matches {}", serde_json::to_string(list)?);
    }
    Ok(())
}

fn grid_size(img_w: usize, img_h: usize, ds: Option<i64>, long: usize) -> (usize, usize, f32) {
    let ds = ds.map_or_else(|| (img_w.max(img_h) as f32 / long as f32).max(1.0), |d| d.max(1) as f32);
    let (w, h) = (((img_w as f32 / ds).round() as usize).max(8), ((img_h as f32 / ds).round() as usize).max(8));
    (w, h, img_w as f32 / w as f32)
}

fn model_names(w: &crate::world::World) -> HashMap<u32, String> {
    w.models().into_iter().filter(|&m| w.visible(m)).map(|m| (m as u32, w.label(m))).collect()
}

fn compare_to_image(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let mut s = setup(ctx, a, true)?;
    let world = ctx.scene.synced_world();
    let comp = world.composite(None).ok_or_else(|| anyhow!("the scene has no visible parts"))?;
    let names = model_names(&world);
    drop(world);
    let mut notes = std::mem::take(&mut s.notes);
    let (mut subj, _) = subjects(ctx, &s, &names, &mut notes);
    filter_subjects(&mut subj, &s, a)?;
    let (gw, gh, ds) = grid_size(s.img.w, s.img.h, int(a, "downscale"), 400);
    let gcam = PhotoCam { w: gw, h: gh, ..s.cam };
    let t = std::time::Instant::now();
    let shot = raycast(&comp.volume, &comp.owners, comp.origin, &gcam, &s.place);
    let elapsed = t.elapsed();
    let sky_ids: Vec<u16> = s.regions.iter().filter(|r| r.kind == RegionKind::Sky).map(|r| r.id).collect();
    let pic = Pic::new(&s.img, s.depth.as_ref(), &s.labels, &sky_ids, gw, gh);
    let region_names: HashMap<u16, String> = s.regions.iter().map(|r| (r.id, region_name(r))).collect();
    let behind = |i: usize, owner: u32| {
        let (o, d) = pixel_ray(&gcam, &s.place, comp.origin, i);
        cast(&comp.volume, &comp.owners, o, d, Some(owner)).is_some()
    };
    let palette = ctx.scene.palette.clone();
    let env = Env { pic: &pic, shot: &shot, palette: &palette, cam: &gcam, place: &s.place, names: &names, region_names: &region_names, ds, behind: &behind };
    let m = measure(&env, &subj);

    let file = s.path.file_name().map_or_else(|| s.path.display().to_string(), |f| f.to_string_lossy().into_owned());
    let mut out = vec![format!(
        "compare_to_image `{file}` ({}x{}) through the photo camera (fov {:.0}, pitch {:.0}, roll {:.0}; eye at world [{:.0}, {:.0}, {:.0}], {:.1} voxels per photo unit), measured at {gw}x{gh} (1 px here = {ds:.1} photo px; raycast {elapsed:.0?}).",
        s.img.w, s.img.h, s.cam.fov_y, s.cam.pitch, s.cam.roll, s.place.offset.x, s.place.offset.y, s.place.offset.z, s.place.scale
    )];
    if !pic.labeled {
        out.push("No regions (analyze_scene not run): the whole picture minus any plain background counts as scene, and parts are measured only for where they land and their colors.".to_string());
    }
    out.extend(notes);
    let total = (gw * gh) as f32;
    out.push(format!(
        "Scene silhouette IoU {} (precision {}: rendered pixels on the photo's scene; recall {}: photo scene covered). Both {}, model-only {} (magenta), photo-only {} (green) of the picture; voxels over sky/background {}.",
        pct(m.iou),
        pct(m.precision),
        pct(m.recall),
        pct(m.both as f32 / total),
        pct(m.model_only as f32 / total),
        pct(m.photo_only as f32 / total),
        pct(m.sky_hits as f32 / total)
    ));
    out.push(format!("Color: mean dE {:.1}, agreement {} (dE 0 = same, ~10 = clearly different shade, 25+ = different color).", m.mean_de, pct(m.agreement)));
    match m.order {
        Some(o) => out.push(format!("Depth order: {} of pixel pairs are in the same near/far order as the photo's depth map (100% = layout in depth matches).", pct(o))),
        None if pic.disp.is_none() => {}
        None => out.push("Depth order: too few shared pixels to judge.".to_string()),
    }
    out.push(format!("Score {:.0}/100 = 75% x IoU {:.2} + 25% x color agreement {:.2}.", m.score, m.iou, m.agreement));
    // Parts nothing in the picture shows (completed hidden floor, backs):
    // fine, and not worth a score.
    let (unseen, ranked): (Vec<&Stats>, Vec<&Stats>) = m.subjects.iter().partition(|st| st.photo_px == 0 && st.part.is_some() && st.share == 0.0);
    if !unseen.is_empty() {
        out.push(format!("Not visible from the photo camera (hidden geometry, not scored): {}.", unseen.iter().map(|st| format!("`{}`", st.name)).collect::<Vec<_>>().join(", ")));
    }
    if !ranked.is_empty() {
        out.push("By region, worst first (score = 70% IoU + 20% color + 10% depth; parts with no region: share of their pixels on the scene instead of IoU):".to_string());
        for (k, st) in ranked.iter().enumerate() {
            let part = match &st.part {
                Some(p) if *p != st.name => format!(" (part `{p}`)"),
                Some(_) => String::new(),
                None => " (no part)".to_string(),
            };
            let depth = st.depth_ok.map_or(String::new(), |d| format!(", depth ok {}", pct(d)));
            let shape = if st.photo_px > 0 { format!("IoU {} (precision {}, recall {})", pct(st.iou), pct(st.precision), pct(st.recall)) } else { format!("on scene {}", pct(st.precision)) };
            let color = if st.both > 0 { format!(", color dE {:.0} (agreement {})", st.mean_de, pct(st.agreement)) } else { String::new() };
            out.push(format!("  {}. {}{part}, {} of the picture: score {:.0}, {shape}{color}{depth}", k + 1, st.name, pct(st.share), st.score));
            out.extend(st.findings.iter().map(|f| format!("     - {f}")));
        }
    }
    out.push("Next: fix the worst region (edit its part), paint_from_image for colors, view_from_image to look through the photo camera, then compare_to_image again.".to_string());
    let img = diff_image(&env, &m, &subj);
    Ok(vec![crate::control::image(img.w, img.h, &img.px)?, text(out.join("\n"))])
}

fn color_set(ctx: &Ctx, a: &Value, key: &str) -> Result<Option<Vec<u8>>> {
    let Some(list) = get(a, key) else { return Ok(None) };
    let list = list.as_array().ok_or_else(|| anyhow!("`{key}` is a list of colors"))?;
    list.iter().map(|c| crate::control::color(ctx.scene, c)).collect::<Result<Vec<u8>>>().map(Some)
}

fn paint_from_image(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let mut s = setup(ctx, a, true)?;
    let prev = ctx.scene.editing();
    let world = ctx.scene.synced_world();
    let comp = world.composite(None).ok_or_else(|| anyhow!("the scene has no visible parts"))?;
    let names = model_names(&world);
    let tilted: Vec<u32> = names.keys().copied().filter(|&id| world.tilted(id as usize)).collect();
    drop(world);
    let mut notes = std::mem::take(&mut s.notes);
    let (mut subj, part_regions) = subjects(ctx, &s, &names, &mut notes);
    let filtered = get(a, "regions").is_some();
    filter_subjects(&mut subj, &s, a)?;

    let palette = ctx.scene.palette.clone();
    let mut allowed: Vec<u8> = match (color_set(ctx, a, "colors")?, get(a, "palette_range").and_then(Value::as_array)) {
        (Some(c), _) => c,
        (None, Some(r)) if r.len() == 2 => {
            let (lo, hi) = (r[0].as_u64().unwrap_or(1).clamp(1, 255) as u8, r[1].as_u64().unwrap_or(255).clamp(1, 255) as u8);
            (lo.min(hi)..=lo.max(hi)).collect()
        }
        _ => {
            let mut used = [false; 256];
            comp.volume.cells.iter().for_each(|&c| used[c as usize] = true);
            (1..=255u8).filter(|&c| used[c as usize]).collect()
        }
    };
    let keep = color_set(ctx, a, "keep")?.unwrap_or_default();
    allowed.retain(|c| !keep.contains(c));
    if allowed.is_empty() {
        bail!("no colors to paint with; pass `colors` or `palette_range`");
    }
    let mut parts: Option<Vec<u32>> = match get(a, "parts").and_then(Value::as_array) {
        Some(list) => Some(list.iter().map(|p| crate::control::find_part(ctx.scene, Some(p)).map(|id| id as u32)).collect::<Result<_>>()?),
        None => None,
    };
    if filtered {
        let from_regions: Vec<u32> = subj.iter().filter_map(|x| x.part.as_ref().map(|p| p.0)).collect();
        parts = Some(match parts {
            Some(p) => p.into_iter().filter(|id| from_regions.contains(id)).collect(),
            None => from_regions,
        });
    }
    let mut skipped_tilted = Vec::new();
    let parts = {
        let mut list = parts.unwrap_or_else(|| names.keys().copied().collect());
        list.retain(|id| {
            let t = tilted.contains(id);
            if t {
                skipped_tilted.push(names[id].clone());
            }
            !t
        });
        list
    };
    let opts = PaintOpts {
        allowed: allowed.clone(),
        keep,
        only: color_set(ctx, a, "only_color")?,
        parts: Some(parts),
        part_regions,
        depth: int(a, "depth").unwrap_or(1).clamp(1, 8) as i32,
        clean: int(a, "clean").unwrap_or(0).clamp(0, 4) as u32,
    };
    // Finer than measuring, so small voxels far away still get samples.
    let (gw, gh, _) = grid_size(s.img.w, s.img.h, None, 900);
    let gcam = PhotoCam { w: gw, h: gh, ..s.cam };
    let shot = raycast(&comp.volume, &comp.owners, comp.origin, &gcam, &s.place);
    let sky_ids: Vec<u16> = s.regions.iter().filter(|r| r.kind == RegionKind::Sky).map(|r| r.id).collect();
    let pic = Pic::new(&s.img, s.depth.as_ref(), &s.labels, &sky_ids, gw, gh);
    let (edits, visible) = plan_paint(&comp.volume, &comp.owners, comp.origin, &shot, &pic, &palette, &opts);

    let mut lines = Vec::new();
    let mut total = 0;
    for (id, cells) in &edits {
        crate::control::focus_part(ctx, Some(&json!(*id)))?;
        let origin = ctx.scene.origin;
        let mut new = ctx.scene.volume.clone();
        let mut n = 0;
        for &(p, c) in cells {
            let l = p - origin;
            if new.contains(l) {
                new.set_index(new.index(l), c);
                n += 1;
            }
        }
        crate::control::apply(ctx, new);
        total += n;
        lines.push(format!("`{}` {n}", ctx.scene.world.label(*id as usize)));
    }
    if ctx.scene.editing() != prev {
        crate::app::set_mode(ctx.scene, ctx.ed, prev);
        crate::app::sync_volume(ctx.r, ctx.scene, &mut ctx.ed.editor);
    }
    let file = s.path.file_name().map_or_else(|| s.path.display().to_string(), |f| f.to_string_lossy().into_owned());
    let mut out = format!("Painted {total} voxels from `{file}` through the photo camera ({visible} visible voxels sampled at {gw}x{gh}), choosing among {} colors.", allowed.len());
    if !lines.is_empty() {
        out.push_str(&format!("\nPer part: {}.", lines.join(", ")));
    }
    if !skipped_tilted.is_empty() {
        out.push_str(&format!("\nSkipped freely rotated parts (their cells don't line up with the world grid): {}.", skipped_tilted.join(", ")));
    }
    for n in notes {
        out.push('\n');
        out.push_str(&n);
    }
    out.push_str("\nNext: compare_to_image to check color agreement; shade_edges / vary_colors for depth.");
    Ok(vec![text(out)])
}

fn view_from_image(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let s = setup(ctx, a, false)?;
    let mut cam = s.cam.render_camera(&s.place);
    // The renderer's coordinates start at the edited volume's cell 0.
    cam.target -= ctx.scene.origin.as_vec3();
    ctx.r.set_camera(cam);
    ctx.r.settings.fov = s.cam.fov_y;
    ctx.r.settings.projection = crate::scene::Projection::Perspective;
    ctx.r.reset();
    let (w, h) = (s.cam.w.max(1) as f32, s.cam.h.max(1) as f32);
    let size = |long: f32| if w >= h { (long, (long * h / w).round()) } else { ((long * w / h).round(), long) };
    let ((sw, sh), (rw, rh)) = (size(800.0), size(960.0));
    let mut out = format!(
        "Camera set to the photo's view: eye at world [{:.0}, {:.0}, {:.0}], pitch {:.0} down, vertical fov {:.0}, perspective. The photo is {}x{} (aspect {:.3}): use screenshot {{\"width\": {sw}, \"height\": {sh}}} (no views: the current camera) or render {{\"width\": {rw}, \"height\": {rh}}} (no frame/views) so the framing matches it.",
        s.place.offset.x, s.place.offset.y, s.place.offset.z, s.cam.pitch, s.cam.fov_y, s.cam.w, s.cam.h, w / h
    );
    if s.cam.roll.abs() > 0.5 {
        out.push_str(&format!(" The photo is rolled {:.1} degrees, which the renderer can't show; compare_to_image measures it exactly.", s.cam.roll));
    }
    out.push_str(" Orbiting or framing in the window moves away from it; call view_from_image again to come back.");
    Ok(vec![text(out)])
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKY: [u8; 4] = [120, 160, 220, 255];

    fn palette() -> Vec<[u8; 4]> {
        let mut p = vec![[0u8, 0, 0, 255]; 256];
        p[1] = [90, 80, 70, 255]; // floor
        p[2] = [180, 40, 40, 255]; // knight red
        p[3] = [40, 90, 200, 255]; // blue
        p[4] = [230, 220, 200, 255]; // bone
        p
    }

    /// A floor slab (owner 1) with a box "knight" (owner 2) standing on it,
    /// the knight `shift` voxels toward +x.
    fn scene(shift: i32, knight: u8) -> (Volume, Vec<u32>) {
        let mut v = Volume::new(IVec3::new(48, 48, 32));
        let mut owners = vec![0u32; v.cells.len()];
        for z in 0..2 {
            for y in 0..48 {
                for x in 0..48 {
                    let p = IVec3::new(x, y, z);
                    v.set(p, 1);
                    owners[v.index(p)] = 1;
                }
            }
        }
        for z in 2..20 {
            for y in 20..26 {
                for x in 20 + shift..28 + shift {
                    let p = IVec3::new(x, y, z);
                    // A bone-colored chest band on the knight.
                    v.set(p, if (12..15).contains(&z) && knight == 2 { 4 } else { knight });
                    owners[v.index(p)] = 2;
                }
            }
        }
        (v, owners)
    }

    fn camera() -> (PhotoCam, Placement) {
        (PhotoCam { w: 160, h: 120, fov_y: 50.0, pitch: 20.0, roll: 0.0, range: 12.0 }, Placement { scale: 8.0, offset: Vec3::new(24.0, -24.0, 22.0) })
    }

    /// The scene rendered as a "photo": flat colors, regions per owner
    /// (3 = sky), and exact depth.
    fn photo(v: &Volume, owners: &[u32], cam: &PhotoCam, place: &Placement) -> (Image, Vec<u16>, DepthMap) {
        let shot = raycast(v, owners, IVec3::ZERO, cam, place);
        let pal = palette();
        let px = shot.hits.iter().map(|h| h.map_or(SKY, |h| pal[h.color as usize])).collect();
        let labels = shot.hits.iter().map(|h| h.map_or(3, |h| h.owner as u16)).collect();
        let far = cam.range;
        let disp = shot.hits.iter().map(|h| h.map_or(0.0, |h| ((1.0 / h.t - 1.0 / far) / (1.0 - 1.0 / far)).clamp(0.0, 1.0))).collect();
        (Image { w: cam.w, h: cam.h, px }, labels, DepthMap { w: cam.w, h: cam.h, disp })
    }

    fn subjects() -> Vec<Subject> {
        vec![
            Subject { name: "floor".into(), part: Some((1, "floor".into())), regions: vec![1] },
            Subject { name: "knight".into(), part: Some((2, "knight".into())), regions: vec![2] },
        ]
    }

    fn run(v: &Volume, owners: &[u32], img: &Image, labels: &[u16], depth: &DepthMap) -> Measure {
        let (cam, place) = camera();
        let shot = raycast(v, owners, IVec3::ZERO, &cam, &place);
        let pic = Pic::new(img, Some(depth), labels, &[3], cam.w, cam.h);
        let names: HashMap<u32, String> = [(1, "floor".to_string()), (2, "knight".to_string())].into();
        let rn: HashMap<u16, String> = [(1, "floor".to_string()), (2, "knight".to_string()), (3, "sky".to_string())].into();
        let behind = |i: usize, o: u32| {
            let (ro, d) = pixel_ray(&cam, &place, IVec3::ZERO, i);
            cast(v, owners, ro, d, Some(o)).is_some()
        };
        let pal = palette();
        let env = Env { pic: &pic, shot: &shot, palette: &pal, cam: &cam, place: &place, names: &names, region_names: &rn, ds: 1.0, behind: &behind };
        let m = measure(&env, &subjects());
        let img = diff_image(&env, &m, &subjects());
        assert!(img.w > 0);
        m
    }

    #[test]
    fn cast_finds_the_first_voxel() {
        let (v, owners) = scene(0, 2);
        // Straight down onto the floor from above.
        let h = cast(&v, &owners, Vec3::new(5.5, 5.5, 40.0), Vec3::new(0.0, 0.0, -1.0), None).unwrap();
        assert_eq!((h.color, h.owner), (1, 1));
        assert!((h.t - 38.0).abs() < 1e-4, "{}", h.t);
        assert_eq!(h.inward(), IVec3::new(0, 0, -1));
        // Horizontally at the knight from -y: its front face at y = 20.
        let h = cast(&v, &owners, Vec3::new(24.5, -10.0, 10.5), Vec3::Y, None).unwrap();
        assert_eq!((h.owner, h.t), (2, 30.0));
        assert_eq!(h.inward(), IVec3::Y);
        // Passing through the knight to the floor behind it isn't possible
        // horizontally, but `only` skips other owners.
        assert!(cast(&v, &owners, Vec3::new(24.5, -10.0, 10.5), Vec3::Y, Some(1)).is_none());
        let h = cast(&v, &owners, Vec3::new(24.5, -10.0, 30.0), Vec3::new(0.0, 1.0, -0.5), Some(1)).unwrap();
        assert_eq!(h.owner, 1);
        // Missing the box entirely.
        assert!(cast(&v, &owners, Vec3::new(-5.0, -5.0, 40.0), Vec3::new(-1.0, 0.0, 0.0), None).is_none());
    }

    #[test]
    fn identical_scene_scores_100() {
        let (v, owners) = scene(0, 2);
        let (cam, place) = camera();
        let (img, labels, depth) = photo(&v, &owners, &cam, &place);
        let m = run(&v, &owners, &img, &labels, &depth);
        assert!(m.iou > 0.999 && m.score > 99.0, "iou {} score {}", m.iou, m.score);
        assert!(m.order.unwrap() > 0.99);
        for s in &m.subjects {
            assert!(s.score > 99.0 && s.findings.is_empty(), "{}: {} {:?}", s.name, s.score, s.findings);
        }
    }

    #[test]
    fn shifted_part_is_named_with_direction() {
        let (v, owners) = scene(0, 2);
        let (cam, place) = camera();
        let (img, labels, depth) = photo(&v, &owners, &cam, &place);
        let (v2, o2) = scene(5, 2);
        let m = run(&v2, &o2, &img, &labels, &depth);
        assert!(m.score < 99.0);
        let worst = &m.subjects[0];
        assert_eq!(worst.name, "knight");
        assert!(worst.score < 80.0, "{}", worst.score);
        let all = worst.findings.join("\n");
        assert!(all.contains("shifted") && all.contains("right of the photo") && all.contains("toward -x"), "{all}");
        assert!(all.contains("voxels"), "{all}");
    }

    #[test]
    fn short_part_and_wrong_color() {
        let (v, owners) = scene(0, 2);
        let (cam, place) = camera();
        let (img, labels, depth) = photo(&v, &owners, &cam, &place);
        // Knight cut down to 10 tall and blue.
        let (mut v2, o2) = scene(0, 3);
        for z in 12..20 {
            for y in 20..26 {
                for x in 20..28 {
                    v2.set(IVec3::new(x, y, z), 0);
                }
            }
        }
        let m = run(&v2, &o2, &img, &labels, &depth);
        let worst = &m.subjects[0];
        assert_eq!(worst.name, "knight");
        let all = worst.findings.join("\n");
        assert!(all.contains("fewer pixels"), "{all}");
        assert!(all.contains("too short") && all.contains("+z"), "{all}");
        assert!(all.contains("hue off") || all.contains("colors"), "{all}");
    }

    #[test]
    fn hidden_part_names_the_occluder() {
        let (v, owners) = scene(0, 2);
        let (cam, place) = camera();
        let (img, labels, depth) = photo(&v, &owners, &cam, &place);
        // A wall of floor-owned voxels in front of the knight.
        let (mut v2, mut o2) = scene(0, 2);
        for z in 2..14 {
            for x in 16..32 {
                let p = IVec3::new(x, 10, z);
                v2.set(p, 1);
                o2[v2.index(p)] = 1;
            }
        }
        let m = run(&v2, &o2, &img, &labels, &depth);
        let k = m.subjects.iter().find(|s| s.name == "knight").unwrap();
        let all = k.findings.join("\n");
        assert!(all.contains("show `floor` instead") && all.contains("behind that part"), "{all}");
        assert!(!all.contains("reach down"), "the hidden bottom is not a shape error: {all}");
    }

    #[test]
    fn paint_takes_the_photo_colors() {
        let (v, owners) = scene(0, 2);
        let (cam, place) = camera();
        let (img, labels, depth) = photo(&v, &owners, &cam, &place);
        // Same shape, knight all blue.
        let (v2, o2) = scene(0, 3);
        let shot = raycast(&v2, &o2, IVec3::ZERO, &cam, &place);
        let pic = Pic::new(&img, Some(&depth), &labels, &[3], cam.w, cam.h);
        let opts = PaintOpts {
            allowed: vec![1, 2, 3, 4],
            keep: vec![],
            only: None,
            parts: None,
            part_regions: [(1, vec![1]), (2, vec![2])].into(),
            depth: 1,
            clean: 1,
        };
        let (edits, visible) = plan_paint(&v2, &o2, IVec3::ZERO, &shot, &pic, &palette(), &opts);
        assert!(visible > 100);
        let knight = &edits[&2];
        assert!(!knight.is_empty() && !edits.contains_key(&1), "{:?}", edits.keys());
        // Every repainted knight voxel became red or bone, matching the photo by height.
        for &(p, c) in knight {
            let want = if (12..15).contains(&p.z) { 4 } else { 2 };
            assert!(c == want || (11..16).contains(&p.z), "{p} -> {c}");
            assert!(p.y == 20 || p.z == 19 || p.x == 20 || p.x == 27, "only the visible surface: {p}");
        }
        let red = knight.iter().filter(|e| e.1 == 2).count();
        assert!(red * 2 > knight.len());
    }

    #[test]
    fn background_flood_without_labels() {
        let (v, owners) = scene(0, 2);
        let (cam, place) = camera();
        let (img, _, _) = photo(&v, &owners, &cam, &place);
        // The floor runs off the bottom edge: no backdrop, all of it counts.
        assert!(Pic::new(&img, None, &[], &[], cam.w, cam.h).on.iter().all(|&o| o));
        let mut img = img;
        // A plain backdrop on every side: the floor mustn't touch the edges.
        for (i, p) in img.px.iter_mut().enumerate() {
            if i % cam.w < 4 || i % cam.w >= cam.w - 4 || i / cam.w >= cam.h - 4 {
                *p = SKY;
            }
        }
        let pic = Pic::new(&img, None, &[], &[], cam.w, cam.h);
        let sky = img.px.iter().filter(|p| **p == SKY).count();
        let off = pic.on.iter().filter(|o| !**o).count();
        assert!(sky > 0 && (off as i64 - sky as i64).abs() < 5, "{off} vs {sky}");
    }

    #[test]
    fn raycast_is_fast() {
        let mut v = Volume::new(IVec3::splat(256));
        for z in 0..256 {
            for y in 0..256 {
                for x in 0..256 {
                    if z < 4 || ((x - 128) * (x - 128) + (y - 160) * (y - 160) < 400 && z < 120) {
                        v.set(IVec3::new(x, y, z), 1);
                    }
                }
            }
        }
        let owners = vec![1u32; v.cells.len()];
        let cam = PhotoCam { w: 400, h: 300, fov_y: 50.0, pitch: 25.0, roll: 0.0, range: 6.0 };
        let place = Placement { scale: 60.0, offset: Vec3::new(128.0, -60.0, 140.0) };
        let t = std::time::Instant::now();
        let shot = raycast(&v, &owners, IVec3::ZERO, &cam, &place);
        let dt = t.elapsed();
        assert!(shot.hits.iter().filter(|h| h.is_some()).count() > 10_000);
        assert!(dt.as_secs_f32() < 1.0, "{dt:?}");
    }
}
