//! build_scene_from_image: a picture's regions to parts. Every pixel of a
//! region is lifted into photo space with the camera and its depth, placed
//! in the world, and voxelized as a surface (neighboring pixels on the same
//! surface are joined, so there are no holes). What nearer regions hide is
//! completed, each region gets a back (relief, solid, mirror) or is filled
//! down to the floor (ground), and colors come from a palette taken from
//! the picture, with glowing colors made emissive.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use glam::{IVec3, Vec3};
use serde_json::{Value, json};

use super::{PhotoCam, Placement, Region, RegionKind, State, load_photo};
use crate::control::surface::oklab;
use crate::control::view::draw::Canvas;
use crate::control::{Ctx, boolean, get, image, int, num, string, text, tool};
use crate::scene::{MaterialKind, Volume};

const DESCRIPTION: &str = "Turn a picture of a whole scene (photo, painting, render, voxel art: rooms, streets, \
landscapes, dungeons, a character in its setting) into voxel parts seen from the picture's own camera. \
Each region of the picture is lifted to 3D with monocular depth and becomes its own part (ground regions \
are filled down to z=0 as solid floor, objects get a plausible back, backdrops a thin relief), the parts of \
regions hidden behind nearer things are completed, and colors come from a palette taken from the picture \
(glowing colors such as lava, crystals or eyes become emissive). Regions come from analyze_scene when it \
ran; otherwise pass `polygons` you trace on the picture (pixel coordinates; later polygons draw over \
earlier ones; what no polygon covers becomes `rest`), else the whole picture is one relief. Background, fog \
and light are set from the picture and the render camera is set to the photo's camera, so render / \
screenshot at the photo's aspect ratio show the same view. One undo step; building again replaces the \
previous build. Then: render to check, look from a 3/4 orbit, rebuild with fill / detail / size changes, \
refine the hero part by hand, and compare_to_image from the photo camera.";

pub fn tools() -> Vec<Value> {
    let region = json!({ "type": ["string", "integer"], "description": "Region name or id" });
    vec![tool(
        "build_scene_from_image",
        DESCRIPTION,
        json!({
            "path": { "type": "string", "description": "Picture file (PNG/JPEG); default: the photo already loaded by analyze_scene or the last build" },
            "size": { "type": "integer", "description": "Voxels across the scene's widest horizontal extent, max 800. Default: from the main object. Voxel art (a block grid in the picture) is ALWAYS matched one picture block = one voxel; for photos the main object gets about 80 voxels of height. Larger = more detail everywhere" },
            "block_pixels": { "type": "number", "description": "Voxel art: pixels per block of the main object, if the measured block size is wrong (see the report)" },
            "regions": { "type": "array", "items": region, "description": "Regions to build (default: every region except sky)" },
            "polygons": { "type": "array", "description": "Standalone region outlines (replace any analysis): [{name, kind: object|ground|backdrop|sky, points: [[x, y], ...]}] in picture pixels (or 0..1 fractions). Draw big areas first (ground, walls), then things in front (the character) — later polygons win", "items": { "type": "object" } },
            "rest": { "type": "string", "enum": ["backdrop", "object", "ground", "sky", "none"], "description": "With polygons: what pixels no polygon covers become (default backdrop, built as region `rest`; sky or none = not built)" },
            "fill": { "description": "How hidden geometry is made: one mode for all regions, or [{region, mode, thickness?}]. Modes: relief (a shell `thickness` voxels deep behind the visible surface), solid (rounded extrusion as thick as the region is wide), mirror (symmetric front/back about the object's mid-depth: characters, statues, vehicles, trees), ground (filled down to z=0). Defaults: ground→ground, object→solid, backdrop→relief 2" },
            "detail": { "type": "array", "items": { "type": "object" }, "description": "[{region, scale}]: voxel density per region, 1 = full (default), 0.5 = 2x2x2 blocks (chunkier far scenery)" },
            "colors": { "type": "integer", "description": "Palette colors to make from the picture (default 64, 4..160)" },
            "palette_range": { "type": "array", "items": { "type": "integer" }, "description": "[first, last] palette slots to write the colors into (default: free slots)" },
            "fov": { "type": "number", "description": "Camera vertical field of view in degrees (default: analysis, else 50)" },
            "pitch": { "type": "number", "description": "Degrees the camera looks down (default: analysis, else fitted to the ground region, else 15)" },
            "roll": { "type": "number", "description": "Degrees the picture is rotated clockwise" },
            "range": { "type": "number", "description": "Farthest depth / nearest depth in the picture (default: analysis, else 6). Lower flattens the scene, higher stretches it deep" },
            "atmosphere": { "type": "boolean", "description": "Set background, fog and light from the picture (default true)" },
            "replace": { "type": "boolean", "description": "Delete the parts of the previous build first (default true)" }
        }),
        &[],
    )]
}

pub fn dispatch(ctx: &mut Ctx, name: &str, args: &Value) -> Option<Result<Vec<Value>>> {
    match name {
        "build_scene_from_image" => Some(build_scene(ctx, args)),
        _ => None,
    }
}

// ---------------------------------------------------------------- plan

/// How the hidden part of a region is made.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fill {
    /// A shell this many voxels deep behind the visible surface.
    Relief(i32),
    /// Rounded extrusion backward, as thick as the region is locally wide.
    Solid,
    /// Front and back symmetric about the object's mid-depth.
    Mirror,
    /// Every column filled down to z = 0.
    Ground,
}

impl Fill {
    fn parse(s: &str, thickness: Option<i64>) -> Result<Fill> {
        Ok(match s {
            "relief" => Fill::Relief(thickness.unwrap_or(2).clamp(1, 64) as i32),
            "solid" => Fill::Solid,
            "mirror" => Fill::Mirror,
            "ground" => Fill::Ground,
            s => bail!("unknown fill {s:?}; use relief, solid, mirror or ground"),
        })
    }

    fn default_for(kind: RegionKind) -> Fill {
        match kind {
            RegionKind::Ground => Fill::Ground,
            RegionKind::Object => Fill::Solid,
            RegionKind::Backdrop | RegionKind::Sky => Fill::Relief(2),
        }
    }

    fn label(self) -> String {
        match self {
            Fill::Relief(n) => format!("relief {n}"),
            Fill::Solid => "solid".into(),
            Fill::Mirror => "mirror".into(),
            Fill::Ground => "ground".into(),
        }
    }
}

/// One region to build.
struct Plan {
    id: u16,
    name: String,
    kind: RegionKind,
    fill: Fill,
    /// Voxels per block side (1 = full detail).
    block: i32,
}

fn region_name(r: &Region) -> String {
    match &r.name {
        Some(n) if !n.trim().is_empty() => n.trim().to_string(),
        _ if r.kind == RegionKind::Ground => "ground".into(),
        _ => format!("region_{}", r.id),
    }
}

/// A region argument (id, name or `region_<id>`) to its id.
fn find_region(regions: &[Region], v: &Value) -> Result<u16> {
    if let Some(id) = v.as_u64() {
        return regions.iter().find(|r| r.id as u64 == id).map(|r| r.id).ok_or_else(|| anyhow!("no region {id}"));
    }
    let key = v.as_str().context("a region is a name or an id")?.trim().to_lowercase();
    regions
        .iter()
        .find(|r| region_name(r).to_lowercase() == key || format!("region_{}", r.id) == key)
        .map(|r| r.id)
        .ok_or_else(|| anyhow!("no region {key:?}; have {}", regions.iter().map(region_name).collect::<Vec<_>>().join(", ")))
}

fn plans(regions: &[Region], a: &Value) -> Result<Vec<Plan>> {
    let ids: Vec<u16> = match get(a, "regions").and_then(Value::as_array) {
        Some(list) => list.iter().map(|v| find_region(regions, v)).collect::<Result<_>>()?,
        None => regions.iter().filter(|r| r.kind != RegionKind::Sky && r.pixels >= 16).map(|r| r.id).collect(),
    };
    let mut out: Vec<Plan> = Vec::new();
    for id in ids {
        if out.iter().any(|p| p.id == id) {
            continue;
        }
        let r = regions.iter().find(|r| r.id == id).expect("resolved");
        out.push(Plan { id, name: region_name(r), kind: r.kind, fill: Fill::default_for(r.kind), block: 1 });
    }
    match get(a, "fill") {
        Some(Value::String(s)) => {
            let f = Fill::parse(s, None)?;
            out.iter_mut().for_each(|p| p.fill = f);
        }
        Some(Value::Array(list)) => {
            for item in list {
                let id = find_region(regions, item.get("region").context("fill items are {region, mode, thickness?}")?)?;
                let f = Fill::parse(item.get("mode").and_then(Value::as_str).context("fill item needs `mode`")?, item.get("thickness").and_then(Value::as_i64))?;
                out.iter_mut().filter(|p| p.id == id).for_each(|p| p.fill = f);
            }
        }
        Some(Value::Object(map)) => {
            for (k, v) in map {
                let id = find_region(regions, &json!(k))?;
                let f = Fill::parse(v.as_str().context("fill values are mode names")?, None)?;
                out.iter_mut().filter(|p| p.id == id).for_each(|p| p.fill = f);
            }
        }
        Some(_) => bail!("`fill` is a mode name or [{{region, mode, thickness?}}]"),
        None => {}
    }
    for item in get(a, "detail").and_then(Value::as_array).into_iter().flatten() {
        let id = find_region(regions, item.get("region").context("detail items are {region, scale}")?)?;
        let s = item.get("scale").and_then(Value::as_f64).context("detail item needs `scale`")?.clamp(0.1, 1.0);
        out.iter_mut().filter(|p| p.id == id).for_each(|p| p.block = (1.0 / s).round().clamp(1.0, 8.0) as i32);
    }
    Ok(out)
}

// ---------------------------------------------------------------- regions

/// Region outlines to a label image; later polygons draw over earlier ones
/// and uncovered pixels become `rest` (unless `rest` is None).
fn rasterize(w: usize, h: usize, polys: &[Value], rest: Option<RegionKind>) -> Result<(Vec<u16>, Vec<Region>)> {
    let mut labels = vec![0u16; w * h];
    let mut regions = Vec::new();
    for (k, p) in polys.iter().enumerate() {
        let id = k as u16 + 1;
        let kind = match p.get("kind").and_then(Value::as_str) {
            Some(s) => RegionKind::parse(s).ok_or_else(|| anyhow!("polygon kind {s:?}; use object, ground, backdrop or sky"))?,
            None => RegionKind::Object,
        };
        let name = p.get("name").and_then(Value::as_str).map(str::to_string);
        let pts: Vec<(f32, f32)> = p
            .get("points")
            .and_then(Value::as_array)
            .context("each polygon needs `points`: [[x, y], ...]")?
            .iter()
            .map(|q| {
                let q = q.as_array().filter(|q| q.len() == 2).context("points are [x, y]")?;
                Ok((q[0].as_f64().context("x")? as f32, q[1].as_f64().context("y")? as f32))
            })
            .collect::<Result<_>>()?;
        if pts.len() < 3 {
            bail!("polygon {} needs at least 3 points", name.as_deref().unwrap_or("?"));
        }
        let unit = pts.iter().all(|&(x, y)| (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
        let pts: Vec<(f32, f32)> = if unit { pts.iter().map(|&(x, y)| (x * w as f32, y * h as f32)).collect() } else { pts };
        fill_polygon(&mut labels, w, h, &pts, id);
        regions.push(Region { id, name, kind, bbox: [0; 4], pixels: 0 });
    }
    if let Some(kind) = rest {
        if labels.contains(&0) {
            let id = regions.len() as u16 + 1;
            labels.iter_mut().filter(|l| **l == 0).for_each(|l| *l = id);
            regions.push(Region { id, name: Some("rest".into()), kind, bbox: [0; 4], pixels: 0 });
        }
    }
    measure(&labels, w, &mut regions);
    regions.retain(|r| r.pixels > 0);
    Ok((labels, regions))
}

/// Even-odd scanline fill of pixel centers inside the polygon.
fn fill_polygon(labels: &mut [u16], w: usize, h: usize, pts: &[(f32, f32)], id: u16) {
    let mut xs = Vec::new();
    for y in 0..h {
        let yc = y as f32 + 0.5;
        xs.clear();
        for i in 0..pts.len() {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            if (a.1 <= yc) != (b.1 <= yc) {
                xs.push(a.0 + (yc - a.1) / (b.1 - a.1) * (b.0 - a.0));
            }
        }
        xs.sort_by(f32::total_cmp);
        for pair in xs.chunks(2) {
            if let [x0, x1] = *pair {
                let lo = (x0 - 0.5).ceil().max(0.0) as usize;
                let hi = ((x1 - 0.5).floor() as i64).min(w as i64 - 1);
                for x in lo as i64..=hi {
                    labels[y * w + x as usize] = id;
                }
            }
        }
    }
}

/// Pixel counts and boxes of the regions.
fn measure(labels: &[u16], w: usize, regions: &mut [Region]) {
    for r in regions.iter_mut() {
        r.pixels = 0;
        r.bbox = [usize::MAX, usize::MAX, 0, 0];
    }
    for (i, &l) in labels.iter().enumerate() {
        if let Some(r) = regions.iter_mut().find(|r| r.id == l) {
            let (x, y) = (i % w, i / w);
            r.pixels += 1;
            r.bbox = [r.bbox[0].min(x), r.bbox[1].min(y), r.bbox[2].max(x), r.bbox[3].max(y)];
        }
    }
}

/// Depth with region edges settled: monocular depth smears across object
/// outlines, so pixels within `r` of another region take the disparity of
/// the nearest pixel deeper inside their own region.
fn settle_depth(w: usize, h: usize, labels: &[u16], disp: &[f32], r: usize) -> Vec<f32> {
    const N8: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
    let n = w * h;
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    for i in 0..n {
        let (x, y) = (i % w, i / w);
        let edge = (x + 1 < w && labels[i + 1] != labels[i]) || (x > 0 && labels[i - 1] != labels[i]) || (y + 1 < h && labels[i + w] != labels[i]) || (y > 0 && labels[i - w] != labels[i]);
        if edge {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        if dist[i] as usize >= r {
            continue;
        }
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        for (dx, dy) in N8 {
            let (nx, ny) = (x + dx, y + dy);
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let j = ny as usize * w + nx as usize;
                if dist[j] == u32::MAX {
                    dist[j] = dist[i] + 1;
                    q.push_back(j);
                }
            }
        }
    }
    // Spread trusted depth into the edge band, region by region.
    let mut out = disp.to_vec();
    let mut done: Vec<bool> = dist.iter().map(|&d| d == u32::MAX || d as usize > r).collect();
    q.clear();
    q.extend((0..n).filter(|&i| done[i]));
    while let Some(i) = q.pop_front() {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        for (dx, dy) in N8 {
            let (nx, ny) = (x + dx, y + dy);
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let j = ny as usize * w + nx as usize;
                if !done[j] && labels[j] == labels[i] {
                    done[j] = true;
                    out[j] = out[i];
                    q.push_back(j);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------- camera

/// The best plane through points: its unit normal (z >= 0) and flatness,
/// the spread across the plane over the spread along it (0 = flat).
fn plane_fit(pts: &[Vec3]) -> Option<(Vec3, f32)> {
    if pts.len() < 12 {
        return None;
    }
    let mean = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let mut c = [[0f32; 3]; 3];
    for p in pts {
        let d = (*p - mean).to_array();
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += d[i] * d[j];
            }
        }
    }
    let m = glam::Mat3::from_cols_array_2d(&c) / pts.len() as f32;
    // Two largest axes by power iteration; the normal is across them.
    let power = |m: glam::Mat3, start: Vec3| {
        let mut v = start;
        for _ in 0..64 {
            let n = m * v;
            if n.length_squared() < 1e-20 {
                break;
            }
            v = n.normalize();
        }
        (v, v.dot(m * v))
    };
    let (e1, l1) = power(m, Vec3::new(1.0, 0.7, 0.3));
    let m2 = m - glam::Mat3::from_cols(e1 * e1.x, e1 * e1.y, e1 * e1.z) * l1;
    let (e2, l2) = power(m2, Vec3::new(-0.3, 0.2, 1.0).cross(e1).normalize_or(Vec3::Y));
    let mut nrm = e1.cross(e2).normalize_or_zero();
    if nrm == Vec3::ZERO || l2 <= 1e-12 {
        return None;
    }
    if nrm.z < 0.0 {
        nrm = -nrm;
    }
    Some((nrm, (nrm.dot(m * nrm) / l2).max(0.0).sqrt()))
}

/// Pitch and roll (degrees) that make a plane through these camera-frame
/// points (x right, y forward, z up) level; None when they aren't planar.
fn level_from_points(pts: &[Vec3]) -> Option<(f32, f32)> {
    // Trimmed refits: rocks, props and steps on the floor don't tilt it.
    let mut keep = pts.to_vec();
    let (mut nrm, mut flat) = plane_fit(&keep)?;
    for _ in 0..3 {
        let mean = keep.iter().copied().sum::<Vec3>() / keep.len() as f32;
        let mut res: Vec<f32> = keep.iter().map(|p| (*p - mean).dot(nrm).abs()).collect();
        let cut = percentile(&mut res, 0.7);
        keep.retain(|p| (*p - mean).dot(nrm).abs() <= cut);
        (nrm, flat) = plane_fit(&keep)?;
    }
    if flat > 0.2 || nrm.z < 0.2 {
        return None;
    }
    let roll = (-nrm.x).atan2(nrm.z);
    let pitch = (-nrm.y).atan2((nrm.x * nrm.x + nrm.z * nrm.z).sqrt());
    Some((pitch.to_degrees(), roll.to_degrees()))
}

// ---------------------------------------------------------------- colors

fn hash01(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297a_2d39);
    x ^= x >> 15;
    x as f32 / u32::MAX as f32
}

/// k-means in OKLab with a fixed-seed k-means++ start: centers and sizes.
fn kmeans(samples: &[Vec3], k: usize) -> Vec<(Vec3, usize)> {
    if samples.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut seed = 1u32;
    let mut centers = vec![samples[samples.len() / 2]];
    let mut d2: Vec<f32> = samples.iter().map(|s| s.distance_squared(centers[0])).collect();
    while centers.len() < k.min(samples.len()) {
        let total: f32 = d2.iter().sum();
        if total <= 1e-9 {
            break;
        }
        seed += 1;
        let mut pick = hash01(seed) * total;
        let mut i = 0;
        while i + 1 < samples.len() && pick > d2[i] {
            pick -= d2[i];
            i += 1;
        }
        centers.push(samples[i]);
        for (d, s) in d2.iter_mut().zip(samples) {
            *d = d.min(s.distance_squared(samples[i]));
        }
    }
    let mut counts = vec![0usize; centers.len()];
    for _ in 0..12 {
        let mut sum = vec![Vec3::ZERO; centers.len()];
        counts.iter_mut().for_each(|c| *c = 0);
        for s in samples {
            let j = nearest(&centers, *s);
            sum[j] += *s;
            counts[j] += 1;
        }
        for j in 0..centers.len() {
            if counts[j] > 0 {
                centers[j] = sum[j] / counts[j] as f32;
            }
        }
    }
    centers.into_iter().zip(counts).filter(|c| c.1 > 0).collect()
}

fn nearest(centers: &[Vec3], c: Vec3) -> usize {
    let mut best = (0, f32::MAX);
    for (j, k) in centers.iter().enumerate() {
        let d = k.distance_squared(c);
        if d < best.1 {
            best = (j, d);
        }
    }
    best.0
}

/// Merge the closest colors until at most `k` remain and none are near
/// duplicates.
fn merge_colors(mut cs: Vec<(Vec3, usize)>, k: usize) -> Vec<(Vec3, usize)> {
    while cs.len() > 1 {
        let mut best = (0, 0, f32::MAX);
        for i in 0..cs.len() {
            for j in i + 1..cs.len() {
                let d = cs[i].0.distance(cs[j].0);
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        if cs.len() <= k && best.2 > 0.02 {
            break;
        }
        let (i, j, _) = best;
        let (a, b) = (cs[i], cs[j]);
        let n = a.1 + b.1;
        cs[i] = ((a.0 * a.1 as f32 + b.0 * b.1 as f32) / n.max(1) as f32, n);
        cs.remove(j);
    }
    cs
}

/// Palette order: chromatic colors by hue sector, then grays; dark to light.
fn palette_order(cs: &[Vec3]) -> Vec<usize> {
    let key = |c: Vec3| {
        let chroma = (c.y * c.y + c.z * c.z).sqrt();
        let sector = if chroma < 0.03 { 99 } else { ((c.z.atan2(c.y).to_degrees() + 360.0 + 15.0) % 360.0 / 30.0) as i32 };
        (sector, (c.x * 1000.0) as i32)
    };
    let mut order: Vec<usize> = (0..cs.len()).collect();
    order.sort_by_key(|&i| key(cs[i]));
    order
}

/// OKLab back to sRGB.
fn srgb(lab: Vec3) -> [u8; 3] {
    let l = lab.x + 0.396_337_78 * lab.y + 0.215_803_76 * lab.z;
    let m = lab.x - 0.105_561_346 * lab.y - 0.063_854_17 * lab.z;
    let s = lab.x - 0.089_484_18 * lab.y - 1.291_485_5 * lab.z;
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    let lin = [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ];
    lin.map(|v| {
        let v = v.clamp(0.0, 1.0);
        let e = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (e * 255.0).round() as u8
    })
}

fn chroma(c: Vec3) -> f32 {
    (c.y * c.y + c.z * c.z).sqrt()
}

/// Bright, saturated colors that stand out from the scene: lava, crystals,
/// lamps, glowing eyes.
fn glows(c: Vec3, median_l: f32) -> bool {
    let (l, ch) = (c.x, chroma(c));
    l > median_l + 0.22 && ((l > 0.62 && ch > 0.11) || (l > 0.78 && ch > 0.07))
}

// ---------------------------------------------------------------- voxels

/// One region's voxels in block units: cell 0 at block `lo`. Cells hold
/// palette color ids + 1 (0 = empty).
struct Grid {
    lo: IVec3,
    dims: IVec3,
    cells: Vec<u8>,
}

impl Grid {
    fn new(lo: IVec3, dims: IVec3) -> Grid {
        Grid { lo, dims, cells: vec![0; (dims.x * dims.y * dims.z) as usize] }
    }

    fn idx(&self, x: i32, y: i32, z: i32) -> usize {
        (x + self.dims.x * (y + self.dims.y * z)) as usize
    }

    fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= self.dims.x || y >= self.dims.y || z >= self.dims.z {
            return 0;
        }
        self.cells[self.idx(x, y, z)]
    }

    fn count(&self) -> usize {
        self.cells.iter().filter(|&&c| c != 0).count()
    }
}

/// Inputs shared by the voxelizer: per-pixel positions (block units,
/// relative to the grid; NaN = not in the region), depth, color id and
/// voxels per pixel.
struct Surface<'a> {
    w: usize,
    h: usize,
    pos: &'a [Vec3],
    depth: &'a [f32],
    color: &'a [u8],
    footprint: &'a [f32],
}

/// Voxelize a region's visible surface into `g`: every pixel votes its
/// color into its cell, and pixel quads on one continuous surface (depth
/// within `tol` and no edge longer than a few footprints) are filled in
/// between, so slanted and stretched surfaces have no holes. Each cell
/// takes its most voted color.
fn voxelize(s: &Surface, g: &mut Grid, tol: f32) {
    let mut votes: Vec<u64> = Vec::new();
    let d = g.dims;
    let mut vote = |p: Vec3, c: u8| {
        let q = p.floor().as_ivec3();
        if q.cmpge(IVec3::ZERO).all() && q.cmplt(d).all() {
            let i = (q.x + d.x * (q.y + d.y * q.z)) as u64;
            votes.push(i << 8 | c as u64);
        }
    };
    let ok = |i: usize| !s.pos[i].x.is_nan();
    let joined = |i: usize, j: usize| {
        let (a, b) = (s.depth[i], s.depth[j]);
        ok(j) && (a - b).abs() <= tol * a.min(b) && s.pos[i].distance(s.pos[j]) <= 4.0 * s.footprint[i].max(s.footprint[j]) + 1.5
    };
    for y in 0..s.h {
        for x in 0..s.w {
            let i = y * s.w + x;
            if !ok(i) {
                continue;
            }
            let c = s.color[i];
            vote(s.pos[i], c);
            vote(s.pos[i], c);
            let right = x + 1 < s.w && joined(i, i + 1);
            let down = y + 1 < s.h && joined(i, i + s.w);
            if right && down && joined(i, i + s.w + 1) && joined(i + 1, i + s.w + 1) && joined(i + s.w, i + s.w + 1) {
                let [p00, p10, p01, p11] = [s.pos[i], s.pos[i + 1], s.pos[i + s.w], s.pos[i + s.w + 1]];
                let n = [p00.distance(p10), p00.distance(p01), p11.distance(p10), p11.distance(p01)].into_iter().fold(0f32, f32::max).ceil() as usize;
                if n > 1 {
                    let cs = [c, s.color[i + 1], s.color[i + s.w], s.color[i + s.w + 1]];
                    for a in 0..=n {
                        for b in 0..=n {
                            if (a == 0 || a == n) && (b == 0 || b == n) {
                                continue;
                            }
                            let (u, v) = (a as f32 / n as f32, b as f32 / n as f32);
                            let p = p00.lerp(p10, u).lerp(p01.lerp(p11, u), v);
                            vote(p, cs[(u > 0.5) as usize + 2 * (v > 0.5) as usize]);
                        }
                    }
                }
            } else {
                for (on, j) in [(right, i + 1), (down, i + s.w)] {
                    let (a, b) = if on { (s.pos[i], s.pos[j]) } else { continue };
                    let n = a.distance(b).ceil() as usize;
                    for k in 1..n {
                        let t = k as f32 / n as f32;
                        vote(a.lerp(b, t), if t < 0.5 { c } else { s.color[j] });
                    }
                }
            }
        }
    }
    votes.sort_unstable();
    let mut k = 0;
    while k < votes.len() {
        let cell = votes[k] >> 8;
        let mut best = (0u8, 0usize);
        while k < votes.len() && votes[k] >> 8 == cell {
            let c = (votes[k] & 0xff) as u8;
            let start = k;
            while k < votes.len() && votes[k] == votes[start] {
                k += 1;
            }
            if k - start > best.1 {
                best = (c, k - start);
            }
        }
        g.cells[cell as usize] = best.0 + 1;
    }
}

/// What hides a cell from the photo's camera.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cover {
    /// Its own region is seen there at that depth: a gap in the sampling.
    Gap,
    /// A nearer ground region.
    Ground,
    /// A nearer region of another kind.
    Other,
}

/// Candidates for the unknown cells of a 2D map that lie between known
/// cells along a row or column: the mean of those linear interpolations,
/// with the color of the nearest known end.
fn fill_gaps(known: &[Option<(f32, u8)>], nx: usize, ny: usize) -> Vec<Option<(f32, u8)>> {
    // (sum, count, distance to the nearest end, its color)
    let mut acc = vec![(0f32, 0u32, u32::MAX, 0u8); nx * ny];
    let mut scan = |start: usize, stride: usize, n: usize| {
        let mut prev: Option<usize> = None;
        for k in 0..n {
            let Some((v, c)) = known[start + k * stride] else { continue };
            if let Some(pk) = prev.filter(|&pk| k > pk + 1) {
                let (pv, pc) = known[start + pk * stride].unwrap();
                for m in pk + 1..k {
                    let t = (m - pk) as f32 / (k - pk) as f32;
                    let j = start + m * stride;
                    let (dist, col) = if m - pk <= k - m { (m - pk, pc) } else { (k - m, c) };
                    acc[j].0 += pv + (v - pv) * t;
                    acc[j].1 += 1;
                    if (dist as u32) < acc[j].2 {
                        acc[j].2 = dist as u32;
                        acc[j].3 = col;
                    }
                }
            }
            prev = Some(k);
        }
    };
    for y in 0..ny {
        scan(y * nx, 1, nx);
    }
    for x in 0..nx {
        scan(x, nx, ny);
    }
    acc.iter().zip(known).map(|(a, k)| (k.is_none() && a.1 > 0).then(|| (a.0 / a.1 as f32, a.3))).collect()
}

/// Ground: complete the heightmap where nearer things hide it (`hidden`
/// says what hides a grid cell from the camera), then fill every column
/// down to z = 0.
fn finish_ground(g: &mut Grid, hidden: &dyn Fn(IVec3) -> Option<Cover>) -> usize {
    let (nx, ny, nz) = (g.dims.x as usize, g.dims.y as usize, g.dims.z);
    let mut known = vec![None; nx * ny];
    for y in 0..ny {
        for x in 0..nx {
            if let Some(z) = (0..nz).rev().find(|&z| g.get(x as i32, y as i32, z) != 0) {
                known[y * nx + x] = Some((z as f32, g.get(x as i32, y as i32, z)));
            }
        }
    }
    // The region's commonest top color: completed cells (unseen, so
    // their texture is unknown) and the slab's sides use it.
    let mut tally = [0usize; 256];
    for k in known.iter().flatten() {
        tally[k.1 as usize] += 1;
    }
    let body = (1..256).max_by_key(|&c| tally[c]).unwrap_or(1) as u8;
    let mut added = 0;
    for (i, cand) in fill_gaps(&known, nx, ny).into_iter().enumerate() {
        let Some((z, _)) = cand else { continue };
        let p = IVec3::new((i % nx) as i32, (i / nx) as i32, (z.round() as i32).clamp(0, nz - 1));
        if hidden(p).is_some() {
            let k = g.idx(p.x, p.y, p.z);
            g.cells[k] = body;
            added += 1;
        }
    }
    // Below the top two cells the sides are body colored (a clean slab
    // instead of streaks).
    for y in 0..ny as i32 {
        for x in 0..nx as i32 {
            let mut below = None;
            for z in (0..nz).rev() {
                let k = g.idx(x, y, z);
                match below {
                    None if g.cells[k] != 0 => below = Some(0),
                    Some(n) => {
                        if g.cells[k] == 0 || n >= 2 {
                            g.cells[k] = if n >= 2 { body } else { g.cells[g.idx(x, y, z + 1)] };
                        }
                        below = Some(n + 1);
                    }
                    None => {}
                }
            }
        }
    }
    added
}

/// Each ground part completes its floor only inside its own box, so floor
/// hidden behind objects between ground regions (behind a character
/// standing on two floor regions) is missing. One heightmap over every
/// ground part, interpolated across gaps that something nearer hides
/// (`hidden` takes a world point), filled down to z = 0 as its own part.
fn complete_floor(parts: &[BuiltPart], hidden: &dyn Fn(Vec3) -> bool) -> Option<BuiltPart> {
    let ground: Vec<&BuiltPart> = parts.iter().filter(|p| p.fill == Fill::Ground).collect();
    if ground.len() < 2 {
        return None;
    }
    let lo = ground.iter().map(|p| p.origin).reduce(IVec3::min)?;
    let hi = ground.iter().map(|p| p.origin + p.volume.dims).reduce(IVec3::max)?;
    let (nx, ny) = ((hi.x - lo.x) as usize, (hi.y - lo.y) as usize);
    let mut known: Vec<Option<(f32, u8)>> = vec![None; nx * ny];
    for p in &ground {
        let d = p.volume.dims;
        for y in 0..d.y {
            for x in 0..d.x {
                let Some(z) = (0..d.z).rev().find(|&z| p.volume.get(IVec3::new(x, y, z)) != 0) else { continue };
                let wz = (p.origin.z + z) as f32;
                let k = (p.origin.y + y - lo.y) as usize * nx + (p.origin.x + x - lo.x) as usize;
                if known[k].is_none_or(|(kz, _)| wz > kz) {
                    known[k] = Some((wz, p.volume.get(IVec3::new(x, y, z))));
                }
            }
        }
    }
    let mut tally = [0usize; 256];
    for k in known.iter().flatten() {
        tally[k.1 as usize] += 1;
    }
    let body = (1..256).max_by_key(|&c| tally[c]).unwrap_or(1) as u8;
    let fills: Vec<(usize, i32)> = fill_gaps(&known, nx, ny)
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let z = c?.0.round() as i32;
            let wc = Vec3::new((lo.x + (i % nx) as i32) as f32 + 0.5, (lo.y + (i / nx) as i32) as f32 + 0.5, z as f32 + 0.5);
            (z >= 0 && hidden(wc)).then_some((i, z))
        })
        .collect();
    if fills.is_empty() {
        return None;
    }
    let top = fills.iter().map(|f| f.1).max()? + 1;
    let dims = IVec3::new(nx as i32, ny as i32, top);
    let mut v = Volume::new(dims);
    for &(i, z) in &fills {
        for zz in 0..=z {
            v.set(IVec3::new((i % nx) as i32, (i / nx) as i32, zz), body);
        }
    }
    let voxels = v.cells.iter().filter(|&&c| c != 0).count();
    let (volume, origin) = (v, IVec3::new(lo.x, lo.y, 0));
    Some(BuiltPart { region: 0, kind: RegionKind::Ground, name: "ground_hidden".into(), fill: Fill::Ground, block: 1, volume, origin, voxels, completed: fills.len() })
}

/// Distance (cells) from each set cell of a 2D mask to the nearest unset
/// cell or the border (two-pass chamfer).
fn distance_inside(mask: &[bool], nx: usize, ny: usize) -> Vec<f32> {
    let mut d: Vec<f32> = mask.iter().map(|&m| if m { 1e9 } else { 0.0 }).collect();
    let at = |d: &[f32], x: i64, y: i64| if x < 0 || y < 0 || x >= nx as i64 || y >= ny as i64 { 0.0 } else { d[y as usize * nx + x as usize] };
    const DIAG: f32 = std::f32::consts::SQRT_2;
    for y in 0..ny as i64 {
        for x in 0..nx as i64 {
            let i = y as usize * nx + x as usize;
            if mask[i] {
                let v = (at(&d, x - 1, y) + 1.0).min(at(&d, x, y - 1) + 1.0).min(at(&d, x - 1, y - 1) + DIAG).min(at(&d, x + 1, y - 1) + DIAG);
                d[i] = d[i].min(v);
            }
        }
    }
    for y in (0..ny as i64).rev() {
        for x in (0..nx as i64).rev() {
            let i = y as usize * nx + x as usize;
            if mask[i] {
                let v = (at(&d, x + 1, y) + 1.0).min(at(&d, x, y + 1) + 1.0).min(at(&d, x + 1, y + 1) + DIAG).min(at(&d, x - 1, y + 1) + DIAG);
                d[i] = d[i].min(v);
            }
        }
    }
    d
}

/// Max of a 2D map over a square window (separable).
fn max_filter(v: &[f32], nx: usize, ny: usize, r: usize) -> Vec<f32> {
    let mut a = vec![0f32; v.len()];
    for y in 0..ny {
        for x in 0..nx {
            a[y * nx + x] = (x.saturating_sub(r)..=(x + r).min(nx - 1)).map(|k| v[y * nx + k]).fold(0.0, f32::max);
        }
    }
    let mut b = vec![0f32; v.len()];
    for y in 0..ny {
        for x in 0..nx {
            b[y * nx + x] = (y.saturating_sub(r)..=(y + r).min(ny - 1)).map(|k| a[k * nx + x]).fold(0.0, f32::max);
        }
    }
    b
}

/// Front map cleanup: columns with fewer than 3 known neighbours go, and
/// spikes more than 3 cells off their neighbours' median are pulled in.
fn clean_front(known: &mut [Option<(f32, u8)>], nx: usize, nz: usize) {
    let old = known.to_vec();
    let mut near = Vec::with_capacity(8);
    for z in 0..nz {
        for x in 0..nx {
            let i = z * nx + x;
            let Some((y, c)) = old[i] else { continue };
            near.clear();
            for (dx, dz) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (xx, zz) = (x as i64 + dx, z as i64 + dz);
                if xx >= 0 && zz >= 0 && (xx as usize) < nx && (zz as usize) < nz {
                    if let Some((v, _)) = old[zz as usize * nx + xx as usize] {
                        near.push(v);
                    }
                }
            }
            if near.len() < 3 {
                known[i] = None;
                continue;
            }
            let med = percentile(&mut near, 0.5);
            if (y - med).abs() > 3.0 {
                known[i] = Some((med, c));
            }
        }
    }
}

/// Objects and backdrops: clean the front (the nearest surface of each
/// x-z column), complete it where nearer things hide it, then give it a
/// back running away from the camera at `eye` (grid x, y): `fill` decides
/// how deep (in cells, at most `cap`). Solid and
/// mirror rebuild each column from its front to its back; relief keeps
/// every visible surface and thickens it. Returns the cells added by
/// completion.
fn finish_object(g: &mut Grid, fill: Fill, block: i32, cap: i32, eye: (f32, f32), hidden: &dyn Fn(IVec3) -> Option<Cover>) -> usize {
    let (nx, ny, nz) = (g.dims.x as usize, g.dims.y, g.dims.z as usize);
    // Backs go straight away from the camera (seen from above), so the
    // photo's view never looks along their sides: x cells per y cell.
    let away = |x: usize, y: i32| ((x as f32 + 0.5 - eye.0) / (y as f32 + 0.5 - eye.1).max(1.0)).clamp(-2.0, 2.0);
    let mut known = vec![None; nx * nz];
    for z in 0..nz {
        for x in 0..nx {
            if let Some(y) = (0..ny).find(|&y| g.get(x as i32, y, z as i32) != 0) {
                known[z * nx + x] = Some((y as f32, g.get(x as i32, y, z as i32)));
            }
        }
    }
    clean_front(&mut known, nx, nz);
    let mut added = 0;
    let mut extra = Vec::new();
    for (i, cand) in fill_gaps(&known, nx, nz).into_iter().enumerate() {
        let Some((y, c)) = cand else { continue };
        let p = IVec3::new((i % nx) as i32, (y.round() as i32).clamp(0, ny - 1), (i / nx) as i32);
        if hidden(p).is_some() {
            known[i] = Some((p.y as f32, c));
            extra.push((p, c));
            added += 1;
        }
    }
    // Hidden below: things whose feet are behind something nearer (not the
    // ground itself) go on down until the floor or whatever is seen there.
    // Only from the region's bottom: not from a beam over an opening.
    let rows: Vec<usize> = (0..nz).filter(|&z| (0..nx).any(|x| known[z * nx + x].is_some())).collect();
    let (zmin, zmax) = (rows.first().copied().unwrap_or(0), rows.last().copied().unwrap_or(0));
    let reach = zmin + (zmax - zmin) / 5;
    for x in 0..nx {
        let Some(z0) = (0..nz).find(|&z| known[z * nx + x].is_some()).filter(|&z| z <= reach) else { continue };
        let (y, c) = known[z0 * nx + x].unwrap();
        for z in (0..z0).rev() {
            let p = IVec3::new(x as i32, y as i32, z as i32);
            if known[z * nx + x].is_some() || hidden(p) != Some(Cover::Other) {
                break;
            }
            known[z * nx + x] = Some((y, c));
            extra.push((p, c));
            added += 1;
        }
    }
    let mask: Vec<bool> = known.iter().map(Option::is_some).collect();
    let dt = distance_inside(&mask, nx, nz);
    let wide = max_filter(&dt, nx, nz, 6);
    // Mirror plane per row: most of the row's front lies before it.
    let mid: Vec<f32> = (0..nz)
        .map(|z| {
            let mut ys: Vec<f32> = (0..nx).filter_map(|x| known[z * nx + x].map(|k| k.0)).collect();
            percentile(&mut ys, 0.85) + 0.5
        })
        .collect();
    let surface = match fill {
        Fill::Relief(_) => g.cells.clone(),
        _ => std::mem::replace(&mut g.cells, vec![0; (g.dims.x * g.dims.y * g.dims.z) as usize]),
    };
    for (p, c) in extra {
        let k = g.idx(p.x, p.y, p.z);
        g.cells[k] = c;
    }
    for z in 0..nz {
        for x in 0..nx {
            let i = z * nx + x;
            let Some((front, fc)) = known[i] else { continue };
            let (dd, rr) = (dt[i], wide[i].max(dt[i]));
            // Round cross sections, but thin at the outline.
            let round = (2.0 * (dd * (2.0 * rr - dd)).max(0.0).sqrt()).min(3.0 * dd);
            match fill {
                Fill::Relief(n) => {
                    // Thicken every surface cell of the column behind itself.
                    let t = ((n + block - 1) / block).clamp(1, cap);
                    for y in 0..ny {
                        let c = surface[g.idx(x as i32, y, z as i32)];
                        if c == 0 {
                            continue;
                        }
                        let slope = away(x, y);
                        for s in 1..t {
                            let (xx, yy) = (x as i32 + (s as f32 * slope).round() as i32, y + s);
                            if xx >= 0 && xx < nx as i32 && yy < ny {
                                let k = g.idx(xx, yy, z as i32);
                                if g.cells[k] == 0 {
                                    g.cells[k] = c;
                                }
                            }
                        }
                    }
                }
                _ => {
                    let f = front as i32;
                    let t = match fill {
                        Fill::Mirror => (2.0 * (mid[z] - front)).max(0.25 * round),
                        _ => 0.5 * round,
                    };
                    let t = (t.round() as i32).clamp(1, cap);
                    // Seen side faces keep their colors; the rest takes the color in front.
                    let (slope, mut color) = (away(x, f), fc);
                    for s in 0..t {
                        let (xx, yy) = (x as i32 + (s as f32 * slope).round() as i32, f + s);
                        if xx < 0 || xx >= nx as i32 || yy >= ny {
                            break;
                        }
                        let k = g.idx(xx, yy, z as i32);
                        if surface[k] != 0 {
                            color = surface[k];
                        }
                        g.cells[k] = color;
                    }
                }
            }
        }
    }
    added
}

/// Remove floating bits: 6-connected pieces smaller than `frac` of the
/// largest piece. Returns the cells removed.
fn drop_floaters(g: &mut Grid, frac: f32) -> usize {
    let n = g.cells.len();
    let mut comp = vec![u32::MAX; n];
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    let (dx, dxy) = (g.dims.x as usize, (g.dims.x * g.dims.y) as usize);
    for s in 0..n {
        if g.cells[s] == 0 || comp[s] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        let mut size = 0;
        comp[s] = id;
        stack.push(s);
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y, z) = (i % dx, i / dx % g.dims.y as usize, i / dxy);
            let mut go = |j: usize| {
                if g.cells[j] != 0 && comp[j] == u32::MAX {
                    comp[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 { go(i - 1) }
            if x + 1 < dx { go(i + 1) }
            if y > 0 { go(i - dx) }
            if y + 1 < g.dims.y as usize { go(i + dx) }
            if z > 0 { go(i - dxy) }
            if z + 1 < g.dims.z as usize { go(i + dxy) }
        }
        sizes.push(size);
    }
    let min = (sizes.iter().copied().max().unwrap_or(0) as f32 * frac).max(4.0) as usize;
    let mut removed = 0;
    for i in 0..n {
        if g.cells[i] != 0 && sizes[comp[i] as usize] < min {
            g.cells[i] = 0;
            removed += 1;
        }
    }
    removed
}

/// Speckle cleanup: an exposed cell whose color none of its 26 neighbours
/// share takes the color most of them have (glowing colors stay).
fn majority(g: &mut Grid, keep: &[bool]) -> usize {
    let old = g.cells.clone();
    let at = |x: i32, y: i32, z: i32| {
        if x < 0 || y < 0 || z < 0 || x >= g.dims.x || y >= g.dims.y || z >= g.dims.z { 0 } else { old[(x + g.dims.x * (y + g.dims.y * z)) as usize] }
    };
    let mut changed = 0;
    for z in 0..g.dims.z {
        for y in 0..g.dims.y {
            for x in 0..g.dims.x {
                let c = at(x, y, z);
                if c == 0 || keep.get(c as usize - 1).copied().unwrap_or(false) {
                    continue;
                }
                let exposed = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)].iter().any(|&(dx, dy, dz)| at(x + dx, y + dy, z + dz) == 0);
                if !exposed {
                    continue;
                }
                let mut tally: Vec<(u8, u8)> = Vec::new();
                let mut own = 0;
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let n = at(x + dx, y + dy, z + dz);
                            if n == 0 || (dx, dy, dz) == (0, 0, 0) {
                                continue;
                            }
                            if n == c {
                                own += 1;
                            }
                            match tally.iter_mut().find(|t| t.0 == n) {
                                Some(t) => t.1 += 1,
                                None => tally.push((n, 1)),
                            }
                        }
                    }
                }
                if own == 0 {
                    if let Some(&(best, n)) = tally.iter().max_by_key(|t| t.1) {
                        if n >= 4 {
                            let k = g.idx(x, y, z);
                            g.cells[k] = best;
                            changed += 1;
                        }
                    }
                }
            }
        }
    }
    changed
}

/// The grid as a part volume in voxels (blocks expanded), cropped to its
/// voxels: (volume, world origin), None when empty.
fn to_volume(g: &Grid, block: i32) -> Option<(Volume, IVec3)> {
    let mut b: Option<(IVec3, IVec3)> = None;
    for z in 0..g.dims.z {
        for y in 0..g.dims.y {
            for x in 0..g.dims.x {
                if g.cells[g.idx(x, y, z)] != 0 {
                    let p = IVec3::new(x, y, z);
                    b = Some(b.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))));
                }
            }
        }
    }
    let (lo, hi) = b?;
    let dims = ((hi - lo + IVec3::ONE) * block).min(IVec3::splat(crate::ops::MAX_DIM));
    let mut cells = vec![0u8; (dims.x * dims.y * dims.z) as usize];
    for z in 0..dims.z {
        for y in 0..dims.y {
            for x in 0..dims.x {
                let c = g.cells[g.idx(lo.x + x / block, lo.y + y / block, lo.z + z / block)];
                cells[(x + dims.x * (y + dims.y * z)) as usize] = c;
            }
        }
    }
    Some((Volume::from_cells(dims, cells), (g.lo + lo) * block))
}

// ---------------------------------------------------------------- build

fn percentile(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let k = ((v.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// Photo space to the world so the built points span `size` voxels across
/// their widest horizontal extent, x and y start near 0, and the ground (if
/// any) sits a few voxels above z = 0 (else the lowest point at 0).
fn choose_placement(pts: &[(Vec3, bool)], size: f32) -> Placement {
    let step = (pts.len() / 40_000).max(1);
    let sample: Vec<&(Vec3, bool)> = pts.iter().step_by(step).collect();
    let axis = |k: usize, ground: bool| -> Vec<f32> { sample.iter().filter(|p| !ground || p.1).map(|p| p.0.to_array()[k]).collect() };
    let (mut xs, mut ys, mut zs, mut gz) = (axis(0, false), axis(1, false), axis(2, false), axis(2, true));
    let (x0, x1) = (percentile(&mut xs, 0.01), percentile(&mut xs, 0.99));
    let (y0, y1) = (percentile(&mut ys, 0.01), percentile(&mut ys, 0.99));
    let extent = (x1 - x0).max(y1 - y0).max(1e-4);
    let scale = size / extent;
    let margin = 2.0;
    let base = (size / 48.0).max(2.0);
    let z = if gz.is_empty() { -percentile(&mut zs, 0.01) * scale } else { -percentile(&mut gz, 0.03) * scale + base };
    Placement { scale, offset: Vec3::new(-x0 * scale + margin, -y0 * scale + margin, z) }
}

/// Render settings read from the picture.
struct Atmosphere {
    background: [u8; 3],
    fog: Option<([u8; 3], f32)>,
    light: f32,
    median_l: f32,
}

fn mean_rgb(img: &super::super::surface::Image, idx: &[usize]) -> [u8; 3] {
    if idx.is_empty() {
        return [40, 40, 40];
    }
    let lin = idx.iter().map(|&i| {
        let p = img.px[i];
        crate::scene::srgb_to_linear(Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 255.0)
    });
    let m = lin.sum::<Vec3>() / idx.len() as f32;
    let e = |v: f32| if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    [m.x, m.y, m.z].map(|v| (e(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

fn read_atmosphere(img: &super::super::surface::Image, disp: &[f32], labels: &[u16], regions: &[Region], depth_voxels: f32) -> Atmosphere {
    let (w, h) = (img.w, img.h);
    let step = ((w * h) / 60_000).max(1);
    let sky: Vec<usize> = (0..w * h).step_by(step).filter(|&i| regions.iter().any(|r| r.id == labels[i] && r.kind == RegionKind::Sky)).collect();
    let mut ds: Vec<f32> = (0..w * h).step_by(step).map(|i| disp[i]).collect();
    let far_cut = percentile(&mut ds, 0.04).max(0.02);
    let far: Vec<usize> = (0..w * h).step_by(step).filter(|&i| disp[i] <= far_cut).collect();
    let background = mean_rgb(img, if sky.is_empty() { &far } else { &sky });
    let mut ls: Vec<f32> = (0..w * h).step_by(step).map(|i| oklab(img.px[i]).x).collect();
    let median_l = percentile(&mut ls, 0.5);
    // Haze: the far band is low in contrast and close to the background.
    let band: Vec<usize> = (0..w * h).step_by(step).filter(|&i| disp[i] < 0.15 && !sky.contains(&i)).collect();
    let fog = (band.len() > 50).then(|| {
        let l: Vec<f32> = band.iter().map(|&i| oklab(img.px[i]).x).collect();
        let mean = l.iter().sum::<f32>() / l.len() as f32;
        let sd = (l.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / l.len() as f32).sqrt();
        let color = mean_rgb(img, &band);
        let gap = oklab([color[0], color[1], color[2], 255]).distance(oklab([background[0], background[1], background[2], 255]));
        (sd, gap, color)
    });
    // Hazy: low contrast, and a blend toward the background (not the
    // background itself, like a studio backdrop).
    let fog = fog.and_then(|(sd, gap, color)| (sd < 0.07 && (0.03..0.15).contains(&gap)).then(|| (color, (40.0 / depth_voxels.max(16.0) * (1.0 - sd / 0.07)).clamp(0.02, 1.0))));
    Atmosphere { background, fog, light: (median_l / 0.3).sqrt().clamp(0.75, 1.0), median_l }
}

/// Monocular depth tends to push the tops of things away (or bend them
/// toward the camera); things mostly stand upright. Take the region's
/// typical distance at each height (a smoothed median per height band) and
/// remove how it changes from the base up, moving each point along its own
/// ray so the picture doesn't change and the relief across the region
/// stays. Regions that are more lying than standing are left alone.
/// Returns the lean removed, in degrees (positive: the top leaned away).
fn stand_upright(ids: &[usize], pts: &mut [Vec3], depth: &mut [f32]) -> Option<f32> {
    if ids.len() < 50 {
        return None;
    }
    let mut zs: Vec<f32> = ids.iter().map(|&i| pts[i].z).collect();
    let (z0, z1) = (percentile(&mut zs, 0.02), percentile(&mut zs, 0.98));
    if z1 - z0 < 1e-4 {
        return None;
    }
    const BANDS: usize = 40;
    let band = |z: f32| (((z - z0) / (z1 - z0) * BANDS as f32) as usize).min(BANDS - 1);
    let mut ys: Vec<Vec<f32>> = vec![Vec::new(); BANDS];
    for &i in ids {
        ys[band(pts[i].z.clamp(z0, z1))].push(pts[i].y);
    }
    let med: Vec<Option<f32>> = ys.iter_mut().map(|v| (v.len() >= 5).then(|| percentile(v, 0.5))).collect();
    let known: Vec<(usize, f32)> = med.iter().enumerate().filter_map(|(k, m)| m.map(|m| (k, m))).collect();
    if known.len() < 4 {
        return None;
    }
    // Fill empty bands from their neighbours, then smooth.
    let filled: Vec<f32> = (0..BANDS).map(|k| known.iter().min_by_key(|(j, _)| j.abs_diff(k)).unwrap().1).collect();
    let smooth: Vec<f32> = (0..BANDS)
        .map(|k| {
            let r = k.saturating_sub(3)..(k + 4).min(BANDS);
            let n = r.len() as f32;
            filled[r].iter().sum::<f32>() / n
        })
        .collect();
    let base = smooth[0];
    let lean = smooth[BANDS - 1] - base;
    if lean.abs() > (z1 - z0) {
        return None;
    }
    for &i in ids {
        let p = pts[i];
        let want = p.y - (smooth[band(p.z.clamp(z0, z1))] - base);
        if p.y > 1e-4 && want > 1e-3 {
            depth[i] *= want / p.y;
            pts[i] = p * (want / p.y);
        }
    }
    Some(lean.atan2(z1 - z0).to_degrees())
}

/// A region's pixels on its main surfaces: within its depth window and in
/// pieces of continuous depth big enough to matter, so background caught
/// inside a rough outline is left out. For a single thing (`one_thing`),
/// pieces lying behind its main piece go too.
fn main_surface(ids: &[usize], w: usize, depth: &[f32], one_thing: bool, focal: f32) -> Vec<usize> {
    let mut ids = ids.to_vec();
    keep_main_depth(&mut ids, depth);
    if ids.is_empty() {
        return ids;
    }
    if one_thing {
        // A thing is about as deep as it is wide: drop what lies much
        // farther behind its core than that (it can reach farther forward).
        let mut d: Vec<f32> = ids.iter().map(|&i| depth[i]).collect();
        let core = percentile(&mut d, 0.35);
        let mut xs: Vec<f32> = ids.iter().map(|&i| (i % w) as f32).collect();
        let mut ys: Vec<f32> = ids.iter().map(|&i| (i / w) as f32).collect();
        let (wide, tall) = (percentile(&mut xs, 0.98) - percentile(&mut xs, 0.02), percentile(&mut ys, 0.98) - percentile(&mut ys, 0.02));
        let size = core / focal;
        let (back, front) = (core + 0.5 * wide.min(tall) * size, core - 0.8 * wide.max(tall) * size);
        ids.retain(|&i| (front..=back).contains(&depth[i]));
    }
    let n = depth.len();
    let mut comp = vec![u32::MAX - 1; n];
    ids.iter().for_each(|&i| comp[i] = u32::MAX);
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    for &s in &ids {
        if comp[s] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        comp[s] = id;
        stack.push(s);
        let mut size = 0usize;
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, d) = (i % w, depth[i]);
            for (ok, j) in [(x > 0, i.wrapping_sub(1)), (x + 1 < w, i + 1), (i >= w, i.wrapping_sub(w)), (i + w < n, i + w)] {
                if ok && comp[j] == u32::MAX && (depth[j] - d).abs() <= 0.04 * depth[j].min(d) {
                    comp[j] = id;
                    stack.push(j);
                }
            }
        }
        sizes.push(size);
    }
    let min = (ids.len() as f32 * 0.015).max(64.0) as usize;
    ids.retain(|&i| sizes[comp[i] as usize] >= min);
    if one_thing && !sizes.is_empty() {
        // Pieces behind the main one are background seen past the object.
        let main = (0..sizes.len()).max_by_key(|&k| sizes[k]).unwrap() as u32;
        let mut md: Vec<f32> = ids.iter().filter(|&&i| comp[i] == main).map(|&i| depth[i]).collect();
        let back = percentile(&mut md, 0.95) * 1.08;
        let mut per: std::collections::HashMap<u32, Vec<f32>> = Default::default();
        ids.iter().for_each(|&i| per.entry(comp[i]).or_default().push(depth[i]));
        let behind: Vec<u32> = per.into_iter().filter_map(|(k, mut d)| (k != main && percentile(&mut d, 0.5) > back).then_some(k)).collect();
        ids.retain(|&i| !behind.contains(&comp[i]));
    }
    ids
}

fn cam_depths(cam: &PhotoCam, disp: &[f32]) -> Vec<f32> {
    disp.iter().map(|&d| cam.depth(d)).collect()
}

/// Drop pixels far in front of or behind a region's main depth: what a
/// rough outline catches of the things around it.
fn keep_main_depth(ids: &mut Vec<usize>, depth: &[f32]) {
    let mut ld: Vec<f32> = ids.iter().map(|&i| depth[i].ln()).collect();
    let (lo, hi) = (percentile(&mut ld, 0.15), percentile(&mut ld, 0.85));
    let m = (2.0 * (hi - lo)).max(0.22);
    ids.retain(|&i| (lo - m..=hi + m).contains(&depth[i].ln()));
}

/// One built part, before it enters the scene.
struct BuiltPart {
    region: u16,
    kind: RegionKind,
    name: String,
    fill: Fill,
    block: i32,
    volume: Volume,
    origin: IVec3,
    voxels: usize,
    completed: usize,
}

/// Everything worked out from the picture before the scene is touched.
struct Built {
    parts: Vec<BuiltPart>,
    /// Palette colors in order; part cells hold index + 1.
    colors: Vec<Vec3>,
    glow: Vec<bool>,
    cam: PhotoCam,
    place: Placement,
    atmosphere: Atmosphere,
    notes: Vec<String>,
    /// The picture with region outlines, for the report image.
    thumb: Canvas,
}

/// Regions, camera, placement, palette and part volumes from the photo in
/// `st` (sets st.labels / st.regions when given polygons, and st.cam).
fn compute(st: &mut State, a: &Value) -> Result<Built> {
    let mut size = int(a, "size").unwrap_or(128).clamp(16, 800) as f32;
    let (w, h) = {
        let p = st.photo.as_ref().context("no picture loaded; pass `path`")?;
        (p.img.w, p.img.h)
    };
    let mut notes = Vec::new();
    if let Some(polys) = get(a, "polygons").and_then(Value::as_array) {
        let rest = match string(a, "rest").unwrap_or("backdrop") {
            "none" => None,
            s => Some(RegionKind::parse(s).ok_or_else(|| anyhow!("rest {s:?}: use backdrop, object, ground, sky or none"))?),
        };
        (st.labels, st.regions) = rasterize(w, h, polys, rest)?;
    } else if st.labels.len() != w * h || st.regions.is_empty() {
        st.labels = vec![1; w * h];
        st.regions = vec![Region { id: 1, name: Some("scene".into()), kind: RegionKind::Backdrop, bbox: [0, 0, w - 1, h - 1], pixels: w * h }];
        notes.push("No regions: built the whole picture as one relief. Run analyze_scene, or pass `polygons`, to split it into ground, objects and sky.".into());
    }
    let mut plans = plans(&st.regions, a)?;
    if plans.is_empty() {
        bail!("no regions to build (sky regions are never built)");
    }

    // Camera: the analysis, else defaults leveled on the ground (polygons
    // mean a standalone build, so they start from defaults too).
    let standalone = get(a, "polygons").is_some();
    let analyzed = st.cam.is_some() && !standalone;
    let mut cam = st.cam.filter(|_| !standalone).unwrap_or_else(|| PhotoCam { range: 3.5, ..PhotoCam::new(w, h) });
    if let Some(v) = num(a, "fov") {
        cam.fov_y = v.clamp(10.0, 120.0);
    }
    if let Some(v) = num(a, "range") {
        cam.range = v.clamp(1.1, 100.0);
    }
    if let Some(v) = num(a, "roll") {
        cam.roll = v.clamp(-45.0, 45.0);
    }
    let photo = st.photo.as_ref().expect("checked");
    let labels = &st.labels;
    let edge = ((w.max(h) as f32) * 0.006).round().max(2.0) as usize;
    let disp = settle_depth(w, h, labels, &photo.depth.disp, edge);
    let ground_ids: Vec<u16> = st.regions.iter().filter(|r| r.kind == RegionKind::Ground).map(|r| r.id).collect();
    if let Some(v) = num(a, "pitch") {
        cam.pitch = v.clamp(-60.0, 85.0);
    } else if !analyzed && !ground_ids.is_empty() {
        let flat = PhotoCam { pitch: 0.0, roll: num(a, "roll").map_or(0.0, |_| cam.roll), ..cam };
        let gp: Vec<usize> = (0..w * h).filter(|&i| ground_ids.contains(&labels[i])).collect();
        let step = (gp.len() / 4000).max(1);
        let pts: Vec<Vec3> = gp.iter().step_by(step).map(|&i| flat.unproject((i % w) as f32 + 0.5, (i / w) as f32 + 0.5, disp[i])).collect();
        match level_from_points(&pts) {
            Some((pitch, roll)) => {
                cam.pitch = pitch.clamp(-10.0, 80.0);
                if num(a, "roll").is_none() {
                    cam.roll = roll.clamp(-15.0, 15.0);
                }
                notes.push(format!("Camera leveled on the ground: pitch {:.1}, roll {:.1}.", cam.pitch, cam.roll));
            }
            None => notes.push("The ground isn't planar enough to level the camera; kept pitch 15 (pass `pitch`).".into()),
        }
    }
    st.cam = Some(cam);

    // Lift every pixel to photo space.
    let mut photo_pts: Vec<Vec3> = (0..w * h).map(|i| cam.unproject((i % w) as f32 + 0.5, (i / w) as f32 + 0.5, disp[i])).collect();
    let mut depth = cam_depths(&cam, &disp);
    // Each region's pixels on its main surfaces, stood upright.
    // One thing (a character, a prop) rather than scenery running off the
    // picture's edges.
    let things: Vec<bool> = plans
        .iter()
        .map(|p| {
            p.kind == RegionKind::Object
                && st.region(p.id).is_some_and(|r| {
                    let b = r.bbox;
                    [b[0] == 0, b[1] == 0, b[2] + 1 >= w, b[3] + 1 >= h].iter().filter(|&&t| t).count() <= 1
                })
        })
        .collect();
    let mut surfaces: Vec<Vec<usize>> = Vec::new();
    for (plan, &one_thing) in plans.iter().zip(&things) {
        let all: Vec<usize> = (0..w * h).filter(|&i| labels[i] == plan.id).collect();
        if plan.fill == Fill::Ground {
            surfaces.push(all);
            continue;
        }
        let ids = main_surface(&all, w, &depth, one_thing, cam.focal());
        if ids.len() < all.len() * 97 / 100 {
            notes.push(format!("Region `{}`: {} pixels off its main surface (background seen past the outline?) were left out.", plan.name, all.len() - ids.len()));
        }
        if let Some(deg) = stand_upright(&ids, &mut photo_pts, &mut depth) {
            if deg.abs() > 3.0 {
                notes.push(format!("Region `{}` stood upright (depth leaned {deg:.0} degrees {}).", plan.name, if deg > 0.0 { "back" } else { "forward" }));
            }
        }
        surfaces.push(ids);
    }
    let built: Vec<bool> = {
        let mut on = vec![false; w * h];
        surfaces.iter().flatten().for_each(|&i| on[i] = true);
        on
    };
    let samples: Vec<(Vec3, bool)> = (0..w * h).filter(|&i| built[i]).map(|i| (photo_pts[i], ground_ids.contains(&labels[i]))).collect();
    let mut place = choose_placement(&samples, size);
    // By default, enough voxels for the main object to read: the largest
    // single thing (else the largest object) gets about HERO voxels from
    // top to bottom.
    const HERO: f32 = 80.0;
    let hero = (0..plans.len()).filter(|&k| plans[k].kind == RegionKind::Object).max_by_key(|&k| (things[k], surfaces[k].len()));
    if let (None, Some(k)) = (get(a, "size"), hero) {
        let (hero, ids) = (&plans[k], &surfaces[k]);
        let step = (ids.len() / 20_000).max(1);
        let mut zs: Vec<f32> = ids.iter().step_by(step).map(|&i| photo_pts[i].z * place.scale).collect();
        let tall = percentile(&mut zs, 0.98) - percentile(&mut zs, 0.02);
        // Voxel art: one picture block = one voxel, always (the picture's
        // own detail). Otherwise enough voxels for the subject to read.
        let r = st.region(hero.id).map(|r| r.bbox);
        let pitch = num(a, "block_pixels").map(|p| (p as f32, 1.0)).or_else(|| {
            let id = hero.id;
            super::pitch::voxel_pitch(&photo.img, &|x, y| labels[y * w + x] == id, r?)
        });
        let target = match pitch {
            Some((p, conf)) if p >= 2.0 => {
                let mut vs: Vec<f32> = ids.iter().step_by(step).map(|&i| (i / w) as f32).collect();
                let px_tall = percentile(&mut vs, 0.98) - percentile(&mut vs, 0.02);
                notes.push(format!(
                    "Voxel art: `{}` is drawn with {p:.1}-pixel blocks (confidence {:.0}%), so it is built {:.0} voxels tall to keep every picture block (pass `block_pixels` if the measured block size is wrong).",
                    hero.name,
                    conf * 100.0,
                    px_tall / p
                ));
                Some(px_tall / p)
            }
            _ => (tall < HERO).then_some(HERO),
        };
        if let Some(target) = target.filter(|_| tall > 1.0) {
            size = (size * target / tall).clamp(16.0, 800.0).round();
            place = choose_placement(&samples, size);
            notes.push(format!("Size {size}: `{}` is about {target:.0} voxels tall (pass `size` to override).", hero.name));
        }
    }
    // Level of detail like the picture's own: a region k times farther than
    // the main object covers k times fewer pixels per unit, so it gets
    // blocks about k voxels wide (unless `detail` set it).
    if let Some(k) = hero {
        let median = |ids: &[usize]| {
            let mut d: Vec<f32> = ids.iter().step_by((ids.len() / 5000).max(1)).map(|&i| depth[i]).collect();
            if d.is_empty() { None } else { Some(percentile(&mut d, 0.5)) }
        };
        if let Some(near) = median(&surfaces[k]) {
            let mut coarse = Vec::new();
            for (plan, ids) in plans.iter_mut().zip(&surfaces) {
                let given = get(a, "detail").and_then(Value::as_array).is_some_and(|l| l.iter().any(|d| d.get("region").is_some_and(|r| find_region(&st.regions, r).ok() == Some(plan.id))));
                if given || plan.block != 1 {
                    continue;
                }
                let Some(d) = median(ids) else { continue };
                let block = ((d / near) * 0.7).floor().clamp(1.0, 4.0) as i32;
                if block > 1 {
                    plan.block = block;
                    coarse.push(format!("`{}` {block}", plan.name));
                }
            }
            if !coarse.is_empty() {
                notes.push(format!("Far regions use bigger blocks, as the picture shows them smaller (`detail` overrides): {}.", coarse.join(", ")));
            }
        }
    }
    let world: Vec<Vec3> = photo_pts.iter().map(|&p| place.to_world(p)).collect();
    let limit = Vec3::new(size * 1.2 + 4.0, size * 1.6 + 4.0, size * 1.2 + 4.0).min(Vec3::splat(crate::ops::MAX_DIM as f32 - 1.0));
    let inside = |p: Vec3| p.cmpge(Vec3::ZERO).all() && p.cmplt(limit).all();
    let focal = cam.focal();
    let footprint: Vec<f32> = depth.iter().map(|&d| d / focal * place.scale).collect();

    // Palette: a few shades per region (k-means over pixels weighted by the
    // voxel area they cover), merged across regions.
    let k_total = int(a, "colors").unwrap_or(64).clamp(4, 160) as usize;
    let mut shares: Vec<(u16, f32)> = plans.iter().map(|p| (p.id, 0.0)).collect();
    for i in (0..w * h).filter(|&i| built[i]) {
        if let Some(s) = shares.iter_mut().find(|s| s.0 == labels[i]) {
            s.1 += footprint[i].min(1.0).powi(2);
        }
    }
    let total: f32 = shares.iter().map(|s| s.1).sum::<f32>().max(1e-6);
    let mut centers: Vec<(Vec3, usize)> = Vec::new();
    for (&(id, share), idx) in shares.iter().zip(&surfaces) {
        let maxw = idx.iter().map(|&i| footprint[i].min(1.0).powi(2)).fold(0.0, f32::max).max(1e-9);
        let take = (8000.0 / idx.len().max(1) as f32).min(1.0);
        let lab: Vec<Vec3> = idx.iter().filter(|&&i| hash01(i as u32) < take * footprint[i].min(1.0).powi(2) / maxw).map(|&i| oklab(photo.img.px[i])).collect();
        let kind = st.region(id).map_or(RegionKind::Object, |r| r.kind);
        let k = ((k_total as f32 * (share / total).sqrt()).round() as usize).clamp(if kind == RegionKind::Object { 6 } else { 4 }, 12.max(k_total / 2));
        centers.extend(kmeans(&lab, k));
    }
    let merged = merge_colors(centers, k_total);
    let order = palette_order(&merged.iter().map(|c| c.0).collect::<Vec<_>>());
    let colors: Vec<Vec3> = order.iter().map(|&i| merged[i].0).collect();
    let color: Vec<u8> = (0..w * h).map(|i| if built[i] { nearest(&colors, oklab(photo.img.px[i])) as u8 } else { 0 }).collect();
    let atmosphere = read_atmosphere(&photo.img, &disp, labels, &st.regions, size);
    let glow: Vec<bool> = colors.iter().map(|&c| glows(c, atmosphere.median_l)).collect();

    // Voxelize region by region.
    let mut parts = Vec::new();
    for (plan, surface) in plans.iter().zip(&surfaces) {
        let b = plan.block as f32;
        let ids: Vec<usize> = surface.iter().copied().filter(|&i| inside(world[i])).collect();
        if ids.len() < 4 {
            notes.push(format!("Region `{}` has no pixels inside the scene; skipped.", plan.name));
            continue;
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &i in &ids {
            lo = lo.min(world[i] / b);
            hi = hi.max(world[i] / b);
        }
        let mut lo = lo.floor().as_ivec3();
        let span = (hi.floor().as_ivec3() - lo + IVec3::ONE).max(IVec3::ONE);
        let cap = match plan.fill {
            Fill::Relief(n) => (n + plan.block - 1) / plan.block,
            Fill::Solid | Fill::Mirror => (span.x.max(span.z) as f32 * 0.6).clamp(2.0, 160.0 / b) as i32,
            Fill::Ground => 0,
        };
        let mut dims = span + IVec3::new(0, cap + 1, 0);
        // Ground fills down to z = 0, and objects may reach down to it.
        dims.z += lo.z;
        lo.z = 0;
        let mut pos = vec![Vec3::NAN; w * h];
        for &i in &ids {
            pos[i] = world[i] / b - lo.as_vec3();
        }
        let fp: Vec<f32> = footprint.iter().map(|f| f / b).collect();
        let mut g = Grid::new(lo, dims);
        voxelize(&Surface { w, h, pos: &pos, depth: &depth, color: &color, footprint: &fp }, &mut g, 0.05);
        let id = plan.id;
        // What hides a cell from the camera: a nearer region, or its own
        // region seen at that depth (a gap in the sampling).
        let hidden = |cell: IVec3| {
            let wc = ((lo + cell).as_vec3() + 0.5) * b;
            let (u, v, dz) = cam.project(place.to_photo(wc))?;
            if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
                return None;
            }
            let i = v as usize * w + u as usize;
            let dp = depth[i];
            if labels[i] == id {
                ((dp - dz).abs() < 0.06 * dz).then_some(Cover::Gap)
            } else if dp < dz * 0.97 {
                Some(if st.region(labels[i]).is_some_and(|r| r.kind == RegionKind::Ground) { Cover::Ground } else { Cover::Other })
            } else {
                None
            }
        };
        let completed = match plan.fill {
            Fill::Ground => finish_ground(&mut g, &hidden),
            f => {
                let eye = place.offset / b - lo.as_vec3();
                finish_object(&mut g, f, plan.block, cap.max(1), (eye.x, eye.y), &hidden)
            }
        };
        drop_floaters(&mut g, 0.03);
        majority(&mut g, &glow);
        let voxels = g.count() * (plan.block.pow(3)) as usize;
        if let Some((volume, origin)) = to_volume(&g, plan.block) {
            parts.push(BuiltPart { region: plan.id, kind: plan.kind, name: plan.name.clone(), fill: plan.fill, block: plan.block, volume, origin, voxels, completed });
        }
    }
    if parts.is_empty() {
        bail!("nothing was built: every region fell outside the scene");
    }
    // Floor hidden behind objects between separately built ground regions.
    let floor_hidden = |wc: Vec3| {
        let Some((u, v, dz)) = cam.project(place.to_photo(wc)) else { return false };
        if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
            return false;
        }
        let i = v as usize * w + u as usize;
        depth[i] < dz * 0.97 && st.region(labels[i]).is_some_and(|r| r.kind != RegionKind::Sky)
    };
    if let Some(p) = complete_floor(&parts, &floor_hidden) {
        notes.push(format!("Floor hidden behind objects completed as `{}` ({} columns).", p.name, p.completed));
        parts.push(p);
    }
    let thumb = outline_thumb(&photo.img, labels, 360);
    Ok(Built { parts, colors, glow, cam, place, atmosphere, notes, thumb })
}

/// The picture scaled to `th` rows with region outlines drawn.
fn outline_thumb(img: &super::super::surface::Image, labels: &[u16], th: u32) -> Canvas {
    let tw = ((img.w as f32 * th as f32 / img.h as f32).round() as u32).max(1);
    let src = |x: u32, y: u32| ((x as usize * img.w / tw as usize).min(img.w - 1), (y as usize * img.h / th as usize).min(img.h - 1));
    let mut px = Vec::with_capacity((tw * th * 4) as usize);
    for y in 0..th {
        for x in 0..tw {
            let (sx, sy) = src(x, y);
            px.extend_from_slice(&img.px[sy * img.w + sx]);
        }
    }
    let mut c = Canvas::new(tw, th, px);
    for y in 0..th {
        for x in 0..tw {
            let (sx, sy) = src(x, y);
            let l = labels[sy * img.w + sx];
            let (rx, ry) = src((x + 1).min(tw - 1), y);
            let (dx, dy) = src(x, (y + 1).min(th - 1));
            if labels[ry * img.w + rx] != l || labels[dy * img.w + dx] != l {
                c.blend(x as i32, y as i32, [255, 255, 255], 0.8);
            }
        }
    }
    c
}

fn build_scene(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let t0 = std::time::Instant::now();
    let st = &mut ctx.ed.tools.photo;
    // The previous build is replaced even when the picture changes.
    let previous: Vec<String> = st.parts.iter().map(|p| p.1.clone()).collect();
    if let Some(p) = string(a, "path") {
        load_photo(st, Path::new(p))?;
    }
    let b = compute(st, a)?;
    let t_compute = t0.elapsed();

    // Palette slots: the range given, else free slots (unused by any part
    // that stays, not reserved by palette tools), lowest run first.
    let replace = boolean(a, "replace").unwrap_or(true);
    let doomed: Vec<usize> = if replace { previous.iter().filter_map(|n| ctx.scene.world.find(n)).filter(|&id| id != crate::world::ROOT).collect() } else { Vec::new() };
    let world = ctx.scene.synced_world();
    let fresh = world.models().iter().all(|&m| world.node(m).and_then(|n| n.volume()).is_none_or(|v| v.cells.iter().all(|&c| c == 0)));
    let mut used = [false; 256];
    used[0] = true;
    for m in world.models() {
        if doomed.contains(&m) {
            continue;
        }
        if let Some(v) = world.node(m).and_then(|n| n.volume()) {
            v.cells.iter().for_each(|&c| used[c as usize] = true);
        }
    }
    drop(world);
    let reserved = ctx.ed.tools.surface.reserved.clone();
    let n = b.colors.len();
    let slots: Vec<u8> = match get(a, "palette_range").and_then(Value::as_array) {
        Some(r) if r.len() == 2 => {
            let (x, y) = (r[0].as_u64().unwrap_or(1).clamp(1, 255) as usize, r[1].as_u64().unwrap_or(255).clamp(1, 255) as usize);
            let range: Vec<u8> = (x.min(y)..=x.max(y)).map(|i| i as u8).collect();
            if range.len() < n {
                bail!("palette_range holds {} slots but the build needs {n} colors; widen it or lower `colors`", range.len());
            }
            range[..n].to_vec()
        }
        Some(_) => bail!("palette_range is [first, last]"),
        None => {
            let free: Vec<u8> = (1..=255u8).filter(|&i| !used[i as usize] && !reserved.contains(&i)).collect();
            if free.len() < n {
                bail!("only {} free palette slots for {n} colors; lower `colors` or pass `palette_range`", free.len());
            }
            let run = (0..=free.len() - n).find(|&s| free[s + n - 1] as usize - free[s] as usize == n - 1);
            run.map_or_else(|| free[..n].to_vec(), |s| free[s..s + n].to_vec())
        }
    };
    let rgb: Vec<[u8; 3]> = b.colors.iter().map(|&c| srgb(c)).collect();
    for (k, &slot) in slots.iter().enumerate() {
        let i = slot as usize;
        ctx.scene.palette[i] = [rgb[k][0], rgb[k][1], rgb[k][2], 255];
        ctx.scene.materials[i] = crate::scene::material(i as u32, ctx.scene.palette[i], None);
        if b.glow[k] {
            ctx.scene.materials[i].kind = MaterialKind::Emit as u32;
            ctx.scene.materials[i].emit = (1.0 + 4.0 * (b.colors[k].x - 0.6)).clamp(1.0, 2.5);
        }
    }

    // Parts: one undo step that removes the previous build and adds these.
    let mut map = [0u8; 256];
    for (k, &s) in slots.iter().enumerate() {
        map[k + 1] = s;
    }
    let parts: Vec<(String, Volume, IVec3)> = b
        .parts
        .iter()
        .map(|p| {
            let mut v = p.volume.clone();
            v.cells.iter_mut().for_each(|c| *c = map[*c as usize]);
            (p.name.clone(), v, p.origin)
        })
        .collect();
    let names: Vec<String> = ctx.scene.change(|w| {
        for &id in &doomed {
            w.delete(id);
        }
        if fresh {
            for m in w.models() {
                w.delete(m);
            }
        }
        parts
            .into_iter()
            .map(|(name, v, origin)| {
                let mut unique = name.clone();
                let mut k = 2;
                while w.find(&unique).is_some() {
                    unique = format!("{name}_{k}");
                    k += 1;
                }
                w.add_model(crate::world::ROOT, &unique, v, origin);
                unique
            })
            .collect()
    });
    crate::app::set_mode(ctx.scene, ctx.ed, None);
    crate::app::sync_volume(ctx.r, ctx.scene, &mut ctx.ed.editor);
    crate::control::materials_changed(ctx);

    // Atmosphere and the photo's camera.
    let at = &b.atmosphere;
    let lin = |c: [u8; 3]| crate::scene::srgb_to_linear(Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) / 255.0);
    let mut atmo = Vec::new();
    if boolean(a, "atmosphere").unwrap_or(true) {
        let s = &mut ctx.r.settings;
        s.bg_mode = crate::scene::BgMode::Color;
        s.bg_color = lin(at.background);
        s.ground = false;
        let tint = lin(at.background);
        let tint = tint / tint.max_element().max(1e-3);
        s.sky_color = Vec3::ONE.lerp(tint, 0.35);
        s.sky_intensity = 0.7 * at.light;
        s.sun_intensity = 0.6 * at.light;
        match at.fog {
            Some((c, d)) => {
                s.fog_color = lin(c);
                s.fog_density = d;
                atmo.push(format!("fog #{:02x}{:02x}{:02x} density {d:.2}", c[0], c[1], c[2]));
            }
            None => s.fog_density = 0.0,
        }
        atmo.insert(0, format!("background #{:02x}{:02x}{:02x}, light x{:.2}, ground plane off", at.background[0], at.background[1], at.background[2], at.light));
    }
    let rc = b.cam.render_camera(&b.place);
    let origin = ctx.scene.origin.as_vec3();
    ctx.r.set_camera(crate::gpu::Camera { target: rc.target - origin, ..rc });
    ctx.r.settings.fov = b.cam.fov_y;
    ctx.r.settings.projection = crate::scene::Projection::Perspective;
    ctx.r.reset();

    // Remember the build for the other photo tools.
    let st = &mut ctx.ed.tools.photo;
    st.place = Some(b.place);
    st.parts = b.parts.iter().zip(&names).map(|(p, n)| (p.region, n.clone())).collect();

    // Report image: the picture with its regions next to the matched render.
    let th = b.thumb.h;
    let tw = b.thumb.w;
    let px = crate::control::render_pixels(ctx, tw, th, 48)?;
    let mut sheet = Canvas::new(tw * 2 + 8, th, [24, 24, 24, 255].repeat(((tw * 2 + 8) * th) as usize));
    sheet.blit(&b.thumb, 0, 0);
    sheet.blit(&Canvas::new(tw, th, px), tw as i32 + 8, 0);

    let mut out = format!("Built {} parts from the picture in {:.1?} ({:.1?} without the preview render):\n", names.len(), t0.elapsed(), t_compute);
    for (p, name) in b.parts.iter().zip(&names) {
        let d = p.volume.dims;
        let mut line = format!("- `{name}` (region {} {}, {}): {} voxels, {}x{}x{} at {:?}", p.region, p.kind.key(), p.fill.label(), p.voxels, d.x, d.y, d.z, p.origin.to_array());
        if p.block > 1 {
            line.push_str(&format!(", {0}x{0}x{0} blocks", p.block));
        }
        if p.completed > 0 {
            line.push_str(&format!(", {} hidden cells completed", p.completed));
        }
        out.push_str(&line);
        out.push('\n');
    }
    let glow: Vec<String> = slots.iter().zip(&rgb).zip(&b.glow).filter(|(_, g)| **g).map(|((s, c), _)| format!("{s} #{:02x}{:02x}{:02x}", c[0], c[1], c[2])).collect();
    out.push_str(&format!("Palette: {} colors from the picture in slots {}..{}", n, slots[0], slots[n - 1]));
    out.push_str(&if glow.is_empty() { "; none glow.\n".to_string() } else { format!("; emissive: {}.\n", glow.join(", ")) });
    let c = &b.cam;
    out.push_str(&format!(
        "Camera: fov {:.0}, pitch {:.1}, roll {:.1}, range {:.1}; {:.2} voxels per photo unit; photo camera at world {:?}.\n",
        c.fov_y,
        c.pitch,
        c.roll,
        c.range,
        b.place.scale,
        b.place.offset.round().to_array()
    ));
    if !atmo.is_empty() {
        out.push_str(&format!("Atmosphere: {}.\n", atmo.join("; ")));
    }
    for note in &b.notes {
        out.push_str(note);
        out.push('\n');
    }
    out.push_str(&format!(
        "The render camera now matches the photo: render or screenshot at {}x{} (the photo's aspect) shows the same view (left: picture with regions; right: quick render). \
Next: look from a 3/4 orbit too (set_camera yaw/pitch), then improve: rebuild with `size` for more detail, `fill` mirror for characters, `detail` 0.5 for far scenery, \
`range` if the scene looks too flat or too deep; refine the hero part by hand; compare_to_image to score it from the photo camera; render.",
        tw * 2,
        th * 2
    ));
    Ok(vec![text(out), image(sheet.w, sheet.h, &sheet.px)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_from(dims: IVec3, f: impl Fn(i32, i32, i32) -> u8) -> Grid {
        let mut g = Grid::new(IVec3::ZERO, dims);
        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    let k = g.idx(x, y, z);
                    g.cells[k] = f(x, y, z);
                }
            }
        }
        g
    }

    #[test]
    fn polygons_rasterize_in_order_with_rest() {
        let polys = vec![
            json!({ "name": "floor", "kind": "ground", "points": [[0, 5], [10, 5], [10, 10], [0, 10]] }),
            json!({ "name": "hero", "points": [[0.2, 0.2], [0.6, 0.2], [0.6, 0.8], [0.2, 0.8]] }),
        ];
        let (labels, regions) = rasterize(10, 10, &polys, Some(RegionKind::Sky)).unwrap();
        assert_eq!(regions.len(), 3);
        assert_eq!(labels[9 * 10 + 9], 1, "floor");
        assert_eq!(labels[6 * 10 + 3], 2, "hero drawn over the floor");
        assert_eq!(labels[0], 3, "rest");
        assert_eq!(regions[1].bbox, [2, 2, 5, 7]);
        assert_eq!(regions[1].pixels, 24);
        assert_eq!(regions[2].kind, RegionKind::Sky);
    }

    #[test]
    fn settled_depth_takes_the_inside_value() {
        // Left half region 1 at disparity 0.2, right half region 2 at 0.8,
        // with a smeared ramp across the boundary.
        let (w, h) = (20, 4);
        let labels: Vec<u16> = (0..w * h).map(|i| if i % w < 10 { 1 } else { 2 }).collect();
        let disp: Vec<f32> = (0..w * h).map(|i| (0.2 + 0.6 * ((i % w) as f32 - 7.0) / 6.0).clamp(0.2, 0.8)).collect();
        let out = settle_depth(w, h, &labels, &disp, 3);
        for y in 0..h {
            assert!((out[y * w + 9] - 0.2).abs() < 1e-6, "{}", out[y * w + 9]);
            assert!((out[y * w + 10] - 0.8).abs() < 1e-6);
        }
    }

    #[test]
    fn ground_plane_levels_the_camera() {
        let cam = PhotoCam { w: 400, h: 300, fov_y: 50.0, pitch: 28.0, roll: 4.0, range: 6.0 };
        let r = cam.rotation().transpose();
        let mut pts = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                pts.push(r * Vec3::new(i as f32 * 0.3 - 3.0, 2.0 + j as f32 * 0.4, -1.5));
            }
        }
        let (pitch, roll) = level_from_points(&pts).unwrap();
        assert!((pitch - 28.0).abs() < 0.2 && (roll - 4.0).abs() < 0.2, "{pitch} {roll}");
        // A sphere is not a plane.
        let blob: Vec<Vec3> = (0..200).map(|i| Vec3::new((i as f32).sin(), (i as f32 * 0.7).cos(), (i as f32 * 1.3).sin())).collect();
        assert!(level_from_points(&blob).is_none());
    }

    #[test]
    fn slanted_surface_voxelizes_without_holes() {
        // A floor seen at a grazing angle: rows of pixels 3 voxels apart in y.
        let (w, h) = (16, 10);
        let pos: Vec<Vec3> = (0..w * h).map(|i| Vec3::new((i % w) as f32 * 0.9 + 0.2, (i / w) as f32 * 3.0 + 0.2, 1.5)).collect();
        let depth: Vec<f32> = (0..w * h).map(|i| 10.0 + (i / w) as f32 * 0.3).collect();
        let color = vec![0u8; w * h];
        let footprint = vec![1.0f32; w * h];
        let mut g = Grid::new(IVec3::ZERO, IVec3::new(15, 29, 3));
        voxelize(&Surface { w, h, pos: &pos, depth: &depth, color: &color, footprint: &footprint }, &mut g, 0.05);
        for y in 0..28 {
            for x in 0..14 {
                assert_ne!(g.get(x, y, 1), 0, "hole at {x},{y}");
            }
        }
        assert_eq!(g.get(5, 5, 0), 0);
        // A depth jump splits surfaces: no sheet joins them.
        let depth2: Vec<f32> = (0..w * h).map(|i| if i / w < 5 { 10.0 } else { 20.0 }).collect();
        let mut g2 = Grid::new(IVec3::ZERO, IVec3::new(15, 29, 3));
        voxelize(&Surface { w, h, pos: &pos, depth: &depth2, color: &color, footprint: &footprint }, &mut g2, 0.05);
        assert_eq!(g2.get(5, 13, 1), 0, "gap between the two surfaces stays open");
    }

    #[test]
    fn gaps_fill_between_known_cells_only() {
        let mut known = vec![None; 5 * 3];
        known[5] = Some((2.0, 1));
        known[9] = Some((6.0, 2));
        let c = fill_gaps(&known, 5, 3);
        assert_eq!(c[6], Some((3.0, 1)));
        assert_eq!(c[8], Some((5.0, 2)));
        assert_eq!(c[0], None);
        assert_eq!(c[5], None, "known cells aren't candidates");
    }

    #[test]
    fn ground_fills_down_and_completes_hidden_cells() {
        // A floor at z = 3 with a hole at x = 2 (hidden) and x = 5 (seen empty).
        let mut g = grid_from(IVec3::new(8, 1, 5), |x, _, z| (z == 3 && x != 2 && x != 5) as u8);
        let added = finish_ground(&mut g, &|p| (p.x == 2).then_some(Cover::Other));
        assert_eq!(added, 1);
        for z in 0..=3 {
            assert_ne!(g.get(2, 0, z), 0);
            assert_eq!(g.get(5, 0, z), 0);
            assert_ne!(g.get(0, 0, z), 0);
        }
        assert_eq!(g.get(0, 0, 4), 0);
    }

    #[test]
    fn fills_give_objects_backs() {
        // A flat 9-wide, 5-tall front at y = 0.
        let front = |x: i32, y: i32, z: i32| (y == 0 && x >= 1 && x <= 9 && z >= 0 && z < 5) as u8;
        let mut relief = grid_from(IVec3::new(11, 20, 5), front);
        finish_object(&mut relief, Fill::Relief(3), 1, 10, (5.5, -1e6), &|_| None);
        assert!(relief.get(5, 2, 2) != 0 && relief.get(5, 3, 2) == 0, "relief is 3 deep");
        let mut solid = grid_from(IVec3::new(11, 20, 5), front);
        finish_object(&mut solid, Fill::Solid, 1, 10, (5.5, -1e6), &|_| None);
        let depth = |g: &Grid, x: i32, z: i32| (0..g.dims.y).filter(|&y| g.get(x, y, z) != 0).count();
        assert!(depth(&solid, 5, 2) > depth(&solid, 1, 2), "rounded: thicker in the middle");
        assert!(depth(&solid, 5, 2) >= 3);
        // Mirror: a bulge toward the camera gets the same bulge behind.
        let bulge = |x: i32, y: i32, z: i32| ((y == if x == 5 { 0 } else { 3 }) && x >= 1 && x <= 9 && z < 5) as u8;
        let mut mirror = grid_from(IVec3::new(11, 20, 5), bulge);
        finish_object(&mut mirror, Fill::Mirror, 1, 12, (5.5, -1e6), &|_| None);
        assert!(depth(&mirror, 5, 2) >= 7, "{}", depth(&mirror, 5, 2));
    }

    #[test]
    fn speckles_are_cleaned_but_glow_stays() {
        let mut g = grid_from(IVec3::new(5, 5, 1), |x, y, _| if (x, y) == (2, 2) { 2 } else { 1 });
        assert_eq!(majority(&mut g, &[false, false]), 1);
        assert_eq!(g.get(2, 2, 0), 1);
        let mut g = grid_from(IVec3::new(5, 5, 1), |x, y, _| if (x, y) == (2, 2) { 2 } else { 1 });
        assert_eq!(majority(&mut g, &[false, true]), 0);
    }

    #[test]
    fn palette_merges_and_orders() {
        let red = oklab([200, 30, 30, 255]);
        let near_red = oklab([202, 31, 30, 255]);
        let gray = oklab([128, 128, 128, 255]);
        let blue = oklab([30, 40, 200, 255]);
        let m = merge_colors(vec![(red, 10), (near_red, 5), (gray, 4), (blue, 3)], 8);
        assert_eq!(m.len(), 3);
        let order = palette_order(&m.iter().map(|c| c.0).collect::<Vec<_>>());
        assert!(chroma(m[order[2]].0) < 0.03, "grays last");
        assert!(glows(oklab([255, 140, 30, 255]), 0.4), "lava glows");
        assert!(!glows(oklab([230, 220, 200, 255]), 0.4), "bone doesn't");
        assert!(!glows(oklab([140, 20, 30, 255]), 0.4), "a dark red cape doesn't");
    }

    /// A floor (bottom half, depth growing toward the horizon) and a red
    /// box standing on it in the middle.
    fn synthetic() -> State {
        let (w, h) = (120, 90);
        let mut px = vec![[90, 90, 100, 255]; w * h];
        let mut disp = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if y >= 45 {
                    px[i] = [120, 100, 70, 255];
                    disp[i] = (y - 45) as f32 / 45.0;
                }
                if (45..75).contains(&x) && (30..70).contains(&y) {
                    px[i] = [200, 40, 40, 255];
                    disp[i] = 0.55;
                }
            }
        }
        let img = super::super::super::surface::Image { w, h, px };
        State { photo: Some(super::super::Photo { path: "x.png".into(), img, depth: super::super::DepthMap { w, h, disp } }), ..Default::default() }
    }

    #[test]
    fn whole_build_from_a_synthetic_photo() {
        let mut st = synthetic();
        let a = json!({
            "size": 64,
            "polygons": [
                { "name": "floor", "kind": "ground", "points": [[0, 45], [120, 45], [120, 90], [0, 90]] },
                { "name": "box", "points": [[45, 30], [75, 30], [75, 70], [45, 70]] }
            ],
            "rest": "sky"
        });
        let b = compute(&mut st, &a).unwrap();
        assert_eq!(b.parts.len(), 2);
        let floor = &b.parts[0];
        assert_eq!(floor.name, "floor");
        assert_eq!(floor.origin.z, 0, "ground filled to z = 0");
        assert!(floor.volume.dims.x <= 80 && floor.volume.dims.x >= 50, "{:?}", floor.volume.dims);
        let bx = &b.parts[1];
        assert!(bx.voxels > 100);
        assert!(b.parts.iter().all(|p| p.origin.cmpge(IVec3::ZERO).all()));
        assert!(b.colors.len() >= 2 && b.colors.len() <= 32);
        assert_eq!(st.regions.len(), 3, "polygons became the regions");
        assert!(st.cam.is_some());
        // The box stands on the floor: its bottom is near the floor's top.
        let floor_top = floor.origin.z + floor.volume.dims.z;
        assert!((bx.origin.z - floor_top).abs() <= 6, "box at {} floor top {floor_top}", bx.origin.z);
    }

    #[test]
    fn builds_from_an_analysis() {
        // What analyze_scene leaves: a camera and labeled regions.
        let mut st = synthetic();
        let (w, h) = (120, 90);
        st.labels = (0..w * h).map(|i| if (45..75).contains(&(i % w)) && (30..70).contains(&(i / w)) { 3 } else if i / w >= 45 { 1 } else { 2 }).collect();
        st.regions = vec![
            Region { id: 1, name: None, kind: RegionKind::Ground, bbox: [0, 45, 119, 89], pixels: 0 },
            Region { id: 2, name: Some("sky".into()), kind: RegionKind::Sky, bbox: [0, 0, 119, 44], pixels: 0 },
            Region { id: 3, name: Some("crate".into()), kind: RegionKind::Object, bbox: [45, 30, 74, 69], pixels: 0 },
        ];
        measure(&st.labels, w, &mut st.regions);
        st.cam = Some(PhotoCam { pitch: 30.0, ..PhotoCam::new(w, h) });
        let b = compute(&mut st, &json!({ "size": 48, "fill": [{ "region": "crate", "mode": "mirror" }] })).unwrap();
        let names: Vec<&str> = b.parts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["ground", "crate"], "sky isn't built");
        assert_eq!(b.parts[1].fill, Fill::Mirror);
        assert_eq!(b.cam.pitch, 30.0, "the analysis camera is kept");
        assert!(b.atmosphere.background[2] >= b.atmosphere.background[0], "background from the sky region");
    }
}
