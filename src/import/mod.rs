//! Importing models made elsewhere: other voxel formats, meshes,
//! heightmaps, slice sheets and images.

pub mod formats;
pub mod mesh;
pub mod picture;
pub mod window;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, bail, ensure};
use glam::{IVec3, Vec3};

use crate::scene::{Scene, Volume};
use crate::world::{ROOT, World};

/// Voxels read from another format, in voxely's axes (z up, a model
/// faces -y), with their own colors.
#[derive(Clone, Debug, Default)]
pub struct Model {
    pub name: String,
    pub dims: IVec3,
    /// Where this model's box sits among the file's other models.
    pub offset: IVec3,
    /// Positions inside 0..dims, colors RGBA (alpha 255).
    pub voxels: Vec<(IVec3, [u8; 4])>,
}

/// How a file is read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    /// Another voxel format (.qb, .vxl, .schem, ...).
    Voxels,
    Mesh(mesh::MeshOptions),
    Image(picture::ImageOptions),
    Heightmap(picture::HeightOptions),
    Slices(picture::SliceOptions),
}

impl How {
    pub fn name(&self) -> &'static str {
        match self {
            How::Voxels => "voxels",
            How::Mesh(_) => "mesh",
            How::Image(_) => "image",
            How::Heightmap(_) => "heightmap",
            How::Slices(_) => "slices",
        }
    }
}

/// Image file extensions (read as an image, a heightmap or slices).
pub const IMAGES: &[&str] = &["png", "jpg", "jpeg"];

/// Every extension the importer reads.
pub fn extensions() -> Vec<&'static str> {
    formats::EXTENSIONS.iter().chain(mesh::EXTENSIONS).chain(IMAGES).copied().collect()
}

fn ext(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// The usual way to read `path` (images default to a flat picture), or
/// None for files the importer doesn't read.
pub fn default_how(path: &Path) -> Option<How> {
    let e = ext(path);
    let e = e.as_str();
    if formats::EXTENSIONS.contains(&e) {
        Some(How::Voxels)
    } else if mesh::EXTENSIONS.contains(&e) {
        Some(How::Mesh(Default::default()))
    } else if IMAGES.contains(&e) {
        Some(How::Image(Default::default()))
    } else {
        None
    }
}

pub fn is_importable(path: &Path) -> bool {
    default_how(path).is_some()
}

/// Read `path` (a file, or for slices also a folder of images) into
/// models no larger than a part may be.
pub fn read(path: &Path, how: &How) -> Result<Vec<Model>> {
    let models = match how {
        How::Voxels => formats::load(path)?,
        How::Mesh(o) => vec![mesh::voxelize(path, o)?],
        How::Image(o) => vec![picture::image(path, o)?],
        How::Heightmap(o) => vec![picture::heightmap(path, o)?],
        How::Slices(o) => vec![picture::slices(path, o)?],
    };
    let models: Vec<Model> = models.into_iter().filter(|m| !m.voxels.is_empty()).collect();
    ensure!(!models.is_empty(), "{} has no voxels", path.display());
    let total: usize = models.iter().map(|m| m.voxels.len()).sum();
    ensure!(total <= MAX_VOXELS, "{} has {total} voxels; the importer takes up to {MAX_VOXELS}", path.display());
    Ok(models.into_iter().flat_map(split).collect())
}

/// Voxels one import may bring in.
pub const MAX_VOXELS: usize = 64 << 20;

/// Cut a model bigger than a part may be into tiles that fit.
fn split(m: Model) -> Vec<Model> {
    let max = crate::ops::MAX_DIM;
    if m.dims.max_element() <= max {
        return vec![m];
    }
    let mut out: HashMap<IVec3, Model> = HashMap::new();
    for (p, c) in m.voxels {
        let t = p / max;
        let tile = out.entry(t).or_insert_with(|| {
            let lo = t * max;
            let name = if m.name.is_empty() { format!("{} {} {}", t.x, t.y, t.z) } else { format!("{} {} {} {}", m.name, t.x, t.y, t.z) };
            Model { name, dims: (m.dims - lo).min(IVec3::splat(max)), offset: m.offset + lo, voxels: Vec::new() }
        });
        tile.voxels.push((p - t * max, c));
    }
    let mut out: Vec<Model> = out.into_values().collect();
    out.sort_by_key(|m| (m.offset.z, m.offset.y, m.offset.x));
    out
}

// ---------------------------------------------------------------- colors

/// Distinct colors and how many voxels use each, most used first.
fn color_counts(models: &[Model]) -> Vec<([u8; 3], usize)> {
    let mut counts: HashMap<[u8; 3], usize> = HashMap::new();
    for m in models {
        for (_, c) in &m.voxels {
            *counts.entry([c[0], c[1], c[2]]).or_default() += 1;
        }
    }
    let mut v: Vec<([u8; 3], usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

/// At most `n` colors standing for `colors` (with counts): all of them
/// when they fit, else median cut weighted by use.
pub fn reduce(colors: &[([u8; 3], usize)], n: usize) -> Vec<[u8; 3]> {
    if colors.len() <= n {
        return colors.iter().map(|c| c.0).collect();
    }
    if n == 0 {
        return Vec::new();
    }
    let mut boxes: Vec<Vec<([u8; 3], usize)>> = vec![colors.to_vec()];
    while boxes.len() < n {
        // Split the box with the widest channel range (times its weight's
        // square root, so busy boxes split first) at its weighted median.
        let score = |b: &Vec<([u8; 3], usize)>| {
            if b.len() < 2 {
                return (0.0, 0);
            }
            let (ch, range) = (0..3)
                .map(|k| {
                    let (lo, hi) = b.iter().fold((255u8, 0u8), |(lo, hi), c| (lo.min(c.0[k]), hi.max(c.0[k])));
                    (k, (hi - lo) as f64)
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let weight: usize = b.iter().map(|c| c.1).sum();
            (range * (weight as f64).sqrt(), ch)
        };
        let (k, (s, ch)) = boxes.iter().map(score).enumerate().max_by(|a, b| a.1.0.total_cmp(&b.1.0)).unwrap();
        if s <= 0.0 {
            break;
        }
        let mut b = boxes.swap_remove(k);
        b.sort_by_key(|c| c.0[ch]);
        let half: usize = b.iter().map(|c| c.1).sum::<usize>() / 2;
        let mut acc = 0;
        let mut cut = 1;
        for (i, c) in b.iter().enumerate() {
            acc += c.1;
            if acc >= half {
                cut = (i + 1).clamp(1, b.len() - 1);
                break;
            }
        }
        let rest = b.split_off(cut);
        boxes.push(b);
        boxes.push(rest);
    }
    boxes
        .iter()
        .map(|b| {
            let w: u64 = b.iter().map(|c| c.1 as u64).sum::<u64>().max(1);
            let mut s = [0u64; 3];
            for c in b {
                for k in 0..3 {
                    s[k] += c.0[k] as u64 * c.1 as u64;
                }
            }
            s.map(|x| ((x + w / 2) / w) as u8)
        })
        .collect()
}

fn lab(c: [u8; 3]) -> Vec3 {
    crate::control::surface::oklab([c[0], c[1], c[2], 255])
}

fn dist(a: Vec3, b: Vec3) -> f32 {
    let d = a - b;
    d.x * d.x + 2.0 * (d.y * d.y + d.z * d.z)
}

/// For each color in `models`, the palette slot to use. Colors already in
/// the palette keep their slot; the rest go into the slots `free` (reduced
/// to fit), or to the nearest palette color. Returns the map and the
/// slots written.
fn assign(palette: &mut [[u8; 4]], models: &[Model], free: &[u8]) -> (HashMap<[u8; 3], u8>, Vec<u8>) {
    let counts = color_counts(models);
    let exact: HashMap<[u8; 3], u8> = (1..256).rev().map(|i| ([palette[i][0], palette[i][1], palette[i][2]], i as u8)).collect();
    let missing: Vec<([u8; 3], usize)> = counts.iter().filter(|c| !exact.contains_key(&c.0)).copied().collect();
    let mut written = Vec::new();
    for (&slot, c) in free.iter().zip(reduce(&missing, free.len())) {
        palette[slot as usize] = [c[0], c[1], c[2], 255];
        written.push(slot);
    }
    let labs: Vec<(u8, Vec3)> = (1..256).map(|i| (i as u8, lab([palette[i][0], palette[i][1], palette[i][2]]))).collect();
    let map = counts
        .iter()
        .map(|&(c, _)| {
            let slot = exact.get(&c).copied().unwrap_or_else(|| {
                let l = lab(c);
                labs.iter().min_by(|a, b| dist(a.1, l).total_cmp(&dist(b.1, l))).map_or(1, |x| x.0)
            });
            (c, slot)
        })
        .collect();
    (map, written)
}

fn volume(m: &Model, map: &HashMap<[u8; 3], u8>) -> Volume {
    let mut v = Volume::new(m.dims.max(IVec3::ONE));
    for &(p, c) in &m.voxels {
        if v.contains(p) {
            v.set(p, map[&[c[0], c[1], c[2]]]);
        }
    }
    v.refresh_bricks();
    v
}

/// A new scene holding `models` as parts, with a palette made from their
/// colors.
pub fn new_scene(models: &[Model]) -> Result<Scene> {
    ensure!(!models.is_empty(), "nothing to import");
    let mut palette = crate::vox::default_palette();
    // Every slot is free: the file's colors replace the default palette
    // (unused slots keep the default's colors).
    let free: Vec<u8> = (1..=255).collect();
    let (map, _) = assign(&mut palette, models, &free);
    let mut world = World::empty();
    let lo = models.iter().map(|m| m.offset).reduce(IVec3::min).unwrap();
    for m in models {
        world.add_model(ROOT, &m.name, volume(m, &map), m.offset - lo);
    }
    let bricks: usize = world.models().iter().filter_map(|&m| world.node(m)?.volume()).map(|v| v.cells.allocated()).sum();
    if bricks > crate::scene::MAX_BRICKS {
        bail!("too large: voxels in {bricks} 8x8x8 bricks (the limit is {})", crate::scene::MAX_BRICKS);
    }
    Ok(Scene::from_world(world, palette))
}

/// Add `models` to `scene` as new parts (grouped under `name` when there
/// are several), right of what's there, as one undo step. Their colors
/// fill unused palette slots, or match the nearest palette colors when
/// `add_colors` is off or the slots run out. Returns the new top node and
/// the palette slots written.
pub fn add_to_scene(scene: &mut Scene, models: &[Model], name: &str, add_colors: bool) -> Result<(usize, Vec<u8>)> {
    ensure!(!models.is_empty(), "nothing to import");
    let used = scene.used_colors();
    let free: Vec<u8> = if add_colors { (1..256).rev().filter(|&i| !used[i]).map(|i| i as u8).collect() } else { Vec::new() };
    let (map, written) = assign(&mut scene.palette, models, &free);
    for &i in &written {
        scene.materials[i as usize] = crate::scene::material(i as u32, scene.palette[i as usize], None);
    }
    scene.world_mode();
    let w = &scene.world;
    let base = w.bounds(ROOT).map_or(IVec3::ZERO, |(lo, s)| IVec3::new(lo.x + s.x + 2, lo.y, lo.z.max(0)));
    let lo = models.iter().map(|m| m.offset).reduce(IVec3::min).unwrap();
    let vols: Vec<(String, Volume, IVec3)> = models.iter().map(|m| (if m.name.is_empty() { name.to_string() } else { m.name.clone() }, volume(m, &map), base + m.offset - lo)).collect();
    let top = scene.change(|w| {
        let ids: Vec<usize> = vols.into_iter().map(|(n, v, at)| w.add_model(ROOT, &n, v, at)).collect();
        match ids.as_slice() {
            [one] => *one,
            _ => {
                let g = w.group(&ids).unwrap_or(ids[0]);
                if let Some(n) = w.node_mut(g) {
                    n.name = name.to_string();
                }
                g
            }
        }
    });
    scene.picked = vec![top];
    Ok((top, written))
}

/// True for voxely's own JSON export, which comes in as a whole tree.
pub fn is_json(path: &Path) -> bool {
    ext(path) == "json"
}

/// What a JSON scene holds, for messages.
pub fn doc_summary(doc: &crate::export_json::Doc) -> String {
    let w = &doc.world;
    let parts = w.models().len();
    let voxels: usize = w.models().iter().filter_map(|&m| w.node(m)?.volume()).map(Volume::count).sum();
    let size = w.bounds(ROOT).map_or(IVec3::ZERO, |b| b.1);
    let anim = if w.animated() { format!(", {} frames", w.anim.frames) } else { String::new() };
    format!("{voxels} voxels in {parts} parts, {} x {} x {}{anim}", size.x, size.y, size.z)
}

/// Add a JSON scene's whole tree (groups, attachments, pivots, sockets,
/// keys, drawings) to `scene` as one group named `name`, right of what's
/// there, as one undo step. Colors as in `add_to_scene`; materials come
/// along into the slots the colors were added to. Returns the group and
/// the palette slots written.
pub fn add_doc(scene: &mut Scene, mut doc: crate::export_json::Doc, name: &str, add_colors: bool) -> Result<(usize, Vec<u8>)> {
    let mut used = vec![false; 256];
    for v in doc.world.volumes_mut() {
        v.cells.filled().for_each(|(_, c)| used[c as usize] = true);
    }
    used[0] = false;
    ensure!(used.iter().any(|&u| u), "nothing to import");
    // One stand-in voxel per color, to share the palette matching.
    let colors: Vec<(IVec3, [u8; 4])> = (1..256).filter(|&i| used[i]).map(|i| (IVec3::ZERO, doc.palette[i])).collect();
    let stand_in = [Model { name: String::new(), dims: IVec3::ONE, offset: IVec3::ZERO, voxels: colors }];
    let taken = scene.used_colors();
    let free: Vec<u8> = if add_colors { (1..256).rev().filter(|&i| !taken[i]).map(|i| i as u8).collect() } else { Vec::new() };
    let (map, written) = assign(&mut scene.palette, &stand_in, &free);
    let mut remap = [0u8; 256];
    for i in (1..256).filter(|&i| used[i]) {
        let c = doc.palette[i];
        remap[i] = map[&[c[0], c[1], c[2]]];
    }
    for v in doc.world.volumes_mut() {
        v.cells.update_filled(|c| *c = remap[*c as usize]);
    }
    for &i in &written {
        scene.materials[i as usize] = crate::scene::material(i as u32, scene.palette[i as usize], None);
    }
    for (i, m) in &doc.materials {
        if written.contains(&remap[*i]) {
            let color = scene.materials[remap[*i] as usize].color;
            scene.materials[remap[*i] as usize] = crate::scene::GpuMaterial { color, ..*m };
        }
    }
    scene.world_mode();
    let w = &scene.world;
    let base = w.bounds(ROOT).map_or(IVec3::ZERO, |(lo, s)| IVec3::new(lo.x + s.x + 2, lo.y, lo.z.max(0)));
    let lo = doc.world.bounds(ROOT).map_or(IVec3::ZERO, |b| b.0);
    let (frames, anim) = (doc.world.anim.frames, doc.world.anim.clone());
    let top = scene.change(|w| {
        // Bring the timeline along when this scene has none.
        if frames > 1 && w.anim.frames < 2 {
            w.anim = anim;
        } else {
            w.anim.frames = w.anim.frames.max(frames);
        }
        w.graft(&doc.world, name, base - lo)
    });
    scene.set_frame(scene.world.frame);
    scene.picked = vec![top];
    Ok((top, written))
}

/// What an import brought in, for messages.
pub fn summary(models: &[Model]) -> String {
    let voxels: usize = models.iter().map(|m| m.voxels.len()).sum();
    let colors = color_counts(models).len();
    let size = models.iter().map(|m| (m.offset, m.offset + m.dims)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))).map_or(IVec3::ZERO, |(lo, hi)| hi - lo);
    let parts = if models.len() == 1 { String::new() } else { format!(" in {} parts", models.len()) };
    format!("{voxels} voxels{parts}, {} x {} x {}, {colors} colors", size.x, size.y, size.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(voxels: &[([i32; 3], [u8; 4])]) -> Model {
        let voxels: Vec<(IVec3, [u8; 4])> = voxels.iter().map(|&(p, c)| (IVec3::from(p), c)).collect();
        let dims = voxels.iter().map(|v| v.0 + 1).reduce(IVec3::max).unwrap();
        Model { name: "m".into(), dims, offset: IVec3::ZERO, voxels }
    }

    #[test]
    fn reduce_keeps_few_colors_and_cuts_many() {
        let few = [([1, 2, 3], 5), ([200, 0, 0], 1)];
        assert_eq!(reduce(&few, 4).len(), 2);
        let many: Vec<([u8; 3], usize)> = (0..=255u8).flat_map(|r| [([r, 0, 0], 1), ([0, r, 255], 1)]).collect();
        let out = reduce(&many, 16);
        assert_eq!(out.len(), 16);
        // Both clusters are represented.
        assert!(out.iter().any(|c| c[2] == 0) && out.iter().any(|c| c[2] == 255));
    }

    #[test]
    fn new_scene_uses_exact_colors() {
        let m = model(&[([0, 0, 0], [10, 20, 30, 255]), ([1, 0, 2], [200, 100, 50, 255])]);
        let s = new_scene(&[m]).unwrap();
        let v = &s.volume;
        let a = s.palette[v.get(IVec3::new(0, 0, 0)) as usize];
        let b = s.palette[v.get(IVec3::new(1, 0, 2)) as usize];
        assert_eq!(a, [10, 20, 30, 255]);
        assert_eq!(b, [200, 100, 50, 255]);
    }

    #[test]
    fn adding_fills_free_slots_and_groups_parts() {
        let mut s = Scene::empty(IVec3::splat(4));
        s.volume.set(IVec3::ZERO, 1);
        let before = s.palette[1];
        let mut a = model(&[([0, 0, 0], [1, 2, 3, 255])]);
        let mut b = model(&[([0, 0, 0], before)]);
        a.name = "a".into();
        b.name = "b".into();
        b.offset = IVec3::new(5, 0, 0);
        let (top, written) = add_to_scene(&mut s, &[a, b], "file", true).unwrap();
        assert_eq!(written.len(), 1, "only the new color takes a slot");
        assert_eq!(s.palette[1], before, "colors in use are kept");
        assert!(s.world.node(top).unwrap().is_group());
        assert_eq!(s.world.label(top), "file");
        assert_eq!(s.world.models().len(), 3);
        assert!(s.can_undo_tree());
    }

    #[test]
    fn big_models_split_into_parts() {
        let max = crate::ops::MAX_DIM;
        let m = Model { name: "big".into(), dims: IVec3::new(max + 10, 2, 1), offset: IVec3::ZERO, voxels: vec![(IVec3::ZERO, [9; 4]), (IVec3::new(max + 5, 1, 0), [9; 4])] };
        let parts = split(m);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1].offset, IVec3::new(max, 0, 0));
        assert_eq!(parts[1].voxels[0].0, IVec3::new(5, 1, 0));
        assert_eq!(parts[1].dims, IVec3::new(10, 2, 1));
    }

    #[test]
    fn json_added_as_parts_keeps_its_tree() {
        let mut w = World::empty();
        let rig = crate::rig::humanoid(&mut w, IVec3::ZERO, 1, "", (10, 20, 30));
        w.anim.frames = 8;
        crate::rig::apply_motion(&mut w, Some(rig), "walk", 8, 1.0).unwrap();
        let mut palette = crate::vox::default_palette();
        palette[10] = [1, 2, 3, 255];
        let src = Scene::from_world(w, palette);
        let doc = crate::export_json::read(crate::export_json::to_string(&src).as_bytes()).unwrap();
        let mut scene = Scene::empty(IVec3::new(4, 4, 4));
        let before = scene.world.models().len();
        let (top, written) = add_doc(&mut scene, doc, "walker", true).unwrap();
        assert!(!written.is_empty());
        let w = &scene.world;
        assert_eq!(w.label(top), "walker");
        let mut under = Vec::new();
        w.visit(top, &mut |id, _| under.push(id));
        let mut orig = Vec::new();
        src.world.visit(ROOT, &mut |id, _| orig.push(id));
        assert_eq!(under.len(), orig.len());
        assert_eq!(w.models().len(), before + src.world.models().len());
        // Keys and attachments came along; the timeline too.
        let keys: usize = under.iter().filter_map(|&i| w.node(i)).map(|n| n.keys.len()).sum();
        let want: usize = src.world.nodes.iter().flatten().map(|n| n.keys.len()).sum();
        assert_eq!((keys, w.anim.frames), (want, 8));
        assert!(under.iter().any(|&i| w.node(i).is_some_and(|n| !n.is_group() && w.node(n.parent.unwrap()).is_some_and(|p| !p.is_group()))));
        // The odd color found a slot holding the same color.
        let used: Vec<u8> = under.iter().filter_map(|&i| w.node(i)?.volume()).flat_map(|v| v.filled().map(|(_, c)| c).collect::<Vec<_>>()).collect();
        assert!(used.iter().any(|&c| scene.palette[c as usize] == [1, 2, 3, 255]));
        // It sits right of what was there.
        assert!(w.bounds(top).unwrap().0.x >= 4);
    }
}
