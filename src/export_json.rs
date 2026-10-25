//! Structured JSON export of a scene, for scripts and other tools
//! (MagicaVoxel issue #22). Voxely is z up; a model faces -y. One file
//! always holds every part separately, each in its own (local) voxel
//! coordinates with its placement in the world:
//!
//! ```text
//! {
//!   "format": "voxely",            // always; readers should check it
//!   "version": 1,
//!   "up": "z",
//!   "palette": ["#rrggbbaa", ...], // 256 entries, by color index; 0 = empty
//!   "materials": [                 // only non-plain (non-diffuse) colors
//!     { "index": 8, "kind": "metal" | "glass" | "emit" | "blend" | "cloud",
//!       "rough", "ior", and per kind "metal", "trans", "emit",
//!       "density", "phase" }
//!   ],
//!   "nodes": [                     // the scene tree, pre-order, no root
//!     { "id", "name", "type": "group" | "part",
//!       "parent": id | null,       // null = top level
//!       "children": [ids],         // a part's children are attached parts
//!       "hidden", "visible",       // own flag; shown after parents/layers
//!       "layer",
//!       "rotation": [[r00,r01,r02],[r10,..],[r20,..]], // 90° turns/flips, rows,
//!                                  // relative to the parent
//!       "translation": [x,y,z],    // relative to the parent (.vox nTRN)
//!       "position": [x,y,z],       // world min corner of its box
//!       "size": [x,y,z],           // world box size
//!       "model": i,                // parts: index into "models"
//!       "tilt": [x,y,z], "pivot": [x,y,z], "sockets": [{ "name", "pos" }],
//!       "keys": [{ "frame", "rotation", "translation", "tilt" }],
//!       "drawings": [{ "frame", "model": i }] // flipbook: each drawing from
//!     }                            // its frame on (these five only when set)
//!   ],
//!   "models": [
//!     { "node": id, "name", "size": [x,y,z],      // local size
//!       "position": [x,y,z],                      // world min corner
//!       "rotation": [[..],[..],[..]],             // to world, rows
//!       "frame": f,                               // only for drawings not shown
//!       "voxels": [[x,y,z,colorIndex], ...] }     // local coordinates
//!   ],
//!   "layers": [{ "id", "name", "hidden" }],
//!   "animation": { "frames", "fps", "looping", "smooth", "frame" } // if animated
//! }
//! ```
//!
//! Local to world: with `R = rotation`, for each row `i` whose nonzero
//! entry `s` is in column `j`, `world[i] = position[i] + v[j]` when `s > 0`
//! and `position[i] + size[j] - 1 - v[j]` when `s < 0`. With the identity
//! that is just `position + v`. A part with a free rotation (`tilt`) is
//! resampled when shown; its `position` is then its tilted box's corner.
//! A part's `model` holds the drawing shown on the current frame; its other
//! drawings follow at the end of `models` with their `frame`.
//!
//! `read` brings a file back as the same tree: groups, attachments,
//! transforms, pivots, sockets, keys and drawings.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use glam::{IVec3, Vec3};
use serde_json::{Value, json};

use crate::anim::{Key, Slot};
use crate::scene::{GpuMaterial, MaterialKind, Scene, Volume};
use crate::world::{Kind, Layer, Node, ROOT, Rot, Socket, World};

pub const VERSION: u64 = 1;

/// Write `scene` as JSON to `path`.
pub fn write(scene: &Scene, path: &Path) -> Result<()> {
    std::fs::write(path, to_string(scene)).with_context(|| format!("writing {}", path.display()))
}

fn rows(r: Rot) -> Value {
    json!(r.m)
}

fn v3(v: IVec3) -> Value {
    json!(v.to_array())
}

fn f3(v: Vec3) -> Value {
    let r = |x: f32| ((x as f64) * 1e4).round() / 1e4;
    json!([r(v.x), r(v.y), r(v.z)])
}

fn hex(c: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}{:02x}", c[0], c[1], c[2], c[3])
}

fn material(i: usize, m: &GpuMaterial) -> Option<Value> {
    let r = |x: f32| ((x as f64) * 1e4).round() / 1e4;
    let mut o = json!({ "index": i, "rough": r(m.rough), "ior": r(m.ior) });
    let kind = match m.kind {
        k if k == MaterialKind::Metal as u32 => {
            o["metal"] = json!(r(m.metal));
            "metal"
        }
        k if k == MaterialKind::Glass as u32 => {
            o["trans"] = json!(r(m.trans));
            "glass"
        }
        k if k == MaterialKind::Emit as u32 => {
            o["emit"] = json!(r(m.emit));
            "emit"
        }
        k if k == MaterialKind::Blend as u32 => {
            o["metal"] = json!(r(m.metal));
            o["trans"] = json!(r(m.trans));
            "blend"
        }
        k if k == MaterialKind::Media as u32 => {
            // As MagicaVoxel's cloud density (`_d`).
            o["density"] = json!(r(m.density / 10.0));
            o["phase"] = json!(r(m.g));
            "cloud"
        }
        _ => return None,
    };
    o["kind"] = json!(kind);
    Some(o)
}

/// A volume's voxels as compact JSON rows, 16 to a line.
fn voxel_rows(v: &Volume) -> String {
    let mut voxels = String::new();
    for (k, (p, c)) in v.filled_sorted().into_iter().enumerate() {
        let sep = match k {
            0 => "\n      ",
            k if k % 16 == 0 => ",\n      ",
            _ => ",",
        };
        let _ = write!(voxels, "{sep}[{},{},{},{c}]", p.x, p.y, p.z);
    }
    voxels
}

/// Tree nodes, and per part its header plus its voxels as compact JSON.
fn nodes_and_models(w: &World) -> (Vec<Value>, Vec<(Value, String)>) {
    let mut nodes = Vec::new();
    let mut models = Vec::new();
    let mut drawings: Vec<(Value, String)> = Vec::new();
    let mut ids = Vec::new();
    w.visit(ROOT, &mut |id, _| ids.push(id));
    // Drawings not shown go after every part's shown model.
    let shown = ids.iter().filter(|&&id| id != ROOT && w.node(id).and_then(Node::volume).is_some()).count();
    for id in ids.into_iter().filter(|&id| id != ROOT) {
        let Some(n) = w.node(id) else { continue };
        let (lo, size) = w.bounds(id).unwrap_or((IVec3::ZERO, IVec3::ZERO));
        let mut o = json!({
            "id": id,
            "name": w.label(id),
            "type": if n.is_group() { "group" } else { "part" },
            "parent": n.parent.filter(|&p| p != ROOT),
            "children": n.children(),
            "hidden": n.hidden,
            "visible": w.visible(id),
            "layer": n.layer,
            "rotation": rows(n.rot),
            "translation": v3(n.t),
            "position": v3(lo),
            "size": v3(size),
        });
        if n.tilted() {
            o["tilt"] = f3(n.tilt);
        }
        if let Some(p) = n.pivot {
            o["pivot"] = f3(p);
        }
        if !n.sockets.is_empty() {
            o["sockets"] = n.sockets.iter().map(|s| json!({ "name": s.name, "pos": f3(s.pos) })).collect();
        }
        if !n.keys.is_empty() {
            o["keys"] = n.keys.iter().map(|k| json!({ "frame": k.frame, "rotation": rows(k.rot), "translation": v3(k.t), "tilt": f3(k.tilt) })).collect();
        }
        if let Some(v) = n.volume() {
            let model = models.len();
            o["model"] = json!(model);
            let head = json!({
                "node": id,
                "name": w.label(id),
                "size": v3(v.dims),
                "position": v3(lo),
                "rotation": rows(w.place(id).rot),
            });
            models.push((head.clone(), voxel_rows(v)));
            if !n.flip.is_empty() {
                let mut list = Vec::new();
                for slot in &n.flip {
                    let index = match &slot.volume {
                        None => model,
                        Some(d) => {
                            let mut h = head.clone();
                            h["size"] = v3(d.dims);
                            h["frame"] = json!(slot.frame);
                            drawings.push((h, voxel_rows(d)));
                            shown + drawings.len() - 1
                        }
                    };
                    list.push(json!({ "frame": slot.frame, "model": index }));
                }
                o["drawings"] = json!(list);
            }
        }
        nodes.push(o);
    }
    models.extend(drawings);
    (nodes, models)
}

/// The JSON text for `scene` (see the module docs).
pub fn to_string(scene: &Scene) -> String {
    let w = scene.synced_world();
    let (nodes, models) = nodes_and_models(&w);
    let line = |v: &Value| serde_json::to_string(v).unwrap_or_default();
    let mut out = String::new();
    let _ = write!(out, "{{\n  \"format\": \"voxely\",\n  \"version\": {VERSION},\n  \"up\": \"z\",\n  \"palette\": [");
    for (i, c) in scene.palette.iter().take(256).enumerate() {
        let sep = if i == 0 { "\n    " } else if i % 8 == 0 { ",\n    " } else { ", " };
        let _ = write!(out, "{sep}\"{}\"", hex(*c));
    }
    out.push_str("\n  ],\n");
    let list = |out: &mut String, key: &str, items: &[Value]| {
        let _ = write!(out, "  \"{key}\": [");
        for (i, v) in items.iter().enumerate() {
            let _ = write!(out, "{}\n    {}", if i == 0 { "" } else { "," }, line(v));
        }
        out.push_str(if items.is_empty() { "],\n" } else { "\n  ],\n" });
    };
    let mats: Vec<Value> = scene.materials.iter().enumerate().skip(1).filter_map(|(i, m)| material(i, m)).collect();
    list(&mut out, "materials", &mats);
    list(&mut out, "nodes", &nodes);
    out.push_str("  \"models\": [");
    // Voxels are spliced in compactly, 16 to a line.
    for (i, (head, voxels)) in models.iter().enumerate() {
        let head = line(head);
        let _ = write!(out, "{}\n    {},\n     \"voxels\": [{voxels}\n    ]}}", if i == 0 { "" } else { "," }, &head[..head.len() - 1]);
    }
    out.push_str(if models.is_empty() { "]" } else { "\n  ]" });
    let layers: Vec<Value> = w.layers.iter().map(|l| json!({ "id": l.id, "name": l.name, "hidden": l.hidden })).collect();
    let _ = write!(out, ",\n  \"layers\": {}", line(&json!(layers)));
    let a = &w.anim;
    if a.frames > 1 || w.nodes.iter().flatten().any(|n| !n.keys.is_empty()) {
        let anim = json!({ "frames": a.frames, "fps": a.fps, "looping": a.looping, "smooth": a.smooth, "frame": w.frame });
        let _ = write!(out, ",\n  \"animation\": {}", line(&anim));
    }
    out.push_str("\n}\n");
    out
}

/// A scene read back from JSON.
pub struct Doc {
    pub world: World,
    pub palette: Vec<[u8; 4]>,
    /// Colors with a material other than plain diffuse.
    pub materials: Vec<(usize, GpuMaterial)>,
}

fn ivec(v: Option<&Value>, what: &str) -> Result<IVec3> {
    let a: [i64; 3] = v.and_then(|v| serde_json::from_value(v.clone()).ok()).with_context(|| format!("json: {what} must be [x, y, z] whole numbers"))?;
    ensure!(a.iter().all(|x| x.unsigned_abs() < 1 << 24), "json: {what} is out of range");
    Ok(IVec3::new(a[0] as i32, a[1] as i32, a[2] as i32))
}

fn fvec(v: Option<&Value>, what: &str) -> Result<Vec3> {
    let a: [f32; 3] = v.and_then(|v| serde_json::from_value(v.clone()).ok()).with_context(|| format!("json: {what} must be [x, y, z]"))?;
    Ok(Vec3::from(a))
}

fn rot(v: Option<&Value>, what: &str) -> Result<Rot> {
    let Some(v) = v else { return Ok(Rot::IDENTITY) };
    let m: [[i32; 3]; 3] = serde_json::from_value(v.clone()).with_context(|| format!("json: {what} must be 3 rows of 3"))?;
    let r = Rot { m };
    let unit = |row: &[i32; 3]| row.iter().filter(|&&x| x != 0).count() == 1 && row.iter().all(|&x| x.abs() <= 1);
    ensure!(m.iter().all(unit) && r.mul(&r.inverse()) == Rot::IDENTITY, "json: {what} must be 90° turns or flips");
    Ok(r)
}

fn color(s: &str) -> Option<[u8; 4]> {
    let h = s.strip_prefix('#')?;
    let b = |i: usize| u8::from_str_radix(h.get(i..i + 2)?, 16).ok();
    match h.len() {
        6 => Some([b(0)?, b(2)?, b(4)?, 255]),
        8 => Some([b(0)?, b(2)?, b(4)?, b(6)?]),
        _ => None,
    }
}

fn model_volume(m: &Value, k: usize, colors: usize) -> Result<Volume> {
    let size = ivec(m.get("size"), &format!("model {k} size"))?;
    ensure!(size.min_element() >= 1 && size.max_element() <= crate::ops::MAX_DIM, "json: model {k} size must be 1 to {} a side", crate::ops::MAX_DIM);
    let mut v = Volume::new(size);
    for (j, p) in m.get("voxels").and_then(Value::as_array).with_context(|| format!("json: model {k} has no voxels"))?.iter().enumerate() {
        let q: [i64; 4] = serde_json::from_value(p.clone()).with_context(|| format!("json: model {k} voxel {j} must be [x, y, z, color]"))?;
        let at = IVec3::new(q[0] as i32, q[1] as i32, q[2] as i32);
        ensure!(q[..3].iter().all(|&x| x >= 0) && v.contains(at), "json: model {k} voxel {j} is outside its size");
        ensure!(q[3] >= 1 && (q[3] as usize) < colors, "json: model {k} voxel {j} color must be 1 to {}", colors - 1);
        v.set(at, q[3] as u8);
    }
    v.refresh_bricks();
    Ok(v)
}

fn read_material(i: usize, rgba: [u8; 4], o: &Value) -> Result<GpuMaterial> {
    let mut m = crate::scene::material(i as u32, rgba, None);
    let f = |k: &str| o.get(k).and_then(Value::as_f64).map(|x| x as f32);
    m.kind = match o.get("kind").and_then(Value::as_str) {
        Some("metal") => MaterialKind::Metal,
        Some("glass") => MaterialKind::Glass,
        Some("emit") => MaterialKind::Emit,
        Some("blend") => MaterialKind::Blend,
        Some("cloud") => MaterialKind::Media,
        k => bail!("json: material {i} has unknown kind {k:?}"),
    } as u32;
    m.rough = f("rough").unwrap_or(m.rough);
    m.ior = f("ior").unwrap_or(m.ior);
    m.metal = f("metal").unwrap_or(m.metal);
    m.trans = f("trans").unwrap_or(m.trans);
    m.emit = f("emit").unwrap_or(m.emit);
    m.density = f("density").map_or(m.density, |d| d * 10.0);
    m.g = f("phase").unwrap_or(m.g);
    Ok(m)
}

/// Read a JSON export back as the same scene tree.
pub fn read(bytes: &[u8]) -> Result<Doc> {
    let doc: Value = serde_json::from_slice(bytes).context("json: not valid JSON")?;
    ensure!(doc.get("format").and_then(Value::as_str) == Some("voxely"), "json: not a voxely export (needs \"format\": \"voxely\")");
    let version = doc.get("version").and_then(Value::as_u64).unwrap_or(0);
    ensure!((1..=VERSION).contains(&version), "json: unsupported version {version}");
    let mut palette = crate::vox::default_palette();
    let entries = doc.get("palette").and_then(Value::as_array).context("json: no palette")?;
    let colors = entries.len().min(256);
    for (i, c) in entries.iter().enumerate().take(256) {
        palette[i] = c.as_str().and_then(color).with_context(|| format!("json: bad palette entry {i}"))?;
    }
    let mut materials = Vec::new();
    for o in doc.get("materials").and_then(Value::as_array).into_iter().flatten() {
        let i = o.get("index").and_then(Value::as_u64).filter(|i| (1..256).contains(i)).context("json: material index must be 1 to 255")? as usize;
        materials.push((i, read_material(i, palette[i], o)?));
    }
    let models = doc.get("models").and_then(Value::as_array).context("json: no models")?;
    let mut world = World::empty();
    if let Some(layers) = doc.get("layers").and_then(Value::as_array) {
        world.layers = layers
            .iter()
            .map(|l| Layer { id: l.get("id").and_then(Value::as_i64).unwrap_or(0) as i32, name: l.get("name").and_then(Value::as_str).unwrap_or_default().to_string(), hidden: l.get("hidden").and_then(Value::as_bool).unwrap_or(false) })
            .collect();
    }
    let mut ids = std::collections::HashMap::new();
    let mut bricks = 0;
    for (k, o) in doc.get("nodes").and_then(Value::as_array).context("json: no nodes")?.iter().enumerate() {
        let what = format!("node {k}");
        let id = o.get("id").and_then(Value::as_u64).with_context(|| format!("json: {what} has no id"))?;
        let parent = match o.get("parent").and_then(Value::as_u64) {
            None => ROOT,
            Some(p) => *ids.get(&p).with_context(|| format!("json: {what}'s parent {p} must come before it"))?,
        };
        let kind = match o.get("type").and_then(Value::as_str) {
            Some("group") => Kind::Group,
            Some("part") => {
                let i = o.get("model").and_then(Value::as_u64).with_context(|| format!("json: {what} has no model"))? as usize;
                let v = model_volume(models.get(i).with_context(|| format!("json: {what}'s model {i} is missing"))?, i, colors)?;
                bricks += v.cells.allocated();
                Kind::Model(v)
            }
            t => bail!("json: {what} type must be group or part, not {t:?}"),
        };
        ensure!(!matches!(kind, Kind::Group) || world.node(parent).is_some_and(Node::is_group), "json: {what} is a group attached to a part");
        let mut flip = Vec::new();
        let mut flip_active = 0;
        for (j, d) in o.get("drawings").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let frame = d.get("frame").and_then(Value::as_u64).with_context(|| format!("json: {what} drawing {j} has no frame"))? as u32;
            let i = d.get("model").and_then(Value::as_u64).with_context(|| format!("json: {what} drawing {j} has no model"))? as usize;
            let volume = if Some(i as u64) == o.get("model").and_then(Value::as_u64) {
                flip_active = j;
                None
            } else {
                let v = model_volume(models.get(i).with_context(|| format!("json: {what} drawing model {i} is missing"))?, i, colors)?;
                bricks += v.cells.allocated();
                Some(v)
            };
            flip.push(Slot { frame, volume });
        }
        ensure!(flip.is_empty() || flip.iter().filter(|s| s.volume.is_none()).count() == 1, "json: {what}'s drawings must include its shown model once");
        let mut keys = Vec::new();
        for (j, kv) in o.get("keys").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let kw = format!("{what} key {j}");
            keys.push(Key {
                frame: kv.get("frame").and_then(Value::as_u64).with_context(|| format!("json: {kw} has no frame"))? as u32,
                rot: rot(kv.get("rotation"), &kw)?,
                t: ivec(kv.get("translation"), &format!("{kw} translation"))?,
                tilt: kv.get("tilt").map_or(Ok(Vec3::ZERO), |t| fvec(Some(t), &format!("{kw} tilt")))?,
            });
        }
        keys.sort_by_key(|k| k.frame);
        let sockets = o
            .get("sockets")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|s| Ok(Socket { name: s.get("name").and_then(Value::as_str).unwrap_or_default().to_string(), pos: fvec(s.get("pos"), &format!("{what} socket"))? }))
            .collect::<Result<Vec<_>>>()?;
        let node = Node {
            name: o.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
            hidden: o.get("hidden").and_then(Value::as_bool).unwrap_or(false),
            layer: o.get("layer").and_then(Value::as_i64).unwrap_or(0) as i32,
            rot: rot(o.get("rotation"), &what)?,
            t: o.get("translation").map_or(Ok(IVec3::ZERO), |t| ivec(Some(t), &format!("{what} translation")))?,
            parent: Some(parent),
            children: Vec::new(),
            kind,
            pivot: o.get("pivot").map(|p| fvec(Some(p), &format!("{what} pivot"))).transpose()?,
            tilt: o.get("tilt").map_or(Ok(Vec3::ZERO), |t| fvec(Some(t), &format!("{what} tilt")))?,
            sockets,
            keys,
            flip,
            flip_active,
        };
        let new = world.nodes.len();
        world.nodes.push(Some(node));
        if let Some(p) = world.node_mut(parent) {
            p.children.push(new);
        }
        ensure!(ids.insert(id, new).is_none(), "json: node id {id} is used twice");
    }
    ensure!(bricks <= crate::scene::MAX_BRICKS, "json: too large ({bricks} 8x8x8 bricks; the limit is {})", crate::scene::MAX_BRICKS);
    if let Some(a) = doc.get("animation") {
        let an = &mut world.anim;
        an.frames = a.get("frames").and_then(Value::as_u64).map_or(an.frames, |f| f.clamp(1, 100_000) as u32);
        an.fps = a.get("fps").and_then(Value::as_f64).map_or(an.fps, |f| f as f32);
        an.looping = a.get("looping").and_then(Value::as_bool).unwrap_or(an.looping);
        an.smooth = a.get("smooth").and_then(Value::as_bool).unwrap_or(an.smooth);
        world.frame = a.get("frame").and_then(Value::as_u64).map_or(0, |f| f as u32).min(an.frames - 1);
    }
    Ok(Doc { world, palette, materials })
}

impl Doc {
    /// A scene of it: the file's palette and materials.
    pub fn scene(self) -> Scene {
        let mut s = Scene::from_world(self.world, self.palette);
        for (i, m) in self.materials {
            s.materials[i] = m;
        }
        s.rebuild_lights();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Volume;

    #[test]
    fn valid_json_with_tree_and_models() {
        let mut w = World::empty();
        let mut a = Volume::new(IVec3::new(2, 1, 1));
        a.set(IVec3::ZERO, 1);
        a.set(IVec3::X, 2);
        let mut b = Volume::new(IVec3::new(1, 1, 3));
        b.set(IVec3::new(0, 0, 2), 3);
        let ia = w.add_model(ROOT, "a", a, IVec3::new(4, 0, 0));
        let ib = w.add_model(ROOT, "b", b, IVec3::ZERO);
        let g = w.group(&[ia, ib]).unwrap();
        w.node_mut(g).unwrap().name = "both".into();
        let mut s = Scene::from_world(w, crate::vox::default_palette());
        s.materials[2].kind = MaterialKind::Metal as u32;
        let v: Value = serde_json::from_str(&to_string(&s)).unwrap();
        assert_eq!(v["format"], "voxely");
        assert_eq!(v["palette"].as_array().unwrap().len(), 256);
        assert_eq!(v["materials"][0]["index"], 2);
        assert_eq!(v["materials"][0]["kind"], "metal");
        let nodes = v["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0]["type"], "group");
        assert_eq!(nodes[0]["parent"], Value::Null);
        assert_eq!(nodes[1]["parent"], nodes[0]["id"]);
        let m = &v["models"][0];
        assert_eq!(m["name"], "a");
        assert_eq!(m["position"], json!([4, 0, 0]));
        assert_eq!(m["voxels"], json!([[0, 0, 0, 1], [1, 0, 0, 2]]));
        assert_eq!(v["models"][1]["voxels"], json!([[0, 0, 2, 3]]));
        assert!(v.get("animation").is_none());
    }

    /// Every field the tree keeps, compared node by node.
    fn same_tree(a: &World, b: &World) {
        let (ia, ib) = (a.models().len(), b.models().len());
        assert_eq!(ia, ib);
        let mut na = Vec::new();
        let mut nb = Vec::new();
        a.visit(ROOT, &mut |id, _| na.push(id));
        b.visit(ROOT, &mut |id, _| nb.push(id));
        assert_eq!(na.len(), nb.len());
        for (&x, &y) in na.iter().zip(&nb).skip(1) {
            let (p, q) = (a.node(x).unwrap(), b.node(y).unwrap());
            assert_eq!(a.label(x), b.label(y));
            assert_eq!(a.label(p.parent.unwrap()), b.label(q.parent.unwrap()), "{}", a.label(x));
            assert_eq!((p.hidden, p.layer, p.rot, p.t, p.children.len()), (q.hidden, q.layer, q.rot, q.t, q.children.len()), "{}", a.label(x));
            assert!((p.tilt - q.tilt).abs().max_element() < 1e-3 && p.pivot.zip(q.pivot).is_none_or(|(u, v)| (u - v).abs().max_element() < 1e-3));
            assert_eq!(p.pivot.is_some(), q.pivot.is_some());
            assert_eq!(p.sockets.len(), q.sockets.len());
            assert_eq!(p.keys.iter().map(|k| (k.frame, k.rot, k.t)).collect::<Vec<_>>(), q.keys.iter().map(|k| (k.frame, k.rot, k.t)).collect::<Vec<_>>(), "{}", a.label(x));
            assert_eq!(p.flip_active, q.flip_active);
            let slots = |n: &Node| n.flip.iter().map(|s| (s.frame, s.volume.as_ref().map(|v| (v.dims, v.filled_sorted())))).collect::<Vec<_>>();
            assert_eq!(slots(p), slots(q), "{}", a.label(x));
            assert_eq!(p.volume().map(|v| (v.dims, v.filled_sorted())), q.volume().map(|v| (v.dims, v.filled_sorted())), "{}", a.label(x));
        }
        assert_eq!((a.anim.clone(), a.frame), (b.anim.clone(), b.frame));
    }

    #[test]
    fn rigged_animated_scene_round_trips() {
        let mut w = World::empty();
        let rig = crate::rig::humanoid(&mut w, IVec3::new(3, 0, 0), 1, "", (10, 20, 30));
        w.anim.frames = 8;
        crate::rig::apply_motion(&mut w, Some(rig), "walk", 8, 1.0).unwrap();
        let parts = w.models();
        // A flipbook drawing from frame 4 on, drawn differently.
        let head = parts[1];
        w.set_frame(4);
        assert!(w.split_frame(head));
        if let Some(Kind::Model(v)) = w.node_mut(head).map(|n| &mut n.kind) {
            v.set(IVec3::ZERO, 40);
        }
        w.set_frame(2);
        let n = w.node_mut(parts[2]).unwrap();
        n.tilt = Vec3::new(0.0, 0.0, 30.0);
        n.pivot = Some(Vec3::new(0.5, 1.5, 2.0));
        n.sockets.push(Socket { name: "grip".into(), pos: Vec3::new(1.0, 0.5, 0.0) });
        w.node_mut(parts[3]).unwrap().hidden = true;
        let mut s = Scene::from_world(w, crate::vox::default_palette());
        s.world_mode();
        s.materials[20].kind = MaterialKind::Metal as u32;
        s.materials[20].metal = 0.75;
        let text = to_string(&s);
        let doc = read(text.as_bytes()).unwrap();
        same_tree(&s.world, &doc.world);
        assert_eq!(doc.palette, s.palette);
        assert_eq!(doc.materials.len(), 1);
        assert_eq!((doc.materials[0].0, doc.materials[0].1.metal), (20, 0.75));
        // The drawing still plays: frame 4 shows it, frame 0 the original.
        let back = doc.scene();
        let mut w2 = back.world.clone();
        w2.set_frame(5);
        let mut w1 = s.world.clone();
        w1.set_frame(5);
        same_tree(&w1, &w2);
        // Written again (ids renumbered in tree order), it reads the same.
        same_tree(&s.world, &read(to_string(&back).as_bytes()).unwrap().world);
    }

    #[test]
    fn rejects_broken_trees() {
        let doc = |nodes: &str| format!(r##"{{"format":"voxely","version":1,"palette":["#00000000","#ff0000ff"],"nodes":[{nodes}],"models":[{{"size":[1,1,1],"voxels":[[0,0,0,1]]}}]}}"##);
        assert!(read(doc(r#"{"id":1,"type":"part","model":0}"#).as_bytes()).is_ok());
        assert!(read(doc(r#"{"id":1,"type":"part","model":0,"parent":7}"#).as_bytes()).is_err());
        assert!(read(doc(r#"{"id":1,"type":"part","model":3}"#).as_bytes()).is_err());
        assert!(read(doc(r#"{"id":1,"type":"part","model":0},{"id":2,"type":"group","parent":1}"#).as_bytes()).is_err());
        assert!(read(doc(r#"{"id":1,"type":"part","model":0,"drawings":[{"frame":0,"model":0},{"frame":2,"model":0}]}"#).as_bytes()).is_err());
    }
}
