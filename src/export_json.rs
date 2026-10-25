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
//!       "keys": [{ "frame", "rotation", "translation", "tilt" }]
//!     }                            // (the last four only when set)
//!   ],
//!   "models": [
//!     { "node": id, "name", "size": [x,y,z],      // local size
//!       "position": [x,y,z],                      // world min corner
//!       "rotation": [[..],[..],[..]],             // to world, rows
//!       "voxels": [[x,y,z,colorIndex], ...] }     // local coordinates
//!   ],
//!   "animation": { "frames", "fps", "looping", "smooth", "frame" } // if animated
//! }
//! ```
//!
//! Local to world: with `R = rotation`, for each row `i` whose nonzero
//! entry `s` is in column `j`, `world[i] = position[i] + v[j]` when `s > 0`
//! and `position[i] + size[j] - 1 - v[j]` when `s < 0`. With the identity
//! that is just `position + v`. A part with a free rotation (`tilt`) is
//! resampled when shown; its `position` is then its tilted box's corner.
//! Flipbook drawings other than the one shown are not written.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use glam::{IVec3, Vec3};
use serde_json::{Value, json};

use crate::scene::{GpuMaterial, MaterialKind, Scene};
use crate::world::{ROOT, Rot, World};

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

/// Tree nodes, and per part its header plus its voxels as compact JSON.
fn nodes_and_models(w: &World) -> (Vec<Value>, Vec<(Value, String)>) {
    let mut nodes = Vec::new();
    let mut models = Vec::new();
    let mut ids = Vec::new();
    w.visit(ROOT, &mut |id, _| ids.push(id));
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
            o["model"] = json!(models.len());
            let mut voxels = String::new();
            for (k, (p, c)) in v.filled_sorted().into_iter().enumerate() {
                let sep = match k {
                    0 => "\n      ",
                    k if k % 16 == 0 => ",\n      ",
                    _ => ",",
                };
                let _ = write!(voxels, "{sep}[{},{},{},{c}]", p.x, p.y, p.z);
            }
            let head = json!({
                "node": id,
                "name": w.label(id),
                "size": v3(v.dims),
                "position": v3(lo),
                "rotation": rows(w.place(id).rot),
            });
            models.push((head, voxels));
        }
        nodes.push(o);
    }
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
    let a = &w.anim;
    if a.frames > 1 || w.nodes.iter().flatten().any(|n| !n.keys.is_empty()) {
        let anim = json!({ "frames": a.frames, "fps": a.fps, "looping": a.looping, "smooth": a.smooth, "frame": w.frame });
        let _ = write!(out, ",\n  \"animation\": {}", line(&anim));
    }
    out.push_str("\n}\n");
    out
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
}
