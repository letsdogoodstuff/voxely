//! Photos and pictures of whole scenes to voxels: monocular depth, the
//! camera that took the picture, regions (objects, ground, sky), building
//! the scene as parts, and measuring it from the photo's own camera.
//!
//! Submodules each own their tools: analyze (depth, camera, regions),
//! build (regions to parts), compare (measure and paint from the camera).

mod analyze;
mod build;
mod camera;
mod compare;
mod depth;
mod pitch;

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::Value;

use super::Ctx;
use super::surface::{Image, load_image};
pub use camera::{PhotoCam, Placement};
pub use depth::DepthMap;

/// A picture with its depth.
pub struct Photo {
    pub path: PathBuf,
    pub img: Image,
    pub depth: DepthMap,
}

/// What a region of the picture is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    /// A thing: character, prop, building, vehicle, rock, tree ...
    Object,
    /// The floor or terrain everything stands on.
    Ground,
    /// Sky or empty background: not built, becomes the render background.
    Sky,
    /// Far scenery: built as a thin relief.
    Backdrop,
}

impl RegionKind {
    pub fn key(self) -> &'static str {
        match self {
            RegionKind::Object => "object",
            RegionKind::Ground => "ground",
            RegionKind::Sky => "sky",
            RegionKind::Backdrop => "backdrop",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "object" => RegionKind::Object,
            "ground" => RegionKind::Ground,
            "sky" => RegionKind::Sky,
            "backdrop" => RegionKind::Backdrop,
            _ => return None,
        })
    }
}

/// A numbered area of the picture (ids start at 1; 0 = unassigned).
#[derive(Clone, Debug)]
pub struct Region {
    pub id: u16,
    pub name: Option<String>,
    pub kind: RegionKind,
    /// Pixel box, inclusive: [x0, y0, x1, y1].
    pub bbox: [usize; 4],
    pub pixels: usize,
}

/// The photo being turned into a scene, shared by the photo tools.
#[derive(Default)]
pub struct State {
    pub photo: Option<Photo>,
    pub cam: Option<PhotoCam>,
    /// Region id per pixel (row-major, picture size); 0 = none.
    pub labels: Vec<u16>,
    pub regions: Vec<Region>,
    /// Regions that look emissive (lava, crystals, lamps), by id.
    pub glow: Vec<u16>,
    /// Height (z) of the floor in photo space, when analyze_scene found a
    /// level floor (the camera is then `-floor_z` above it).
    pub floor_z: Option<f32>,
    /// Set once the scene is built: photo space to world.
    pub place: Option<Placement>,
    /// Region id to the part built from it.
    pub parts: Vec<(u16, String)>,
}

impl State {
    pub fn region(&self, id: u16) -> Option<&Region> {
        self.regions.iter().find(|r| r.id == id)
    }
}

/// Load a picture and estimate its depth, reusing the current photo when
/// it is the same file.
pub fn load_photo<'a>(st: &'a mut State, path: &Path) -> Result<&'a Photo> {
    let same = st.photo.as_ref().is_some_and(|p| p.path == path);
    if !same {
        let img = load_image(path)?;
        let depth = depth::estimate(&img)?;
        st.photo = Some(Photo { path: path.to_path_buf(), img, depth });
        st.cam = None;
        st.labels.clear();
        st.regions.clear();
        st.glow.clear();
        st.floor_z = None;
        st.place = None;
        st.parts.clear();
    }
    Ok(st.photo.as_ref().expect("just loaded"))
}

pub const PART_TOOLS: &[&str] = &[];

/// Automatic builds from depth and photo-colored painting make lumpy,
/// speckled models, so agents aren't offered them (they still dispatch).
const UNLISTED: &[&str] = &["build_scene_from_image", "paint_from_image"];

pub fn tools() -> Vec<Value> {
    let mut t = analyze::tools();
    t.extend(build::tools());
    t.extend(compare::tools());
    t.retain(|t| !UNLISTED.contains(&t["name"].as_str().unwrap_or("")));
    t
}

pub fn dispatch(ctx: &mut Ctx, name: &str, args: &Value) -> Option<Result<Vec<Value>>> {
    analyze::dispatch(ctx, name, args)
        .or_else(|| build::dispatch(ctx, name, args))
        .or_else(|| compare::dispatch(ctx, name, args))
}
