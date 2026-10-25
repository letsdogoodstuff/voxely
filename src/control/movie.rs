//! Movies: turntables and animations rendered out to GIF, PNG frames or MP4.

use std::path::PathBuf;

use anyhow::{Result, bail};
use serde_json::{Value, json};

use super::{Ctx, image, int, num, string, text, tool};
use crate::app;
use crate::movie::{Job, Look, Motion, MovieSettings, Output};

pub const PART_TOOLS: &[&str] = &[];

pub fn tools() -> Vec<Value> {
    vec![tool(
        "render_movie",
        "Render a movie file from the window's camera and render settings: a turntable (the camera goes once around its target), the animation played through, or both (the animation loops while the camera goes around). \
         Path traced by default, or look \"model\" for the modeler's flat view (much faster). Writes a looping GIF, a folder of numbered PNG frames, or an MP4 (needs ffmpeg). \
         Returns the file and a strip of a few frames. Path tracing takes a while: frames × samples, so keep samples modest (default 64) and try a small size first.",
        json!({
            "motion": { "type": "string", "enum": ["turntable", "animation", "both"], "description": "Default turntable" },
            "look": { "type": "string", "enum": ["render", "model"], "description": "render: path traced (default); model: the modeler view" },
            "format": { "type": "string", "enum": ["gif", "png", "mp4"], "description": "gif (default), png: a folder of frames, mp4: H.264 through ffmpeg" },
            "frames": { "type": "integer", "description": "Turntable frames (default 48; with both, rounded up to whole loops of the animation)" },
            "turns": { "type": "number", "description": "Times around (default 1; negative is clockwise)" },
            "fps": { "type": "number", "description": "Turntable frames per second (default 24); the animation plays at its own fps" },
            "width": { "type": "integer", "description": "Default: the Image size in the render panel" },
            "height": { "type": "integer" },
            "samples": { "type": "integer", "description": "Path-traced samples per pixel per frame (default 64)" },
            "path": { "type": "string", "description": "Output file, or folder for png (default: <workspace>/export/<project>-<motion>-<time>.<ext>)" },
        }),
        &[],
    )]
}

pub fn dispatch(ctx: &mut Ctx, name: &str, a: &Value) -> Option<Result<Vec<Value>>> {
    match name {
        "render_movie" => Some(render_movie(ctx, a)),
        _ => None,
    }
}

/// Movie settings from tool arguments, starting from `base`.
pub fn settings(a: &Value, base: MovieSettings) -> Result<MovieSettings> {
    let mut s = base;
    if let Some(m) = string(a, "motion") {
        s.motion = match m {
            "turntable" => Motion::Turntable,
            "animation" => Motion::Animation,
            "both" => Motion::Both,
            m => bail!("unknown motion {m:?}; use turntable, animation or both"),
        };
    }
    if let Some(l) = string(a, "look") {
        s.look = match l {
            "render" => Look::Render,
            "model" => Look::Model,
            l => bail!("unknown look {l:?}; use render or model"),
        };
    }
    if let Some(f) = string(a, "format") {
        s.output = match f {
            "gif" => Output::Gif,
            "png" | "frames" => Output::Frames,
            "mp4" => Output::Mp4,
            f => bail!("unknown format {f:?}; use gif, png or mp4"),
        };
    }
    if let Some(n) = int(a, "frames") {
        s.frames = n.clamp(1, 10_000) as u32;
    }
    if let Some(t) = num(a, "turns") {
        s.turns = t;
    }
    if let Some(f) = num(a, "fps") {
        s.fps = f.clamp(1.0, 120.0);
    }
    if let Some(n) = int(a, "samples") {
        s.spp = n.clamp(1, 65536) as u32;
    }
    Ok(s)
}

fn render_movie(ctx: &mut Ctx, a: &Value) -> Result<Vec<Value>> {
    let s = settings(a, MovieSettings::default())?;
    let image_size = ctx.ed.image;
    let size = (int(a, "width").map_or(image_size.width, |w| w.max(16) as u32), int(a, "height").map_or(image_size.height, |h| h.max(16) as u32));
    let path = match string(a, "path") {
        Some(p) => PathBuf::from(p),
        None => crate::movie::movie_path(&app::workspace_dir().join("export"), &ctx.ed.name(), &s),
    };
    ctx.scene.settings = ctx.r.settings.clone();
    let made = Job::start(ctx.r, ctx.scene, &s, size, path)?.run()?;
    ctx.ed.export_status = Some(made.summary());
    let (w, h, px) = &made.sheet;
    Ok(vec![text(made.summary()), image(*w, *h, px)?])
}
