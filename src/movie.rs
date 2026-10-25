//! Movies: a turntable around the model, the animation played through, or
//! both at once, path traced or drawn by the modeler, written as a GIF, a
//! folder of PNG frames or (when ffmpeg is installed) an MP4.
//!
//! A `Job` renders from its own copy of the scene, so the window stays
//! usable and nothing about the live scene changes. The window runs a few
//! samples per frame (`step`); the MCP tool runs it to the end (`run`).

use std::f32::consts::TAU;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use glam::Vec3;

use crate::gpu::{Camera, Renderer};
use crate::scene::{Projection, Scene};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    /// The camera goes around the model.
    Turntable,
    /// The timeline plays through once.
    Animation,
    /// The animation loops while the camera goes around.
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// Path traced with the render settings.
    Render,
    /// The modeler's flat view: fast.
    Model,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Gif,
    /// A folder of numbered PNGs.
    Frames,
    /// H.264 through ffmpeg.
    Mp4,
}

impl Motion {
    pub fn name(self) -> &'static str {
        match self {
            Motion::Turntable => "turntable",
            Motion::Animation => "animation",
            Motion::Both => "movie",
        }
    }
    fn animates(self) -> bool {
        self != Motion::Turntable
    }
    fn turns(self) -> bool {
        self != Motion::Animation
    }
}

impl Output {
    pub fn extension(self) -> &'static str {
        match self {
            Output::Gif => "gif",
            Output::Frames => "",
            Output::Mp4 => "mp4",
        }
    }
}

/// What to make; the size comes from the Image settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovieSettings {
    pub motion: Motion,
    pub look: Look,
    pub output: Output,
    /// Turntable frames for one pass around (with Both: rounded up to whole
    /// loops of the animation).
    pub frames: u32,
    /// Times around over the movie; negative goes clockwise.
    pub turns: f32,
    /// Turntable speed; the animation plays at its own fps.
    pub fps: f32,
    /// Samples per pixel per frame when path tracing.
    pub spp: u32,
}

impl Default for MovieSettings {
    fn default() -> Self {
        MovieSettings { motion: Motion::Turntable, look: Look::Render, output: Output::Gif, frames: 48, turns: 1.0, fps: 24.0, spp: 64 }
    }
}

/// ffmpeg, if installed. Apps started from the Finder get a short PATH, so
/// the usual install folders are searched too.
pub fn ffmpeg() -> Option<PathBuf> {
    static FOUND: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOUND
        .get_or_init(|| {
            let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
            let path = std::env::var_os("PATH").unwrap_or_default();
            std::env::split_paths(&path)
                .chain(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(PathBuf::from))
                .map(|d| d.join(name))
                .find(|p| p.is_file())
        })
        .clone()
}

/// Frames and fps for `s` with an animation of `frames` at `fps`.
pub fn plan(s: &MovieSettings, anim: &crate::anim::Anim) -> (u32, f32) {
    let spin = s.frames.clamp(1, 10_000);
    match s.motion {
        Motion::Turntable => (spin, s.fps.clamp(1.0, 120.0)),
        Motion::Animation => (anim.frames.max(1), anim.fps.max(0.5)),
        Motion::Both => (spin.div_ceil(anim.frames.max(1)) * anim.frames.max(1), anim.fps.max(0.5)),
    }
}

/// A new movie path in `dir`: `castle-turntable-1761300000.gif`, or a
/// folder for frames.
pub fn movie_path(dir: &Path, project: &str, s: &MovieSettings) -> PathBuf {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let name = format!("{project}-{}-{secs}", s.motion.name());
    match s.output {
        Output::Frames => dir.join(name),
        o => dir.join(format!("{name}.{}", o.extension())),
    }
}

enum Sink {
    Gif(gif::Encoder<BufWriter<std::fs::File>>, u16),
    Frames(PathBuf),
    Mp4(std::process::Child),
}

impl Sink {
    fn open(output: Output, path: &Path, (w, h): (u32, u32), fps: f32) -> Result<Sink> {
        let dir = if output == Output::Frames { path } else { path.parent().unwrap_or(Path::new(".")) };
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        Ok(match output {
            Output::Gif => {
                if w > u16::MAX as u32 || h > u16::MAX as u32 {
                    bail!("a GIF can be at most 65535 pixels a side");
                }
                let file = BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
                let mut enc = gif::Encoder::new(file, w as u16, h as u16, &[])?;
                enc.set_repeat(gif::Repeat::Infinite)?;
                // GIF delays are in hundredths of a second.
                Sink::Gif(enc, (100.0 / fps).round().max(2.0) as u16)
            }
            Output::Frames => Sink::Frames(path.to_path_buf()),
            Output::Mp4 => {
                let exe = ffmpeg().context("MP4 needs ffmpeg, which isn't installed (brew install ffmpeg); GIF and PNG frames work without it")?;
                let child = std::process::Command::new(exe)
                    .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-r", &format!("{fps}"), "-i", "-"])
                    // H.264 wants even sizes.
                    .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"])
                    .arg(path)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .context("starting ffmpeg")?;
                Sink::Mp4(child)
            }
        })
    }

    fn push(&mut self, index: u32, (w, h): (u32, u32), mut px: Vec<u8>) -> Result<()> {
        match self {
            Sink::Gif(enc, delay) => {
                let mut frame = gif::Frame::from_rgba_speed(w as u16, h as u16, &mut px, 10);
                frame.delay = *delay;
                frame.dispose = gif::DisposalMethod::Background;
                enc.write_frame(&frame)?;
            }
            Sink::Frames(dir) => crate::save_png(&dir.join(format!("frame-{:04}.png", index + 1)), w, h, &px)?,
            Sink::Mp4(child) => {
                // Transparent pixels would come out with stray colors.
                for p in px.chunks_exact_mut(4) {
                    if p[3] < 255 {
                        let a = p[3] as u32;
                        for c in &mut p[..3] {
                            *c = (*c as u32 * a / 255) as u8;
                        }
                        p[3] = 255;
                    }
                }
                child.stdin.as_mut().context("ffmpeg closed")?.write_all(&px).context("writing to ffmpeg")?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        match self {
            Sink::Gif(enc, _) => {
                enc.into_inner()?.flush()?;
            }
            Sink::Frames(_) => {}
            Sink::Mp4(mut child) => {
                drop(child.stdin.take());
                let out = child.wait_with_output()?;
                if !out.status.success() {
                    bail!("ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr).trim());
                }
            }
        }
        Ok(())
    }
}

/// A movie being rendered.
pub struct Job {
    pub settings: MovieSettings,
    pub path: PathBuf,
    pub total: u32,
    pub fps: f32,
    /// Frames written so far.
    pub done: u32,
    scene: Scene,
    renderer: Renderer,
    camera: Camera,
    /// World point the camera looks at (it stays put as parts move).
    target: Vec3,
    projection: Projection,
    size: (u32, u32),
    /// Samples traced into the frame in progress.
    traced: u32,
    sink: Option<Sink>,
    started: Instant,
    /// A few small frames for a contact sheet.
    thumbs: Vec<(u32, u32, Vec<u8>)>,
}

/// What a finished job made.
pub struct Made {
    pub path: PathBuf,
    pub frames: u32,
    pub fps: f32,
    pub size: (u32, u32),
    pub seconds: f32,
    /// Up to 8 frames side by side: width, height, RGBA.
    pub sheet: (u32, u32, Vec<u8>),
}

impl Made {
    pub fn summary(&self) -> String {
        format!(
            "Wrote {} ({} frames at {} fps, {}×{}, {:.1} s of movie) in {:.1} s",
            self.path.display(),
            self.frames,
            self.fps,
            self.size.0,
            self.size.1,
            self.frames as f32 / self.fps,
            self.seconds
        )
    }
}

const THUMBS: u32 = 8;
const THUMB_W: u32 = 200;

impl Job {
    /// Get ready to render `scene` as `r` shows it (camera and render
    /// settings) at `size`, into `path`.
    pub fn start(r: &Renderer, scene: &Scene, s: &MovieSettings, size: (u32, u32), path: PathBuf) -> Result<Job> {
        let (w, h) = (size.0.clamp(16, 8192), size.1.clamp(16, 8192));
        let anim = &scene.world.anim;
        if s.motion == Motion::Animation && anim.frames < 2 {
            bail!("there's only one animation frame; use a turntable, or set the frame count in the timeline");
        }
        if s.look == Look::Model && r.modeler_format().is_none() {
            bail!("no modeler here to draw with; use the path-traced look");
        }
        let (total, fps) = plan(s, anim);
        let mut copy = Scene::from_world(scene.synced_world().into_owned(), scene.palette.clone());
        copy.materials = scene.materials.clone();
        copy.settings = r.settings.clone();
        copy.world_mode();
        if s.motion.animates() && anim.frames > 1 {
            copy.set_frame(0);
        }
        copy.rebuild_lights();
        let format = if s.look == Look::Model { r.modeler_format() } else { None };
        let mut renderer = Renderer::new(r.device.clone(), r.queue.clone(), &copy, format, w, h);
        renderer.settings = r.settings.clone();
        let sink = Sink::open(s.output, &path, (w, h), fps)?;
        Ok(Job {
            settings: *s,
            path,
            total,
            fps,
            done: 0,
            scene: copy,
            renderer,
            camera: r.camera,
            target: r.camera.target + scene.origin.as_vec3(),
            projection: r.settings.projection,
            size: (w, h),
            traced: 0,
            sink: Some(sink),
            started: Instant::now(),
            thumbs: Vec::new(),
        })
    }

    /// Done so far, 0 to 1, counting samples of the frame in progress.
    pub fn progress(&self) -> f32 {
        let part = if self.settings.look == Look::Render { self.traced as f32 / self.settings.spp.max(1) as f32 } else { 0.0 };
        ((self.done as f32 + part) / self.total as f32).min(1.0)
    }

    pub fn finished(&self) -> bool {
        self.done >= self.total
    }

    /// Pose the scene and camera for frame `i`.
    fn pose(&mut self, i: u32) {
        let s = &self.settings;
        let frames = self.scene.world.anim.frames;
        if s.motion.animates() && frames > 1 && self.scene.world.frame != i % frames {
            self.scene.set_frame(i % frames);
            self.scene.rebuild_lights();
            self.renderer.upload_scene(&self.scene, None);
            self.renderer.set_lights(&self.scene.lights, self.scene.light_power);
        }
        let mut cam = self.camera;
        cam.target = self.target - self.scene.origin.as_vec3();
        if s.motion.turns() {
            cam.yaw += TAU * s.turns * i as f32 / self.total as f32;
        }
        self.renderer.set_camera(cam);
        self.renderer.reset();
    }

    /// Work for about `budget` (path tracing: one batch of samples); true
    /// once every frame is written.
    pub fn step(&mut self, budget: Duration) -> Result<bool> {
        let t0 = Instant::now();
        while !self.finished() && t0.elapsed() < budget {
            if self.traced == 0 {
                self.pose(self.done);
            }
            let px = match self.settings.look {
                Look::Model => {
                    let cam = self.renderer.camera;
                    self.renderer.modeler_image_from(self.size.0, self.size.1, &cam, self.projection)?
                }
                Look::Render => {
                    // A few samples per step keeps the window responsive (GPU
                    // work is queued, so the clock can't tell how much).
                    let n = (self.settings.spp.max(1) - self.traced).min(8);
                    self.renderer.accumulate(n);
                    self.traced += n;
                    if self.traced < self.settings.spp.max(1) {
                        return Ok(false);
                    }
                    self.renderer.read_pixels()?
                }
            };
            self.traced = 0;
            self.keep_thumb(&px);
            let (i, size) = (self.done, self.size);
            self.sink.as_mut().context("already finished")?.push(i, size, px)?;
            self.done += 1;
        }
        Ok(self.finished())
    }

    fn keep_thumb(&mut self, px: &[u8]) {
        let every = self.total.div_ceil(THUMBS).max(1);
        if self.done % every != 0 {
            return;
        }
        let (w, h) = self.size;
        let tw = THUMB_W.min(w);
        let th = (h * tw / w).max(1);
        let mut out = vec![0u8; (tw * th * 4) as usize];
        for y in 0..th {
            for x in 0..tw {
                let (sx, sy) = (x * w / tw, y * h / th);
                let s = ((sy * w + sx) * 4) as usize;
                let d = ((y * tw + x) * 4) as usize;
                out[d..d + 4].copy_from_slice(&px[s..s + 4]);
            }
        }
        self.thumbs.push((tw, th, out));
    }

    /// Close the file once every frame is written.
    pub fn finish(mut self) -> Result<Made> {
        if !self.finished() {
            bail!("the movie isn't finished");
        }
        self.sink.take().context("already finished")?.finish()?;
        let (tw, th) = self.thumbs.first().map_or((1, 1), |t| (t.0, t.1));
        let n = self.thumbs.len().max(1) as u32;
        let mut sheet = vec![0u8; (tw * n * th * 4) as usize];
        for (k, (_, _, px)) in self.thumbs.iter().enumerate() {
            for y in 0..th as usize {
                let row = &px[y * tw as usize * 4..(y + 1) * tw as usize * 4];
                let at = (y * (tw * n) as usize + k * tw as usize) * 4;
                sheet[at..at + row.len()].copy_from_slice(row);
            }
        }
        Ok(Made { path: self.path, frames: self.total, fps: self.fps, size: self.size, seconds: self.started.elapsed().as_secs_f32(), sheet: (tw * n, th, sheet) })
    }

    /// Stop early, removing what was written.
    pub fn cancel(mut self) {
        if let Some(Sink::Mp4(mut child)) = self.sink.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = if self.settings.output == Output::Frames { std::fs::remove_dir_all(&self.path) } else { std::fs::remove_file(&self.path) };
    }

    /// Render the whole movie now.
    pub fn run(mut self) -> Result<Made> {
        while !self.step(Duration::from_secs(3600))? {}
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::Anim;

    #[test]
    fn plans() {
        let s = MovieSettings { frames: 30, fps: 20.0, ..Default::default() };
        let anim = Anim { frames: 8, fps: 12.0, ..Default::default() };
        assert_eq!(plan(&s, &anim), (30, 20.0));
        assert_eq!(plan(&MovieSettings { motion: Motion::Animation, ..s }, &anim), (8, 12.0));
        // Whole loops of the animation while going around.
        assert_eq!(plan(&MovieSettings { motion: Motion::Both, ..s }, &anim), (32, 12.0));
    }

    #[test]
    fn names() {
        let s = MovieSettings::default();
        let p = movie_path(Path::new("/x"), "castle", &s);
        assert!(p.to_string_lossy().starts_with("/x/castle-turntable-") && p.extension().is_some_and(|e| e == "gif"));
        let f = movie_path(Path::new("/x"), "castle", &MovieSettings { output: Output::Frames, motion: Motion::Animation, ..s });
        assert!(f.extension().is_none() && f.to_string_lossy().contains("castle-animation-"));
    }
}
