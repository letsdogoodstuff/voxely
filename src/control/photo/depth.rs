//! Monocular depth: Depth Anything V2 (small, ONNX) run locally through
//! ONNX Runtime. The model is downloaded once into the user's cache folder.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use ort::session::Session;
use ort::value::Tensor;

use crate::control::surface::Image;

const MODEL_FILE: &str = "depth-anything-v2-small.onnx";
const MODEL_URL: &str = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx";
/// The network's input: the long side, a multiple of its 14-pixel patches.
const INPUT_LONG: usize = 518;
const PATCH: usize = 14;

/// Relative depth per pixel, at the image's own resolution.
pub struct DepthMap {
    pub w: usize,
    pub h: usize,
    /// Disparity (inverse depth up to scale and shift), normalized so the
    /// 1st percentile is 0 (far) and the 99th is 1 (near); clamped to 0..1.
    pub disp: Vec<f32>,
}

impl DepthMap {
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.disp[y.min(self.h - 1) * self.w + x.min(self.w - 1)]
    }

    /// Bilinear sample at a pixel position (pixel centers at +0.5).
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let fx = (x - 0.5).clamp(0.0, (self.w - 1) as f32);
        let fy = (y - 0.5).clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (fx as usize, fy as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let a = self.at(x0, y0) * (1.0 - tx) + self.at(x1, y0) * tx;
        let b = self.at(x0, y1) * (1.0 - tx) + self.at(x1, y1) * tx;
        a * (1.0 - ty) + b * ty
    }
}

/// Where models are kept: $VOXELY_MODELS, else the platform cache folder.
pub fn models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("VOXELY_MODELS") {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    let cache = if cfg!(target_os = "macos") {
        home.join("Library").join("Caches")
    } else {
        std::env::var_os("XDG_CACHE_HOME").map_or_else(|| home.join(".cache"), PathBuf::from)
    };
    cache.join("voxely").join("models")
}

/// The model file, downloading it (about 100 MB, once) if missing.
fn model_path() -> Result<PathBuf> {
    let dir = models_dir();
    let path = dir.join(MODEL_FILE);
    if path.exists() {
        return Ok(path);
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let tmp = dir.join(format!("{MODEL_FILE}.part"));
    log::info!("downloading the depth model to {}", path.display());
    let status = std::process::Command::new("curl")
        .args(["-L", "--fail", "--silent", "--show-error", "-o"])
        .arg(&tmp)
        .arg(MODEL_URL)
        .status()
        .context("running curl to download the depth model")?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        bail!("downloading the depth model from {MODEL_URL} failed; put {MODEL_FILE} in {} by hand", dir.display());
    }
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

fn session() -> Result<&'static Mutex<Session>> {
    static SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
    if let Some(s) = SESSION.get() {
        return Ok(s);
    }
    let path = model_path()?;
    let s = Session::builder()
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(&path)
        .map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
    Ok(SESSION.get_or_init(|| Mutex::new(s)))
}

/// Estimate depth for a picture. Transparent pixels are treated as far.
pub fn estimate(img: &Image) -> Result<DepthMap> {
    if img.w < 8 || img.h < 8 {
        bail!("the picture is too small for depth ({}x{})", img.w, img.h);
    }
    let scale = INPUT_LONG as f32 / img.w.max(img.h) as f32;
    let snap = |n: usize| (((n as f32 * scale) / PATCH as f32).round() as usize).max(1) * PATCH;
    let (iw, ih) = (snap(img.w), snap(img.h));
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let mut data = vec![0f32; 3 * iw * ih];
    for y in 0..ih {
        for x in 0..iw {
            let c = bilinear(img, (x as f32 + 0.5) * img.w as f32 / iw as f32, (y as f32 + 0.5) * img.h as f32 / ih as f32);
            for k in 0..3 {
                data[k * iw * ih + y * iw + x] = (c[k] / 255.0 - MEAN[k]) / STD[k];
            }
        }
    }
    let raw = {
        let mut s = session()?.lock().map_err(|_| anyhow!("depth model lock poisoned"))?;
        let input = Tensor::from_array(([1usize, 3, ih, iw], data)).map_err(|e| anyhow!("{e}"))?;
        let out = s.run(ort::inputs![input]).map_err(|e| anyhow!("depth model: {e}"))?;
        let (shape, d) = out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let n = shape.len();
        if n < 2 || shape[n - 1] as usize != iw || shape[n - 2] as usize != ih {
            bail!("unexpected depth output shape {shape:?}");
        }
        d.to_vec()
    };
    // Normalize by robust percentiles.
    let mut sorted = raw.clone();
    sorted.sort_by(f32::total_cmp);
    let lo = sorted[sorted.len() / 100];
    let hi = sorted[sorted.len() * 99 / 100].max(lo + 1e-6);
    let low = DepthMap { w: iw, h: ih, disp: raw.iter().map(|v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0)).collect() };
    // Back to the picture's resolution.
    let mut disp = Vec::with_capacity(img.w * img.h);
    for y in 0..img.h {
        for x in 0..img.w {
            let d = low.sample((x as f32 + 0.5) * iw as f32 / img.w as f32, (y as f32 + 0.5) * ih as f32 / img.h as f32);
            disp.push(if img.px[y * img.w + x][3] < 128 { 0.0 } else { d });
        }
    }
    Ok(DepthMap { w: img.w, h: img.h, disp })
}

fn bilinear(img: &Image, x: f32, y: f32) -> [f32; 3] {
    let fx = (x - 0.5).clamp(0.0, (img.w - 1) as f32);
    let fy = (y - 0.5).clamp(0.0, (img.h - 1) as f32);
    let (x0, y0) = (fx as usize, fy as usize);
    let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let p = |x: usize, y: usize| img.px[y * img.w + x];
    let mut out = [0f32; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let a = p(x0, y0)[k] as f32 * (1.0 - tx) + p(x1, y0)[k] as f32 * tx;
        let b = p(x0, y1)[k] as f32 * (1.0 - tx) + p(x1, y1)[k] as f32 * tx;
        *o = a * (1.0 - ty) + b * ty;
    }
    out
}
