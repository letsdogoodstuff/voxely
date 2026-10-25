//! The camera that took a photo, and the mapping between its pixels and
//! "photo space" and the voxel world.
//!
//! Photo space: the camera at the origin, z up, looking along +y when the
//! pitch is 0 (so the photo is a FRONT view: screen right = +x). Units are
//! arbitrary (the near plane at disparity 1 is 1 unit away).
//! The voxel world is photo space scaled and moved: world = p * scale + offset.

use glam::{Mat3, Vec3};

use crate::gpu::Camera;

#[derive(Clone, Copy, Debug)]
pub struct PhotoCam {
    /// Picture size in pixels.
    pub w: usize,
    pub h: usize,
    /// Vertical field of view, degrees.
    pub fov_y: f32,
    /// Degrees the camera looks down (negative: up).
    pub pitch: f32,
    /// Degrees the picture is rotated clockwise (a tilted horizon).
    pub roll: f32,
    /// Ratio of the farthest depth (disparity 0) to the nearest (disparity 1).
    pub range: f32,
}

impl PhotoCam {
    pub fn new(w: usize, h: usize) -> Self {
        PhotoCam { w, h, fov_y: 50.0, pitch: 15.0, roll: 0.0, range: 6.0 }
    }

    /// Focal length in pixels.
    pub fn focal(&self) -> f32 {
        self.h as f32 * 0.5 / (self.fov_y.to_radians() * 0.5).tan()
    }

    /// Camera to photo space: roll about the view axis, then pitch down.
    pub fn rotation(&self) -> Mat3 {
        Mat3::from_rotation_x(-self.pitch.to_radians()) * Mat3::from_rotation_y(self.roll.to_radians())
    }

    /// Distance along the optical axis for a normalized disparity.
    pub fn depth(&self, disp: f32) -> f32 {
        let far = self.range.max(1.0001);
        1.0 / (disp.clamp(0.0, 1.0) * (1.0 - 1.0 / far) + 1.0 / far)
    }

    /// The ray through a pixel position (pixel centers at +0.5), in photo
    /// space, scaled so its optical-axis component is 1.
    pub fn ray(&self, u: f32, v: f32) -> Vec3 {
        let f = self.focal();
        let c = Vec3::new((u - self.w as f32 * 0.5) / f, 1.0, -(v - self.h as f32 * 0.5) / f);
        self.rotation() * c
    }

    /// The photo-space point seen at a pixel with a normalized disparity.
    pub fn unproject(&self, u: f32, v: f32, disp: f32) -> Vec3 {
        self.ray(u, v) * self.depth(disp)
    }

    /// A photo-space point to (u, v, depth along the optical axis); None
    /// behind the camera.
    pub fn project(&self, p: Vec3) -> Option<(f32, f32, f32)> {
        let c = self.rotation().transpose() * p;
        if c.y <= 1e-6 {
            return None;
        }
        let f = self.focal();
        Some((c.x / c.y * f + self.w as f32 * 0.5, -c.z / c.y * f + self.h as f32 * 0.5, c.y))
    }

    /// The renderer's camera that sees the voxel world as this photo (roll
    /// is not representable and is ignored). Use with fov = fov_y and an
    /// image of the photo's aspect ratio.
    pub fn render_camera(&self, place: &Placement) -> Camera {
        let pitch = self.pitch.to_radians();
        let fwd = Vec3::new(0.0, pitch.cos(), -pitch.sin());
        let dist = place.scale.max(1e-3) * 2.0;
        Camera { target: place.offset + fwd * dist, yaw: -std::f32::consts::FRAC_PI_2, pitch, dist }
    }
}

/// Photo space to the voxel world.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    /// Voxels per photo-space unit.
    pub scale: f32,
    /// Where the camera sits in the world.
    pub offset: Vec3,
}

impl Placement {
    pub fn to_world(&self, p: Vec3) -> Vec3 {
        p * self.scale + self.offset
    }

    pub fn to_photo(&self, w: Vec3) -> Vec3 {
        (w - self.offset) / self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_inverts_unproject() {
        let cam = PhotoCam { w: 640, h: 480, fov_y: 55.0, pitch: 20.0, roll: 3.0, range: 5.0 };
        for &(u, v, d) in &[(10.0, 20.0, 0.1), (320.0, 240.0, 0.5), (600.0, 470.0, 0.95)] {
            let p = cam.unproject(u, v, d);
            let (pu, pv, depth) = cam.project(p).unwrap();
            assert!((pu - u).abs() < 1e-2 && (pv - v).abs() < 1e-2, "{u},{v} -> {pu},{pv}");
            assert!((depth - cam.depth(d)).abs() < 1e-3);
        }
    }

    #[test]
    fn render_camera_looks_like_the_photo() {
        let cam = PhotoCam { w: 400, h: 300, fov_y: 50.0, pitch: 25.0, roll: 0.0, range: 4.0 };
        let place = Placement { scale: 40.0, offset: Vec3::new(64.0, -30.0, 50.0) };
        let rc = cam.render_camera(&place);
        assert!((rc.eye() - place.offset).length() < 1e-3);
        let (fwd, right, _) = rc.basis();
        assert!((fwd - cam.ray(200.0, 150.0).normalize()).length() < 1e-4);
        assert!((right - Vec3::X).length() < 1e-4);
    }
}
