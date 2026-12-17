//! Platform-neutral display geometry (RFC 0022 section 8.1).
//!
//! Swapchain extents and the windowed demos measure a window's drawable in
//! **backing pixels**. AppKit and `CAMetalLayer` describe a window's content in
//! logical **points** and expose a backing scale factor (`backingScaleFactor`,
//! usually `1.0` or `2.0`). The conversion and the per-frame resize decision
//! are pure functions so every rule is unit-tested on every platform, without
//! a window or a GPU.

use gantry_host_api::swapchain::SwapchainInfo;

/// A non-finite or non-positive scale factor is treated as `1.0`, so a broken
/// display report degrades to points-as-pixels instead of zeroing a drawable.
fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Converts logical points to backing pixels: `round(points * scale)`.
///
/// A non-finite or non-positive bound contributes `0` on its axis; a
/// non-finite or non-positive scale is treated as `1.0`. Each axis rounds to
/// the nearest integer (`f64::round`) and saturates at `u32::MAX`. A zero-area
/// drawable (either axis zero) is `(0, 0)`.
pub fn backing_pixels(logical: (f64, f64), scale: f64) -> (u32, u32) {
    let scale = sanitize_scale(scale);
    let axis = |points: f64| -> u32 {
        if !points.is_finite() || points <= 0.0 {
            return 0;
        }
        let pixels = (points * scale).round();
        if pixels <= 0.0 {
            0
        } else if pixels >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            pixels as u32
        }
    };
    let width = axis(logical.0);
    let height = axis(logical.1);
    if width == 0 || height == 0 {
        (0, 0)
    } else {
        (width, height)
    }
}

/// Converts backing pixels to logical points: `pixels / scale`.
///
/// The inverse of [`backing_pixels`] up to rounding, used when creating or
/// resizing an AppKit window whose content rect is specified in points. A
/// non-finite or non-positive scale is treated as `1.0`.
pub fn points_for_pixels(pixels: (u32, u32), scale: f64) -> (f64, f64) {
    let scale = sanitize_scale(scale);
    (f64::from(pixels.0) / scale, f64::from(pixels.1) / scale)
}

/// What the render loop should do with the window's current drawable this
/// frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameAction {
    /// The drawable has no area (minimised, hidden, or not on screen): do not
    /// acquire or present.
    Suspend,
    /// The swapchain is empty or its extent no longer matches the window:
    /// resize it to the window's current backing pixels first.
    Resize,
    /// The swapchain matches the drawable: draw and present.
    Draw,
}

/// Chooses [`FrameAction`] from the current backing pixels and the swapchain's
/// info: a zero-sized drawable suspends, a size mismatch (or an empty
/// swapchain) resizes, and a match draws.
pub fn frame_action(pixels: (u32, u32), info: &SwapchainInfo) -> FrameAction {
    if pixels.0 == 0 || pixels.1 == 0 {
        FrameAction::Suspend
    } else if info.is_empty() || info.width != pixels.0 || info.height != pixels.1 {
        FrameAction::Resize
    } else {
        FrameAction::Draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::resource::Format;

    fn info(width: u32, height: u32, image_count: u32) -> SwapchainInfo {
        SwapchainInfo {
            width,
            height,
            format: Format::B8G8R8A8Unorm,
            image_count,
            generation: 0,
        }
    }

    #[test]
    fn backing_pixels_scales_points_at_one_two_fractional_and_three() {
        assert_eq!(backing_pixels((320.0, 200.0), 1.0), (320, 200));
        assert_eq!(backing_pixels((160.0, 100.0), 2.0), (320, 200));
        assert_eq!(backing_pixels((200.0, 100.0), 1.5), (300, 150));
        assert_eq!(backing_pixels((100.0, 50.0), 3.0), (300, 150));
        // Rounding to nearest, half away from zero.
        assert_eq!(backing_pixels((10.6, 10.4), 1.0), (11, 10));
        assert_eq!(backing_pixels((10.5, 9.5), 1.0), (11, 10));
        assert_eq!(backing_pixels((33.333_333, 66.666_666), 1.5), (50, 100));
    }

    #[test]
    fn backing_pixels_treats_non_finite_or_negative_bounds_as_zero_area() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
            assert_eq!(backing_pixels((bad, 100.0), 1.0), (0, 0), "{bad}");
            assert_eq!(backing_pixels((100.0, bad), 1.0), (0, 0), "{bad}");
        }
        assert_eq!(backing_pixels((0.0, 0.0), 2.0), (0, 0));
        assert_eq!(backing_pixels((-10.0, -10.0), 2.0), (0, 0));
        // A sub-pixel extent rounds to zero, which is still a zero-area
        // drawable rather than a 1x0 strip.
        assert_eq!(backing_pixels((0.4, 100.0), 1.0), (0, 0));
        assert_eq!(backing_pixels((100.0, 0.4), 1.0), (0, 0));
    }

    #[test]
    fn backing_pixels_treats_invalid_scale_as_one() {
        for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(backing_pixels((320.0, 200.0), bad), (320, 200), "{bad}");
            assert_eq!(points_for_pixels((320, 200), bad), (320.0, 200.0), "{bad}");
        }
    }

    #[test]
    fn backing_pixels_saturates_instead_of_overflowing() {
        assert_eq!(backing_pixels((1.0e12, 1.0e12), 1.0), (u32::MAX, u32::MAX));
        assert_eq!(backing_pixels((f64::MAX, 100.0), 2.0), (u32::MAX, 200));
        assert_eq!(
            backing_pixels((f64::from(u32::MAX), 1.0), 1.0),
            (u32::MAX, 1)
        );
        assert_eq!(
            backing_pixels((f64::from(u32::MAX) - 0.4, 1.0), 1.0),
            (u32::MAX, 1)
        );
    }

    #[test]
    fn points_for_pixels_round_trips_through_backing_pixels() {
        for (pixels, scale) in [
            ((320, 200), 1.0),
            ((320, 200), 2.0),
            ((300, 150), 1.5),
            ((300, 150), 3.0),
            ((400, 250), 1.5),
            ((401, 251), 1.75),
            ((1, 1), 2.0),
        ] {
            let points = points_for_pixels(pixels, scale);
            assert_eq!(backing_pixels(points, scale), pixels, "{pixels:?} {scale}");
        }
        assert_eq!(points_for_pixels((0, 0), 2.0), (0.0, 0.0));
        assert_eq!(points_for_pixels((160, 100), 2.0), (80.0, 50.0));
    }

    #[test]
    fn frame_action_suspends_resizes_or_draws() {
        let live = info(320, 200, 2);
        // Zero drawable suspends, even when the swapchain still has a size.
        assert_eq!(frame_action((0, 0), &live), FrameAction::Suspend);
        assert_eq!(frame_action((0, 200), &live), FrameAction::Suspend);
        assert_eq!(frame_action((320, 0), &live), FrameAction::Suspend);
        assert_eq!(frame_action((0, 0), &info(0, 0, 2)), FrameAction::Suspend);
        // An empty swapchain with a live drawable resizes.
        assert_eq!(
            frame_action((320, 200), &info(0, 0, 2)),
            FrameAction::Resize
        );
        assert_eq!(
            frame_action((320, 200), &info(0, 200, 2)),
            FrameAction::Resize
        );
        assert_eq!(
            frame_action((320, 200), &info(320, 200, 0)),
            FrameAction::Resize
        );
        // A size mismatch on either axis resizes.
        assert_eq!(frame_action((400, 200), &live), FrameAction::Resize);
        assert_eq!(frame_action((320, 250), &live), FrameAction::Resize);
        // Matching extent draws.
        assert_eq!(frame_action((320, 200), &live), FrameAction::Draw);
    }
}
