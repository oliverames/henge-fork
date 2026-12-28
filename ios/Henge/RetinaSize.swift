import CoreGraphics

/// The Mac's screen size at Retina density, from what UIKit says about the panel. Pure arithmetic, so the sizes
/// can be checked without a device.
///
/// A point is not a fixed number of pixels. `UIScreen.scale` is the factor the system renders at (2 on an iPad,
/// 3 on an iPhone Duo) and stays put when an iPad is set to a larger-space Display Zoom, while the panel's pixels
/// do not change: `nativeScale` is panel pixels per point and follows the zoom. Pixels from points use `nativeScale`.
enum RetinaSize {
    /// MacBook Pro-style corner geometry for a built-in display with physical corner radius `panelRadius` (in iOS pt).
    /// macOS's menu bar Apple logo and right-side status items clear up to ~20 macOS pt of corner radius (matching a
    /// 14" MacBook Pro's ~20.2 pt corners). When a phone's physical corner radius is larger (59 pt on iPhone Duo),
    /// the Mac screen is inset just enough for a continuous rounded rectangle of `cornerRadius` to sit completely
    /// inside the physical display bezel without clipping any corner.
    struct CornerFit: Equatable {
        let inset: CGFloat
        let cornerRadius: CGFloat

        static let none = CornerFit(inset: 0, cornerRadius: 0)
    }

    /// A size macOS is asked for is a multiple of 8, like every size Henge offers.
    private static func floor8(_ v: CGFloat) -> Int { Int(v) / 8 * 8 }

    /// Corner radius and minimum edge inset (in iOS pt) so the Mac's rounded corners sit inside the device's physical
    /// continuous corners without clipping the Apple logo, menu bar clock, Dock, or window corners.
    ///
    /// For Apple's continuous squircle, an inner rounded rectangle of radius `r` sits completely inside an outer one
    /// of radius `R` when inset symmetrically by at least `0.2915 * (R - r)` (circular arc: `0.2929 * (R - r)`).
    /// We use `0.295 * (R - r) + 1` rounded up to whole points for a crisp bezel margin.
    static func corners(panelRadius: CGFloat, nativeScale: CGFloat, panelWidth: CGFloat, retina: Bool) -> CornerFit {
        guard panelRadius > 0, nativeScale > 0 else { return .none }
        // 20 macOS pt in iOS points: at 2x Retina that is 40 physical px = 40 / nativeScale iOS pt;
        // at 1x Fit (1920 px wide) that is 20 * panelWidth / 1920 iOS pt.
        let macBookSafeRadius: CGFloat = retina ? (40.0 / nativeScale) : (20.0 * min(panelWidth, 1920) / 1920.0)
        let r = min(panelRadius, macBookSafeRadius)
        guard panelRadius > r + 0.5 else { return CornerFit(inset: 0, cornerRadius: r) }
        let pad = ceil((panelRadius - r) * 0.295 + 1.0)
        return CornerFit(inset: pad, cornerRadius: r)
    }

    /// The whole panel on its side, every physical pixel, minus any side strip and corner-clearance inset.
    /// `strip` is a width in points kept at the right (an iPhone Duo's side strip for the status bar and controls);
    /// it comes off the long side (and when larger than the corner inset, already clears the right corners).
    static func panel(nativePixels: CGSize, nativeScale: CGFloat, strip: CGFloat = 0, cornerRadius: CGFloat = 0) -> (width: Int, height: Int) {
        let longPx = max(nativePixels.width, nativePixels.height)
        let shortPx = min(nativePixels.width, nativePixels.height)
        let fit = corners(panelRadius: cornerRadius, nativeScale: nativeScale, panelWidth: longPx / max(nativeScale, 1), retina: true)
        let leftPt = fit.inset
        let rightPt = max(strip, fit.inset)
        let long = longPx - (leftPt + rightPt) * nativeScale
        let short = shortPx - 2 * fit.inset * nativeScale
        return (floor8(long), floor8(short))
    }

    /// A space of this many points (a window, or the whole screen in the other orientation), in panel pixels.
    static func live(points: CGSize, nativeScale: CGFloat) -> (width: Int, height: Int) {
        (floor8(points.width * nativeScale), floor8(points.height * nativeScale))
    }
}
