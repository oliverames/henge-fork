# External Display Graphics Audit (1440p & 4K on iPhone Duo / Chickadee)

## Summary
- **Primary bottleneck at 1440p and 4K:** Emulated guest CPU (WindowServer `SkyLight` + CoreGraphics 2× HiDPI software rasterization), compounded by thermal coupling from unnecessary host GPU DRAM traffic (especially cursor-move full-screen 4K redraws and scaled HiDPI drawable inflation).
- **Host GPU presenter bandwidth is NOT the raw limit:** 1.77–2.65 GB/s at 1440p and 3.98–5.97 GB/s at native 4K (3–9% of A20 Pro LPDDR5X bandwidth).
- **Critical Jetsam risk at 4K:** `op == 0x3f` (`CmdDiscard`) is currently a no-op and never marks host private `MTLHeap`s/textures volatile (`MTLPurgeableStateVolatile`), leaving 120–600+ MB of idle host GPU allocations wired on top of 8 GB guest RAM.

## Frame Sizes & Pixel Formats
- **1440p (`2560×1440`, 1× at default 24" externalInches):** `BGRA8Unorm` = 14.75 MB (900 × 16 KB pages); `'RGhA'` (`RGBA16Float`) = 29.49 MB (1,800 pages).
- **4K native (`3840×2160`, 2× HiDPI):** `BGRA8Unorm` = 33.18 MB (2,025 pages); `'RGhA'` = 66.36 MB (4,050 pages).
- **4K scaled HiDPI tiers (`devices/pvg_lite.c:266-272`):** `"Looks like 2304×1296"` = `4608×2592` (47.78 MB BGRA8 / 95.55 MB RGhA); `"More Space 3008×1692"` = `6016×3384` (81.43 MB BGRA8 / 162.86 MB RGhA).

## Per-Frame Copies, Blits & Scans (`devices/pvg_metal.m`, `devices/pvg_lite.c`)
1. **Guest RAM -> Scanout `MTLBuffer`:** **0 copies** for single-plane desktop (`BGRA8`/`RGhA`) and direct-page `'b3a8'` WebKit tiles (`vm_remap` / `direct_ram` + `newBufferWithBytesNoCopy:`).
2. **Host-IOSurface planar (`'444f'` / 4K video):** **1 CPU row-by-row `memcpy`** per changed plane in `sync_iosurface` (`pvg_metal.m:2044-2060`, 11–25 MB) plus a **full-plane CRC32C scan (`pvg_hash.c`) on every `exec:`** (`pvg_metal.m:3825-3829`).
3. **Presenter pass (`encodeDisplayPassToDrawable:`, `pvg_metal.m:4349-4399`):** **1 fullscreen Metal render pass** (linear `screen_tex` -> `framebufferOnly=YES` `BGRA8Unorm` drawable + cursor quad). **0 CPU readback copies on iOS.**
4. **Per-`exec:` CPU metadata overhead:** `malloc` + `ring_read` per FIFO command (`pvg_lite.c:906-913`), `hv_pvg_lite_task_read` into `cmd_buf` (`pvg_metal.m:3888`), plus full resource object-list re-reads (`pvg_metal.m:2489`) and mapped-buffer page-table re-walks (`pvg_metal.m:1000-1010`) on every `exec:`.

## Host Physical DRAM Overhead (above 8 GB Guest RAM)
- **1440p steady / with video:** ~95–210 MB / ~180–300 MB (`CAMetalLayer` 2× drawables 29.5 MB, private `MTLHeap`s/RTs 50–150 MB, binary archives ~14–30 MB).
- **4K native steady / with video:** ~200–445 MB / ~300–795 MB (`CAMetalLayer` 2× drawables 66.4 MB, private `MTLHeap`s/RTs 120–350 MB).
- **4K scaled `"More Space"` (`6016×3384`):** ~430–800+ MB host DRAM (+ ~489 MB guest RAM for 3× RGhA scanouts).

## Pacing & `thermal_hz_div`
- `HV_THERMAL_GOVERNOR=0` is default; enabling it halves ONLY host `CAMetalDisplayLink` to 30 Hz while guest `IOTimerEventSource` still drives WindowServer and Speedometer `rAF` at 60 Hz (chopping drag/scroll fluidity without saving guest CPU).
- `metalDisplayLink:needsUpdate:` (`pvg_metal.m:4787-4793`) pauses the display link on the very first clean vsync, causing 1–2 frame beat judder against the unsynchronized guest 60 Hz timer.

## Top 5 Ranked Fixes
1. **Clamp `CAMetalLayer.drawableSize` to physical monitor pixels** (`pvg_metal.m:4805-4812`) and use direct `tex.read()` on 1:1 scanout (saves 29–96.5 MB Jetsam RAM and up to 2.45× presenter fill rate on scaled 4K; preserves Direct-to-Display).
2. **Move hardware cursor (`gfx + 0x1220`) to a lightweight overlay `CALayer`** instead of triggering full-screen 1440p/4K Metal passes on every mouse move (eliminates 1.8–6.0 GB/s DRAM heat on idle/reading desktops).
3. **Honor `MTLPurgeableStateVolatile` on `op == 0x3f` (`CmdDiscard`) and `0x3e`** (`pvg_metal.m:5017-5028`), reclaiming 100–400+ MB of idle host private GPU memory under Jetsam pressure.
4. **Trust explicit `0x22`/`0x25`/`0x28`/`0x20` invalidations** instead of re-walking buffer page tables and object lists on every `exec:`, and single-pass `newSurface:` page collection.
5. **Add 6–10 vsync grace hysteresis before pausing `CAMetalDisplayLink`** and gate `'444f'`/`x420` CRC32C scans on `rflags & 1` / once per swap.
