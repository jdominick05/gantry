# RFC 0022 — macOS Presentation: CAMetalLayer, `VK_EXT_metal_surface` and `SurfaceTarget::MetalLayer`

- **Status:** Accepted and implemented for issue #14 (slices A and B; macOS guest hardware validation is run by the coordinator before merge)
- **Issue:** [#14](https://github.com/jdominick05/gantry/issues/14)
- **Crates:** `gantry-host-api`, `gantry-host`
- **Base:** `main` at `067f3d9` (`feat/macos-presentation`)
- **Companion:** issue #12 (MoltenVK loader discovery, portability enumeration/features, capability diagnostics). This RFC assumes #12 lands first or that the implementation is rebased onto #12 before hardware validation; section 6.6 lists the exact overlap.

## Summary

Adds native macOS window presentation to Gantry without adding a Cargo dependency:
`SurfaceTarget::MetalLayer { layer: usize }` in the neutral API, a `cfg(target_os = "macos")`
AppKit/QuartzCore window module built on the Objective-C runtime, `vkCreateMetalSurfaceEXT`
surface creation in `Context` and `VkHost`, Retina/DPI/resize handling through `CAMetalLayer`,
and macOS paths for `present --vkhost` and `raymarch --window`. Windows and Linux behavior is
unchanged; `gantry-host-api` still depends only on `std`.

Decisions at a glance:

| # | Decision | Section |
|---:|---|---|
| D1 | Use raw Objective-C runtime FFI in a `cfg(target_os = "macos")` module; no `objc2*` crates, no `build.rs`, no `Cargo.lock` change. Link `AppKit`, `Metal`, `QuartzCore`, `Foundation`, `CoreGraphics` and `objc` only from macOS items. | 3 |
| D2 | `SurfaceTarget::MetalLayer { layer: usize }` plus `const fn SurfaceTarget::metal_layer(layer: usize)`; no platform handle types in `gantry-host-api`. | 4 |
| D3 | A safe `gantry_host::macos::Window` (macOS only) owns `NSApplication` setup, `NSWindow`, `NSView`, `CAMetalLayer` and delegate objects, and exposes `window_target()`, `surface_target()`, `pixel_size()`, `backing_scale()`, `pump_events()`, `resize_pixels()` and `is_suspended()`. It is `!Send + !Sync` and main-thread only. | 5 |
| D4 | `context::WindowTarget` on macOS is `{ pub layer: usize }`; `Context::new` enables `VK_KHR_surface` + `VK_EXT_metal_surface` only when a window is requested and creates the instance surface with `vkCreateMetalSurfaceEXT`. | 6 |
| D5 | `vkhost::present::Presenter` carries `win32` only on Windows and `metal` only on macOS; `create_surface` matches both targets with cfg arms and returns `Unsupported("surface target")` for the other platform's variant; `window_alive` tests target liveness (`IsWindow` on Windows, non-zero layer on macOS). | 7 |
| D6 | Backing size is pixels: `drawableSize = round(bounds.size * backingScaleFactor)`, `contentsScale = backingScaleFactor`, `layer.frame = view.bounds`; swapchain extents and demo `--width`/`--height` are pixels, never points. Pure math lives in a platform-neutral `display.rs`. | 8, 9 |
| D7 | Resize/minimise is a pure three-way decision (`Suspend`, `Resize`, `Draw`); a zero/minimised drawable never reaches `vkAcquireNextImageKHR`; resize and scale changes update the layer then call `resize_swapchain` at the new pixel size. | 8 |
| D8 | Non-blocking event pump (`nextEventMatchingMask:untilDate:inMode:dequeue:` with `distantPast`); ESC (keyCode 53), the close button (`windowShouldClose:` returns `NO` until teardown) and Cmd+Q (`applicationShouldTerminate:` cancels) only set a quit flag. Teardown always drops `VkHost`/`Context` (swapchains, surface, device) before releasing the window/layer. | 5.4, 5.5 |
| D9 | `present --vkhost` runs the full contract check on macOS; plain `present` on macOS presents a continuous animated clear through `VkHost`; `raymarch --window` shares its render loop through a small `WindowOps` trait. Headless demos are untouched. | 9 |
| D10 | Cross-platform unit tests cover `MetalLayer` construction/dispatch, DPI/resize math and MoltenVK-shaped swapchain planning; macOS AppKit code is exercised by the guest hardware validation, not by headless unit tests. | 10 |
| D11 | Two reviewable slices: A = neutral API + surface + swapchain + pure tests; B = macOS window module + demos + docs + guest validation. | 15 |

## 1. Problem

`SurfaceTarget` has only the `Win32` variant (`crates/gantry-host-api/src/swapchain.rs`),
`Context` only enables `VK_KHR_win32_surface` and rejects a window off Windows
(`crates/gantry-host/src/context.rs`), `VkHost`'s `Presenter` only loads
`ash::khr::win32_surface`, and `present` / `raymarch --window` compile only on Windows.
RFC 0019 already fixes the neutral shape: `SurfaceTarget::MetalLayer { layer: usize }` with no
platform types in the API crate.

On macOS, Vulkan presentation goes through MoltenVK and `VK_EXT_metal_surface`:
the native surface is a `CAMetalLayer` owned by an `NSView` in an `NSWindow` in an
`NSApplication`. The layer has logical bounds in points and a backing scale factor
(`backingScaleFactor`, usually 1.0 or 2.0), while Vulkan/Metal swapchain images are sized in
drawable pixels (`CAMetalLayer.drawableSize`). A correct implementation therefore has three
separate jobs: neutral API growth, safe surface/swapchain ownership and lifetime across two
systems (Vulkan/MoltenVK and AppKit), and exact pixel/logical size handling across resize,
minimise and display changes.

## 2. Scope

In scope:

- `SurfaceTarget::MetalLayer` and a helper constructor in `gantry-host-api`.
- A macOS-only window abstraction in `gantry-host` (AppKit/QuartzCore via ObjC runtime).
- `Context` surface creation with `VK_EXT_metal_surface`; `VkHost` `Presenter` and surface
  creation/resize liveness for `MetalLayer`.
- Retina/DPI, resize, minimise/non-zero handling, lifecycle/drop order, event loop/quit handling.
- `present` (`--vkhost` and default) and `raymarch --window` macOS paths, docs and guest
  validation steps.

Out of scope: Linux X11/Wayland (RFC 0019, separate slice), Metal-native `HostGpu`, HDR/EDR
colour spaces beyond `SRGB_NONLINEAR`, iOS/Mac Catalyst, and changing the `HostGpu` trait or
`MockHost` validation rules.

## 3. Platform boundary and dependency decision (D1)

### 3.1 Options considered

| Criterion | Raw Objective-C runtime FFI (chosen) | `objc2` / `objc2-app-kit` / `objc2-quartz-core` / `objc2-foundation` |
|---|---|---|
| New Cargo dependencies | **None**; `gantry-host` keeps `ash`, `anyhow`, `naga` (optional), `gfx10-spv`, `gantry-host-api`, `windows-sys` (Windows only) | 4–6 direct crates plus transitive (`objc2`, `objc2-encode`, `objc2-core-foundation`, `objc2-foundation`, `objc2-app-kit`, `objc2-quartz-core`, `bitflags`, `block2`, …) added to `Cargo.lock` |
| `THIRD_PARTY.md` / licensing | System frameworks only; note added, no crate rows | Every direct crate row plus license table update (all MIT/Apache-2.0 compatible but review burden grows) |
| Windows/Linux compile | Items are `#[cfg(target_os = "macos")]`; rustc on Windows/Linux never parses framework link attributes or Objective-C calls | Dependencies are target-gated in `Cargo.toml`, so not compiled on Windows/Linux, but Cargo still resolves and locks them; offline guest builds need the registry cache primed |
| Maintenance / API surface | ~20 selectors and 2 runtime-created delegate classes, stable Apple runtime APIs and public documentation; selector typos fail at runtime and are checked by guest validation | Typed bindings with safe wrappers and `define_class!`, but pinning/upgrading `objc2-app-kit` features is its own churn and its class coverage is large |
| Safety | `unsafe` concentrated in one private `objc` submodule with typed `objc_msgSend` wrappers and `// SAFETY:` comments | Fewer unsafe blocks at call sites, same underlying `objc_msgSend` ABI handled by the crates |
| Repo precedent | Mirrors the repository's minimal-dependency stance (`gantry-host-api` is `std`-only; `windows-sys` is used instead of the larger `windows` crate); the host already isolates platform code with cfg | Adds the first macOS-specific dependency family to a workspace that has five direct crates total |
| Clean-room | Original Rust FFI declarations against public Apple headers/docs; no copied third-party source | Same, plus third-party binding source compiled in |

**Decision:** raw Objective-C runtime FFI. It is sufficient for the small AppKit/QuartzCore
surface required here, avoids new dependency/network/lockfile risk on the macOS guest, and
matches the project's dependency policy. `objc2` remains a reasonable future refactor if the
macOS window surface grows (menus, input, multiple windows), but is not justified for issue #14.

### 3.2 Module layout and compile isolation

All Apple code is `cfg(target_os = "macos")`:

- `crates/gantry-host/src/macos.rs` — safe window API (`Window`), event pump and delegate state.
  Declared in `lib.rs` as `#[cfg(target_os = "macos")] pub mod macos;`. No Apple symbol appears
  in any signature visible to other platforms; on Windows/Linux the module does not exist.
- `crates/gantry-host/src/macos/objc.rs` — private raw FFI: runtime functions, framework link
  attributes, selector table, typed `msg_send` helpers, delegate class construction and IMPs.
- `crates/gantry-host/src/display.rs` — platform-neutral pure functions for logical↔pixel
  conversion and frame/resize decisions, compiled and tested on every platform.
- `crates/gantry-host/src/context.rs` — `WindowTarget` macOS arm and the
  `vkCreateMetalSurfaceEXT` call inside `#[cfg(target_os = "macos")]` blocks.
- `crates/gantry-host/src/vkhost/present.rs` — cfg-selected `Presenter` fields and
  `create_surface` arms; no Apple symbol outside cfg arms.

Framework linkage uses item-level link attributes inside `macos/objc.rs` (no `build.rs` is
added, so the crate's build script and all other targets are unchanged):

```rust
#[link(name = "objc")]
unsafe extern "C" { /* objc_getClass, sel_registerName, objc_msgSend, ... */ }

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}
#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}
```

(Extern blocks for AppKit/Foundation constants such as `NSDefaultRunLoopMode` live in the same
module.) `gantry-host` is edition 2021; `unsafe extern "C" { ... }` is valid on the 1.88 MSRV.
Windows/Linux builds never compile these blocks. On macOS the system linker resolves the
frameworks; nothing is vendored.

### 3.3 Unsafe policy and FFI surface

The workspace has no `#![forbid(unsafe_code)]` (the host is unsafe-heavy by nature: Vulkan
calls, raw handles). Follow the existing style: small `unsafe fn`/`unsafe extern "C"` items,
`// SAFETY:` comments on every `unsafe` block, safe public APIs.

Rules for `macos/objc.rs`:

1. **No raw `objc_msgSend` outside typed helpers.** Declare `fn objc_msgSend();` in the
   `objc` extern block only to take its address; every call goes through
   `unsafe fn send_0/1/2/3<T>(obj, sel, args...) -> T` that transmutes to an
   `unsafe extern "C" fn(*mut c_void, Sel, ...) -> T` with the exact ABI of that selector.
2. **Struct returns on x86_64.** `NSRect`/`CGRect` (32 bytes) returned from `bounds`, `frame`
   and `convertRectToBacking:` use `objc_msgSend_stret` on `target_arch = "x86_64"` and plain
   `objc_msgSend` with a `-> CGRect` function pointer on `aarch64` (Apple's arm64 ABI returns
   large structs directly through `objc_msgSend`; `objc_msgSend_stret` does not exist there).
   One `#[cfg(target_arch = "x86_64")]` helper `send_rect` isolates this. Structs are
   `#[repr(C)]` `CGPoint { x: f64, y: f64 }`, `CGSize { width: f64, height: f64 }`,
   `CGRect { origin: CGPoint, size: CGSize }`.
3. **Class lookup and selectors.** A `Sel(&'static CStr)`/`Class` helper resolves
   `objc_getClass` and `sel_registerName` once and checks for null. Every selector is a C string
   literal in one table. Setup fails with a named error if a required class/selector is missing
   (`respondsToSelector:` / `class_getInstanceMethod` where useful) instead of nil-messaging
   silently.
4. **Delegate classes via the runtime.** Two small classes are allocated once with
   `objc_allocateClassPair(objc_getClass("NSObject"), "...", 0)`, methods added with
   `class_addMethod` and registered with `objc_registerClassPair`:
   - `GantryWindowDelegate` (`NSWindowDelegate` methods):
     `windowShouldClose:` (`BOOL`, returns `NO` and sets quit), `windowDidResize:`,
     `windowDidChangeBackingProperties:`, `windowDidMiniaturize:`, `windowDidDeminiaturize:`.
   - `GantryAppDelegate` (`NSApplicationDelegate` methods):
     `applicationShouldTerminate:` (returns `NSTerminateCancel` and sets quit),
     `applicationShouldTerminateAfterLastWindowClosed:` (returns `NO`).
   IMPs are `extern "C"` functions with `*mut c_void` arguments returning integer 0/1 for
   `BOOL`; type encodings are fixed strings matching macOS `BOOL`/`NSInteger` encodings
   (`c@:@` for `BOOL` methods, `v@:@` for void delegate notifications, `Q@:@` for
   `NSApplicationTerminateReply`). Callback state is a single `static` quit/dirty flag guarded
   by the single-window rule (section 5.1); callbacks only set atomics, never touch Vulkan.
5. **Memory management.** Manual retain/release with ownership documented per field. Owned
   references come from `alloc`/`init` (window, view, layer, delegates, NSString title); no
   autoreleased factory result is stored without retain. `objc_autoreleasePoolPush()` /
   `objc_autoreleasePoolPop()` wrap window setup and each event-pump call. `NSWindow` gets
   `setReleasedWhenClosed:NO` so a red-button close never frees the window under the wrapper.

If the `objc2` family is ever adopted instead, it replaces only `macos/objc.rs`; the safe
`macos::Window` API and all other files stay unchanged. `THIRD_PARTY.md` records the system
frameworks (not Cargo dependencies) and updates the design-record range to `0002`–`0022`.

## 4. Neutral API: `SurfaceTarget::MetalLayer` (D2)

`crates/gantry-host-api/src/swapchain.rs`:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SurfaceTarget {
    /// A Win32 window: the window handle and the instance handle, both as
    /// integers so the crate has no platform dependency.
    Win32 { hwnd: usize, hinstance: usize },
    /// A Metal layer (`CAMetalLayer`): the layer pointer as an integer so the
    /// crate has no platform dependency.
    MetalLayer {
        /// The platform's `CAMetalLayer` pointer.
        layer: usize,
    },
}

impl SurfaceTarget {
    /// A Win32 target from the two raw handles.
    pub const fn win32(hwnd: usize, hinstance: usize) -> Self { /* unchanged */ }

    /// A Metal-layer target from the raw `CAMetalLayer` pointer.
    pub const fn metal_layer(layer: usize) -> Self {
        SurfaceTarget::MetalLayer { layer }
    }
}
```

- Module docs update: both `Win32` and `MetalLayer` carry integers; a host refuses a target it
  cannot present to with `GpuError::Unsupported` or reports it dead (`SurfaceLost`).
- `lib.rs` neutrality paragraph gains `MetalLayer` alongside `Win32`; no new root export.
- `size_of::<SurfaceTarget>()` is `3 * size_of::<usize>()` (the two-`usize` `Win32` payload
  dominates; adding a second variant requires the shared enum discriminant/tag, so the 24-byte
  Rust layout replaces the single-variant 16-byte layout — the planner's `2 * size_of::<usize>()`
  was not achievable with `layer: usize` and no niche); the existing size assertion test is
  updated minimally to the 3-word layout and a new test covers `metal_layer` construction,
  field equality, `Hash`, and matching.
- `#[non_exhaustive]` is retained. Inside the workspace the only exhaustive matches are in
  `vkhost/present.rs` (`create_surface`, `resize_now`), both updated in section 7. `MockHost`
  never inspects the target (`mock.rs` stores `SwapchainDesc` as-is), so it already accepts
  `SurfaceTarget::metal_layer(..)`; add one case to `vkhost/tests_swapchain.rs` proving
  `check_swapchain_desc` and `MockHost::create_swapchain` accept a `MetalLayer` descriptor
  unchanged.
- `MockHost` must not validate handles by value (it never did for `Win32`); fixtures keep
  `SurfaceTarget::win32(..)` placeholders, so Windows/Linux tests are untouched.

## 5. macOS window layer (D3, D8)

### 5.1 `gantry_host::macos::Window`

`crates/gantry-host/src/macos.rs` (macOS only) exposes:

```rust
pub struct Window { /* !Send + !Sync: raw pointers + PhantomData<*mut ()> */ }

impl Window {
    /// Creates the shared NSApplication (regular policy, activated) and a
    /// titled/closable/miniaturizable/resizable NSWindow whose drawable is
    /// approximately `width_px` x `height_px` backing pixels.
    pub fn new_pixels(title: &str, width_px: u32, height_px: u32) -> anyhow::Result<Window>;

    /// A borrowed handle for Context::new. Valid while the Window is alive.
    pub fn window_target(&self) -> WindowTarget;
    /// SurfaceTarget::metal_layer(self.layer()).
    pub fn surface_target(&self) -> SurfaceTarget;
    /// Raw CAMetalLayer pointer bits (never 0 while alive).
    pub fn layer(&self) -> usize;

    /// Current drawable backing pixels; syncs layer frame/contentsScale/drawableSize
    /// first. Returns (0, 0) while minimised/hidden or before a drawable exists.
    pub fn pixel_size(&mut self) -> (u32, u32);
    /// Logical content size in points.
    pub fn logical_size(&mut self) -> (f64, f64);
    /// Window backingScaleFactor (sanitised to a finite value >= 1.0? see 8.1).
    pub fn backing_scale(&mut self) -> f64;
    /// Resizes the content area so the backing drawable becomes `width_px` x
    /// `height_px` pixels, then syncs the layer; returns the resulting pixel size.
    pub fn resize_pixels(&mut self, width_px: u32, height_px: u32) -> (u32, u32);

    /// Drains queued NSEvents without blocking; returns false once quit was
    /// requested (ESC, window close, Cmd+Q).
    pub fn pump_events(&mut self) -> bool;
    /// True when minimised/hidden (no drawable should be acquired).
    pub fn is_suspended(&mut self) -> bool;
}
```

The struct owns the `NSWindow`, its `NSView` content view, the `CAMetalLayer`, the title
`NSString`, and the two delegate objects; all are released in `Drop`. It is `!Send + !Sync`
by construction (raw pointer fields). At most one `Window` is active per process, guarded by
an `AtomicBool` `ACTIVE` in `macos.rs`: a second construction returns an error instead of
overwriting the delegate callback state. The first `Drop` clears the delegate pointers and
the `ACTIVE` flag. Tests/demos create one window per process.

`Window::new_pixels` first checks `pthread_main_np() != 0` and returns an error otherwise, so
no AppKit call can happen off the main thread. It obtains the screen scale from
`NSScreen.mainScreen.backingScaleFactor` (fallback 1.0), computes the content size in points
with `display::points_for_pixels`, and creates the window.

### 5.2 AppKit setup sequence (main thread, inside an autorelease pool)

1. `NSApplication sharedApplication`; `setActivationPolicy:NSApplicationActivationPolicyRegular`;
   `setDelegate:` the app delegate object; `finishLaunching`; `activateIgnoringOtherApps:YES`.
2. `NSWindow alloc` + `initWithContentRect:styleMask:backing:defer:` with
   `Titled | Closable | Miniaturizable | Resizable` and `NSBackingStoreBuffered`;
   `setReleasedWhenClosed:NO`; `setTitle:` (owned `NSString` from UTF-8 bytes, no
   filesystem/session data); `center`; `setDelegate:` the window delegate.
3. `NSView alloc` + `initWithFrame:` content rect; `setWantsLayer:YES`; create
   `CAMetalLayer alloc` + `init`; assign `view.setLayer:layer` (layer-hosting view, owning
   references kept by `Window`). After ordering the window front, verify
   `[view.layer isKindOfClass:[CAMetalLayer class]]` and that it is our layer; MoltenVK
   observes `view.layer` replacement and would mark the surface lost, so the wrapper never
   replaces it.
4. Configure the layer defaults: `contentsScale = backingScaleFactor`,
   `layer.frame = view.bounds`, `pixelFormat = MTLPixelFormatBGRA8Unorm`,
   `framebufferOnly = YES`, `maximumDrawableCount = 3`, `displaySyncEnabled = YES`,
   `allowsNextDrawableTimeout = YES`, `opaque = YES`, `drawableSize = pixel_size`.
   These are defaults only: MoltenVK overwrites `drawableSize`, `pixelFormat`,
   `maximumDrawableCount`, `displaySyncEnabled`, `framebufferOnly`, `opaque` and colour space
   when a swapchain is created on the layer (section 8.4).
5. `window.setContentView:view`; `makeKeyAndOrderFront:nil`; then `sync_drawable()` so the
   first pixel size reflects the window's real backing scale.

If the process has no GUI/WindowServer connection (for example a plain SSH daemon context),
window creation returns an error naming the requirement (a logged-in GUI session); the demo
exits non-zero without touching Vulkan.

### 5.3 Event pump and quit handling

`pump_events` loops until `nextEventMatchingMask:NSEventMaskAny untilDate:[NSDate distantPast]
inMode:NSDefaultRunLoopMode dequeue:YES` returns nil (non-blocking; does not stall rendering):

- `NSEventTypeKeyDown` (10) with `keyCode == 53` (ESC): set quit flag.
- `[NSApp sendEvent:event]` for every event, so AppKit dispatches close/minimise/resize/backing
  notifications to the delegates.
- Delegate callbacks only set atomics: `windowShouldClose:` sets quit and returns `NO` (the
  window stays alive until the host is dropped), `applicationShouldTerminate:` sets quit and
  returns `NSTerminateCancel`, `windowDidResize:` / `windowDidChangeBackingProperties:` /
  `windowDidMiniaturize:` / `windowDidDeminiaturize:` mark the drawable dirty.

The render loop checks `pump_events()` each frame and also checks the quit flag in
`is_suspended`/the loop break. Pressing the red close button, ESC, or Cmd+Q therefore leaves
the loop at a frame boundary; the caller tears down Vulkan first and the `Window` is dropped
last. `--frames N` breaks the same loop after N presented frames, so hardware validation
exercises the identical clean-exit path. `frames == 0` (raymarch) keeps the existing
"until closed" meaning.

### 5.4 Drawable synchronisation and resize

`sync_drawable()` (called at the start of `pixel_size()`, `logical_size()`,
`backing_scale()`, `resize_pixels()` and after `new_pixels`):

1. Read `view.bounds` (points) and `window.backingScaleFactor`.
2. `layer.frame = view.bounds`; `layer.contentsScale = sanitised scale`;
   `layer.drawableSize = display::backing_pixels(bounds, scale)`.
3. Return the pixel size (or `(0, 0)` when the window is minimised/hidden/not visible).

The delegate's resize/backing callbacks mark dirty; even without them, querying each frame
re-reads bounds and scale and repairs the layer, so a missed notification cannot leave a stale
drawable. Multi-monitor scale change (`windowDidChangeBackingProperties:`): the backing scale
changes, `contentsScale` and `drawableSize` update, `pixel_size()` changes, the loop calls
`resize_swapchain` at the new pixel size. Minimise: `[window isMiniaturized]` or hidden makes
`pixel_size()` return `(0, 0)`; the loop suspends without calling acquire or present and wakes
on deminiaturise.

### 5.5 Lifetime and drop order

The contract, from outermost to innermost:

1. Swapchains and every `VkImage`/`VkSemaphore` they own are destroyed (`VkHost::drop` or
   explicit `destroy_swapchain` + `device_wait_idle`).
2. `VkDevice`, every `VkSurfaceKHR` (per-swapchain surfaces in `VkHost` and `Context.surface`),
   debug messenger, then `VkInstance` are destroyed (`Context::drop`).
3. `Window::drop`: `[window setDelegate:nil]`, `[NSApp setDelegate:nil]`,
   `[window orderOut:nil]`, `[window close]`, `setContentView:nil`, release layer/view/window/
   delegates/title, clear `ACTIVE`.

Demos enforce this order by owning `Window` in `main`, constructing `Context`/`VkHost` inside a
helper that drops them before returning, and dropping `Window` after the validation count is
read. MoltenVK's `vkCreateMetalSurfaceEXT` retains the `CAMetalLayer` for the life of the
surface, so even a buggy caller would not immediately free the layer, but the AppKit window
and view must outlive presentation; the wrapper still requires the documented order.

## 6. Context and `VK_EXT_metal_surface` (D4)

### 6.1 `WindowTarget`

In `crates/gantry-host/src/context.rs`:

```rust
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub struct WindowTarget { pub hwnd: HWND, pub hinstance: HINSTANCE } // unchanged

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct WindowTarget {
    /// Borrowed CAMetalLayer pointer bits; owned by the caller's macos::Window.
    pub layer: usize,
}

#[cfg(target_os = "macos")]
impl WindowTarget {
    pub const fn from_layer(layer: usize) -> Self { Self { layer } }
}

#[cfg(not(any(windows, target_os = "macos")))]
#[derive(Clone, Copy, Debug)]
pub struct WindowTarget; // unchanged Linux placeholder
```

The wrapper is a borrowed handle, not an owner: `Context` never retains or releases AppKit
objects. `macos::Window::window_target()` returns `WindowTarget::from_layer(self.layer())`.
Docs on `WindowTarget` state the layer must outlive the context and every surface/swapchain
created from it.

### 6.2 Instance extensions

When `window.is_some()`:

```rust
extensions.push(ash::khr::surface::NAME.as_ptr());
#[cfg(windows)]
extensions.push(ash::khr::win32_surface::NAME.as_ptr());
#[cfg(target_os = "macos")]
{
    // Check the loader/MoltenVK offers VK_EXT_metal_surface and return a
    // clear error naming the extension if not.
    extensions.push(ash::ext::metal_surface::NAME.as_ptr());
}
```

On Linux with `Some(WindowTarget)`, only `VK_KHR_surface` is pushed (unchanged) and surface
creation still returns the existing "no surface backend exists on this platform" error.

`ash 0.38` already exposes `ash::ext::metal_surface::{NAME, Instance}` and
`vk::MetalSurfaceCreateInfoEXT::default().layer(*const vk::CAMetalLayer)` unconditionally, so
no ash feature or version change is needed.

### 6.3 Surface creation

Replace the non-Windows rejection in `Context::new` with three cfg arms:

```rust
let surface = if let Some(target) = window {
    #[cfg(windows)]
    { /* existing win32 create_win32_surface, unchanged */ }

    #[cfg(target_os = "macos")]
    {
        if target.layer == 0 {
            return Err(anyhow!("window target has no CAMetalLayer"));
        }
        let metal = ash::ext::metal_surface::Instance::new(&entry, &instance);
        let info = vk::MetalSurfaceCreateInfoEXT::default()
            .layer(target.layer as *const vk::CAMetalLayer);
        Some(unsafe { metal.create_metal_surface(&info, None)? })
    }

    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = target;
        return Err(anyhow!(
            "a window was requested, but no surface backend exists on this platform"
        ));
    }
} else {
    None
};
```

Errors from `create_metal_surface` propagate through `anyhow` with context (extension missing,
surface lost). Device selection then requires `VK_KHR_swapchain` and queue present support on
that surface exactly as on Windows; `Context::drop` already destroys `self.surface` after the
device and before the debug messenger/instance, which is the required order relative to the
device's swapchains.

### 6.4 Multiple surfaces on one layer

`Context` creates one `VkSurfaceKHR` for queue selection, and `VkHost::create_surface` creates
a separate `VkSurfaceKHR` per swapchain (the same pattern as Win32). MoltenVK's public
`MVKSurface` implementation retains the layer per surface and tracks an active swapchain per
surface, so multiple surfaces on one `CAMetalLayer` are valid as long as only one live
swapchain is attached at a time. The contract is: **one live swapchain per window/layer**;
Gantry never creates two concurrent swapchains on one target. (MoltenVK reports
`VK_ERROR_NATIVE_WINDOW_IN_USE_KHR` only when a second swapchain is created on the same
surface with a mismatched `oldSwapchain`.)

### 6.5 Error behavior

- `layer == 0` in `create_swapchain`'s target: `GpuError::SurfaceLost` (via `window_alive`).
- `VK_EXT_metal_surface` not offered by the loader/ICD: `Context::new` error naming the
  extension.
- `vkCreateMetalSurfaceEXT` returning `VK_ERROR_SURFACE_LOST_KHR` or another Vulkan error:
  propagated (`surface_error` maps `SURFACE_LOST` to `SurfaceLost` for swapchain creation).
- Queue cannot present to the surface: `Unsupported("presentation from this queue")`, surface
  destroyed first, as on Win32.

### 6.6 Merge assumptions with issue #12 (bootstrap)

Issue #12 changes: loader discovery in `Context` (Entry fallback), instance extension/flags
for `VK_KHR_portability_enumeration` + `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`,
device extension `VK_KHR_portability_subset` and `VkPhysicalDevicePortabilitySubsetFeaturesKHR`
negotiation, and probe/capability diagnostics. This slice does not modify any of those
mechanisms. Overlap in `context.rs` is limited to:

1. the `if window.is_some()` extension-name push block (we add only the macOS
   `metal_surface::NAME` arm),
2. the surface-creation block after `create_instance` (we replace only the non-Windows error
   arm with the macOS creation arm), and
3. `WindowTarget` definitions.

Implementation assumes the branch is rebased onto #12 once it lands (or that #12 merges first).
If implemented on `067f3d9` before #12, those two hunks conflict only textually at merge time;
no feature-negotiation logic is changed. Hardware validation must run on a build that includes
#12, because MoltenVK refuses instance/device creation without portability enumeration/features.
`Context::surface` creation on macOS does not require any additional portability feature; the
surface extensions are validated by the Khronos layer per #12's setup.

## 7. `VkHost` swapchain integration (D5)

### 7.1 `Presenter` fields

`crates/gantry-host/src/vkhost/present.rs`:

```rust
pub(super) struct Presenter {
    surface: ash::khr::surface::Instance,
    #[cfg(windows)]
    win32: ash::khr::win32_surface::Instance,
    #[cfg(target_os = "macos")]
    metal: ash::ext::metal_surface::Instance,
    swapchain: ash::khr::swapchain::Device,
}
```

`Presenter::new` loads `surface` and `swapchain` as now, loads `win32` only on Windows
(unchanged) and `metal` only on macOS with
`ash::ext::metal_surface::Instance::new(&context.entry, &context.instance)`. On platforms with
neither field (Linux) `Presenter::new` still only runs when `context.surface` is `Some`
(impossible on Linux today) and the unused fields simply do not exist. Module docs change from
"Win32 surfaces" to "Win32 and MetalLayer surfaces".

### 7.2 `create_surface`

Replace the Win32-only match with a cfg-arm match on the variant, keeping Win32 code identical
inside its arm:

- `SurfaceTarget::Win32 { hwnd, hinstance }`:
  `#[cfg(windows)]` existing `window_alive(hwnd)` + `hinstance == 0` check +
  `create_win32_surface`; `#[cfg(not(windows))]` return `Err(GpuError::Unsupported("surface target"))`.
- `SurfaceTarget::MetalLayer { layer }`:
  `#[cfg(target_os = "macos")]`:
  1. `if !window_alive(SurfaceTarget::MetalLayer { layer }) { return Err(GpuError::SurfaceLost); }`
     (defined as `layer != 0`; a null layer is the only safely detectable dead target, because
     dereferencing a freed pointer is undefined).
  2. `let info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer as *const vk::CAMetalLayer);`
     `let surface = unsafe { presenter.metal.create_metal_surface(&info, None) }.map_err(surface_error)?;`
  3. The same queue-present-support check as Win32: on failure destroy the surface and return
     `Unsupported("presentation from this queue")` or the mapped surface error.
  `#[cfg(not(target_os = "macos"))]` return `Err(GpuError::Unsupported("surface target"))`.

This gives Windows `create_swapchain(MetalLayer)` -> `Unsupported("surface target")` (unchanged
from today's `let ... else`), macOS `create_swapchain(Win32)` -> `Unsupported("surface target")`,
and Linux both -> unsupported unless a future X11/Wayland target lands.

### 7.3 `window_alive` and `resize_now`

`window_alive` becomes target-aware (or a small wrapper `target_alive(target) -> bool`):

- Windows `Win32 { hwnd, .. }`: `IsWindow(hwnd) != 0` (unchanged).
- macOS `MetalLayer { layer }`: `layer != 0`.
- Any other target on the current platform: `false` (only reached if a caller passes a foreign
  variant to a helper; `create_surface` already returns `Unsupported` for that case).

In `resize_now`, replace the Win32-only destructure with the target-aware liveness check before
`device_wait_idle`/`plan_on`; on macOS `resize_swapchain(swapchain, 0, 0)` still takes the
existing early `minimise()` path before any liveness check (`OutOfDate` on acquire, generation
preserved, no Vulkan call). `destroy_swapchain_now` and `destroy_vk_swapchain` need no change:
they destroy the chain then the per-swapchain surface, never touching AppKit objects.

### 7.4 Planning on a MetalLayer surface

`plan_on` queries capabilities/formats/present modes and calls the existing pure `plan` in
`vkhost/swapchain.rs`; no rule changes. Against MoltenVK 1.4.x, the relevant public behavior is:

| Surface query | MoltenVK response | `plan` outcome |
|---|---|---|
| `minImageCount` / `maxImageCount` | Metal swapchain limits (typically 2–3; bounded by Metal) | `requested.max(min)`, refused if above max (`Unsupported("swapchain image count")`) |
| `currentExtent` | natural drawable size: `layer.bounds.size * layer.contentsScale` (pixels) | caller passes `window.pixel_size()`; `choose_extent` clamps to `[1, maxImageDimension2D]` |
| `minImageExtent` / `maxImageExtent` | `1x1` / `maxImageDimension2D` | same clamp as today |
| formats | `BGRA8Unorm`, `BGRA8Unorm_sRGB`, `RGBA16Float`, `RGB10A2Unorm`, … each with `SRGB_NONLINEAR` among colour spaces | requested `B8G8R8A8Unorm` matches directly; requested `R8G8B8A8Unorm` falls back to `B8G8R8A8Unorm` via `swapped_order` |
| present modes | `FIFO` always; `IMMEDIATE` where Metal supports it; **no `MAILBOX`** | `Mailbox` is refused by name (`Unsupported("present mode")`) — unchanged VkHost contract and `present --vkhost` probe accepts "refused by name" |
| composite alpha | `OPAQUE | POST_MULTIPLIED | INHERIT` | `choose_alpha` picks `OPAQUE`; MoltenVK sets `layer.opaque = YES` |
| usage flags | `COLOR_ATTACHMENT | STORAGE | TRANSFER_SRC | TRANSFER_DST | SAMPLED` | `COLOR_ATTACHMENT` plus `TRANSFER_SRC`/`TRANSFER_DST` if format features allow; readback works in `present --vkhost` |

`plan` and `vkhost/swapchain.rs` are not modified; new device-free tests in
`tests_swapchain.rs` encode a MoltenVK-shaped caps/formats/modes fixture and assert the rows
above (including `Mailbox` -> `Unsupported("present mode")`, `RGBA8` -> `BGRA8` fallback,
`OPAQUE` alpha, extent equals requested pixels, `B8G8R8A8Unorm` selection).

### 7.5 Validation and recreate behavior

- `create_swapchain_now` already destroys the surface when `plan_on`/`build` fails, so a
  refused `Mailbox` probe leaks nothing.
- `resize_now` waits idle, plans with the new pixel extent, hands the old chain to the new
  creation (`oldSwapchain` contract), bumps `generation`, releases old image ids (stale ids
  answer `InvalidHandle`) and destroys the old chain. Public MoltenVK `MVKSwapchain` requires
  `oldSwapchain == surface->_activeSwapchain`; the existing handoff satisfies this.
- Presentation validation counts errors with `VK_LAYER_KHRONOS_validation`; demos read
  `validation_errors()` after the host is dropped and fail on any non-zero count. The validation
  layer's `--validation` run is part of guest acceptance (section 10.4).

## 8. Retina, DPI and resize rules (D6, D7)

### 8.1 Pixel vs logical size

All Gantry swapchain extents are **backing pixels**. Let `bounds = (w_pt, h_pt)` be the content
view bounds in points and `s = window.backingScaleFactor`:

```
pixel_size = (round(w_pt * s), round(h_pt * s))     // clamped to u32, 0 when bounds empty
points_for_pixels((w_px, h_px), s) = (w_px / s, h_px / s)
```

`crates/gantry-host/src/display.rs` holds these as pure functions:

- `pub fn backing_pixels(logical: (f64, f64), scale: f64) -> (u32, u32)`: non-finite/negative
  bounds -> 0 for that axis; non-finite or non-positive scale -> treated as `1.0`; rounds to
  nearest (`f64::round`), clamps to `u32::MAX`; zero area stays `(0, 0)`.
- `pub fn points_for_pixels(pixels: (u32, u32), scale: f64) -> (f64, f64)`: inverse used by
  `Window::new_pixels` / `resize_pixels`.
- `pub enum FrameAction { Suspend, Resize, Draw }` and
  `pub fn frame_action(pixels: (u32, u32), info: &SwapchainInfo) -> FrameAction`:
  - `pixels.0 == 0 || pixels.1 == 0` -> `Suspend`;
  - `info.is_empty() || info.width != pixels.0 || info.height != pixels.1` -> `Resize`;
  - otherwise -> `Draw`.

The macOS demos use `frame_action`; Windows keeps its existing `GetClientRect`/`IsIconic`
logic path.

### 8.2 Layer properties

| Property | App-set value | Notes |
|---|---|---|
| `contentsScale` | `window.backingScaleFactor` (sanitised, typically 1.0 or 2.0) | Updated on every `sync_drawable`; required for MoltenVK's natural extent (`bounds * contentsScale`) |
| `drawableSize` | `display::backing_pixels(view.bounds, contentsScale)` | Updated with bounds and scale; MoltenVK also sets it to the swapchain `imageExtent` when a swapchain is created, so the two must be equal |
| `frame` | `view.bounds` (points) | Layer-hosting view geometry is managed explicitly |
| `pixelFormat` | `MTLPixelFormatBGRA8Unorm` (public Metal enum value) | Default only; MoltenVK sets it from the swapchain format (`B8G8R8A8Unorm` -> BGRA8Unorm) |
| `framebufferOnly` | `YES` | MoltenVK sets it to `NO` when swapchain usage includes transfer/sampled/storage (so `present --vkhost` readback via `TRANSFER_SRC` works) |
| `maximumDrawableCount` | `3` | MoltenVK sets it to the swapchain image count (clamped) |
| `displaySyncEnabled` | `YES` | MoltenVK sets it per present mode (`IMMEDIATE` disables, `FIFO` enables) |
| `opaque` / colour space | `YES` / sRGB | MoltenVK sets from composite alpha/colour space; `OPAQUE` and `SRGB_NONLINEAR` |

The app owns `contentsScale`, `frame`, and the pre-swapchain `drawableSize`; after a swapchain
exists MoltenVK owns `pixelFormat`, `maximumDrawableCount`, `displaySyncEnabled`,
`framebufferOnly`, `opaque` and colour space. Demos never set layer properties directly after a
swapchain is created; they only call `window.pixel_size()`/`resize_pixels()`.

### 8.3 Resize and out-of-date flow

1. Window resize (drag, programmatic `resize_pixels`, or display-scale change) fires delegate
   callbacks marking dirty; `pixel_size()` then recomputes `bounds * scale`, updates
   `layer.frame`, `contentsScale`, `drawableSize`, and returns the new pixel size.
2. `frame_action(new_pixels, info)`:
   - `Suspend`: pump events, do not acquire or present; sleep ~16 ms to avoid spinning.
     Optionally call `resize_swapchain(swapchain, 0, 0)` if a caller wants the explicit
     minimised state; the demos keep the session contract check explicit and simply skip.
   - `Resize`: `gpu.wait_idle()` then `gpu.resize_swapchain(swapchain, w_px, h_px)`, which waits
     for device idle, re-plans on the surface (caps.currentExtent now reflects the new natural
     extent), rebuilds the chain, bumps generation and invalidates old image ids; recreate
     per-size render targets (raymarch) before drawing.
   - `Draw`: acquire/render/present as usual.
3. `acquire`/`present` returning `OutOfDate` (or `PresentResult::out_of_date`/`suboptimal`):
   re-query `window.pixel_size()`; if non-zero, resize the swapchain to it and continue; if
   zero, suspend. A stale `present` result (the image was still consumed) is not an error.

### 8.4 Minimise and zero drawable

When minimised/hidden or before the window is on screen, `pixel_size()` returns `(0, 0)` and
`frame_action` yields `Suspend`. The demo never calls `vkAcquireNextImageKHR` with a zero or
stale drawable: public MoltenVK `MVKPresentableSwapchainImage::getCAMetalDrawable` retries
`nextDrawable` up to the image count and reports `VK_ERROR_OUT_OF_POOL_MEMORY` when none is
available, which Gantry's `acquire_outcome` maps to `GpuError::OutOfMemory`. Suspending on the
window side avoids that misleading error; an explicit `resize_swapchain(swapchain, 0, 0)`
still gives `OutOfDate` from the pure `check_acquire`/`check_present` rules (tested by
`present --vkhost`). `destroy_swapchain`/resize to zero do not call into AppKit.

### 8.5 Present mode and alpha

`PresentMode::Fifo` is always available; `Immediate` is selected when MoltenVK advertises it;
`Mailbox` is refused by name (`Unsupported("present mode")`). Demos that historically fell back
to FIFO when a mode was unavailable (plain `present`, `raymarch --window`) print a short note
and retry FIFO on `Unsupported("present mode")`; the `VkHost` contract itself remains
fail-closed. `CompositeAlpha::OPAQUE` is chosen when offered (MoltenVK offers it), matching an
opaque window; no transparency/blending is requested.

## 9. Demos and hardware validation (D9)

### 9.1 `present`

Current `crates/gantry-host/src/bin/present.rs` has a Windows-only `imp` module and a non-Windows
`main` that bails. Changes:

- Add `#[cfg(target_os = "macos")] mod mac_imp` with `main()` dispatching from the file's
  `main` (`#[cfg(windows)]`, `#[cfg(target_os = "macos")]`, and an updated
  `#[cfg(not(any(windows, target_os = "macos")))]` bail message naming Win32 and macOS).
- Keep the Win32 `imp` path behavior unchanged. Extract only the platform-neutral
  `--vkhost` check body out of `imp::vkhost` into a `#[cfg(any(windows, target_os = "macos"))]`
  module `vkhost_check` parameterized by a tiny `WindowOps` trait:
  `surface_target()`, `pixel_size()`, `pump() -> bool`, `resize_to_pixels(w, h)`.
  - `Win32Ops` wraps `HWND`/`HINSTANCE` with the existing `client_size`, `pump`, `outer_size`
    + `SetWindowPos` logic (identical behavior).
  - `MacOps` wraps `&mut macos::Window`: `surface_target()`, `pixel_size()` (syncs the layer),
    `pump()` (`pump_events`), `resize_to_pixels(400, 250)` (`resize_pixels` then pump).
  - The check reads `(w_px, h_px) = ops.pixel_size()` instead of calling `client_size(hwnd)`.
    `stale` on macOS is `SurfaceTarget::metal_layer(0)` (the null-layer target is the safe dead
    target -> `SurfaceLost`); Windows keeps its destroyed `HWND`.
  - Readback buffer size is computed from the larger of the initial and resized pixel extents
    (`max(w0*h0, w1*h1) * 4`, checked arithmetic) instead of fixed `512 * 512 * 4`, so a
    differing backing scale or DPI rounding can never silently overflow the staging buffer.
  - Resize check compares the returned `SwapchainInfo` to the window's actual pixel size after
    resizing (on Retina this is `round(points * scale)`), generation + 1, same format, old
    image/view ids `InvalidHandle`. Minimise check calls `resize_swapchain(0, 0)` and asserts
    empty info, same generation and `acquire` -> `OutOfDate`.
- `present --vkhost` on macOS: creates `macos::Window::new_pixels(title, 320, 200)`;
  `Context::new(validation, device, Some(window.window_target()))`; `VkHost::new`;
  `vkhost_check::check`; drops host; reads `validation_errors()` after host drop; prints the
  summary (device, format, pixel extent, image count, frames, resized extent/generation,
  drawable scale/logical size, mailbox/immediate outcomes, validation errors 0).
- Plain `present` on macOS (no `--vkhost`): a compact continuous animated clear through
  `VkHost`'s swapchain (acquire -> view -> barrier `Present -> RenderTarget` -> clear colour
  animated by elapsed time -> barrier `RenderTarget -> Present` -> submit/fence -> present),
  using `frame_action` for resize/suspend, `--frames` (default 600), `--present` with FIFO
  fallback, `--validation`, `--device`, print periodic FPS and `presented N frames`. The
  legacy raw-ash V1 concrete loop remains Win32-only; docs state that on macOS both `present`
  modes use `VkHost`'s swapchain. Default window is 1280x720 backing pixels (logical size is
  `pixels / scale`).

### 9.2 `raymarch --window`

- Add a small `WindowOps` trait in `raymarch.rs` and make the existing `win_imp::render_loop`
  generic over it (`surface_target`, `pixel_size`, `is_suspended`, `pump`). The Win32 wrapper
  calls exactly the current `client_size`/`IsIconic`/`pump` functions; the macOS wrapper calls
  `macos::Window::pixel_size`/`is_suspended`/`pump_events`. `render_loop` uses
  `display::frame_action` (or the equivalent `(0,0)`/dimension check) to suspend or resize.
- Add `#[cfg(target_os = "macos")] mod mac_imp`: create
  `macos::Window::new_pixels("Gantry RDNA2 Raymarcher", cfg.width, cfg.height)` (default
  1280x720 backing pixels; logical size is `pixels / scale`), `Context::new(...,
  Some(window.window_target()))`, `VkHost::new`, target `SurfaceTarget::metal_layer(layer)`,
  run the shared render loop (swapchain format requested `R8G8B8A8Unorm`; VkHost/MoltenVK may
  plan `B8G8R8A8Unorm`, which `TargetState` already handles through its `swap_rb`/staging
  fallback), drop host before window, check `validation_errors() == 0`, print summary.
- `run_window_mode` dispatch: `#[cfg(windows)]` -> `win_imp`, `#[cfg(target_os = "macos")]` ->
  `mac_imp`, `#[cfg(not(any(windows, target_os = "macos")))]` -> existing bail message.
- `--frames N` exits after N presented frames (0 = until closed, unchanged); resize/scale
  changes recreate render targets via the existing `resize_swapchain_and_targets`; minimised
  windows suspend. `--present` on macOS accepts FIFO/Immediate, and if `Mailbox` is refused by
  name prints a note and retries FIFO.
- Headless `raymarch` and all other headless demos are untouched (the `--window` branch is the
  only path changed).

### 9.3 Observable evidence (privacy-safe)

Printed by the demos at runtime (no paths, hostnames, serials or session IDs; stdout only, not
committed raw logs):

- `present --vkhost`: `window: CAMetalLayer drawable <W>x<H> px (<Wpt>x<Hpt> pt, scale <S>)`,
  `swapchain: B8G8R8A8Unorm <W>x<H> x<N> fifo` (or fallback format), `resize -> <W>x<H>
  generation 1`, `minimised -> out of date`, `<frames> frames acquired, cleared, read back
  exactly (<texels> texels) and presented`, `mailbox refused by name, immediate created`,
  `0 validation errors`.
- `raymarch --window`: `device: <adapter name> | macOS CAMetalLayer <W>x<H> px (<Wpt>x<Hpt> pt,
  scale <S>) | VkHost swapchain (<Format>) | raymarch <W>x<H> (... GFX10 insts -> ... SPIR-V
  words) | presented <N> frames | 0 validation errors`.
- Process exit status 0 only when validation error count is 0 and the frame target is met (or
  the user closed the window).

### 9.4 Guest hardware validation (coordinator-run)

Prerequisites: build rebased on #12 (loader discovery, portability enumeration/subset), guest
with MoltenVK ICD, validation layer and Homebrew loader in the normal environment as verified
in #12. The validation must run inside a logged-in GUI/WindowServer session (e.g. a terminal
in the guest's VNC desktop); a plain non-GUI SSH session has no WindowServer connection and
cannot create `NSApplication`/`CAMetalLayer` drawables. If automation is needed from SSH, it
must target the existing GUI login session rather than a headless daemon context.

Steps (coordinator; not run by the planner):

```sh
cargo check --workspace --all-targets
cargo check --workspace --all-targets --features wgsl
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo run --release --bin present -- --vkhost --frames 12 --validation
cargo run --release --bin present -- --frames 120 --validation
cargo run --release --bin raymarch -- --window --frames 60 --width 640 --height 360 --validation
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
```

Expected: all exit 0; `present --vkhost` prints the full check summary (initial drawable,
resized generation 1, minimise out-of-date, mailbox refused / immediate created, exact readback
of every texel, 0 validation errors); `raymarch --window` renders 60 frames at the drawable pixel
extent with 0 validation errors. Manual checks on the VNC desktop: drag-resize during
`raymarch --window --frames 0` (swapchain tracks the pixel size without validation errors),
ESC and red-close-button exit cleanly, Cmd+Q exits cleanly, minimise/deminiaturise suspends and
resumes. Where the virtual display reports scale 1.0, DPI math is still covered by unit tests;
the printed `scale` line records the guest's actual backing scale.

## 10. Tests (D10)

### 10.1 Platform-neutral unit tests (run on Windows/Linux CI and macOS)

- `gantry-host-api/src/swapchain.rs`: existing Win32/size tests unchanged; add
  `MetalLayer` constructor/field/equality/hash/match test and keep the enum-size assertion
  (`2 * size_of::<usize>()`).
- `crates/gantry-host/src/display.rs`: `backing_pixels` at 1x/2x/1.5x/3x, zero/negative/NaN/
  infinite inputs, rounding, saturation; `points_for_pixels` round-trips; `frame_action` table
  (zero pixels with live info -> `Suspend`, empty info with non-zero pixels -> `Resize`, size
  mismatch -> `Resize`, match -> `Draw`).
- `crates/gantry-host/src/vkhost/tests_swapchain.rs`: MoltenVK-shaped caps/formats/modes plan
  cases (BGRA8 selection, RGBA8 -> BGRA8 fallback, `OPAQUE` alpha, `Mailbox` refusal,
  `Immediate`/`FIFO` acceptance, extent clamp at 1..maxImageDimension2D, `SMALL`/zero-size
  OutOfDate); `check_swapchain_desc` and `MockHost` accept `SurfaceTarget::metal_layer(..)`
  descriptors; existing Win32 tests unchanged.
- All existing `gantry-host-api` conformance/mock/trace tests unchanged (target-agnostic).

### 10.2 macOS-only unit tests (`#[cfg(all(test, target_os = "macos"))]`)

Pure, no WindowServer: FFI helper sanity that does not create AppKit windows (for example
class lookup for `NSString`/`NSObject`/`CAMetalLayer` only if safe headless; otherwise keep
class lookups inside window setup). Any test that would open an `NSWindow` is omitted from
`cargo test` (CI has no macOS runner and headless test hosts may lack WindowServer); the AppKit
path is covered by the guest validation.

### 10.3 Windows/Linux gates (CI unchanged)

- `cargo fmt -p gantry-host -- --check` (never `cargo fmt --all` or `-p gfx10-spv`).
- `cargo check --workspace --all-targets` and `--features wgsl`.
- `cargo test --workspace` (Windows MSVC and Linux lavapipe).
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` (doc links resolve; macOS module
  is cfg'd out on Linux).
- `python3 -I tools/privacy_scan.py --self-test` and `python3 -I tools/privacy_scan.py .`
- `scripts/linux-validation.sh` unchanged (no new headless demo; window demos are not run
  there).

### 10.4 Guest validation

As in section 9.4: full check/test/doc/privacy plus the three windowed commands with
`--validation` and manual resize/close/minimise checks. A separate compile check of the
x86_64 slice (`cargo check --target x86_64-apple-darwin` if that toolchain is installed on the
guest) is desirable for the `objc_msgSend_stret` arm, but arm64 is the blocking gate.

## 11. File-touch matrix

Created:

- `docs/rfc/0022-macos-presentation.md` — this design record (planner output).
- `crates/gantry-host/src/display.rs` — platform-neutral DPI/resize pure functions + tests.
- `crates/gantry-host/src/macos.rs` — macOS `Window` API, delegate state, event pump, drawable sync.
- `crates/gantry-host/src/macos/objc.rs` — macOS raw ObjC runtime/framework FFI, typed msg_send
  helpers, delegate classes, link attributes.

Modified:

- `crates/gantry-host-api/src/swapchain.rs` — `SurfaceTarget::MetalLayer`, `metal_layer`
  constructor, docs, tests.
- `crates/gantry-host-api/src/lib.rs` — neutrality docs mention `MetalLayer`.
- `crates/gantry-host/src/lib.rs` — `pub mod display;`, `#[cfg(target_os = "macos")] pub mod macos;`,
  module doc line.
- `crates/gantry-host/src/context.rs` — macOS `WindowTarget`, extension enable, metal surface
  creation; docs.
- `crates/gantry-host/src/vkhost/present.rs` — cfg `Presenter` fields, `create_surface` match,
  target-aware liveness in `resize_now`, module docs.
- `crates/gantry-host/src/vkhost/tests_swapchain.rs` — MetalLayer/MoltenVK-shaped planning tests.
- `crates/gantry-host/src/bin/present.rs` — shared `vkhost_check` + `WindowOps`, macOS
  `mac_imp` (`--vkhost` and plain `present`), non-window backend message.
- `crates/gantry-host/src/bin/raymarch.rs` — `WindowOps`-generic windowed render loop, macOS
  `mac_imp`, cfg dispatch.
- `docs/architecture.md` — §2 dependency boundary note (macOS system frameworks via cfg module,
  no crate; `SurfaceTarget::MetalLayer` integer), §6.7 swapchain target/liveness/lifetime notes,
  §7.2/§8.1 note that plain `present` on macOS uses `VkHost`, §9 add RFC 0022 row.
- `docs/demos.md` — `--window` now Win32 + macOS; `present`/`present --vkhost` macOS behavior and
  sizes (backing pixels); no change to headless rows.
- `README.md` — windowing note, layout RFC range `0002`–`0022`, presentation row mentions
  macOS/MoltenVK; optional macOS run example (`present --vkhost`, `raymarch --window`).
- `CONTRIBUTING.md` — reference-doc RFC range `0002`–`0022` (docs sync only).
- `THIRD_PARTY.md` — original-source range `0002`–`0022`; note Apple system frameworks are
  linked via the Objective-C runtime from cfg-gated code, with no new Cargo dependencies or
  third-party source.

Explicitly untouched:

- `Cargo.toml`, `crates/*/Cargo.toml`, `Cargo.lock` — no new crates, features, or `build.rs`.
- `crates/gantry-host-api/src/{host.rs,mock.rs,handle.rs,conformance.rs,conformance/*,device.rs,resource.rs,...}`
  — no trait, handle, feature flag, or mock policy change.
- `crates/gfx10-spv/**` — no shader/compiler change.
- `crates/gantry-host/src/vkhost/swapchain.rs` — pure planning rules unchanged (tests added
  elsewhere).
- `crates/gantry-host/src/vkhost/mod.rs` — no `HostGpu` change; `Presenter::new` and swapchain
  dispatch already route through `present.rs`.
- `crates/gantry-host/src/context.rs` loader/portability/device-feature logic — owned by #12;
  this slice only touches `WindowTarget`, the instance-extension list, and surface creation.
- Win32 branches inside `present.rs` / `raymarch.rs` and `context.rs` — behavior unchanged;
  `windows-sys` version/features unchanged.
- `scripts/linux-validation.sh`, `.github/workflows/ci.yml`, `tools/privacy_scan.py`,
  `tests/golden/**`, `docs/assets/**`.
- `docs/rfc/0019-cross-platform-surfaces-and-targets.md` — umbrella RFC stays as written;
  RFC 0022 implements its macOS `MetalLayer` item (Linux items remain separate).

## 12. Invariants and failure table

### 12.1 Invariants

| # | Invariant |
|---:|---|
| I1 | `gantry-host-api` stays `std`-only; `SurfaceTarget::MetalLayer` carries only `usize`; no ObjC/Vulkan/AppKit type appears in the API crate. |
| I2 | Every Apple symbol, framework link attribute, `#[link]`, and AppKit call lives under `cfg(target_os = "macos")`; Windows/Linux builds compile no Apple code and no new crate. |
| I3 | A `VkSurfaceKHR`/`VkSwapchainKHR` built from a `CAMetalLayer` is destroyed before the `macos::Window` that owns the layer; demos always drop `VkHost`/`Context` first. |
| I4 | AppKit window creation, event pumping and delegate callbacks run only on the main thread; `Window` is `!Send + !Sync`. |
| I5 | Swapchain width/height equals drawable backing pixels `round(bounds * backingScaleFactor)`; swapchain plan/choose functions remain pure and unchanged; `contentsScale`, `layer.frame` and `drawableSize` stay in sync with the view/window. |
| I6 | A zero/minimised drawable never reaches `vkAcquireNextImageKHR`; zero-size API calls behave as before (`resize_swapchain(0, 0)` -> empty info, acquire/present `OutOfDate`; create with zero extent -> `InvalidArgument`). |
| I7 | One live swapchain per window/layer; a resize hands the old chain to the new one, bumps generation, invalidates old image ids; destroy waits for device idle. |
| I8 | Windows behavior and tests are unchanged (Win32 target, `IsWindow`, `SetWindowPos`, `GetClientRect`, `IsIconic`, exact readback checks); Linux headless behavior is unchanged. |
| I9 | Validation error count is read after host teardown and must be 0 for a passing demo; `--frames N` and user close/ESC use the same teardown path. |
| I10 | Committed files and runtime evidence contain no machine paths, hostnames, credentials, session IDs, raw logs, or title-specific content; privacy scan reports 0 hits. |

### 12.2 Failure table

| Condition | Where handled | Result |
|---|---|---|
| `SurfaceTarget::MetalLayer { layer: 0 }` | `vkhost::present` target liveness (`create_surface`, `resize_now`) | `GpuError::SurfaceLost` |
| `SurfaceTarget::Win32` on macOS or `MetalLayer` on Windows/Linux | `create_surface` cfg arms | `GpuError::Unsupported("surface target")` |
| `VK_EXT_metal_surface` not offered by loader/ICD | `Context::new` (macOS + window) | `anyhow` error naming the extension, no instance/surface leak |
| `WindowTarget { layer: 0 }` passed to `Context::new` | `Context::new` macOS arm | `anyhow` error ("no CAMetalLayer"), before `create_metal_surface` |
| Layer is not a live `CAMetalLayer` / MoltenVK reports surface lost | `vkCreateMetalSurfaceEXT` / swapchain query | `SurfaceLost` (mapping in `surface_error` / `present_outcome`); callers must pass a live layer (undefined pointer is not detectable) |
| Queue family cannot present to the surface | `create_surface` check (both platforms) | surface destroyed, `Unsupported("presentation from this queue")` |
| Window minimized/hidden/zero bounds | `macos::Window::pixel_size` -> `(0,0)`, `display::frame_action` | `Suspend`: no acquire/present (avoids MoltenVK `OUT_OF_POOL_MEMORY` -> `OutOfMemory`); explicit `resize_swapchain(0,0)` -> `OutOfDate` on acquire/present |
| Window resized / backing scale changed (multi-monitor) | delegate dirty flag + `sync_drawable`, `frame_action` -> `Resize` | layer updated, `resize_swapchain` at new pixel size, generation + 1, old ids `InvalidHandle` |
| Resize/scale race with acquire/present (`OutOfDate`/`Suboptimal`) | demo loops re-query pixel size and resize/suspend | recovers or suspends without error |
| Red close button | `windowShouldClose:` sets quit, returns `NO` | loop exits, host dropped, surface/chain destroyed, window closed in `Drop` |
| ESC key | pump sees keyDown keyCode 53 | same clean exit path |
| Cmd+Q / terminate | `applicationShouldTerminate:` sets quit, returns `NSTerminateCancel` | same clean exit path |
| `--frames N` reached | demo loop break | same clean exit path; prints 0 validation errors if clean |
| `present --vkhost` frames < 2 | demo ensure | existing error "needs at least 2 frames..." |
| Mailbox requested on MoltenVK | `VkHost` `choose_present_mode`; `present --vkhost` probe; demos fallback | `Unsupported("present mode")` (probe accepts "refused by name"); plain `present`/`raymarch` print fallback and use FIFO |
| Readback extent larger than old fixed buffer | adaptive readback allocation in `present --vkhost` | no overflow; exact texel check at actual pixel extent |
| No GUI/WindowServer session | `macos::Window::new_pixels` | clear error naming the requirement; non-zero exit before Vulkan setup |
| Validation layer reports errors at teardown | demos read `validation_errors()` after host drop | non-zero exit and error message; no silent pass |
| `present`/`raymarch --window` on Linux | cfg dispatch | existing "needs a window backend" bail (message names Win32 and macOS) |

## 13. Formal-soundness checklist

- [ ] **S1 Neutral API.** `gantry-host-api` has zero new dependencies; `SurfaceTarget` remains
  `Copy + Eq + Hash + #[non_exhaustive]`, carries only integers, keeps its size assertion; docs
  in `swapchain.rs`/`lib.rs` updated; MockHost/conformance/trace behavior unchanged.
- [ ] **S2 cfg isolation.** `grep`/review shows every `extern "C"`, `#[link(kind = "framework")]`,
  `objc_msgSend`, `NSApplication`/`NSWindow`/`NSView`/`CAMetalLayer` reference is inside
  `cfg(target_os = "macos")` items; Windows/Linux `cargo check --all-targets`, tests, rustdoc
  pass with no new warnings; no `build.rs`, `Cargo.toml`, or `Cargo.lock` change.
- [ ] **S3 ABI soundness.** Typed `msg_send` wrappers match selector signatures; `CGRect`
  returns use `objc_msgSend_stret` on x86_64 and direct struct return on aarch64; no message is
  sent to nil; delegate IMP type encodings match macOS `BOOL`/`NSInteger`; autorelease pools
  wrap setup and pumps; objects are released once and `releasedWhenClosed` is `NO`.
- [ ] **S4 Threading.** `Window` is `!Send + !Sync`; construction asserts main thread; every
  AppKit call originates from the main-thread demo loop; delegate callbacks only touch atomics.
- [ ] **S5 Lifetime.** Drop order in both demos is host/context (swapchains, surface, device,
  instance) before `Window`; `Window::drop` nils delegates before closing/releasing; surface
  and swapchain creation failure paths destroy the surface and leave no leak; validation count
  is read after host drop.
- [ ] **S6 DPI/resize soundness.** `drawableSize`, `contentsScale`, and `layer.frame` are set
  from view bounds and backing scale on every sync; swapchain width/height always equal
  `pixel_size()`; `display.rs` tests cover 1x/2x/fractional/zero/saturating cases and the
  `Suspend`/`Resize`/`Draw` transitions; multi-monitor scale change recreates the swapchain;
  minimised/zero drawable never reaches acquire.
- [ ] **S7 Swapchain rules.** `vkhost/swapchain.rs` untouched; `plan` tests cover MoltenVK
  caps/formats/modes; resize bumps generation, invalidates old images and hands
  `oldSwapchain`; destroy waits idle; one swapchain per layer contract documented.
- [ ] **S8 Platform preservation.** Win32 code paths compile and behavior is unchanged;
  headless demos and `scripts/linux-validation.sh` unchanged; `--validation` demos still count
  validation errors and fail non-zero on any error.
- [ ] **S9 Hardware evidence.** Guest validation (section 9.4) passes with exit 0, exact
  `present --vkhost` readback, `raymarch --window --frames 60 --validation` 0 validation
  errors, resize/minimise/ESC/close/Cmd+Q manual checks clean; evidence is stdout summaries,
  no raw logs committed.
- [ ] **S10 Hygiene.** `cargo fmt -p gantry-host -- --check` clean (no `cargo fmt --all`/
  `-p gfx10-spv`), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` clean,
  `python3 -I tools/privacy_scan.py --self-test` and `.` report 0 hits, docs synced
  (`architecture.md`, `demos.md`, `README.md`, `THIRD_PARTY.md`, RFC 0022 status).

## 14. Risks and mitigations

| # | Risk | Mitigation |
|---:|---|---|
| R1 | AppKit main-thread/WindowServer pitfalls (headless SSH has no GUI session; `releasedWhenClosed` double free; live-resize modal loop stalls redraw; app termination bypasses cleanup) | Main-thread assert; `setReleasedWhenClosed:NO`; delegate-based quit flags returning `NO`/`NSTerminateCancel`; non-blocking pump; teardown in `Drop`; GUI-session prerequisite documented and checked; first guest smoke test is window creation + `--frames 2` |
| R2 | Raw `objc_msgSend` ABI mistakes (x86_64 `CGRect` stret, `BOOL` encoding, selector typos, missing autorelease drain) | Typed `send_*`/`send_rect` helpers with cfg for x86_64/aarch64; selector table in one module; class/selector existence checks returning errors; autorelease pool per pump; arm64 guest validation plus optional x86_64 `cargo check`; all FFI in one reviewed file |
| R3 | Layer-hosting view misconfiguration (view replaces layer, layer frame/bounds drift, `contentsScale` stale) | Explicit `sync_drawable` sets `frame`, `contentsScale`, `drawableSize` from `view.bounds`/`backingScaleFactor`; verify `view.layer` is our `CAMetalLayer`; never replace layer; if the guest shows layer-hosting issues, fallback is an `NSView` subclass overriding `+layerClass` (same runtime class machinery, no FFI expansion) |
| R4 | MoltenVK differences from Win32 (currentExtent = natural extent; swapchain creation overwrites layer properties; no Mailbox; acquire returns `OUT_OF_POOL_MEMORY` when no drawable; framebufferOnly/format changes) | Pass backing pixels as swapchain size; suspend on zero/minimised; treat Mailbox as refused by name with FIFO fallback in demos; encode MoltenVK caps in pure plan tests; keep one swapchain per layer; validation on guest |
| R5 | Validation errors on MoltenVK/portability (missing portability enumeration/subset, surface lifecycle misuse, sync validation noise) | Rebase on #12 before hardware validation; enable `VK_EXT_metal_surface` only for windows; destroy surfaces on every failure path; wait idle before resize/destroy; run with `--validation` and fix root causes rather than filtering |
| R6 | Dependency availability/clean-room on guest or offline CI | Zero new crates; system frameworks only; `THIRD_PARTY.md` note; no copied source |
| R7 | Pixel/readback mismatch on Retina or resize (fixed 512x512x4 buffer, points vs pixels) | `display.rs` pixel math/tests; swapchain sizes always pixels; adaptive readback sizing; `present --vkhost` compares against actual `window.pixel_size()` after resize |
| R8 | Dangling `CAMetalLayer` pointer cannot be validated like `HWND` | Contract documented (layer outlives context/swapchains); demos drop host before window; `layer == 0` is the only "dead" target; no dereference of arbitrary pointers in Gantry code |
| R9 | `raymarch` swapchain format storage support on MoltenVK (`BGRA8` storage fallback path) | Existing `TargetState` `Unsupported` fallback (render RGBA8 + staging copy/swap_rb) is exercised by guest run; if MoltenVK returns a different error, handle it explicitly in the mac run and record the outcome |
| R10 | Retina drawable size makes default `raymarch` heavier | `--width/--height` are backing pixels; default 1280x720 pixels yields a 640x360-point window at 2x; validation uses 640x360 pixels; no logical-point blowup |
| R11 | Formatting/docs gates (rustfmt scope, rustdoc links, privacy scanner) | Only `cargo fmt -p gantry-host`; all new docs links relative and checked with `-D warnings`; no machine paths/raw logs; privacy scan self-test + scan |

## 15. Staged slices

The work is split into two reviewable slices; they may be two commits in one PR or two PRs.
Each slice lands only with its gate green.

**Slice A — neutral API, surface and swapchain (no visible window yet).**

- `SurfaceTarget::MetalLayer` + `metal_layer` + tests/docs (`gantry-host-api`).
- `display.rs` pure DPI/resize helpers + tests.
- `context.rs` macOS `WindowTarget`, `VK_EXT_metal_surface` enable/check/surface creation.
- `vkhost/present.rs` cfg `Presenter`, `create_surface` arms, target-aware liveness/resize;
  `tests_swapchain.rs` MoltenVK-shaped plan cases.
- `docs/architecture.md` API/host notes, `THIRD_PARTY.md` range/note.
- Gate: Windows/Linux `cargo check --workspace --all-targets` (+ wgsl), `cargo test --workspace`,
  `cargo fmt -p gantry-host -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace
  --no-deps`, privacy scan (0); macOS guest `cargo check --workspace --all-targets` on the
  #12-rebased branch (coordinator).

**Slice B — macOS window module, demos, docs and hardware validation.**

- `macos.rs` + `macos/objc.rs` (`Window`, delegates, event pump, drawable sync, teardown).
- `present.rs` shared `vkhost_check`/`WindowOps` + `mac_imp` (`--vkhost` and plain `present`);
  `raymarch.rs` `WindowOps` refactor + `mac_imp`.
- Docs: `docs/demos.md`, `README.md`, `docs/architecture.md` (demo/lifetime notes, §9 RFC 0022
  row), `CONTRIBUTING.md` range, `THIRD_PARTY.md`; RFC 0022 status updated to accepted/implemented
  when merged.
- Gate: all Slice A gates plus guest hardware validation (section 9.4) with 0 validation errors
  and privacy-safe evidence summary.

## 16. Provenance and licensing

- **Clean-room sources.** Public Khronos Vulkan specification for `VK_EXT_metal_surface`
  (`VkMetalSurfaceCreateInfoEXT`, `pLayer`, `VK_KHR_surface` dependency); public Apple
  documentation for `NSApplication`, `NSWindow`, `NSWindowDelegate`, `NSApplicationDelegate`,
  `NSView` (layer-backing), `NSEvent`, `NSWindow.backingScaleFactor`,
  `NSWindowDidChangeBackingPropertiesNotification`, and `CAMetalLayer` (`contentsScale`,
  `drawableSize`, `pixelFormat`, `framebufferOnly`, `maximumDrawableCount`, `displaySyncEnabled`,
  `nextDrawable`); public MoltenVK documentation/source (Apache-2.0) read only to verify surface
  and swapchain behavior (layer retention per surface, natural extent = bounds × contentsScale,
  surface formats/present modes, layer property updates on swapchain creation, acquire failure
  when no drawable is available); `ash` 0.38's generated bindings inspected in the local Cargo
  registry for the existing `ash::ext::metal_surface` and `vk::MetalSurfaceCreateInfoEXT`
  names; existing Gantry source, RFC 0019, issues #12 and #14.
- **No copied third-party code.** No Objective-C source, MoltenVK source, emulator, runtime,
  or windowing crate source is copied or vendored; the implementation is original Rust FFI
  declarations and logic written from the public API contracts above. No game/title names,
  assets, dumps, or machine-specific paths appear in code, tests, docs, or committed evidence.
- **License.** Gantry is MIT-licensed (see `LICENSE`); contributions are under the MIT License
  with no CLA (`CONTRIBUTING.md`). Apple system frameworks are linked at build/run time, not
  redistributed; no new Cargo dependencies are introduced, so `THIRD_PARTY.md` only records the
  framework linkage note and the design-record range update.
