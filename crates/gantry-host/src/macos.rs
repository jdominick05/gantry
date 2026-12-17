//! Native macOS window presentation (RFC 0022).
//!
//! [`Window`] creates the shared `NSApplication` (regular activation policy),
//! a titled/closable/miniaturizable/resizable `NSWindow`, its `NSView` content
//! view and a `CAMetalLayer` configured for Metal/Vulkan presentation. The raw
//! Objective-C runtime FFI lives in the private [`objc`] submodule; this module
//! is the safe, main-thread-only API.
//!
//! - **Main thread only.** [`Window`] is `!Send + !Sync`, [`Window::new_pixels`]
//!   fails off the main thread, and at most one `Window` may be active per
//!   process (a second construction returns an error instead of overwriting
//!   the delegate callback state).
//! - **Pixels, not points.** `pixel_size` and `resize_pixels` are backing
//!   pixels (`round(bounds * backingScaleFactor)`); the layer's `contentsScale`,
//!   `frame` and `drawableSize` are kept in sync on every query. While the
//!   window is minimised or hidden, `pixel_size` returns `(0, 0)` and a render
//!   loop must not acquire an image.
//! - **Lifetime.** `VkHost`/`Context` (swapchains, surfaces, device, instance)
//!   must be dropped before the `Window`: the layer belongs to the window and
//!   MoltenVK's surface retains it. The window module never touches Vulkan.
//! - **Quit.** ESC (key code 53), Cmd+Q (key code 12 with the command
//!   modifier), the red close button (`windowShouldClose:` returns `NO`) and a
//!   terminate request (`applicationShouldTerminate:` returns
//!   `NSTerminateCancel`) only set a quit flag, observed by
//!   [`Window::pump_events`]. The caller tears Vulkan down first and drops the
//!   `Window` last.
//! - A process without a WindowServer connection (for example a plain SSH
//!   daemon context) cannot open a window; [`Window::new_pixels`] returns an
//!   error naming the GUI-session requirement before touching AppKit.

mod objc;

use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, ensure, Result};
use gantry_host_api::swapchain::SurfaceTarget;

use crate::context::WindowTarget;
use crate::display;

use objc::{CGPoint, CGRect, CGSize, Object, Sel, Selectors};

/// The one-window-per-process guard. A second [`Window`] would share the
/// static delegate callbacks and overwrite the first window's flags.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Set by ESC, Cmd+Q, the close button and terminate requests; read by the
/// event pump. Delegate IMPs only store into it.
static QUIT_FLAG: AtomicBool = AtomicBool::new(false);
/// Set by resize/backing/minimise delegate callbacks; the layer is still
/// re-synchronised on every query so a missed notification cannot leave a
/// stale drawable.
static DIRTY_FLAG: AtomicBool = AtomicBool::new(true);

// Public AppKit/CoreGraphics/Metal constants (values from the public headers).
const NS_APPLICATION_ACTIVATION_POLICY_REGULAR: i64 = 0;
/// `NSWindowStyleMaskTitled | Closable | Miniaturizable | Resizable`.
const NS_WINDOW_STYLE_MASK: u64 = 1 | 2 | 4 | 8;
/// `NSBackingStoreBuffered`.
const NS_BACKING_STORE_BUFFERED: u64 = 2;
/// `NSEventTypeKeyDown`.
const NS_EVENT_TYPE_KEY_DOWN: u64 = 10;
/// `NSEventMaskAny`.
const NSEVENT_MASK_ANY: u64 = u64::MAX;
/// Virtual key code 53 (`kVK_ANSI_Escape`).
const KEY_CODE_ESCAPE: u16 = 53;
/// Virtual key code 12 (`kVK_ANSI_Q`).
const KEY_CODE_Q: u16 = 12;
/// `NSEventModifierFlagCommand`.
const NS_EVENT_MODIFIER_FLAG_COMMAND: u64 = 1 << 20;
/// `MTLPixelFormatBGRA8Unorm`.
const MTL_PIXEL_FORMAT_BGRA8_UNORM: u64 = 80;
const MAXIMUM_DRAWABLE_COUNT: u64 = 3;

fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

fn class_named(name: &CStr) -> Result<Object> {
    objc::class(name).ok_or_else(|| {
        anyhow!(
            "Objective-C class {} is not available",
            name.to_string_lossy()
        )
    })
}

fn require_instance_methods(cls: Object, class_name: &str, methods: &[(Sel, &str)]) -> Result<()> {
    for &(sel, method) in methods {
        if !objc::has_instance_method(cls, sel) {
            return Err(anyhow!(
                "Objective-C method -[{class_name} {method}] is not available"
            ));
        }
    }
    Ok(())
}

fn require_class_methods(
    cls: Object,
    class_name: &str,
    responds: Sel,
    methods: &[(Sel, &str)],
) -> Result<()> {
    for &(sel, method) in methods {
        // SAFETY: `cls` is a valid class object and `responds` is
        // `respondsToSelector:`; sending it to a class object checks class
        // methods without touching any window.
        let ok = unsafe { objc::send_bool_sel(cls, responds, sel) };
        if !ok {
            return Err(anyhow!(
                "Objective-C class method +[{class_name} {method}] is not available"
            ));
        }
    }
    Ok(())
}

/// A native macOS window whose drawable is a `CAMetalLayer`.
///
/// Main-thread only, `!Send + !Sync`; see the module docs for lifetime and
/// pixel-size rules.
pub struct Window {
    /// `NSApplication` singleton (`sharedApplication`), not owned.
    app: Object,
    /// Owned `NSWindow` (`alloc`/`initWithContentRect:...`), released in Drop.
    window: Object,
    /// Owned `NSView` content view, released in Drop.
    view: Object,
    /// Owned `CAMetalLayer` set as the view's layer, released in Drop.
    layer: Object,
    /// Owned `NSString` title (`alloc`/`initWithUTF8String:`), released in Drop.
    title: Object,
    /// Owned `GantryWindowDelegate` instance, released in Drop.
    window_delegate: Object,
    /// Owned `GantryAppDelegate` instance, released in Drop.
    app_delegate: Object,
    event_class: Object,
    date_class: Object,
    metal_class: Object,
    sels: Selectors,
    /// Raw pointers already make the struct `!Send + !Sync`; this is explicit.
    _not_send_or_sync: PhantomData<*mut ()>,
}

impl Window {
    /// Creates the shared `NSApplication` (regular policy, activated) and a
    /// titled/closable/miniaturizable/resizable `NSWindow` whose content
    /// drawable is approximately `width_px` x `height_px` **backing pixels**
    /// (logical content size is `pixels / backingScaleFactor` points).
    ///
    /// Fails off the main thread, when another [`Window`] is alive, when the
    /// process has no WindowServer/GUI session, or when an Objective-C class
    /// or method the module needs is unavailable.
    pub fn new_pixels(title: &str, width_px: u32, height_px: u32) -> Result<Window> {
        // SAFETY: `pthread_main_np` has no preconditions and reads no memory.
        ensure!(
            unsafe { objc::pthread_main_np() } != 0,
            "macOS window creation must run on the main thread"
        );
        ensure!(
            width_px > 0 && height_px > 0,
            "window pixel size must be non-zero"
        );
        ensure!(
            objc::has_window_server_session(),
            "macOS window presentation requires a logged-in GUI session with a WindowServer connection"
        );
        let title =
            CString::new(title).map_err(|_| anyhow!("window title contains an interior NUL"))?;
        if ACTIVE
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(anyhow!(
                "a Gantry macOS window is already active in this process"
            ));
        }
        QUIT_FLAG.store(false, Ordering::SeqCst);
        DIRTY_FLAG.store(true, Ordering::SeqCst);
        match Self::create(&title, width_px, height_px) {
            Ok(window) => Ok(window),
            Err(error) => {
                ACTIVE.store(false, Ordering::SeqCst);
                Err(error)
            }
        }
    }

    fn create(title: &CString, width_px: u32, height_px: u32) -> Result<Window> {
        let _pool = objc::AutoreleasePool::new();
        let sels = Selectors::new();
        let responds = objc::selector(c"respondsToSelector:");

        let ns_string = class_named(c"NSString")?;
        let ns_application = class_named(c"NSApplication")?;
        let ns_window = class_named(c"NSWindow")?;
        let ns_view = class_named(c"NSView")?;
        let ns_event = class_named(c"NSEvent")?;
        let ns_date = class_named(c"NSDate")?;
        let ns_screen = class_named(c"NSScreen")?;
        let metal_class = class_named(c"CAMetalLayer")?;

        // Named failure if the runtime lacks anything this module sends;
        // nothing is nil-messaged or left to an Objective-C exception.
        require_class_methods(ns_string, "NSString", responds, &[(sels.alloc, "alloc")])?;
        require_instance_methods(
            ns_string,
            "NSString",
            &[(sels.init_with_utf8_string, "initWithUTF8String:")],
        )?;
        require_class_methods(
            ns_application,
            "NSApplication",
            responds,
            &[(sels.shared_application, "sharedApplication")],
        )?;
        require_instance_methods(
            ns_application,
            "NSApplication",
            &[
                (sels.set_activation_policy, "setActivationPolicy:"),
                (sels.set_delegate, "setDelegate:"),
                (sels.finish_launching, "finishLaunching"),
                (
                    sels.activate_ignoring_other_apps,
                    "activateIgnoringOtherApps:",
                ),
                (sels.is_hidden, "isHidden"),
                (sels.send_event, "sendEvent:"),
                (sels.is_kind_of_class, "isKindOfClass:"),
            ],
        )?;
        require_class_methods(ns_window, "NSWindow", responds, &[(sels.alloc, "alloc")])?;
        require_instance_methods(
            ns_window,
            "NSWindow",
            &[
                (
                    sels.init_with_content_rect_style_mask_backing_defer,
                    "initWithContentRect:styleMask:backing:defer:",
                ),
                (sels.set_released_when_closed, "setReleasedWhenClosed:"),
                (sels.set_title, "setTitle:"),
                (sels.center, "center"),
                (sels.set_delegate, "setDelegate:"),
                (sels.set_content_view, "setContentView:"),
                (sels.make_key_and_order_front, "makeKeyAndOrderFront:"),
                (sels.order_out, "orderOut:"),
                (sels.close, "close"),
                (sels.is_miniaturized, "isMiniaturized"),
                (sels.is_visible, "isVisible"),
                (sels.backing_scale_factor, "backingScaleFactor"),
                (sels.set_content_size, "setContentSize:"),
            ],
        )?;
        require_class_methods(ns_view, "NSView", responds, &[(sels.alloc, "alloc")])?;
        require_instance_methods(
            ns_view,
            "NSView",
            &[
                (sels.init_with_frame, "initWithFrame:"),
                (sels.set_wants_layer, "setWantsLayer:"),
                (sels.set_layer, "setLayer:"),
                (sels.layer, "layer"),
                (sels.bounds, "bounds"),
            ],
        )?;
        require_class_methods(
            metal_class,
            "CAMetalLayer",
            responds,
            &[(sels.alloc, "alloc")],
        )?;
        require_instance_methods(
            metal_class,
            "CAMetalLayer",
            &[
                (sels.init, "init"),
                (sels.set_contents_scale, "setContentsScale:"),
                (sels.set_frame, "setFrame:"),
                (sels.set_drawable_size, "setDrawableSize:"),
                (sels.set_pixel_format, "setPixelFormat:"),
                (sels.set_framebuffer_only, "setFramebufferOnly:"),
                (sels.set_maximum_drawable_count, "setMaximumDrawableCount:"),
                (sels.set_display_sync_enabled, "setDisplaySyncEnabled:"),
                (
                    sels.set_allows_next_drawable_timeout,
                    "setAllowsNextDrawableTimeout:",
                ),
                (sels.set_opaque, "setOpaque:"),
                (sels.is_kind_of_class, "isKindOfClass:"),
                (sels.release, "release"),
            ],
        )?;
        require_class_methods(
            ns_event,
            "NSEvent",
            responds,
            &[(
                sels.next_event_matching,
                "nextEventMatchingMask:untilDate:inMode:dequeue:",
            )],
        )?;
        require_instance_methods(
            ns_event,
            "NSEvent",
            &[
                (sels.event_type, "type"),
                (sels.key_code, "keyCode"),
                (sels.modifier_flags, "modifierFlags"),
            ],
        )?;
        require_class_methods(
            ns_date,
            "NSDate",
            responds,
            &[(sels.distant_past, "distantPast")],
        )?;
        require_class_methods(
            ns_screen,
            "NSScreen",
            responds,
            &[(sels.main_screen, "mainScreen")],
        )?;
        require_instance_methods(
            ns_screen,
            "NSScreen",
            &[(sels.backing_scale_factor, "backingScaleFactor")],
        )?;

        // SAFETY: main thread checked above; `ns_application` is a valid class
        // object and `+[NSApplication sharedApplication]` is its initializer.
        let app = unsafe { objc::send_id(ns_application, sels.shared_application) };
        ensure!(
            app != ptr::null_mut(),
            "NSApplication sharedApplication returned nil"
        );
        let (window_delegate, app_delegate) =
            objc::create_delegates(&sels).map_err(|error| anyhow!(error))?;

        // From here on `Window` owns every object assigned to it: any `?`
        // drops it, which clears the delegates and releases the objects.
        let mut window = Window {
            app,
            window: ptr::null_mut(),
            view: ptr::null_mut(),
            layer: ptr::null_mut(),
            title: ptr::null_mut(),
            window_delegate,
            app_delegate,
            event_class: ns_event,
            date_class: ns_date,
            metal_class,
            sels,
            _not_send_or_sync: PhantomData,
        };

        // SAFETY: every receiver is a valid Objective-C object or class on the
        // main thread; the selectors were validated above and their signatures
        // match the `send_*` helper used. The autorelease pool spans setup.
        unsafe {
            // Step 1: regular policy, app delegate, launch, activate.
            let _ = objc::send_bool_i64(
                app,
                sels.set_activation_policy,
                NS_APPLICATION_ACTIVATION_POLICY_REGULAR,
            );
            objc::send_void_ptr(app, sels.set_delegate, app_delegate);
            objc::send_void(app, sels.finish_launching);
            objc::send_void_bool(app, sels.activate_ignoring_other_apps, true);

            let screen = objc::send_id(ns_screen, sels.main_screen);
            let scale = if screen.is_null() {
                1.0
            } else {
                sanitize_scale(objc::send_f64(screen, sels.backing_scale_factor))
            };
            let (width_pt, height_pt) = display::points_for_pixels((width_px, height_px), scale);
            let content_rect = CGRect {
                origin: CGPoint { x: 0.0, y: 0.0 },
                size: CGSize {
                    width: width_pt,
                    height: height_pt,
                },
            };

            // Step 2: NSWindow.
            let allocated = objc::send_id(ns_window, sels.alloc);
            ensure!(!allocated.is_null(), "NSWindow alloc returned nil");
            let ns_window_obj = objc::send_id_rect_style(
                allocated,
                sels.init_with_content_rect_style_mask_backing_defer,
                content_rect,
                NS_WINDOW_STYLE_MASK,
                NS_BACKING_STORE_BUFFERED,
                false,
            );
            ensure!(
                !ns_window_obj.is_null(),
                "NSWindow initialization returned nil"
            );
            window.window = ns_window_obj;
            objc::send_void_bool(window.window, sels.set_released_when_closed, false);
            objc::send_void(window.window, sels.center);
            objc::send_void_ptr(window.window, sels.set_delegate, window.window_delegate);

            // Owned title NSString from the caller's UTF-8 bytes.
            let allocated = objc::send_id(ns_string, sels.alloc);
            ensure!(!allocated.is_null(), "NSString alloc returned nil");
            let title_obj =
                objc::send_id_cstr(allocated, sels.init_with_utf8_string, title.as_ptr());
            ensure!(!title_obj.is_null(), "NSString initialization returned nil");
            window.title = title_obj;
            objc::send_void_ptr(window.window, sels.set_title, window.title);

            // Step 3: NSView + CAMetalLayer (layer-hosting: our layer is kept).
            let allocated = objc::send_id(ns_view, sels.alloc);
            ensure!(!allocated.is_null(), "NSView alloc returned nil");
            let view_obj = objc::send_id_rect(allocated, sels.init_with_frame, content_rect);
            ensure!(!view_obj.is_null(), "NSView initialization returned nil");
            window.view = view_obj;
            objc::send_void_bool(window.view, sels.set_wants_layer, true);

            let allocated = objc::send_id(metal_class, sels.alloc);
            ensure!(!allocated.is_null(), "CAMetalLayer alloc returned nil");
            let layer_obj = objc::send_id(allocated, sels.init);
            ensure!(
                !layer_obj.is_null(),
                "CAMetalLayer initialization returned nil"
            );
            window.layer = layer_obj;
            objc::send_void_ptr(window.view, sels.set_layer, window.layer);

            // Step 4: layer defaults. MoltenVK overwrites the swapchain-owned
            // properties when a swapchain is created; our sync only repairs
            // frame, contentsScale and drawableSize afterwards.
            let bounds = objc::send_rect(window.view, sels.bounds);
            let initial_pixels =
                display::backing_pixels((bounds.size.width, bounds.size.height), scale);
            objc::send_void_f64(window.layer, sels.set_contents_scale, scale);
            objc::send_void_rect(window.layer, sels.set_frame, bounds);
            objc::send_void_u64(
                window.layer,
                sels.set_pixel_format,
                MTL_PIXEL_FORMAT_BGRA8_UNORM,
            );
            objc::send_void_bool(window.layer, sels.set_framebuffer_only, true);
            objc::send_void_u64(
                window.layer,
                sels.set_maximum_drawable_count,
                MAXIMUM_DRAWABLE_COUNT,
            );
            objc::send_void_bool(window.layer, sels.set_display_sync_enabled, true);
            objc::send_void_bool(window.layer, sels.set_allows_next_drawable_timeout, true);
            objc::send_void_bool(window.layer, sels.set_opaque, true);
            objc::send_void_size(
                window.layer,
                sels.set_drawable_size,
                CGSize {
                    width: f64::from(initial_pixels.0),
                    height: f64::from(initial_pixels.1),
                },
            );

            // Step 5: attach the view, order the window front, verify the
            // layer was not replaced, then synchronise the real geometry.
            objc::send_void_ptr(window.window, sels.set_content_view, window.view);
            objc::send_void_ptr(
                window.window,
                sels.make_key_and_order_front,
                ptr::null_mut(),
            );
            let current = objc::send_id(window.view, sels.layer);
            ensure!(
                current == window.layer,
                "NSView.layer is not the owned CAMetalLayer"
            );
            let is_metal = objc::send_bool_ptr(current, sels.is_kind_of_class, window.metal_class);
            ensure!(is_metal, "NSView.layer is not a CAMetalLayer");
        }

        window.sync_geometry();
        Ok(window)
    }

    /// A borrowed window target for [`crate::context::Context::new`]. Valid
    /// while this `Window` is alive.
    pub fn window_target(&self) -> WindowTarget {
        WindowTarget::from_layer(self.layer())
    }

    /// The `SurfaceTarget::MetalLayer` naming this window's layer.
    pub fn surface_target(&self) -> SurfaceTarget {
        SurfaceTarget::metal_layer(self.layer())
    }

    /// The raw `CAMetalLayer` pointer bits (never 0 while alive).
    pub fn layer(&self) -> usize {
        self.layer as usize
    }

    /// True when the window is minimised, hidden, or its application is
    /// hidden. A render loop must not acquire an image while this holds.
    pub fn is_suspended(&mut self) -> bool {
        // SAFETY: `self.window` and `self.app` are valid objects owned by the
        // window on the main thread; the selectors take no arguments.
        unsafe {
            objc::send_bool(self.window, self.sels.is_miniaturized)
                || !objc::send_bool(self.window, self.sels.is_visible)
                || objc::send_bool(self.app, self.sels.is_hidden)
        }
    }

    /// Reads the view bounds and window backing scale, repairs the layer's
    /// `frame`, `contentsScale` and `drawableSize`, and returns
    /// `(bounds, sanitised scale, backing pixels, suspended)`.
    fn sync_geometry(&self) -> (CGRect, f64, (u32, u32), bool) {
        // SAFETY: valid view/window/layer objects on the main thread; the
        // getters return CGRect/f64/BOOL and the setters take CGRect/f64/CGSize.
        unsafe {
            let bounds = objc::send_rect(self.view, self.sels.bounds);
            let scale = sanitize_scale(objc::send_f64(self.window, self.sels.backing_scale_factor));
            let pixels = display::backing_pixels((bounds.size.width, bounds.size.height), scale);
            objc::send_void_f64(self.layer, self.sels.set_contents_scale, scale);
            objc::send_void_rect(self.layer, self.sels.set_frame, bounds);
            objc::send_void_size(
                self.layer,
                self.sels.set_drawable_size,
                CGSize {
                    width: f64::from(pixels.0),
                    height: f64::from(pixels.1),
                },
            );
            // The layer is repaired on every query even if a delegate callback
            // was missed; clear the dirty flag for callers that watch it.
            let _ = DIRTY_FLAG.swap(false, Ordering::SeqCst);
            let suspended = objc::send_bool(self.window, self.sels.is_miniaturized)
                || !objc::send_bool(self.window, self.sels.is_visible)
                || objc::send_bool(self.app, self.sels.is_hidden);
            (bounds, scale, pixels, suspended)
        }
    }

    /// The current drawable size in backing pixels, after syncing the layer's
    /// frame, `contentsScale` and `drawableSize` from the view bounds and
    /// window backing scale. Returns `(0, 0)` while minimised/hidden or when
    /// the bounds have zero area.
    pub fn pixel_size(&mut self) -> (u32, u32) {
        let (_, _, pixels, suspended) = self.sync_geometry();
        if suspended {
            (0, 0)
        } else {
            pixels
        }
    }

    /// The logical content size in points.
    pub fn logical_size(&mut self) -> (f64, f64) {
        let (bounds, _, _, _) = self.sync_geometry();
        (bounds.size.width, bounds.size.height)
    }

    /// The window's `backingScaleFactor`, sanitised to a finite value greater
    /// than zero (invalid values become `1.0`).
    pub fn backing_scale(&mut self) -> f64 {
        let (_, scale, _, _) = self.sync_geometry();
        scale
    }

    /// Resizes the content area so the backing drawable becomes approximately
    /// `width_px` x `height_px` pixels, syncs the layer and returns the
    /// resulting pixel size. A zero request is a no-op returning `(0, 0)`.
    pub fn resize_pixels(&mut self, width_px: u32, height_px: u32) -> (u32, u32) {
        if width_px == 0 || height_px == 0 {
            return (0, 0);
        }
        // SAFETY: valid window on the main thread; backingScaleFactor returns
        // CGFloat and setContentSize: takes NSSize (CGSize) in points.
        let scale =
            unsafe { sanitize_scale(objc::send_f64(self.window, self.sels.backing_scale_factor)) };
        let points = display::points_for_pixels((width_px, height_px), scale);
        // SAFETY: `self.window` is a valid NSWindow and `set_content_size` was
        // validated; it takes NSSize by value.
        unsafe {
            objc::send_void_size(
                self.window,
                self.sels.set_content_size,
                CGSize {
                    width: points.0,
                    height: points.1,
                },
            );
        }
        self.pixel_size()
    }

    /// Drains queued `NSEvent`s without blocking (`nextEventMatchingMask:` with
    /// `NSEventMaskAny`, `[NSDate distantPast]` and `dequeue:YES`), dispatches
    /// each through `[NSApp sendEvent:]`, and returns `false` once quit was
    /// requested (ESC, Cmd+Q, the close button or a terminate request).
    pub fn pump_events(&mut self) -> bool {
        if QUIT_FLAG.load(Ordering::SeqCst) {
            return false;
        }
        let _pool = objc::AutoreleasePool::new();
        // SAFETY: main-thread window; `date_class`/`event_class` are valid
        // classes, selectors were validated, and each event is dispatched to
        // the app before being read again.
        unsafe {
            let date = objc::send_id(self.date_class, self.sels.distant_past);
            let mode = objc::default_run_loop_mode();
            loop {
                let event = objc::send_id_next_event(
                    self.event_class,
                    self.sels.next_event_matching,
                    NSEVENT_MASK_ANY,
                    date,
                    mode,
                    true,
                );
                if event.is_null() {
                    break;
                }
                let event_type = objc::send_u64(event, self.sels.event_type);
                if event_type == NS_EVENT_TYPE_KEY_DOWN {
                    let key = objc::send_u16(event, self.sels.key_code);
                    if key == KEY_CODE_ESCAPE {
                        QUIT_FLAG.store(true, Ordering::SeqCst);
                    } else if key == KEY_CODE_Q {
                        // Without a menu bar Cmd+Q does not reach
                        // `terminate:`; treating the key equivalent as quit
                        // keeps the same clean frame-boundary exit path.
                        let flags = objc::send_u64(event, self.sels.modifier_flags);
                        if flags & NS_EVENT_MODIFIER_FLAG_COMMAND != 0 {
                            QUIT_FLAG.store(true, Ordering::SeqCst);
                        }
                    }
                }
                objc::send_void_ptr(self.app, self.sels.send_event, event);
            }
        }
        !QUIT_FLAG.load(Ordering::SeqCst)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        let _pool = objc::AutoreleasePool::new();
        // SAFETY: main-thread-only `Window`; each non-null field is an owned
        // reference we release exactly once after clearing both delegates
        // (RFC 0022 section 5.5). Null fields occur when setup failed partway.
        unsafe {
            if !self.window.is_null() {
                objc::send_void_ptr(self.window, self.sels.set_delegate, ptr::null_mut());
            }
            if !self.app.is_null() {
                objc::send_void_ptr(self.app, self.sels.set_delegate, ptr::null_mut());
            }
            if !self.window.is_null() {
                objc::send_void_ptr(self.window, self.sels.order_out, ptr::null_mut());
                objc::send_void(self.window, self.sels.close);
                objc::send_void_ptr(self.window, self.sels.set_content_view, ptr::null_mut());
            }
            let layer = objc::take(&mut self.layer);
            objc::release(layer, &self.sels);
            let view = objc::take(&mut self.view);
            objc::release(view, &self.sels);
            let window = objc::take(&mut self.window);
            objc::release(window, &self.sels);
            let window_delegate = objc::take(&mut self.window_delegate);
            objc::release(window_delegate, &self.sels);
            let app_delegate = objc::take(&mut self.app_delegate);
            objc::release(app_delegate, &self.sels);
            let title = objc::take(&mut self.title);
            objc::release(title, &self.sels);
        }
        ACTIVE.store(false, Ordering::SeqCst);
    }
}
