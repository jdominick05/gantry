//! Raw Objective-C runtime and framework FFI for [`super::Window`] (RFC 0022
//! sections 3.2 and 3.3). Compiled only on macOS.
//!
//! - Every framework link attribute in the crate lives in this module:
//!   `objc`, AppKit, Metal, QuartzCore, Foundation and CoreGraphics. There is
//!   no `build.rs` and no `objc2` dependency.
//! - No raw `objc_msgSend` call exists outside the typed `send_*` helpers
//!   below. Each helper transmutes the runtime entry point to the exact C
//!   signature of the selectors that use it.
//! - `CGRect` returns (32 bytes) go through `objc_msgSend_stret` on x86_64;
//!   on arm64 Apple's ABI returns them directly through `objc_msgSend`.
//! - The two delegate classes are built at run time with
//!   `objc_allocateClassPair`/`class_addMethod`/`objc_registerClassPair`; their
//!   IMPs only store into the atomics in the parent module and never touch
//!   Vulkan or AppKit state.
//! - Memory is managed manually: owned references come from `alloc`/`init`
//!   (or `alloc` + a class factory that we retain), and `Window::drop` releases
//!   every object once after clearing delegates. Every setup and event pump is
//!   wrapped in an `NSAutoreleasePool` push/pop.

use std::ffi::{c_char, c_void, CStr};
use std::mem;
use std::ptr;
use std::sync::atomic::Ordering;

/// An Objective-C object pointer (`id`).
pub(crate) type Object = *mut c_void;
/// An Objective-C selector (`SEL`).
pub(crate) type Sel = *mut c_void;

/// `CGPoint` / `NSPoint`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CGPoint {
    pub x: f64,
    pub y: f64,
}

/// `CGSize` / `NSSize`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CGSize {
    pub width: f64,
    pub height: f64,
}

/// `CGRect` / `NSRect`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CGRect {
    pub origin: CGPoint,
    pub size: CGSize,
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Object;
    fn objc_allocateClassPair(
        superclass: Object,
        name: *const c_char,
        extra_bytes: usize,
    ) -> Object;
    fn objc_disposeClassPair(cls: Object);
    fn objc_registerClassPair(cls: Object);
    fn class_addMethod(cls: Object, name: Sel, imp: *const c_void, types: *const c_char) -> i8;
    fn class_getInstanceMethod(cls: Object, name: Sel) -> *const c_void;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

// The system frameworks are linked only from this macOS module (RFC 0022 D1).
// Their classes are reached by name through the Objective-C runtime; the only
// direct symbols are Foundation's run-loop mode constant and `CFRelease` (which
// Foundation re-exports), and CoreGraphics' session query.
#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}
#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {}
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGSessionCopyCurrentDictionary() -> *const c_void;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {
    #[allow(non_upper_case_globals)]
    static NSDefaultRunLoopMode: Object;
    fn CFRelease(cf: *const c_void);
}

unsafe extern "C" {
    /// Non-zero on the process's main thread (`libSystem`, linked by `std`).
    pub(crate) fn pthread_main_np() -> i32;
}

/// `NSAutoreleasePool` push/pop guard. `Drop` balances the push even on an
/// early error return.
pub(crate) struct AutoreleasePool {
    token: *mut c_void,
}

impl AutoreleasePool {
    pub(crate) fn new() -> Self {
        // SAFETY: pushes a pool onto the calling thread's autorelease stack;
        // `Drop` pops the matching token on the same thread.
        let token = unsafe { objc_autoreleasePoolPush() };
        Self { token }
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        // SAFETY: `self.token` is the token from the matching push above, and
        // `Window` is main-thread only, so the pop happens on the same thread.
        unsafe { objc_autoreleasePoolPop(self.token) };
    }
}

/// Whether the process runs inside a Quartz GUI session with a WindowServer
/// connection. A plain SSH daemon context returns `false`, so window setup can
/// fail with a clear message before touching AppKit.
pub(crate) fn has_window_server_session() -> bool {
    // SAFETY: `CGSessionCopyCurrentDictionary` returns a +1 CFDictionary or
    // null; the dictionary is released immediately and never inspected.
    let dictionary = unsafe { CGSessionCopyCurrentDictionary() };
    if dictionary.is_null() {
        return false;
    }
    // SAFETY: `dictionary` is a non-null +1 CFType from CoreGraphics and
    // `CFRelease` consumes that reference. Foundation re-exports CoreFoundation.
    unsafe { CFRelease(dictionary) };
    true
}

/// The `NSDefaultRunLoopMode` constant (`NSString *`), valid for the process
/// lifetime.
pub(crate) fn default_run_loop_mode() -> Object {
    // SAFETY: `NSDefaultRunLoopMode` is an immutable Foundation constant.
    unsafe { NSDefaultRunLoopMode }
}

/// Resolves an Objective-C class by name; `None` if it is not loaded.
pub(crate) fn class(name: &CStr) -> Option<Object> {
    // SAFETY: `objc_getClass` accepts any NUL-terminated string and returns
    // nil when no class has that name.
    let cls = unsafe { objc_getClass(name.as_ptr()) };
    (!cls.is_null()).then_some(cls)
}

/// Registers (or looks up) a selector by name.
pub(crate) fn selector(name: &CStr) -> Sel {
    // SAFETY: `sel_registerName` accepts any NUL-terminated string and returns
    // the unique selector for that name (never null).
    unsafe { sel_registerName(name.as_ptr()) }
}

/// Whether `cls` (or a superclass) implements the instance method `sel`.
pub(crate) fn has_instance_method(cls: Object, sel: Sel) -> bool {
    // SAFETY: `cls` is a valid class object and `sel` a registered selector;
    // `class_getInstanceMethod` only inspects the class's method tables.
    !unsafe { class_getInstanceMethod(cls, sel) }.is_null()
}

/// Every selector the window module sends, resolved once into a table.
#[derive(Clone, Copy)]
pub(crate) struct Selectors {
    pub(crate) alloc: Sel,
    pub(crate) init: Sel,
    pub(crate) release: Sel,
    pub(crate) responds_to_selector: Sel,
    pub(crate) is_kind_of_class: Sel,
    pub(crate) init_with_utf8_string: Sel,
    pub(crate) shared_application: Sel,
    pub(crate) set_activation_policy: Sel,
    pub(crate) set_delegate: Sel,
    pub(crate) finish_launching: Sel,
    pub(crate) activate_ignoring_other_apps: Sel,
    pub(crate) is_hidden: Sel,
    pub(crate) send_event: Sel,
    pub(crate) init_with_content_rect_style_mask_backing_defer: Sel,
    pub(crate) set_released_when_closed: Sel,
    pub(crate) set_title: Sel,
    pub(crate) center: Sel,
    pub(crate) set_content_view: Sel,
    pub(crate) make_key_and_order_front: Sel,
    pub(crate) order_out: Sel,
    pub(crate) close: Sel,
    pub(crate) is_miniaturized: Sel,
    pub(crate) is_visible: Sel,
    pub(crate) backing_scale_factor: Sel,
    pub(crate) set_content_size: Sel,
    pub(crate) init_with_frame: Sel,
    pub(crate) set_wants_layer: Sel,
    pub(crate) set_layer: Sel,
    pub(crate) layer: Sel,
    pub(crate) bounds: Sel,
    pub(crate) set_contents_scale: Sel,
    pub(crate) set_frame: Sel,
    pub(crate) set_drawable_size: Sel,
    pub(crate) set_pixel_format: Sel,
    pub(crate) set_framebuffer_only: Sel,
    pub(crate) set_maximum_drawable_count: Sel,
    pub(crate) set_display_sync_enabled: Sel,
    pub(crate) set_allows_next_drawable_timeout: Sel,
    pub(crate) set_opaque: Sel,
    pub(crate) next_event_matching: Sel,
    pub(crate) event_type: Sel,
    pub(crate) key_code: Sel,
    pub(crate) modifier_flags: Sel,
    pub(crate) distant_past: Sel,
    pub(crate) main_screen: Sel,
}

impl Selectors {
    pub(crate) fn new() -> Self {
        Self {
            alloc: selector(c"alloc"),
            init: selector(c"init"),
            release: selector(c"release"),
            responds_to_selector: selector(c"respondsToSelector:"),
            is_kind_of_class: selector(c"isKindOfClass:"),
            init_with_utf8_string: selector(c"initWithUTF8String:"),
            shared_application: selector(c"sharedApplication"),
            set_activation_policy: selector(c"setActivationPolicy:"),
            set_delegate: selector(c"setDelegate:"),
            finish_launching: selector(c"finishLaunching"),
            activate_ignoring_other_apps: selector(c"activateIgnoringOtherApps:"),
            is_hidden: selector(c"isHidden"),
            send_event: selector(c"sendEvent:"),
            init_with_content_rect_style_mask_backing_defer: {
                selector(c"initWithContentRect:styleMask:backing:defer:")
            },
            set_released_when_closed: selector(c"setReleasedWhenClosed:"),
            set_title: selector(c"setTitle:"),
            center: selector(c"center"),
            set_content_view: selector(c"setContentView:"),
            make_key_and_order_front: selector(c"makeKeyAndOrderFront:"),
            order_out: selector(c"orderOut:"),
            close: selector(c"close"),
            is_miniaturized: selector(c"isMiniaturized"),
            is_visible: selector(c"isVisible"),
            backing_scale_factor: selector(c"backingScaleFactor"),
            set_content_size: selector(c"setContentSize:"),
            init_with_frame: selector(c"initWithFrame:"),
            set_wants_layer: selector(c"setWantsLayer:"),
            set_layer: selector(c"setLayer:"),
            layer: selector(c"layer"),
            bounds: selector(c"bounds"),
            set_contents_scale: selector(c"setContentsScale:"),
            set_frame: selector(c"setFrame:"),
            set_drawable_size: selector(c"setDrawableSize:"),
            set_pixel_format: selector(c"setPixelFormat:"),
            set_framebuffer_only: selector(c"setFramebufferOnly:"),
            set_maximum_drawable_count: selector(c"setMaximumDrawableCount:"),
            set_display_sync_enabled: selector(c"setDisplaySyncEnabled:"),
            set_allows_next_drawable_timeout: selector(c"setAllowsNextDrawableTimeout:"),
            set_opaque: selector(c"setOpaque:"),
            next_event_matching: selector(c"nextEventMatchingMask:untilDate:inMode:dequeue:"),
            event_type: selector(c"type"),
            key_code: selector(c"keyCode"),
            modifier_flags: selector(c"modifierFlags"),
            distant_past: selector(c"distantPast"),
            main_screen: selector(c"mainScreen"),
        }
    }
}

fn msg_send_address() -> *const c_void {
    let function: unsafe extern "C" fn() = objc_msgSend;
    function as *const () as *const c_void
}

#[cfg(target_arch = "x86_64")]
fn msg_send_stret_address() -> *const c_void {
    let function: unsafe extern "C" fn() = objc_msgSend_stret;
    function as *const () as *const c_void
}

// --- Typed msg_send helpers ------------------------------------------------
//
// Every helper is `unsafe`: the caller must pass a live receiver, a selector
// whose exact signature matches the function-pointer type below, and valid
// arguments. `Window` keeps the receivers alive for its whole lifetime and
// validates the classes/selectors at setup.

pub(crate) unsafe fn send_id(obj: Object, sel: Sel) -> Object {
    // SAFETY: selector takes no arguments and returns an object pointer.
    let function: unsafe extern "C" fn(Object, Sel) -> Object =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

pub(crate) unsafe fn send_void(obj: Object, sel: Sel) {
    // SAFETY: selector takes no arguments and returns void.
    let function: unsafe extern "C" fn(Object, Sel) = unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

pub(crate) unsafe fn send_bool(obj: Object, sel: Sel) -> bool {
    // SAFETY: selector takes no arguments and returns a C `BOOL` in the low
    // byte of the return register (`bool` reads that byte as 0/1).
    let function: unsafe extern "C" fn(Object, Sel) -> bool =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

pub(crate) unsafe fn send_f64(obj: Object, sel: Sel) -> f64 {
    // SAFETY: selector takes no arguments and returns a `CGFloat` (`double`).
    let function: unsafe extern "C" fn(Object, Sel) -> f64 =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

pub(crate) unsafe fn send_u64(obj: Object, sel: Sel) -> u64 {
    // SAFETY: selector takes no arguments and returns an `NSUInteger`/64-bit
    // integer (`NSEventType`, `NSEventModifierFlags`).
    let function: unsafe extern "C" fn(Object, Sel) -> u64 =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

pub(crate) unsafe fn send_u16(obj: Object, sel: Sel) -> u16 {
    // SAFETY: selector takes no arguments and returns `unsigned short`
    // (`NSEvent.keyCode`).
    let function: unsafe extern "C" fn(Object, Sel) -> u16 =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

pub(crate) unsafe fn send_bool_sel(obj: Object, sel: Sel, arg: Sel) -> bool {
    // SAFETY: `respondsToSelector:` takes one `SEL` and returns `BOOL`.
    let function: unsafe extern "C" fn(Object, Sel, Sel) -> bool =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_bool_ptr(obj: Object, sel: Sel, arg: Object) -> bool {
    // SAFETY: `isKindOfClass:` takes a `Class` pointer and returns `BOOL`.
    let function: unsafe extern "C" fn(Object, Sel, Object) -> bool =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_bool_i64(obj: Object, sel: Sel, arg: i64) -> bool {
    // SAFETY: `setActivationPolicy:` takes `NSApplicationActivationPolicy`
    // (`NSInteger`) and returns `BOOL`.
    let function: unsafe extern "C" fn(Object, Sel, i64) -> bool =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_void_ptr(obj: Object, sel: Sel, arg: Object) {
    // SAFETY: selector takes one object pointer and returns void.
    let function: unsafe extern "C" fn(Object, Sel, Object) =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_void_bool(obj: Object, sel: Sel, arg: bool) {
    // SAFETY: selector takes one C `BOOL` (one byte, 0/1) and returns void.
    let function: unsafe extern "C" fn(Object, Sel, bool) =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_void_u64(obj: Object, sel: Sel, arg: u64) {
    // SAFETY: selector takes one 64-bit integer (`NSUInteger`/`MTLPixelFormat`)
    // and returns void.
    let function: unsafe extern "C" fn(Object, Sel, u64) =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_void_f64(obj: Object, sel: Sel, arg: f64) {
    // SAFETY: selector takes one `CGFloat` (`double`) and returns void.
    let function: unsafe extern "C" fn(Object, Sel, f64) =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_void_size(obj: Object, sel: Sel, arg: CGSize) {
    // SAFETY: selector takes `CGSize` by value and returns void.
    let function: unsafe extern "C" fn(Object, Sel, CGSize) =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_void_rect(obj: Object, sel: Sel, arg: CGRect) {
    // SAFETY: selector takes `CGRect` by value and returns void.
    let function: unsafe extern "C" fn(Object, Sel, CGRect) =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_id_cstr(obj: Object, sel: Sel, arg: *const c_char) -> Object {
    // SAFETY: `initWithUTF8String:` takes one C string and returns `instancetype`.
    let function: unsafe extern "C" fn(Object, Sel, *const c_char) -> Object =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_id_rect(obj: Object, sel: Sel, arg: CGRect) -> Object {
    // SAFETY: `initWithFrame:` takes `CGRect` by value and returns `instancetype`.
    let function: unsafe extern "C" fn(Object, Sel, CGRect) -> Object =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, arg) }
}

pub(crate) unsafe fn send_id_rect_style(
    obj: Object,
    sel: Sel,
    rect: CGRect,
    style_mask: u64,
    backing: u64,
    defer: bool,
) -> Object {
    // SAFETY:
    // `-[NSWindow initWithContentRect:styleMask:backing:defer:]` takes a
    // `CGRect`, two `NSUInteger`s and a `BOOL`, and returns `instancetype`.
    let function: unsafe extern "C" fn(Object, Sel, CGRect, u64, u64, bool) -> Object =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, rect, style_mask, backing, defer) }
}

pub(crate) unsafe fn send_id_next_event(
    obj: Object,
    sel: Sel,
    mask: u64,
    until: Object,
    mode: Object,
    dequeue: bool,
) -> Object {
    // SAFETY: `-[NSApplication nextEventMatchingMask:untilDate:inMode:dequeue:]`
    // is an instance method of `NSApplication` (the receiver is the shared
    // application object, not an `NSEvent` class). It takes `NSEventMask`
    // (`NSUInteger`), `NSDate *`, `NSRunLoopMode` (`NSString *`) and `BOOL`,
    // and returns `NSEvent *`.
    let function: unsafe extern "C" fn(Object, Sel, u64, Object, Object, bool) -> Object =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel, mask, until, mode, dequeue) }
}

/// Sends a no-argument selector returning a `CGRect` (`bounds`, `frame`).
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn send_rect(obj: Object, sel: Sel) -> CGRect {
    // SAFETY: on x86_64 a 32-byte struct return goes through the stret entry
    // point, whose first argument is the hidden return buffer pointer.
    let function: unsafe extern "C" fn(*mut CGRect, Object, Sel) =
        unsafe { mem::transmute(msg_send_stret_address()) };
    let mut rect = CGRect::default();
    unsafe { function(&mut rect, obj, sel) };
    rect
}

/// Sends a no-argument selector returning a `CGRect` (`bounds`, `frame`).
#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn send_rect(obj: Object, sel: Sel) -> CGRect {
    // SAFETY: on arm64 Apple's ABI returns the 32-byte `CGRect` directly
    // through `objc_msgSend`.
    let function: unsafe extern "C" fn(Object, Sel) -> CGRect =
        unsafe { mem::transmute(msg_send_address()) };
    unsafe { function(obj, sel) }
}

// --- Runtime-created delegate classes --------------------------------------

// Type encodings: `c@:@` is `BOOL (id, SEL, id)` (captured `@`), `v@:@` is
// `void (id, SEL, id)` and `Q@:@` is `NSUInteger (id, SEL, id)` for
// `NSApplicationTerminateReply` (0 = `NSTerminateCancel`).

unsafe extern "C" fn window_should_close(_this: Object, _cmd: Sel, _sender: Object) -> bool {
    super::QUIT_FLAG.store(true, Ordering::SeqCst);
    false
}

unsafe extern "C" fn window_did_change(_this: Object, _cmd: Sel, _sender: Object) {
    super::DIRTY_FLAG.store(true, Ordering::SeqCst);
}

unsafe extern "C" fn application_should_terminate(
    _this: Object,
    _cmd: Sel,
    _sender: Object,
) -> usize {
    super::QUIT_FLAG.store(true, Ordering::SeqCst);
    0
}

unsafe extern "C" fn application_should_terminate_after_last_window_closed(
    _this: Object,
    _cmd: Sel,
    _sender: Object,
) -> bool {
    false
}

fn add_method(cls: Object, name: &CStr, imp: *const c_void, types: &CStr) -> Result<(), String> {
    // SAFETY: `cls` is a newly allocated class pair, `name` is a valid C
    // string selector, `imp` is a function pointer with the exact C ABI, and
    // `types` is a static NUL-terminated type encoding.
    let added = unsafe { class_addMethod(cls, selector(name), imp, types.as_ptr()) };
    if added != 0 {
        Ok(())
    } else {
        Err(format!(
            "Objective-C runtime refused method {} on a delegate class",
            name.to_string_lossy()
        ))
    }
}

fn ensure_delegate_class(
    name: &CStr,
    methods: &[(&CStr, *const c_void, &CStr)],
) -> Result<Object, String> {
    if let Some(cls) = class(name) {
        return Ok(cls);
    }
    let Some(base) = class(c"NSObject") else {
        return Err("Objective-C class NSObject is not available".to_string());
    };
    // SAFETY: `base` is NSObject; a fresh class pair is allocated, populated
    // with valid IMPs and encodings and registered once.
    let cls = unsafe { objc_allocateClassPair(base, name.as_ptr(), 0) };
    if cls.is_null() {
        return Err(format!(
            "could not allocate Objective-C class {}",
            name.to_string_lossy()
        ));
    }
    for &(method, imp, types) in methods {
        if let Err(error) = add_method(cls, method, imp, types) {
            // SAFETY: `cls` was allocated above and has not been registered.
            unsafe { objc_disposeClassPair(cls) };
            return Err(error);
        }
    }
    // SAFETY: `cls` is the allocated pair populated above; registering makes
    // it visible to the runtime for the process lifetime.
    unsafe { objc_registerClassPair(cls) };
    Ok(cls)
}

fn instance_of(cls: Object, sels: &Selectors, what: &str) -> Result<Object, String> {
    // SAFETY: `cls` is a registered NSObject subclass; `alloc`/`init` are
    // inherited NSObject methods.
    let allocated = unsafe { send_id(cls, sels.alloc) };
    if allocated.is_null() {
        return Err(format!("alloc returned nil for {what}"));
    }
    // SAFETY: `allocated` is an uninitialized instance of `cls`; `init`
    // returns the initialized object (or nil).
    let instance = unsafe { send_id(allocated, sels.init) };
    if instance.is_null() {
        // SAFETY: `allocated` was owned and never initialized; release it.
        unsafe { send_void(allocated, sels.release) };
        return Err(format!("init returned nil for {what}"));
    }
    Ok(instance)
}

/// Creates and registers (once per process) `GantryWindowDelegate` and
/// `GantryAppDelegate`, then returns one owned instance of each. Both objects
/// must be released with `release` after the delegates are cleared.
pub(crate) fn create_delegates(sels: &Selectors) -> Result<(Object, Object), String> {
    let should_close: unsafe extern "C" fn(Object, Sel, Object) -> bool = window_should_close;
    let did_change: unsafe extern "C" fn(Object, Sel, Object) = window_did_change;
    let should_terminate: unsafe extern "C" fn(Object, Sel, Object) -> usize =
        application_should_terminate;
    let after_last: unsafe extern "C" fn(Object, Sel, Object) -> bool =
        application_should_terminate_after_last_window_closed;

    let window_class = ensure_delegate_class(
        c"GantryWindowDelegate",
        &[
            (
                c"windowShouldClose:",
                should_close as *const () as *const c_void,
                c"c@:@",
            ),
            (
                c"windowDidResize:",
                did_change as *const () as *const c_void,
                c"v@:@",
            ),
            (
                c"windowDidChangeBackingProperties:",
                did_change as *const () as *const c_void,
                c"v@:@",
            ),
            (
                c"windowDidMiniaturize:",
                did_change as *const () as *const c_void,
                c"v@:@",
            ),
            (
                c"windowDidDeminiaturize:",
                did_change as *const () as *const c_void,
                c"v@:@",
            ),
        ],
    )?;
    let app_class = ensure_delegate_class(
        c"GantryAppDelegate",
        &[
            (
                c"applicationShouldTerminate:",
                should_terminate as *const () as *const c_void,
                c"Q@:@",
            ),
            (
                c"applicationShouldTerminateAfterLastWindowClosed:",
                after_last as *const () as *const c_void,
                c"c@:@",
            ),
        ],
    )?;
    let window_delegate = instance_of(window_class, sels, "GantryWindowDelegate")?;
    match instance_of(app_class, sels, "GantryAppDelegate") {
        Ok(app_delegate) => Ok((window_delegate, app_delegate)),
        Err(error) => {
            // SAFETY: `window_delegate` is an owned instance and no delegate
            // has been assigned yet.
            unsafe { send_void(window_delegate, sels.release) };
            Err(error)
        }
    }
}

/// Releases an owned object once.
pub(crate) unsafe fn release(obj: Object, sels: &Selectors) {
    if !obj.is_null() {
        // SAFETY: the caller owns exactly one reference to `obj` and does not
        // use it after this call.
        unsafe { send_void(obj, sels.release) };
    }
}

/// Clears a pointer slot after taking its value (for `Drop` idempotence).
pub(crate) fn take(slot: &mut Object) -> Object {
    mem::replace(slot, ptr::null_mut())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn core_classes_and_selectors_resolve_without_creating_a_window() {
        for name in [
            c"NSObject",
            c"NSString",
            c"NSApplication",
            c"NSWindow",
            c"NSView",
            c"CAMetalLayer",
            c"NSEvent",
            c"NSDate",
            c"NSScreen",
        ] {
            assert!(class(name).is_some(), "missing class {name:?}");
        }
        let sels = Selectors::new();
        assert!(!sels.alloc.is_null());
        assert!(!sels.next_event_matching.is_null());
        assert!(!default_run_loop_mode().is_null());
    }
}
