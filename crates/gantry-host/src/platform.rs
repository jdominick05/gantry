//! Platform-isolated Vulkan loader discovery and instance setup.
//!
//! On Windows and Linux `ash::Entry::load()` uses the platform's loader name
//! (`vulkan-1.dll`, `libvulkan.so.1`) and its normal loader search path. On
//! macOS a Vulkan loader usually lives in the Vulkan SDK or a Homebrew prefix
//! that dyld does not search by default, so after the standard load fails the
//! macOS path tries documented fallback locations with
//! [`ash::Entry::load_from`]. No other platform changes behaviour.
//!
//! Portability enumeration is an instance-level switch: when the loader
//! offers `VK_KHR_portability_enumeration`, the host enables it and sets
//! `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`. Loaders without it
//! keep their previous instance flags and extension list.

use anyhow::Result;
use ash::{vk, Entry};
use std::ffi::CStr;
use std::path::{Path, PathBuf};

/// The instance extension a portability driver requires to be enumerated.
const PORTABILITY_ENUMERATION_EXTENSION: &str = "VK_KHR_portability_enumeration";

/// Load the Vulkan loader entry points for this platform.
///
/// Windows and Linux call [`ash::Entry::load`] exactly as before. macOS first
/// calls it too, then falls back to the macOS candidate path list
/// (`macos_loader_candidate_paths` on macOS).
pub fn load_entry() -> Result<Entry> {
    #[cfg(target_os = "macos")]
    {
        load_entry_macos()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(unsafe { Entry::load()? })
    }
}

/// What the loader reports about `VK_KHR_portability_enumeration`.
///
/// `extension` is true only when the loader listed the extension; the
/// extension name and the create-info flag follow it, so a loader without it
/// sees the exact create info this crate built before portability support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PortabilityEnumeration {
    /// `VK_KHR_portability_enumeration` is in the loader's instance extensions.
    pub extension: bool,
}

impl PortabilityEnumeration {
    /// Decide from a loader's reported instance extension names.
    ///
    /// Pure so the gating rule is unit-testable without a loader.
    pub fn from_extension_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        Self {
            extension: names
                .into_iter()
                .any(|name| name == PORTABILITY_ENUMERATION_EXTENSION),
        }
    }

    /// The extension to enable, when the loader offers it.
    pub fn extension_name(self) -> Option<&'static CStr> {
        self.extension
            .then_some(vk::KHR_PORTABILITY_ENUMERATION_NAME)
    }

    /// `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` when enabled,
    /// otherwise no flags.
    pub fn flags(self) -> vk::InstanceCreateFlags {
        if self.extension {
            vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
        } else {
            vk::InstanceCreateFlags::empty()
        }
    }
}

/// Ask the loader whether it offers `VK_KHR_portability_enumeration`.
///
/// A failed query is treated as "not offered" so older loaders keep their
/// previous behaviour. The extension is instance-level and can be queried
/// before any instance exists.
pub fn portability_enumeration(entry: &Entry) -> PortabilityEnumeration {
    let Ok(properties) = (unsafe { entry.enumerate_instance_extension_properties(None) }) else {
        return PortabilityEnumeration::default();
    };
    PortabilityEnumeration::from_extension_names(properties.iter().filter_map(|property| {
        unsafe { CStr::from_ptr(property.extension_name.as_ptr()) }
            .to_str()
            .ok()
    }))
}

/// Create a headless instance with no layers or validation, enabling
/// portability enumeration when the loader offers it.
///
/// `probe` uses this. `Context` adds layers, debug-utils and surface
/// extensions through the same [`portability_enumeration`] decision.
pub fn create_instance(
    entry: &Entry,
    application_name: &CStr,
    api_version: u32,
) -> Result<ash::Instance> {
    let application_info = vk::ApplicationInfo::default()
        .application_name(application_name)
        .api_version(api_version);
    let portability = portability_enumeration(entry);
    let extensions: Vec<*const std::ffi::c_char> = portability
        .extension_name()
        .map(|name| vec![name.as_ptr()])
        .unwrap_or_default();
    let info = vk::InstanceCreateInfo::default()
        .flags(portability.flags())
        .application_info(&application_info)
        .enabled_extension_names(&extensions);
    Ok(unsafe { entry.create_instance(&info, None)? })
}

/// Build the ordered candidate list: `$VULKAN_SDK/lib/libvulkan.dylib`
/// first when the SDK variable is set and non-empty, then the supplied fixed
/// fallback paths, with empty entries and duplicates removed.
///
/// Pure and platform-neutral so ordering is unit-tested without touching the
/// filesystem or encoding a machine-specific path in a test.
pub fn loader_candidates(env_sdk: Option<&Path>, fallbacks: &[PathBuf]) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let mut push_unique = |path: PathBuf| {
        if !path.as_os_str().is_empty() && !candidates.contains(&path) {
            candidates.push(path);
        }
    };
    if let Some(sdk) = env_sdk.filter(|path| !path.as_os_str().is_empty()) {
        push_unique(sdk.join("lib").join("libvulkan.dylib"));
    }
    for fallback in fallbacks {
        push_unique(fallback.clone());
    }
    candidates
}

/// Fixed macOS loader locations, in search order after the standard
/// `ash::Entry::load()` attempt and the Vulkan SDK's own loader.
#[cfg(target_os = "macos")]
const MACOS_LOADER_FALLBACKS: &[&str] = &[
    "/opt/homebrew/lib/libvulkan.dylib",
    "/usr/local/lib/libvulkan.dylib",
    "/opt/homebrew/opt/vulkan-loader/lib/libvulkan.dylib",
    "/usr/local/opt/vulkan-loader/lib/libvulkan.dylib",
];

/// Homebrew Cellar roots searched for a keg-only `vulkan-loader` install.
#[cfg(target_os = "macos")]
const MACOS_LOADER_CELLARS: &[&str] = &[
    "/opt/homebrew/Cellar/vulkan-loader",
    "/usr/local/Cellar/vulkan-loader",
];

/// Order versioned Cellar directories newest-first (numeric version
/// components descending), with descending path order as a stable tie-break.
/// Pure so the ordering is unit-tested without a filesystem; the newest
/// installed loader is tried first.
pub fn order_cellar_versions_newest_first(versions: &mut [PathBuf]) {
    fn version_key(path: &Path) -> Vec<u64> {
        path.file_name()
            .and_then(|name| name.to_str())
            .map(|name| {
                name.split(|ch: char| !ch.is_ascii_digit())
                    .filter(|part| !part.is_empty())
                    .filter_map(|part| part.parse::<u64>().ok())
                    .collect()
            })
            .unwrap_or_default()
    }
    versions.sort_by(|a, b| {
        let (key_a, key_b) = (version_key(a), version_key(b));
        key_b.cmp(&key_a).then_with(|| b.cmp(a))
    });
}

/// The macOS candidate paths: `$VULKAN_SDK/lib` first, then Homebrew and
/// system prefixes, then any versioned Homebrew Cellar installs, newest first.
#[cfg(target_os = "macos")]
fn macos_loader_candidate_paths() -> Vec<PathBuf> {
    let fallbacks: Vec<PathBuf> = MACOS_LOADER_FALLBACKS
        .iter()
        .map(|path| PathBuf::from(*path))
        .collect();
    let env_sdk = std::env::var_os("VULKAN_SDK").map(PathBuf::from);
    let mut candidates = loader_candidates(env_sdk.as_deref(), &fallbacks);
    let mut cellar_paths = Vec::new();
    for cellar in MACOS_LOADER_CELLARS {
        let Ok(entries) = std::fs::read_dir(*cellar) else {
            continue;
        };
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_dir())
            .collect();
        order_cellar_versions_newest_first(&mut versions);
        for version in versions {
            cellar_paths.push(version.join("lib").join("libvulkan.dylib"));
        }
    }
    for path in loader_candidates(None, &cellar_paths) {
        if !candidates.contains(&path) {
            candidates.push(path);
        }
    }
    candidates
}

#[cfg(target_os = "macos")]
fn load_entry_macos() -> Result<Entry> {
    let standard_error = match unsafe { Entry::load() } {
        Ok(entry) => return Ok(entry),
        Err(error) => error,
    };
    let mut failures = vec![format!("standard libvulkan.dylib: {standard_error}")];
    let candidates = macos_loader_candidate_paths();
    if candidates.is_empty() {
        return Err(anyhow::anyhow!(
            "no Vulkan loader found on macOS: standard load failed ({standard_error}) and no fallback paths were available"
        ));
    }
    for path in &candidates {
        match unsafe { Entry::load_from(path) } {
            Ok(entry) => return Ok(entry),
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }
    Err(anyhow::anyhow!(
        "no Vulkan loader found on macOS; tried standard libvulkan.dylib and {} candidate path(s): {}",
        candidates.len(),
        failures.join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portability_enumeration_is_enabled_only_when_the_loader_offers_it() {
        let offered = PortabilityEnumeration::from_extension_names([
            "VK_KHR_surface",
            "VK_KHR_portability_enumeration",
            "VK_EXT_debug_utils",
        ]);
        assert!(offered.extension);
        assert_eq!(
            offered.extension_name(),
            Some(vk::KHR_PORTABILITY_ENUMERATION_NAME)
        );
        assert_eq!(
            offered.flags(),
            vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
        );

        for names in [
            &[][..],
            &["VK_KHR_surface", "VK_KHR_get_physical_device_properties2"][..],
        ] {
            let absent = PortabilityEnumeration::from_extension_names(names.iter().copied());
            assert!(!absent.extension);
            assert_eq!(absent.extension_name(), None);
            assert!(absent.flags().is_empty());
        }
    }

    #[test]
    fn loader_candidates_prefer_the_sdk_then_keep_fallback_order_and_deduplicate() {
        let sdk = Path::new("sdk/root");
        let fallbacks = vec![
            PathBuf::from("prefix/first/libvulkan.dylib"),
            PathBuf::from("prefix/first/libvulkan.dylib"),
            PathBuf::from("prefix/second/libvulkan.dylib"),
        ];
        assert_eq!(
            loader_candidates(Some(sdk), &fallbacks),
            vec![
                PathBuf::from("sdk/root/lib/libvulkan.dylib"),
                PathBuf::from("prefix/first/libvulkan.dylib"),
                PathBuf::from("prefix/second/libvulkan.dylib"),
            ]
        );

        // An unset or empty SDK variable contributes no candidate; a fallback
        // that repeats the SDK path is kept only once, at its first position.
        assert_eq!(
            loader_candidates(None, &fallbacks),
            vec![
                PathBuf::from("prefix/first/libvulkan.dylib"),
                PathBuf::from("prefix/second/libvulkan.dylib"),
            ]
        );
        assert_eq!(
            loader_candidates(Some(Path::new("")), &fallbacks),
            vec![
                PathBuf::from("prefix/first/libvulkan.dylib"),
                PathBuf::from("prefix/second/libvulkan.dylib"),
            ]
        );
        let duplicate_sdk = vec![PathBuf::from("sdk/root/lib/libvulkan.dylib")];
        assert_eq!(
            loader_candidates(Some(sdk), &duplicate_sdk),
            vec![PathBuf::from("sdk/root/lib/libvulkan.dylib")]
        );
    }

    #[test]
    fn cellar_versions_are_ordered_newest_first() {
        let mut versions = vec![
            PathBuf::from("cellar/vulkan-loader/1.4.2"),
            PathBuf::from("cellar/vulkan-loader/1.10.0"),
            PathBuf::from("cellar/vulkan-loader/1.4.0"),
        ];
        order_cellar_versions_newest_first(&mut versions);
        assert_eq!(
            versions,
            vec![
                PathBuf::from("cellar/vulkan-loader/1.10.0"),
                PathBuf::from("cellar/vulkan-loader/1.4.2"),
                PathBuf::from("cellar/vulkan-loader/1.4.0"),
            ]
        );
        // The ordered Cellar paths are appended after the fixed fallbacks and
        // keep the newest-first order through the candidate builder.
        let fallbacks = vec![PathBuf::from("prefix/lib/libvulkan.dylib")];
        let cellar = vec![
            versions[0].join("lib/libvulkan.dylib"),
            versions[1].join("lib/libvulkan.dylib"),
        ];
        let mut combined = loader_candidates(Some(Path::new("sdk")), &fallbacks);
        combined.extend(loader_candidates(None, &cellar));
        assert_eq!(
            combined,
            vec![
                PathBuf::from("sdk/lib/libvulkan.dylib"),
                PathBuf::from("prefix/lib/libvulkan.dylib"),
                PathBuf::from("cellar/vulkan-loader/1.10.0/lib/libvulkan.dylib"),
                PathBuf::from("cellar/vulkan-loader/1.4.2/lib/libvulkan.dylib"),
            ]
        );
    }
}
