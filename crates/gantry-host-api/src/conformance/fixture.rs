//! V4: the shader and surface fixtures the conformance suite runs with (#143).
//!
//! The suite's pipeline and presentation paths need a shader the host can
//! consume and a surface it can present to. [`Fixtures`] carries both:
//!
//! - a [`ShaderProvider`], asked once per pipeline stage for a module in the
//!   host's native format. Each [`ShaderRequest`] names the stage, the format
//!   and the root signature the pipeline is created with, so a host that
//!   checks a module's root fields against its signature (RFC 0008 section
//!   6.3) can answer with a module built for that signature. A provider that
//!   answers `None` leaves the case's placeholder in place.
//! - an optional caller-provided [`SurfaceTarget`]. With none, the swapchain
//!   case skips presentation by name instead of handing a real host handles
//!   that name no window.
//!
//! [`MinimalSpirv`] is the built-in SPIR-V provider: three hand-encoded,
//! signature-independent modules, one per [`ShaderStage`] the suite uses.
//! There is no built-in DXIL. A DXIL container holds compiled bitcode and a
//! container hash, which cannot be written out by hand here, so a D3D12 host
//! supplies its own modules through a provider.
//!
//! No fixture adds a set/binding ABI (RFC 0004, RFC 0008): the built-in
//! modules declare no descriptor set, binding, push-constant block or
//! interface variable at all.

use crate::pipeline::{RootSignatureDesc, ShaderCode, ShaderFormat, ShaderStage};
use crate::swapchain::SurfaceTarget;

/// The shaders and the surface one conformance run uses.
///
/// [`Fixtures::placeholders`] is what [`conformance`](super::conformance) and
/// the MockHost oracle run with. A real host builds its own with
/// [`Fixtures::new`] and, when it has a window, [`Fixtures::with_surface`],
/// and passes it to [`conformance_with_fixtures`](super::conformance_with_fixtures).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct Fixtures<'a> {
    /// Answers each pipeline stage the portable cases create.
    pub shaders: &'a dyn ShaderProvider,
    /// The surface the swapchain case presents to, or `None` to skip
    /// presentation.
    pub surface: Option<SurfaceTarget>,
}

impl<'a> Fixtures<'a> {
    /// Fixtures with `shaders` and no surface.
    pub fn new(shaders: &'a dyn ShaderProvider) -> Self {
        Self {
            shaders,
            surface: None,
        }
    }

    /// The same fixtures presenting to `surface`.
    pub fn with_surface(mut self, surface: SurfaceTarget) -> Self {
        self.surface = Some(surface);
        self
    }

    /// The placeholders: a provider that answers nothing, so every stage keeps
    /// the case's placeholder bytes, and a Win32 surface whose handles name no
    /// window. The mock accepts both; a real host may refuse them with a named
    /// `Unsupported`.
    pub fn placeholders() -> Fixtures<'static> {
        Fixtures {
            shaders: &Placeholders,
            surface: Some(PLACEHOLDER_SURFACE),
        }
    }
}

/// The Win32 handles the placeholder fixtures present to: integers that name no
/// window.
pub(super) const PLACEHOLDER_SURFACE: SurfaceTarget =
    SurfaceTarget::win32(0x0000_1234, 0x0000_5678);

/// The provider behind [`Fixtures::placeholders`]: it answers nothing.
struct Placeholders;

impl ShaderProvider for Placeholders {
    fn shader(&self, _request: &ShaderRequest<'_>) -> Option<FixtureShader> {
        None
    }
}

/// What the suite asks a [`ShaderProvider`] for: one stage of one pipeline.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ShaderRequest<'a> {
    /// The stage the module implements.
    pub stage: ShaderStage,
    /// The format the host consumes natively (SPIR-V for Vulkan, DXIL for
    /// D3D12). An answer in another format fails the case.
    pub format: ShaderFormat,
    /// The root signature the pipeline is created with. A host whose modules
    /// declare the signature's fields builds the module from it; the suite
    /// never asks for a descriptor set or binding.
    pub root_signature: &'a RootSignatureDesc<'a>,
}

/// One module a provider supplies, with the entry point to call.
///
/// The code is owned, so a provider can build a module per request as well as
/// hand out a constant one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixtureShader {
    code: OwnedCode,
    entry_point: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum OwnedCode {
    Dxil(Vec<u8>),
    Spirv(Vec<u32>),
}

impl FixtureShader {
    /// A SPIR-V module and its entry point.
    pub fn spirv(words: impl Into<Vec<u32>>, entry_point: impl Into<String>) -> Self {
        Self {
            code: OwnedCode::Spirv(words.into()),
            entry_point: entry_point.into(),
        }
    }

    /// A DXIL container and its entry point.
    pub fn dxil(bytes: impl Into<Vec<u8>>, entry_point: impl Into<String>) -> Self {
        Self {
            code: OwnedCode::Dxil(bytes.into()),
            entry_point: entry_point.into(),
        }
    }

    /// The module as the pipeline description takes it.
    pub fn code(&self) -> ShaderCode<'_> {
        match &self.code {
            OwnedCode::Dxil(bytes) => ShaderCode::Dxil(bytes),
            OwnedCode::Spirv(words) => ShaderCode::Spirv(words),
        }
    }

    /// The entry point to call.
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }
}

/// Supplies the modules a conformance run creates pipelines with.
///
/// The suite calls [`shader`](ShaderProvider::shader) once per stage of each
/// pipeline a portable case creates, in the host's native format. `None`
/// keeps the case's placeholder, which a real host may refuse with a named
/// `Unsupported`. Any closure `Fn(&ShaderRequest) -> Option<FixtureShader>` is
/// a provider.
pub trait ShaderProvider {
    /// The module for `request`, or `None` to keep the placeholder.
    fn shader(&self, request: &ShaderRequest<'_>) -> Option<FixtureShader>;
}

impl<F> ShaderProvider for F
where
    F: Fn(&ShaderRequest<'_>) -> Option<FixtureShader>,
{
    fn shader(&self, request: &ShaderRequest<'_>) -> Option<FixtureShader> {
        self(request)
    }
}

/// The built-in SPIR-V provider: [`SPIRV_VERTEX`], [`SPIRV_FRAGMENT`],
/// [`SPIRV_COMPUTE`] and [`SPIRV_MESH`] for those stages, entry point
/// [`SPIRV_ENTRY_POINT`].
///
/// The modules are valid for any root signature a host does not check them
/// against: they declare no interface, no push-constant block and no binding.
/// It answers `None` for DXIL and for the task stage (task shaders are not
/// part of the contract, RFC 0014 section 9).
#[derive(Clone, Copy, Debug, Default)]
pub struct MinimalSpirv;

impl ShaderProvider for MinimalSpirv {
    fn shader(&self, request: &ShaderRequest<'_>) -> Option<FixtureShader> {
        if request.format != ShaderFormat::Spirv {
            return None;
        }
        let words = match request.stage {
            ShaderStage::Vertex => SPIRV_VERTEX,
            ShaderStage::Fragment => SPIRV_FRAGMENT,
            ShaderStage::Compute => SPIRV_COMPUTE,
            ShaderStage::Mesh => SPIRV_MESH,
            _ => return None,
        };
        Some(FixtureShader::spirv(words, SPIRV_ENTRY_POINT))
    }
}

/// The entry point of every built-in SPIR-V module.
pub const SPIRV_ENTRY_POINT: &str = "main";

/// One module that returns at once: the header, `Shader`, `Logical GLSL450`,
/// one entry point `main` of execution model `$model` (the name is two words,
/// `main` and a NUL word), the stage's execution modes and a void function.
macro_rules! minimal_spirv {
    ($model:expr; $($mode:expr),* $(,)?) => {
        &[
            // Header: magic, SPIR-V 1.0, generator 0, id bound 5, schema 0.
            0x0723_0203, 0x0001_0000, 0, 5, 0,
            // OpCapability Shader
            0x0002_0011, 1,
            // OpMemoryModel Logical GLSL450
            0x0003_000E, 0, 1,
            // OpEntryPoint <model> %1 "main"
            0x0005_000F, $model, 1, 0x6E69_616D, 0,
            // OpExecutionMode %1 ..., when the stage needs one
            $($mode,)*
            // %2 = OpTypeVoid; %3 = OpTypeFunction %2
            0x0002_0013, 2,
            0x0003_0021, 3, 2,
            // %1 = OpFunction %2 None %3; %4 = OpLabel; OpReturn; OpFunctionEnd
            0x0005_0036, 2, 1, 0, 3,
            0x0002_00F8, 4,
            0x0001_00FD,
            0x0001_0038,
        ]
    };
}

/// A vertex module (execution model `Vertex`) that returns at once.
pub const SPIRV_VERTEX: &[u32] = minimal_spirv!(0;);

/// A fragment module (execution model `Fragment`, `OriginUpperLeft` as Vulkan
/// requires) that returns at once and writes no attachment.
pub const SPIRV_FRAGMENT: &[u32] = minimal_spirv!(4; 0x0003_0010, 1, 7);

/// A compute module (execution model `GLCompute`, `LocalSize 1 1 1`) that
/// returns at once.
pub const SPIRV_COMPUTE: &[u32] = minimal_spirv!(5; 0x0006_0010, 1, 17, 1, 1, 1);

/// A mesh module (execution model `MeshEXT`, SPIR-V 1.6, `MeshShadingEXT` from
/// `SPV_EXT_mesh_shader`) that returns at once (RFC 0014 section 7.3 row 4):
/// `LocalSize 1 1 1`, `OutputVertices 3`, `OutputPrimitivesEXT 1` and
/// `OutputTrianglesEXT`, so a host that scans for the three output modes finds
/// them. It sets no output counts and declares no output, so it draws nothing
/// and is valid for any root signature. The enumerants are the SPIR-V
/// grammar's: `MeshEXT` 5365, `MeshShadingEXT` 5283, `OutputPrimitivesEXT`
/// 5270 and `OutputTrianglesEXT` 5298.
pub const SPIRV_MESH: &[u32] = &[
    // Header: magic, SPIR-V 1.6, generator 0, id bound 5, schema 0.
    0x0723_0203,
    0x0001_0600,
    0,
    5,
    0,
    // OpCapability Shader; OpCapability MeshShadingEXT
    0x0002_0011,
    1,
    0x0002_0011,
    5283,
    // OpExtension "SPV_EXT_mesh_shader" (19 characters, a NUL, five words)
    0x0006_000A,
    0x5F56_5053,
    0x5F54_5845,
    0x6873_656D,
    0x6168_735F,
    0x0072_6564,
    // OpMemoryModel Logical GLSL450
    0x0003_000E,
    0,
    1,
    // OpEntryPoint MeshEXT %1 "main"
    0x0005_000F,
    5365,
    1,
    0x6E69_616D,
    0,
    // OpExecutionMode %1 LocalSize 1 1 1
    0x0006_0010,
    1,
    17,
    1,
    1,
    1,
    // OpExecutionMode %1 OutputVertices 3
    0x0004_0010,
    1,
    26,
    3,
    // OpExecutionMode %1 OutputPrimitivesEXT 1
    0x0004_0010,
    1,
    5270,
    1,
    // OpExecutionMode %1 OutputTrianglesEXT
    0x0003_0010,
    1,
    5298,
    // %2 = OpTypeVoid; %3 = OpTypeFunction %2
    0x0002_0013,
    2,
    0x0003_0021,
    3,
    2,
    // %1 = OpFunction %2 None %3; %4 = OpLabel; OpReturn; OpFunctionEnd
    0x0005_0036,
    2,
    1,
    0,
    3,
    0x0002_00F8,
    4,
    0x0001_00FD,
    0x0001_0038,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// One instruction: its opcode and operand words.
    fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
        let mut found = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            assert!(
                count > 0 && at + count <= words.len(),
                "instruction at word {at} overruns the module"
            );
            found.push((words[at] & 0xFFFF, &words[at + 1..at + count]));
            at += count;
        }
        found
    }

    /// The structure a Vulkan consumer needs from each built-in module. The
    /// structure is the invariant here: the modules are fixtures, not emitter
    /// output, and a real host parses exactly these words. `spirv-val` checks
    /// the rest when the local SDK has it.
    #[test]
    fn each_minimal_module_is_one_entry_point_of_its_stage() {
        // (module, version word, execution model, required execution modes,
        // capabilities, extensions)
        type Row = (
            &'static str,
            &'static [u32],
            u32,
            u32,
            &'static [u32],
            &'static [u32],
            &'static [&'static str],
        );
        let cases: [Row; 4] = [
            ("vertex", SPIRV_VERTEX, 0x0001_0000, 0, &[], &[1], &[]),
            ("fragment", SPIRV_FRAGMENT, 0x0001_0000, 4, &[7], &[1], &[]),
            ("compute", SPIRV_COMPUTE, 0x0001_0000, 5, &[17], &[1], &[]),
            // `LocalSize`, `OutputVertices`, `OutputPrimitivesEXT` and
            // `OutputTrianglesEXT`, in the order the module declares them.
            (
                "mesh",
                SPIRV_MESH,
                0x0001_0600,
                5365,
                &[17, 26, 5270, 5298],
                &[1, 5283],
                &["SPV_EXT_mesh_shader"],
            ),
        ];
        for (name, words, version, model, modes, capabilities, extensions) in cases {
            assert_eq!(&words[..3], &[0x0723_0203, version, 0], "{name}: header");
            let bound = words[3];
            assert_eq!(words[4], 0, "{name}: schema");
            let insts = instructions(words);
            let entries: Vec<&[u32]> = insts
                .iter()
                .filter(|(op, _)| *op == 15)
                .map(|(_, operands)| *operands)
                .collect();
            assert_eq!(entries.len(), 1, "{name}: one OpEntryPoint");
            let entry = entries[0];
            assert_eq!(entry[0], model, "{name}: execution model");
            assert!(entry[1] < bound, "{name}: entry id inside the bound");
            let name_bytes: Vec<u8> = entry[2..]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .take_while(|&byte| byte != 0)
                .collect();
            assert_eq!(
                name_bytes,
                SPIRV_ENTRY_POINT.as_bytes(),
                "{name}: entry name"
            );
            // The entry id is the function the module defines.
            assert!(
                insts
                    .iter()
                    .any(|(op, operands)| *op == 54 && operands[1] == entry[1]),
                "{name}: the entry point names a function"
            );
            let declared: Vec<u32> = insts
                .iter()
                .filter(|(op, operands)| *op == 16 && operands[0] == entry[1])
                .map(|(_, operands)| operands[1])
                .collect();
            assert_eq!(declared, modes, "{name}: execution modes");
            // The capabilities and extensions the stage needs, and no more.
            let declared_capabilities: Vec<u32> = insts
                .iter()
                .filter(|(op, _)| *op == 17)
                .map(|(_, operands)| operands[0])
                .collect();
            assert_eq!(declared_capabilities, capabilities, "{name}: capabilities");
            let declared_extensions: Vec<String> = insts
                .iter()
                .filter(|(op, _)| *op == 10)
                .map(|(_, operands)| {
                    let bytes: Vec<u8> = operands
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .take_while(|&byte| byte != 0)
                        .collect();
                    String::from_utf8(bytes).expect("an extension name is UTF-8")
                })
                .collect();
            assert_eq!(declared_extensions, extensions, "{name}: extensions");
            // No set/binding ABI and no interface: no decoration and no
            // variable of any storage class.
            assert!(
                insts.iter().all(|(op, _)| *op != 71 && *op != 59),
                "{name}: declares a decoration or a variable"
            );
            assert_eq!(insts.last().map(|(op, _)| *op), Some(56), "{name}: ends");
            dump_module(name, words);
        }
    }

    /// Write `words` to `GANTRY_SPV_DIR` and run `spirv-val --target-env
    /// vulkan1.3` on it when the variable is set and the local SDK has the
    /// validator. CI sets neither; the dump is the artifact for a manual run.
    fn dump_module(name: &str, words: &[u32]) {
        // One dump name per emitted module in this process: writing the same
        // name with different words races the parallel test runner, so fail
        // at once and name the collision. Rewriting the same words under the
        // same name is the same module, already dumped and validated, and
        // is skipped.
        enum Seen {
            Fresh,
            Same,
            Different,
        }
        let seen = {
            static SEEN: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>> =
                std::sync::Mutex::new(std::collections::BTreeMap::new());
            let mut seen = SEEN.lock().expect("dump seen");
            match seen.get(name) {
                Some(previous) if previous.as_slice() == words => Seen::Same,
                Some(_) => Seen::Different,
                None => {
                    seen.insert(name.to_string(), words.to_vec());
                    Seen::Fresh
                }
            }
        };
        match seen {
            Seen::Same => return,
            Seen::Different => panic!(
                "SPIR-V dump name `conformance_fixture_{name}.spv` written twice with different modules in one process; \
                 make the dump name unique per emitted module"
            ),
            Seen::Fresh => {}
        }
        let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
            return;
        };
        std::fs::create_dir_all(&dir).expect("dump directory");
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let path = std::path::Path::new(&dir).join(format!("conformance_fixture_{name}.spv"));
        std::fs::write(&path, bytes).expect("dump module");
        let output = match std::process::Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg(&path)
            .output()
        {
            Ok(output) => output,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("{name}: cannot run spirv-val: {error}"),
        };
        assert!(
            output.status.success(),
            "{name}: spirv-val rejected the module: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn request<'a>(
        stage: ShaderStage,
        format: ShaderFormat,
        root_signature: &'a RootSignatureDesc<'a>,
    ) -> ShaderRequest<'a> {
        ShaderRequest {
            stage,
            format,
            root_signature,
        }
    }

    #[test]
    fn minimal_spirv_answers_each_suite_stage_in_spirv_only() {
        let empty = RootSignatureDesc::new(&[]);
        for (stage, words) in [
            (ShaderStage::Vertex, SPIRV_VERTEX),
            (ShaderStage::Fragment, SPIRV_FRAGMENT),
            (ShaderStage::Compute, SPIRV_COMPUTE),
            (ShaderStage::Mesh, SPIRV_MESH),
        ] {
            let shader = MinimalSpirv
                .shader(&request(stage, ShaderFormat::Spirv, &empty))
                .unwrap();
            assert_eq!(shader.code(), ShaderCode::Spirv(words));
            assert_eq!(shader.entry_point(), SPIRV_ENTRY_POINT);
            // DXIL is the host's to supply.
            assert_eq!(
                MinimalSpirv.shader(&request(stage, ShaderFormat::Dxil, &empty)),
                None
            );
        }
        // Task shaders are deferred (RFC 0014 section 9): no module for them.
        assert_eq!(
            MinimalSpirv.shader(&request(ShaderStage::Task, ShaderFormat::Spirv, &empty)),
            None
        );
    }

    #[test]
    fn the_placeholders_answer_nothing_and_present_to_no_window() {
        let fixtures = Fixtures::placeholders();
        let empty = RootSignatureDesc::new(&[]);
        for format in [ShaderFormat::Spirv, ShaderFormat::Dxil] {
            let asked = request(ShaderStage::Compute, format, &empty);
            assert_eq!(fixtures.shaders.shader(&asked), None);
        }
        assert_eq!(fixtures.surface, Some(PLACEHOLDER_SURFACE));

        // A caller's fixtures start with no surface and take one explicitly;
        // a closure is a provider.
        let window = SurfaceTarget::win32(7, 9);
        let dxil = |asked: &ShaderRequest<'_>| {
            (asked.format == ShaderFormat::Dxil).then(|| FixtureShader::dxil(*b"DXBC", "main"))
        };
        let fixtures = Fixtures::new(&dxil);
        assert_eq!(fixtures.surface, None);
        assert_eq!(fixtures.with_surface(window).surface, Some(window));
        let asked = request(ShaderStage::Vertex, ShaderFormat::Dxil, &empty);
        let shader = fixtures.shaders.shader(&asked).unwrap();
        assert_eq!(shader.code(), ShaderCode::Dxil(b"DXBC"));
        assert_eq!(shader.entry_point(), "main");
    }
}
