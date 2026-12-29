//! V4: unit tests for the trace model, codec, digest, recorder and player.
//!
//! The digest and pattern vectors come from outside this crate (FIPS 180-4's
//! examples and Python's `hashlib`), so they check the implementation rather
//! than restate it.

use super::codec::{Value, parse};
use super::*;
use crate::command::CommandListKind;
use crate::device::Api;
use crate::mock::MockHost;
use crate::pipeline::{RootParameter, RootSignatureDesc};
use crate::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
};
use crate::{BufferId, GpuError, HostGpu};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn refusal(kind: ErrorKind, what: &str) -> Refusal {
    Refusal {
        kind,
        what: what.to_owned(),
    }
}

fn upload(size: u64) -> BufferDesc {
    BufferDesc::new(size, BufferUsage::STAGING).in_memory(MemoryClass::Upload)
}

fn fixture() -> Trace {
    Trace::from_jsonl(fixture::BUFFER_COPY_JSONL).unwrap()
}

// ── digest and pattern ──────────────────────────────────────────────────────

#[test]
fn sha256_matches_independent_vectors() {
    let vectors: [(&[u8], &str); 4] = [
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            &[b'a'; 1_000_000],
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        ),
    ];
    for (input, digest) in vectors {
        assert_eq!(hex(&sha256(input)), digest, "{} bytes", input.len());
    }
    // The padding boundaries: 55 bytes fit one block, 56 spill into a second,
    // 63 and 64 bracket a full block.
    let boundaries = [
        (
            55,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            56,
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
        ),
        (
            63,
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
        ),
        (
            64,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
    ];
    for (len, digest) in boundaries {
        assert_eq!(hex(&sha256(&vec![b'a'; len])), digest, "{len} bytes");
    }
}

#[test]
fn a_pattern_is_xorshift32_in_little_endian_words() {
    // Seed 1: the first two states are 0x0004_2021 and 0x0408_0601.
    assert_eq!(hex(&Pattern::xorshift32(1, 8).bytes()), "2120040001060804");
    // A length that is not a multiple of four keeps the first bytes of the
    // last word.
    assert_eq!(hex(&Pattern::xorshift32(1, 6).bytes()), "212004000106");
    assert!(Pattern::xorshift32(1, 0).bytes().is_empty());

    // The fixture's pattern, checked against Python's hashlib.
    let bytes = Pattern::xorshift32(fixture::BUFFER_COPY_SEED, fixture::BUFFER_COPY_BYTES).bytes();
    assert_eq!(
        hex(&sha256(&bytes)),
        "84c933f90e873ed2896871ef6e5e5c00f2a8ccf27267d0b7250f345dab137752"
    );
    assert_eq!(hex(&bytes[..16]), "19460c513e552ee03a8fb97bb5a88301");
    // No 4-byte word repeats, so a shifted or dropped word cannot read back
    // the same bytes.
    let mut words: Vec<&[u8]> = bytes.chunks_exact(4).collect();
    words.sort_unstable();
    words.dedup();
    assert_eq!(words.len(), bytes.len() / 4);
}

// ── model ───────────────────────────────────────────────────────────────────

#[test]
fn names_round_trip_and_cover_every_variant() {
    for capability in Capability::ALL {
        assert_eq!(Capability::from_name(capability.name()), Some(capability));
    }
    for kind in ErrorKind::ALL {
        assert_eq!(ErrorKind::from_name(kind.name()), Some(kind));
    }
    assert_eq!(Capability::from_name("warp_drive"), None);
    // One capability per boolean `Features` flag, each read from its own
    // field.
    let mut features = crate::device::Features::default();
    assert!(Capability::ALL.iter().all(|cap| !cap.present_in(&features)));
    features.mesh_shaders = true;
    let present: Vec<Capability> = Capability::ALL
        .into_iter()
        .filter(|cap| cap.present_in(&features))
        .collect();
    assert_eq!(present, [Capability::MeshShaders]);
    assert_eq!(ErrorKind::from_name("teapot"), None);
    let errors = [
        GpuError::OutOfMemory,
        GpuError::DeviceLost,
        GpuError::InvalidHandle,
        GpuError::InvalidArgument("x"),
        GpuError::Unsupported("x"),
        GpuError::OutOfRange,
        GpuError::Timeout,
        GpuError::SurfaceLost,
        GpuError::OutOfDate,
        GpuError::HostClosed,
    ];
    let kinds: Vec<ErrorKind> = errors.into_iter().map(ErrorKind::of).collect();
    assert_eq!(kinds, ErrorKind::ALL);
}

#[test]
fn a_refusal_matches_its_kind_and_optionally_its_reason() {
    let recorded = refusal(
        ErrorKind::Unsupported,
        "device-local memory is not mappable",
    );
    let reworded = GpuError::Unsupported("not host visible");
    assert!(recorded.matches(reworded, false));
    assert!(!recorded.matches(reworded, true));
    assert!(recorded.matches(
        GpuError::Unsupported("device-local memory is not mappable"),
        true
    ));
    // Another kind never matches, and a rule-naming kind must name one.
    assert!(!recorded.matches(GpuError::InvalidArgument("not host visible"), false));
    assert!(!recorded.matches(GpuError::Unsupported(""), false));
    // A fixed-message kind matches on its kind.
    assert!(
        refusal(ErrorKind::OutOfRange, "value out of range").matches(GpuError::OutOfRange, true)
    );
}

#[test]
fn a_readback_is_hex_up_to_the_limit_and_a_digest_above() {
    let small = [7u8; HEX_LIMIT];
    let large = [7u8; HEX_LIMIT + 1];
    assert_eq!(Expect::of(&small), Expect::Hex(small.to_vec()));
    assert_eq!(Expect::of(&large), Expect::Sha256(sha256(&large)));
    assert!(Expect::of(&large).matches(&large));
    assert!(!Expect::of(&large).matches(&small));
    assert!(!Expect::of(&small).matches(&large));
}

// ── codec ───────────────────────────────────────────────────────────────────

/// Every operation, every error kind, every resource state, every list kind,
/// every usage flag and both payload and expectation forms.
fn every_op() -> Trace {
    let states = [
        ResourceState::Undefined,
        ResourceState::Common,
        ResourceState::RenderTarget,
        ResourceState::DepthStencilRead,
        ResourceState::DepthStencilWrite,
        ResourceState::ShaderResource,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
        ResourceState::CopyDest,
        ResourceState::VertexBuffer,
        ResourceState::IndexBuffer,
        ResourceState::IndirectArgument,
        ResourceState::Present,
    ];
    let barriers = states
        .iter()
        .zip(states.iter().cycle().skip(1))
        .enumerate()
        .map(|(index, (before, after))| BufferBarrier {
            buffer: 1 + (index % 2) as Logical,
            before: *before,
            after: *after,
        })
        .collect();
    let every_flag = BufferUsage {
        vertex: true,
        index: true,
        constant: true,
        shader_read: true,
        unordered_access: true,
        indirect: true,
        ..BufferUsage::NONE
    };
    let device = BufferDesc::new(128, every_flag).starting_in(ResourceState::UnorderedAccess);
    use ErrorKind as K;
    Trace {
        header: Header {
            source_api: Api::D3d12,
            requires: vec![Capability::TimelineFences, Capability::CoherentMemory],
        },
        ops: vec![
            TraceOp::CreateBuffer {
                desc: upload(64),
                outcome: Ok(1),
            },
            TraceOp::CreateBuffer {
                desc: BufferDesc {
                    size: 0,
                    usage: BufferUsage::NONE,
                    memory: MemoryClass::Readback,
                    initial_state: ResourceState::CopyDest,
                },
                outcome: Err(refusal(K::InvalidArgument, "zero-size buffer")),
            },
            TraceOp::CreateBuffer {
                desc: BufferDesc {
                    size: 64,
                    usage: BufferUsage::STAGING,
                    memory: MemoryClass::DeviceHostCoherent,
                    initial_state: ResourceState::Common,
                },
                outcome: Err(refusal(
                    K::Unsupported,
                    "device-local host-coherent memory unavailable",
                )),
            },
            TraceOp::CreateBuffer {
                desc: device,
                outcome: Ok(2),
            },
            TraceOp::BufferDesc {
                buffer: 2,
                outcome: Ok(device),
            },
            TraceOp::BufferDesc {
                buffer: 1,
                outcome: Err(refusal(K::InvalidHandle, "invalid handle")),
            },
            TraceOp::BufferAddress {
                buffer: 1,
                outcome: Ok(()),
            },
            TraceOp::Map {
                buffer: 1,
                offset: 0,
                size: 64,
                outcome: Ok(()),
            },
            TraceOp::Map {
                buffer: 2,
                offset: 0,
                size: 128,
                outcome: Err(refusal(
                    K::Unsupported,
                    "say \"no\" \\ \n\t\u{1}\u{7f} é 😀",
                )),
            },
            TraceOp::Write {
                buffer: 1,
                offset: 0,
                data: Payload::Hex(vec![0x00, 0x01, 0xfe, 0xff]),
                outcome: Ok(()),
            },
            TraceOp::Write {
                buffer: 1,
                offset: 4,
                data: Payload::Pattern(Pattern::xorshift32(7, 60)),
                outcome: Ok(()),
            },
            TraceOp::Read {
                buffer: 1,
                offset: 0,
                size: 4,
                outcome: Ok(Expect::Hex(vec![0x00, 0x01, 0xfe, 0xff])),
            },
            TraceOp::Read {
                buffer: 1,
                offset: 0,
                size: 64,
                outcome: Ok(Expect::Sha256([0xab; 32])),
            },
            TraceOp::Read {
                buffer: 1,
                offset: 60,
                size: 8,
                outcome: Err(refusal(K::OutOfRange, "value out of range")),
            },
            TraceOp::Unmap { buffer: 1 },
            TraceOp::CreateCommandList {
                kind: CommandListKind::Graphics,
                outcome: Ok(1),
            },
            TraceOp::CreateCommandList {
                kind: CommandListKind::Compute,
                outcome: Ok(2),
            },
            TraceOp::CreateCommandList {
                kind: CommandListKind::Copy,
                outcome: Err(refusal(K::OutOfMemory, "out of memory")),
            },
            TraceOp::BeginCommandList {
                list: 1,
                outcome: Ok(()),
            },
            TraceOp::Barriers {
                list: 1,
                barriers,
                outcome: Ok(()),
            },
            TraceOp::Barriers {
                list: 1,
                barriers: Vec::new(),
                outcome: Err(refusal(K::DeviceLost, "device lost")),
            },
            TraceOp::CopyBuffer {
                list: 1,
                src: 1,
                src_offset: 8,
                size: 16,
                dst: 2,
                dst_offset: 32,
                outcome: Ok(()),
            },
            TraceOp::EndCommandList {
                list: 1,
                outcome: Ok(()),
            },
            TraceOp::ResetCommandList {
                list: 2,
                outcome: Err(refusal(K::Timeout, "wait timed out")),
            },
            TraceOp::CreateFence {
                initial: 5,
                outcome: Ok(1),
            },
            TraceOp::CreateFence {
                initial: u64::MAX,
                outcome: Err(refusal(K::SurfaceLost, "surface lost")),
            },
            TraceOp::Submit {
                lists: vec![1, 2],
                wait: Some(FenceValue { fence: 1, value: 5 }),
                signal: Some(FenceValue { fence: 1, value: 6 }),
                outcome: Ok(()),
            },
            TraceOp::Submit {
                lists: Vec::new(),
                wait: None,
                signal: None,
                outcome: Err(refusal(K::InvalidArgument, "empty submission")),
            },
            TraceOp::WaitFence {
                fence: 1,
                value: 6,
                timeout_ns: None,
                outcome: Ok(()),
            },
            TraceOp::WaitFence {
                fence: 1,
                value: 7,
                timeout_ns: Some(0),
                outcome: Err(refusal(K::Timeout, "wait timed out")),
            },
            TraceOp::FenceValue {
                fence: 1,
                outcome: Ok(6),
            },
            TraceOp::FenceValue {
                fence: 1,
                outcome: Err(refusal(K::OutOfDate, "swapchain out of date")),
            },
            TraceOp::WaitIdle { outcome: Ok(()) },
            TraceOp::DestroyCommandList { list: 2 },
            TraceOp::DestroyFence { fence: 1 },
            TraceOp::DestroyBuffer { buffer: 2 },
        ],
    }
}

#[test]
fn every_op_round_trips_in_canonical_form() {
    let trace = every_op();
    let mut names: Vec<&str> = trace.ops.iter().map(TraceOp::name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 21, "every TraceOp variant appears");

    let text = trace.to_jsonl();
    let decoded = Trace::from_jsonl(&text).unwrap();
    assert_eq!(decoded, trace);
    assert_eq!(decoded.to_jsonl(), text);

    // One record per line, each op line opening with its name, no
    // whitespace outside strings, and a newline after the last line.
    assert!(text.ends_with('\n'));
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), trace.ops.len() + 1);
    assert!(lines[0].starts_with(r#"{"trace":"gantry-hostgpu","version":1,"#));
    for (line, op) in lines[1..].iter().zip(&trace.ops) {
        assert!(
            line.starts_with(&format!(r#"{{"op":"{}""#, op.name())),
            "{line}"
        );
    }
    assert!(text.contains(r#""what":"say \"no\" \\ \n\t\u0001"#));
}

#[test]
fn any_json_spelling_reads_and_writes_back_canonically() {
    let spelled = concat!(
        " { \"version\" : 1 , \"trace\":\"gantry-hostgpu\", \"requires\" : [ ] ,",
        "\"payload\":\"hex\",\"source_api\":\"vulkan\" }\r\n",
        "{\"outcome\":\"ok\",\"state\":\"common\",\"memory\":\"upload\",",
        "\"usage\":[\"copy_dest\",\"copy_source\"],\"size\":64,\"id\":1,\"op\":\"create_buffer\"}\r\n",
        "{\"op\":\"map_buffer\",\"buffer\":1,\"offset\":0,\"size\":4,",
        "\"outcome\":{\"error\":{\"what\":\"\\u0041\\/\\b\\f\\ud83d\\ude00\",\"kind\":\"unsupported\"}}}",
    );
    let canonical = concat!(
        "{\"trace\":\"gantry-hostgpu\",\"version\":1,\"source_api\":\"vulkan\",",
        "\"payload\":\"hex\",\"requires\":[]}\n",
        "{\"op\":\"create_buffer\",\"id\":1,\"size\":64,\"usage\":[\"copy_source\",\"copy_dest\"],",
        "\"memory\":\"upload\",\"state\":\"common\",\"outcome\":\"ok\"}\n",
        "{\"op\":\"map_buffer\",\"buffer\":1,\"offset\":0,\"size\":4,",
        "\"outcome\":{\"error\":{\"kind\":\"unsupported\",\"what\":\"A/\\u0008\\u000c😀\"}}}\n",
    );
    let trace = Trace::from_jsonl(spelled).unwrap();
    assert_eq!(trace.to_jsonl(), canonical);
    assert_eq!(Trace::from_jsonl(canonical).unwrap(), trace);
}

#[test]
fn the_json_layer_parses_the_subset_and_names_what_it_refuses() {
    assert_eq!(
        parse(r#"{"a":[true,false,null,{"b":"c"}],"n":18446744073709551615}"#),
        Ok(Value::Object(vec![
            (
                "a".to_owned(),
                Value::Array(vec![
                    Value::Bool(true),
                    Value::Bool(false),
                    Value::Null,
                    Value::Object(vec![("b".to_owned(), Value::String("c".to_owned()))]),
                ]),
            ),
            ("n".to_owned(), Value::Number(u64::MAX)),
        ]))
    );
    let refused = [
        (r#"{"a":1.5}"#, "number is not an unsigned integer"),
        (r#"{"a":1e3}"#, "number is not an unsigned integer"),
        (r#"{"a":-1}"#, "number is not an unsigned integer"),
        (r#"{"a":01}"#, "number has a leading zero"),
        (r#"{"a":18446744073709551616}"#, "number does not fit u64"),
        (r#"{"a":1} x"#, "trailing characters after the record"),
        (r#"{"a":1,"a":2}"#, "duplicate field"),
        ("{\"a\":\"tab\there\"}", "control character in a string"),
        (r#"{"a":"\x"}"#, "unknown escape in a string"),
        (r#"{"a":"\ud800"}"#, "unpaired surrogate in a string"),
        (r#"{"a":"\udc00"}"#, "unpaired surrogate in a string"),
        (r#"{"a":"\u12"}"#, "short \\u escape in a string"),
        (r#"{"a":"open"#, "unterminated string"),
        (r#"{"a""#, "expected ':' after an object key"),
        (r#"{"a":1"#, "expected ',' or '}' in an object"),
        (r#"{"a":[1 2]}"#, "expected ',' or ']' in an array"),
        (r#"{a:1}"#, "object key is not a string"),
        (r#"{"a":tru}"#, "unexpected character"),
        (r#"{"a":}"#, "unexpected character"),
        ("", "unexpected end of record"),
        ("[[[[[[[[[[1]]]]]]]]]]", "record nests too deeply"),
    ];
    for (text, what) in refused {
        assert_eq!(parse(text), Err(what), "{text}");
    }
}

const HEADER: &str = r#"{"trace":"gantry-hostgpu","version":1,"source_api":"vulkan","payload":"hex","requires":["timeline_fences"]}"#;
const BUFFER: &str = r#"{"op":"create_buffer","id":1,"size":64,"usage":["copy_source","copy_dest"],"memory":"upload","state":"common","outcome":"ok"}"#;
const MAP: &str = r#"{"op":"map_buffer","buffer":1,"offset":0,"size":64,"outcome":"ok"}"#;

fn jsonl(lines: &[&str]) -> String {
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

#[track_caller]
fn malformed(text: &str) -> (usize, &'static str, String) {
    match Trace::from_jsonl(text) {
        Err(TraceError::Malformed { line, what, field }) => (line, what, field),
        other => panic!("expected a malformed record, got {other:?}"),
    }
}

#[test]
fn an_empty_input_has_no_header() {
    assert_eq!(Trace::from_jsonl(""), Err(TraceError::MissingHeader));
    assert_eq!(Trace::from_jsonl("\n"), Err(TraceError::MissingHeader));
    assert_eq!(Trace::from_jsonl("\r\n"), Err(TraceError::MissingHeader));
}

#[test]
fn an_unknown_version_is_named_before_its_fields() {
    let v2 = r#"{"trace":"gantry-hostgpu","version":2,"source_api":"vulkan","payload":"zstd","requires":[],"shaders":true}"#;
    assert_eq!(
        Trace::from_jsonl(v2),
        Err(TraceError::UnknownVersion { version: 2 })
    );
    let v0 = HEADER.replace(r#""version":1"#, r#""version":0"#);
    assert_eq!(
        Trace::from_jsonl(&v0),
        Err(TraceError::UnknownVersion { version: 0 })
    );
    assert_eq!(
        TraceError::UnknownVersion { version: 2 }.to_string(),
        "unknown trace schema version 2"
    );
}

#[test]
fn a_malformed_header_names_its_rule() {
    let cases = [
        (
            HEADER.replace("gantry-hostgpu", "other-trace"),
            "not a gantry-hostgpu trace",
            "trace",
        ),
        (
            HEADER.replace(r#""hex""#, r#""base64""#),
            "unknown payload encoding",
            "payload",
        ),
        (
            HEADER.replace("vulkan", "metal"),
            "unknown source api",
            "source_api",
        ),
        (
            HEADER.replace("timeline_fences", "warp_drive"),
            "unknown capability",
            "requires",
        ),
        (
            HEADER.replace(
                r#"["timeline_fences"]"#,
                r#"["timeline_fences","timeline_fences"]"#,
            ),
            "capabilities are repeated or out of order",
            "requires",
        ),
        (
            HEADER.replace(
                r#"["timeline_fences"]"#,
                r#"["coherent_memory","timeline_fences"]"#,
            ),
            "capabilities are repeated or out of order",
            "requires",
        ),
        (
            HEADER.replace(r#""version":1"#, r#""version":"1""#),
            "field is not an unsigned integer",
            "version",
        ),
        (
            HEADER.replace(r#","payload":"hex""#, ""),
            "missing field",
            "payload",
        ),
        (
            HEADER.replace(r#"}"#, r#","comment":"x"}"#),
            "unknown field",
            "comment",
        ),
        ("[1]".to_owned(), "record is not an object", ""),
    ];
    for (header, what, field) in cases {
        assert_eq!(
            malformed(&jsonl(&[&header])),
            (1, what, field.to_owned()),
            "{header}"
        );
    }
}

#[test]
fn a_malformed_operation_names_its_line_rule_and_field() {
    let zeros_digest = hex(&sha256(&[0; 8]));
    let zero_seed = format!(
        r#"{{"op":"write","buffer":1,"offset":0,"pattern":"xorshift32","seed":0,"len":8,"sha256":"{zeros_digest}","outcome":"ok"}}"#
    );
    let cases: Vec<(Vec<String>, usize, &str, &str)> = vec![
        (vec![r#"{"op":"teleport"}"#.into()], 2, "unknown op", "op"),
        (vec![r#"{"buffer":1}"#.into()], 2, "missing field", "op"),
        (vec![BUFFER.replace(r#""size":64,"#, "")], 2, "missing field", "size"),
        (vec![BUFFER.replace(r#""size":64"#, r#""size":64,"colour":"red""#)], 2, "unknown field", "colour"),
        (vec![BUFFER.replace(r#""size":64"#, r#""size":"64""#)], 2, "field is not an unsigned integer", "size"),
        (vec![BUFFER.replace("upload", "vram")], 2, "unknown memory class", "memory"),
        (vec![BUFFER.replace(r#""common""#, r#""asleep""#)], 2, "unknown resource state", "state"),
        (vec![BUFFER.replace("copy_dest", "teleport")], 2, "unknown usage flag", "usage"),
        (vec![BUFFER.replace("copy_dest", "copy_source")], 2, "usage flag is repeated", "usage"),
        (vec![BUFFER.replace(r#""ok""#, r#""maybe""#)], 2, "outcome is neither \"ok\" nor an error", "outcome"),
        (
            vec![BUFFER.replace(r#""id":1,"#, "").replace(r#""ok""#, r#"{"error":{"kind":"lost","what":"x"}}"#)],
            2,
            "unknown error kind",
            "kind",
        ),
        (
            vec![BUFFER.replace(r#""id":1,"#, "").replace(r#""ok""#, r#"{"error":{"kind":"timeout"}}"#)],
            2,
            "missing field",
            "what",
        ),
        (vec![BUFFER.replace(r#""id":1,"#, "")], 2, "a successful create needs an id", "id"),
        (
            vec![BUFFER.replace(r#""ok""#, r#"{"error":{"kind":"out_of_memory","what":"out of memory"}}"#)],
            2,
            "a refused create has no id",
            "id",
        ),
        (vec![BUFFER.replace(r#""id":1"#, r#""id":2"#)], 2, "logical id out of sequence", "id"),
        (vec![BUFFER.replace(r#""id":1"#, r#""id":4294967296"#)], 2, "logical id does not fit u32", "id"),
        (vec![BUFFER.into(), MAP.replace(r#""buffer":1"#, r#""buffer":2"#)], 3, "logical id was never created", "buffer"),
        (vec![BUFFER.into(), MAP.into(), MAP.into()], 4, "buffer already has a mapped window", "buffer"),
        (
            vec![BUFFER.into(), r#"{"op":"write","buffer":1,"offset":0,"hex":"00","outcome":"ok"}"#.into()],
            3,
            "buffer has no mapped window",
            "buffer",
        ),
        (vec![BUFFER.into(), r#"{"op":"unmap_buffer","buffer":1}"#.into()], 3, "buffer has no mapped window", "buffer"),
        (
            vec![BUFFER.into(), MAP.into(), r#"{"op":"write","buffer":1,"offset":0,"hex":"0A","outcome":"ok"}"#.into()],
            4,
            "field is not lowercase hex",
            "hex",
        ),
        (
            vec![BUFFER.into(), MAP.into(), r#"{"op":"write","buffer":1,"offset":0,"hex":"abc","outcome":"ok"}"#.into()],
            4,
            "field is not lowercase hex",
            "hex",
        ),
        (
            vec![BUFFER.into(), MAP.into(), r#"{"op":"write","buffer":1,"offset":0,"outcome":"ok"}"#.into()],
            4,
            "a write needs hex or a pattern",
            "hex",
        ),
        (
            vec![
                BUFFER.into(),
                MAP.into(),
                format!(r#"{{"op":"write","buffer":1,"offset":0,"pattern":"xorshift32","seed":1,"len":8,"sha256":"{zeros_digest}","outcome":"ok"}}"#),
            ],
            4,
            "pattern digest does not match its bytes",
            "sha256",
        ),
        (
            vec![
                BUFFER.into(),
                MAP.into(),
                format!(r#"{{"op":"write","buffer":1,"offset":0,"pattern":"lfsr","seed":1,"len":8,"sha256":"{zeros_digest}","outcome":"ok"}}"#),
            ],
            4,
            "unknown pattern",
            "pattern",
        ),
        (
            vec![
                BUFFER.into(),
                MAP.into(),
                format!(r#"{{"op":"write","buffer":1,"offset":0,"pattern":"xorshift32","seed":1,"len":{},"sha256":"{zeros_digest}","outcome":"ok"}}"#, MAX_PAYLOAD_BYTES + 1),
            ],
            4,
            "payload is too large",
            "len",
        ),
        (vec![BUFFER.into(), MAP.into(), zero_seed], 4, "pattern seed is zero", "seed"),
        (
            vec![BUFFER.into(), MAP.into(), r#"{"op":"read","buffer":1,"offset":0,"size":2,"outcome":"ok","expect_hex":"00"}"#.into()],
            4,
            "expect_hex length differs from the read size",
            "expect_hex",
        ),
        (
            vec![BUFFER.into(), MAP.into(), r#"{"op":"read","buffer":1,"offset":0,"size":2,"outcome":"ok","expect_sha256":"00"}"#.into()],
            4,
            "digest is not 32 bytes",
            "expect_sha256",
        ),
        (
            vec![BUFFER.into(), MAP.into(), r#"{"op":"read","buffer":1,"offset":0,"size":2,"outcome":"ok"}"#.into()],
            4,
            "a successful read needs expect_hex or expect_sha256",
            "expect_hex",
        ),
        (
            vec![
                BUFFER.into(),
                MAP.into(),
                r#"{"op":"read","buffer":1,"offset":0,"size":2,"outcome":{"error":{"kind":"out_of_range","what":"value out of range"}},"expect_hex":"0000"}"#.into(),
            ],
            4,
            "unknown field",
            "expect_hex",
        ),
        (vec![BUFFER.into(), String::new(), MAP.into()], 3, "blank line", ""),
        (vec![BUFFER.into(), "{\"op\":".into()], 3, "unexpected end of record", ""),
    ];
    for (ops, line, what, field) in cases {
        let mut lines = vec![HEADER];
        lines.extend(ops.iter().map(String::as_str));
        let text = jsonl(&lines);
        assert_eq!(malformed(&text), (line, what, field.to_owned()), "{text}");
    }
    // A fence operation needs the capability that makes fences portable.
    let no_fences = HEADER.replace(r#""timeline_fences""#, "");
    let text = jsonl(&[
        &no_fences,
        r#"{"op":"create_fence","id":1,"initial":0,"outcome":"ok"}"#,
    ]);
    assert_eq!(
        malformed(&text),
        (
            2,
            "fence operation without the timeline_fences capability",
            "requires".to_owned()
        )
    );
    assert_eq!(
        TraceError::malformed(3, "unknown field", "colour").to_string(),
        "line 3: unknown field (`colour`)"
    );
}

// ── recorder ────────────────────────────────────────────────────────────────

#[test]
fn a_call_outside_schema_1_is_forwarded_but_unrecordable() {
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let texture = host.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::R8Unorm,
        TextureUsage::SAMPLED,
    ));
    assert!(texture.is_ok(), "the call reached the wrapped host");
    host.create_buffer(&upload(16)).unwrap();
    match host.trace() {
        Err(TraceError::Unrecordable { call, what }) => {
            assert_eq!(call, "create_texture");
            assert!(what.contains("schema version 1"));
        }
        other => panic!("expected an unrecordable recording, got {other:?}"),
    }
}

#[test]
fn heap_roots_are_forwarded_and_unrecordable() {
    // RFC 0013 section 9.5: both calls reach the wrapped host (its answer is
    // the caller's), and the recording says what it cannot hold.
    let host = RecordingHost::new(Box::new(MockHost::new()));
    assert_eq!(
        host.create_root_signature(&RootSignatureDesc::new(&[RootParameter::ResourceHeap])),
        Err(GpuError::Unsupported("descriptor heap roots"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "create_root_signature",
            ..
        })
    ));

    let host = RecordingHost::new(Box::new(MockHost::new()));
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    assert_eq!(
        host.set_descriptor_heaps(list, &[]),
        Err(GpuError::Unsupported("descriptor heap roots"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "set_descriptor_heaps",
            ..
        })
    ));

    // The stencil reference is forwarded too: the mock's default refusal
    // reaches the caller, and the call is not in the schema.
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    assert_eq!(
        host.set_stencil_reference(list, 1),
        Err(GpuError::Unsupported("stencil reference"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "set_stencil_reference",
            ..
        })
    ));

    // The depth bounds range is forwarded too, with the same refusal and
    // the same absence from the schema.
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    assert_eq!(
        host.set_depth_bounds(list, 0.25, 0.75),
        Err(GpuError::Unsupported("depth bounds"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "set_depth_bounds",
            ..
        })
    ));

    // Blend factor, sparse render passes, and extended indirect dispatch are
    // forwarded too, marking the recording unrecordable outside schema 1.
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    assert_eq!(
        host.set_blend_factor(list, [0.25, 0.5, 0.75, 1.0]),
        Err(GpuError::Unsupported("blend factor"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "set_blend_factor",
            ..
        })
    ));

    let host = RecordingHost::new(Box::new(MockHost::new()));
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    assert_eq!(
        host.begin_render_pass_ex(list, &crate::command::RenderPassDescEx::new(&[])),
        Err(GpuError::Unsupported("sparse render targets"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "begin_render_pass_ex",
            ..
        })
    ));

    let host = RecordingHost::new(Box::new(MockHost::new()));
    let list = host.create_command_list(CommandListKind::Compute).unwrap();
    assert_eq!(
        host.dispatch_indirect_ex(
            list,
            crate::command::IndirectArgs::dispatches(0x1000, 2, 12)
        ),
        Err(GpuError::Unsupported("indirect dispatch multi"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "dispatch_indirect_ex",
            ..
        })
    ));

    let host = RecordingHost::new(Box::new(MockHost::new()));
    assert_eq!(
        host.create_heap(&crate::resource::MemoryHeapDesc::new(
            64 * 1024,
            MemoryClass::Device,
        )),
        Err(GpuError::Unsupported("placed resources"))
    );
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "create_heap",
            ..
        })
    ));
}

#[test]
fn a_handle_the_recorder_did_not_create_is_unrecordable() {
    let host = RecordingHost::new(Box::new(MockHost::new()));
    host.destroy_buffer(BufferId::new(42, 0));
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "destroy_buffer",
            ..
        })
    ));
}

#[test]
fn a_refused_create_takes_no_logical_id() {
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let zero = BufferDesc::new(0, BufferUsage::STAGING);
    assert_eq!(
        host.create_buffer(&zero),
        Err(GpuError::InvalidArgument("zero-size buffer"))
    );
    host.create_buffer(&upload(16)).unwrap();
    assert_eq!(
        host.trace().unwrap().ops,
        [
            TraceOp::CreateBuffer {
                desc: zero,
                outcome: Err(refusal(ErrorKind::InvalidArgument, "zero-size buffer")),
            },
            TraceOp::CreateBuffer {
                desc: upload(16),
                outcome: Ok(1),
            },
        ]
    );
}

#[test]
fn a_stale_handle_keeps_its_logical_id_and_replays_stale() {
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let first = host.create_buffer(&upload(16)).unwrap();
    host.destroy_buffer(first);
    let second = host.create_buffer(&upload(16)).unwrap();
    assert_eq!(host.buffer_desc(first), Err(GpuError::InvalidHandle));
    host.buffer_desc(second).unwrap();
    let trace = host.trace().unwrap();
    assert_eq!(
        trace.ops[1..],
        [
            TraceOp::DestroyBuffer { buffer: 1 },
            TraceOp::CreateBuffer {
                desc: upload(16),
                outcome: Ok(2),
            },
            TraceOp::BufferDesc {
                buffer: 1,
                outcome: Err(refusal(ErrorKind::InvalidHandle, "invalid handle")),
            },
            TraceOp::BufferDesc {
                buffer: 2,
                outcome: Ok(upload(16)),
            },
        ]
    );
    let report = TracePlayer::new(&trace)
        .unwrap()
        .exact_reasons()
        .play(&MockHost::new());
    assert_eq!(report, Report::Pass { ops: 5 });
}

#[test]
fn a_write_behind_the_recorders_back_is_recorded_at_unmap() {
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let buffer = host.create_buffer(&upload(32)).unwrap();
    let mut range = host.map_buffer(buffer, 8, 16).unwrap();
    range.write(2, &[1, 2, 3]).unwrap();
    // Writing the bytes a window already holds is not a change.
    range.write(9, &[0]).unwrap();
    host.write_mapped(&mut range, 12, &[9, 9]).unwrap();
    host.unmap_buffer(range);
    let mut range = host.map_buffer(buffer, 8, 16).unwrap();
    let mut all = [0; 16];
    host.read_mapped(&mut range, 0, &mut all).unwrap();
    host.unmap_buffer(range);
    assert_eq!(all, [0, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 9, 9, 0, 0]);

    let trace = host.trace().unwrap();
    let window = |offset| TraceOp::Map {
        buffer: 1,
        offset,
        size: 16,
        outcome: Ok(()),
    };
    assert_eq!(
        trace.ops[1..],
        [
            window(8),
            TraceOp::Write {
                buffer: 1,
                offset: 12,
                data: Payload::Hex(vec![9, 9]),
                outcome: Ok(()),
            },
            TraceOp::Write {
                buffer: 1,
                offset: 2,
                data: Payload::Hex(vec![1, 2, 3]),
                outcome: Ok(()),
            },
            TraceOp::Unmap { buffer: 1 },
            window(8),
            TraceOp::Read {
                buffer: 1,
                offset: 0,
                size: 16,
                outcome: Ok(Expect::Hex(all.to_vec())),
            },
            TraceOp::Unmap { buffer: 1 },
        ]
    );
    assert!(
        TracePlayer::new(&trace)
            .unwrap()
            .play(&MockHost::new())
            .passed()
    );
}

#[test]
fn another_hosts_range_is_forwarded_but_not_recorded() {
    let other = MockHost::new();
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let mine = host.create_buffer(&upload(16)).unwrap();
    let theirs = other.create_buffer(&upload(16)).unwrap();
    let mine_range = host.map_buffer(mine, 0, 16).unwrap();
    let their_range = other.map_buffer(theirs, 0, 16).unwrap();

    // Not one of the recorder's windows: the wrapped host ignores it and the
    // recorder records nothing, even if the ids collide.
    host.unmap_buffer(their_range);
    assert_eq!(host.trace().unwrap().ops.len(), 2);
    assert_eq!(
        other.map_buffer(theirs, 0, 16).err(),
        Some(GpuError::InvalidArgument("buffer is already mapped")),
        "the other host's mapping is untouched"
    );
    host.unmap_buffer(mine_range);
    assert_eq!(
        host.trace().unwrap().ops.last(),
        Some(&TraceOp::Unmap { buffer: 1 })
    );

    // An access through a range the recorder did not map cannot be recorded.
    let other = MockHost::new();
    let theirs = other.create_buffer(&upload(16)).unwrap();
    let mut their_range = other.map_buffer(theirs, 0, 16).unwrap();
    host.write_mapped(&mut their_range, 0, &[1]).unwrap();
    other.unmap_buffer(their_range);
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable { call: "write", .. })
    ));
}

#[test]
fn fence_operations_require_timeline_fences_and_require_adds_more() {
    let host = RecordingHost::new(Box::new(MockHost::new()));
    host.create_buffer(&upload(16)).unwrap();
    assert!(host.trace().unwrap().header.requires.is_empty());
    host.require(Capability::CoherentMemory);
    let fence = host.create_fence(0).unwrap();
    host.destroy_fence(fence);
    host.require(Capability::CoherentMemory);
    assert_eq!(
        host.trace().unwrap().header.requires,
        [Capability::TimelineFences, Capability::CoherentMemory]
    );
}

// ── player ──────────────────────────────────────────────────────────────────

/// The index of the first operation `pick` selects.
fn find(trace: &Trace, pick: impl Fn(&TraceOp) -> bool) -> usize {
    trace.ops.iter().position(pick).unwrap()
}

#[track_caller]
fn divergence(trace: &Trace) -> Divergence {
    match TracePlayer::new(trace).unwrap().play(&MockHost::new()) {
        Report::Fail(divergence) => divergence,
        other => panic!("expected a divergence, got {other:?}"),
    }
}

#[test]
fn a_changed_readback_names_its_line_and_first_byte() {
    let mut trace = fixture();
    let index = find(&trace, |op| {
        matches!(
            op,
            TraceOp::Read {
                outcome: Ok(Expect::Hex(_)),
                ..
            }
        )
    });
    if let TraceOp::Read {
        outcome: Ok(Expect::Hex(bytes)),
        ..
    } = &mut trace.ops[index]
    {
        bytes[3] ^= 0x80;
    }
    let found = divergence(&trace);
    assert_eq!(
        (found.index, found.line, found.op),
        (index, index + 2, "read")
    );
    assert!(
        found.expected.contains("(byte 3 = 0xd1)"),
        "{}",
        found.expected
    );
    assert!(
        found.actual.starts_with("readback 19460c51"),
        "{}",
        found.actual
    );
    assert!(
        found
            .to_string()
            .starts_with(&format!("line {} (read): expected readback", index + 2))
    );
}

#[test]
fn a_changed_digest_names_the_actual_digest() {
    let mut trace = fixture();
    let index = find(&trace, |op| {
        matches!(
            op,
            TraceOp::Read {
                outcome: Ok(Expect::Sha256(_)),
                ..
            }
        )
    });
    if let TraceOp::Read { outcome, .. } = &mut trace.ops[index] {
        *outcome = Ok(Expect::Sha256([0; 32]));
    }
    let found = divergence(&trace);
    assert_eq!((found.line, found.op), (index + 2, "read"));
    assert_eq!(
        found.actual,
        "readback sha256 84c933f90e873ed2896871ef6e5e5c00f2a8ccf27267d0b7250f345dab137752"
    );
}

#[test]
fn a_changed_fence_value_names_both_values() {
    let mut trace = fixture();
    let index = find(&trace, |op| matches!(op, TraceOp::FenceValue { .. }));
    if let TraceOp::FenceValue { outcome, .. } = &mut trace.ops[index] {
        *outcome = Ok(2);
    }
    let found = divergence(&trace);
    assert_eq!(found.op, "fence_value");
    assert_eq!(
        (found.expected.as_str(), found.actual.as_str()),
        ("fence value 2", "fence value 1")
    );
}

#[test]
fn outcomes_must_agree_in_both_directions() {
    // The trace expects a refusal and the target accepts.
    let mut trace = fixture();
    let index = find(&trace, |op| {
        matches!(
            op,
            TraceOp::Write {
                outcome: Err(_),
                ..
            }
        )
    });
    if let TraceOp::Write { offset, .. } = &mut trace.ops[index] {
        *offset = 0;
    }
    let found = divergence(&trace);
    assert_eq!((found.line, found.op), (index + 2, "write"));
    assert_eq!(found.expected, r#"error out_of_range "value out of range""#);
    assert_eq!(found.actual, "ok");

    // The trace expects success and the target refuses.
    let mut trace = fixture();
    let index = find(&trace, |op| matches!(op, TraceOp::CopyBuffer { .. }));
    if let TraceOp::CopyBuffer { size, .. } = &mut trace.ops[index] {
        *size = 2 * fixture::BUFFER_COPY_BYTES;
    }
    let found = divergence(&trace);
    assert_eq!(
        (found.line, found.op, found.expected.as_str()),
        (index + 2, "copy_buffer", "ok")
    );
    assert!(found.actual.starts_with("error "), "{}", found.actual);

    // Another kind of refusal is a divergence even without exact reasons.
    let mut trace = fixture();
    let index = find(&trace, |op| {
        matches!(
            op,
            TraceOp::Map {
                outcome: Err(_),
                ..
            }
        )
    });
    if let TraceOp::Map {
        outcome: Err(refused),
        ..
    } = &mut trace.ops[index]
    {
        refused.kind = ErrorKind::InvalidArgument;
    }
    let found = divergence(&trace);
    assert_eq!(found.line, index + 2);
    assert_eq!(
        found.actual,
        r#"error unsupported "device-local memory is not mappable""#
    );
}

#[test]
fn exact_reasons_compare_the_wording_and_the_default_does_not() {
    let mut trace = fixture();
    let index = find(&trace, |op| {
        matches!(
            op,
            TraceOp::Map {
                outcome: Err(_),
                ..
            }
        )
    });
    if let TraceOp::Map {
        outcome: Err(refused),
        ..
    } = &mut trace.ops[index]
    {
        refused.what = "another host's wording".to_owned();
    }
    let player = TracePlayer::new(&trace).unwrap();
    assert!(player.play(&MockHost::new()).passed());
    match player.exact_reasons().play(&MockHost::new()) {
        Report::Fail(found) => {
            assert_eq!(found.line, index + 2);
            assert_eq!(
                found.expected,
                r#"error unsupported "another host's wording""#
            );
        }
        other => panic!("expected a divergence, got {other:?}"),
    }
}

#[test]
fn an_unbounded_wait_is_bounded_by_the_player() {
    // A wait for a value nothing signals: recorded without a timeout, it
    // times out on replay instead of hanging.
    let mut trace = fixture();
    let index = find(&trace, |op| matches!(op, TraceOp::WaitFence { .. }));
    if let TraceOp::WaitFence {
        value, timeout_ns, ..
    } = &mut trace.ops[index]
    {
        *value = 99;
        *timeout_ns = None;
    }
    let report = TracePlayer::new(&trace)
        .unwrap()
        .wait_limit_ns(1_000_000)
        .play(&MockHost::new());
    match report {
        Report::Fail(found) => {
            assert_eq!(found.op, "wait_fence");
            assert_eq!(found.actual, r#"error timeout "wait timed out""#);
        }
        other => panic!("expected a timeout, got {other:?}"),
    }
}

#[test]
fn the_player_refuses_an_invalid_trace() {
    let mut trace = fixture();
    trace.ops.insert(0, TraceOp::Unmap { buffer: 1 });
    assert!(matches!(
        TracePlayer::new(&trace),
        Err(TraceError::Malformed { line: 2, .. })
    ));
    assert!(
        !Report::Skip {
            missing: vec![Capability::TimelineFences]
        }
        .passed()
    );
}
