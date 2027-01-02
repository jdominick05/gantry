//! V4: the JSONL encoding of trace schema version 1.
//!
//! One header line, then one operation per line. The writer emits the
//! canonical form: no whitespace, a fixed key order per record, lowercase hex,
//! decimal integers and `\n` after every line. The reader parses JSON (any
//! whitespace, any key order, a trailing `\r` per line) but only the records
//! this schema defines: an unknown field, a missing field, a duplicate key, a
//! negative or fractional number and an unknown name are named
//! [`TraceError::Malformed`] errors, and a header with another version is
//! [`TraceError::UnknownVersion`].
//!
//! The JSON layer is a small recursive parser over the subset the schema
//! uses (objects, arrays, strings, unsigned integers, booleans, `null`); it
//! is not a general JSON library and is not exported.

use core::fmt::Write as _;

use crate::command::CommandListKind;
use crate::device::Api;
use crate::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

use super::TraceError;
use super::digest::sha256;
use super::model::{
    BufferBarrier, Capability, ErrorKind, Expect, FenceValue, Header, Logical, MAX_PAYLOAD_BYTES,
    Outcome, Pattern, Payload, Refusal, Trace, TraceOp,
};

/// The header's `trace` field: which format the file is.
pub const FORMAT: &str = "gantry-hostgpu";

/// The header's `version` field for the schema this module reads and writes.
pub const SCHEMA_VERSION: u64 = 1;

/// The header's `payload` field: how literal bytes are spelled.
const PAYLOAD_ENCODING: &str = "hex";

/// The only pattern generator schema version 1 defines.
const PATTERN_XORSHIFT32: &str = "xorshift32";

/// The deepest nesting a record may have; schema 1 needs three levels.
const MAX_DEPTH: usize = 8;

const APIS: [(Api, &str); 2] = [(Api::Vulkan, "vulkan"), (Api::D3d12, "d3d12")];

const MEMORY: [(MemoryClass, &str); 4] = [
    (MemoryClass::Device, "device"),
    (MemoryClass::Upload, "upload"),
    (MemoryClass::Readback, "readback"),
    (MemoryClass::DeviceHostCoherent, "device_host_coherent"),
];

const STATES: [(ResourceState, &str); 13] = [
    (ResourceState::Undefined, "undefined"),
    (ResourceState::Common, "common"),
    (ResourceState::RenderTarget, "render_target"),
    (ResourceState::DepthStencilRead, "depth_stencil_read"),
    (ResourceState::DepthStencilWrite, "depth_stencil_write"),
    (ResourceState::ShaderResource, "shader_resource"),
    (ResourceState::UnorderedAccess, "unordered_access"),
    (ResourceState::CopySource, "copy_source"),
    (ResourceState::CopyDest, "copy_dest"),
    (ResourceState::VertexBuffer, "vertex_buffer"),
    (ResourceState::IndexBuffer, "index_buffer"),
    (ResourceState::IndirectArgument, "indirect_argument"),
    (ResourceState::Present, "present"),
];

const LIST_KINDS: [(CommandListKind, &str); 4] = [
    (CommandListKind::Graphics, "graphics"),
    (CommandListKind::Compute, "compute"),
    (CommandListKind::Direct, "direct"),
    (CommandListKind::Copy, "copy"),
];

/// [`BufferUsage`]'s flags, in field order.
const USAGE: [&str; 8] = [
    "copy_source",
    "copy_dest",
    "vertex",
    "index",
    "constant",
    "shader_read",
    "unordered_access",
    "indirect",
];

fn usage_flags(usage: BufferUsage) -> [bool; 8] {
    [
        usage.copy_source,
        usage.copy_dest,
        usage.vertex,
        usage.index,
        usage.constant,
        usage.shader_read,
        usage.unordered_access,
        usage.indirect,
    ]
}

fn usage_from(flags: [bool; 8]) -> BufferUsage {
    let [
        copy_source,
        copy_dest,
        vertex,
        index,
        constant,
        shader_read,
        unordered_access,
        indirect,
    ] = flags;
    BufferUsage {
        copy_source,
        copy_dest,
        vertex,
        index,
        constant,
        shader_read,
        unordered_access,
        indirect,
    }
}

fn name_of<T: PartialEq>(table: &[(T, &'static str)], value: &T) -> &'static str {
    table
        .iter()
        .find(|(entry, _)| entry == value)
        .map(|(_, name)| *name)
        .expect("every value of a named enum is in its table")
}

impl Trace {
    /// The trace in canonical JSONL: the header line, one line per operation,
    /// each ended by `\n`.
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        encode_header(&mut out, &self.header);
        for op in &self.ops {
            encode_op(&mut out, op);
        }
        out
    }

    /// Read a JSONL trace and [validate](Trace::validate) it.
    ///
    /// A blank line, a record that is not one this schema defines and an
    /// invalid script are [`TraceError::Malformed`] with the line number; a
    /// header with another version is [`TraceError::UnknownVersion`]; an
    /// empty input is [`TraceError::MissingHeader`].
    pub fn from_jsonl(text: &str) -> Result<Self, TraceError> {
        let mut lines: Vec<&str> = text
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
            .collect();
        if lines.last() == Some(&"") {
            lines.pop();
        }
        let Some((first, rest)) = lines.split_first() else {
            return Err(TraceError::MissingHeader);
        };
        if first.is_empty() {
            return Err(TraceError::MissingHeader);
        }
        let header = decode_header(first)?;
        let mut ops = Vec::with_capacity(rest.len());
        for (index, text) in rest.iter().enumerate() {
            let line = index + 2;
            if text.is_empty() {
                return Err(TraceError::malformed(line, "blank line", ""));
            }
            ops.push(decode_op(line, text)?);
        }
        let trace = Trace { header, ops };
        trace.validate()?;
        Ok(trace)
    }
}

// ── writing ─────────────────────────────────────────────────────────────────

/// One JSON object being written, keys in call order.
struct Obj<'a> {
    out: &'a mut String,
    empty: bool,
}

impl<'a> Obj<'a> {
    fn open(out: &'a mut String) -> Self {
        out.push('{');
        Self { out, empty: true }
    }

    fn key(&mut self, key: &str) -> &mut String {
        if !self.empty {
            self.out.push(',');
        }
        self.empty = false;
        write_string(self.out, key);
        self.out.push(':');
        self.out
    }

    fn num(&mut self, key: &str, value: u64) {
        let out = self.key(key);
        let _ = write!(out, "{value}");
    }

    fn str(&mut self, key: &str, value: &str) {
        write_string(self.key(key), value);
    }

    fn hex(&mut self, key: &str, bytes: &[u8]) {
        let out = self.key(key);
        out.push('"');
        for byte in bytes {
            let _ = write!(out, "{byte:02x}");
        }
        out.push('"');
    }

    fn strs<'s>(&mut self, key: &str, items: impl IntoIterator<Item = &'s str>) {
        let out = self.key(key);
        out.push('[');
        for (index, item) in items.into_iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            write_string(out, item);
        }
        out.push(']');
    }

    fn obj(&mut self, key: &str) -> Obj<'_> {
        Obj::open(self.key(key))
    }

    fn close(self) {
        self.out.push('}');
    }
}

fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn encode_header(out: &mut String, header: &Header) {
    let mut o = Obj::open(out);
    o.str("trace", FORMAT);
    o.num("version", SCHEMA_VERSION);
    o.str("source_api", name_of(&APIS, &header.source_api));
    o.str("payload", PAYLOAD_ENCODING);
    o.strs("requires", header.requires.iter().map(|cap| cap.name()));
    o.close();
    out.push('\n');
}

fn encode_desc(o: &mut Obj<'_>, desc: &BufferDesc) {
    o.num("size", desc.size);
    let flags = usage_flags(desc.usage);
    o.strs(
        "usage",
        USAGE
            .iter()
            .zip(flags)
            .filter(|(_, set)| *set)
            .map(|(name, _)| *name),
    );
    o.str("memory", name_of(&MEMORY, &desc.memory));
    o.str("state", name_of(&STATES, &desc.initial_state));
}

fn encode_outcome<T>(o: &mut Obj<'_>, outcome: &Outcome<T>) {
    match outcome {
        Ok(_) => o.str("outcome", "ok"),
        Err(refusal) => {
            let mut wrapper = o.obj("outcome");
            let mut error = wrapper.obj("error");
            error.str("kind", refusal.kind.name());
            error.str("what", &refusal.what);
            error.close();
            wrapper.close();
        }
    }
}

fn encode_fence_value(o: &mut Obj<'_>, key: &str, value: &Option<FenceValue>) {
    if let Some(value) = value {
        let mut inner = o.obj(key);
        inner.num("fence", u64::from(value.fence));
        inner.num("value", value.value);
        inner.close();
    }
}

fn encode_op(out: &mut String, op: &TraceOp) {
    let mut o = Obj::open(out);
    o.str("op", op.name());
    match op {
        TraceOp::CreateBuffer { desc, outcome } => {
            if let Ok(id) = outcome {
                o.num("id", u64::from(*id));
            }
            encode_desc(&mut o, desc);
            encode_outcome(&mut o, outcome);
        }
        TraceOp::DestroyBuffer { buffer } | TraceOp::Unmap { buffer } => {
            o.num("buffer", u64::from(*buffer));
        }
        TraceOp::BufferDesc { buffer, outcome } => {
            o.num("buffer", u64::from(*buffer));
            encode_outcome(&mut o, outcome);
            if let Ok(desc) = outcome {
                let mut inner = o.obj("desc");
                encode_desc(&mut inner, desc);
                inner.close();
            }
        }
        TraceOp::BufferAddress { buffer, outcome } => {
            o.num("buffer", u64::from(*buffer));
            encode_outcome(&mut o, outcome);
        }
        TraceOp::Map {
            buffer,
            offset,
            size,
            outcome,
        } => {
            o.num("buffer", u64::from(*buffer));
            o.num("offset", *offset);
            o.num("size", *size);
            encode_outcome(&mut o, outcome);
        }
        TraceOp::Write {
            buffer,
            offset,
            data,
            outcome,
        } => {
            o.num("buffer", u64::from(*buffer));
            o.num("offset", *offset);
            match data {
                Payload::Hex(bytes) => o.hex("hex", bytes),
                Payload::Pattern(pattern) => {
                    o.str("pattern", PATTERN_XORSHIFT32);
                    o.num("seed", u64::from(pattern.seed));
                    o.num("len", pattern.len);
                    o.hex("sha256", &sha256(&pattern.bytes()));
                }
            }
            encode_outcome(&mut o, outcome);
        }
        TraceOp::Read {
            buffer,
            offset,
            size,
            outcome,
        } => {
            o.num("buffer", u64::from(*buffer));
            o.num("offset", *offset);
            o.num("size", *size);
            encode_outcome(&mut o, outcome);
            match outcome {
                Ok(Expect::Hex(bytes)) => o.hex("expect_hex", bytes),
                Ok(Expect::Sha256(digest)) => o.hex("expect_sha256", digest),
                Err(_) => {}
            }
        }
        TraceOp::CreateCommandList { kind, outcome } => {
            if let Ok(id) = outcome {
                o.num("id", u64::from(*id));
            }
            o.str("kind", name_of(&LIST_KINDS, kind));
            encode_outcome(&mut o, outcome);
        }
        TraceOp::DestroyCommandList { list } => o.num("list", u64::from(*list)),
        TraceOp::BeginCommandList { list, outcome }
        | TraceOp::EndCommandList { list, outcome }
        | TraceOp::ResetCommandList { list, outcome } => {
            o.num("list", u64::from(*list));
            encode_outcome(&mut o, outcome);
        }
        TraceOp::Barriers {
            list,
            barriers,
            outcome,
        } => {
            o.num("list", u64::from(*list));
            let array = o.key("barriers");
            array.push('[');
            for (index, barrier) in barriers.iter().enumerate() {
                if index > 0 {
                    array.push(',');
                }
                let mut item = Obj::open(&mut *array);
                item.num("buffer", u64::from(barrier.buffer));
                item.str("before", name_of(&STATES, &barrier.before));
                item.str("after", name_of(&STATES, &barrier.after));
                item.close();
            }
            array.push(']');
            encode_outcome(&mut o, outcome);
        }
        TraceOp::CopyBuffer {
            list,
            src,
            src_offset,
            size,
            dst,
            dst_offset,
            outcome,
        } => {
            o.num("list", u64::from(*list));
            o.num("src", u64::from(*src));
            o.num("src_offset", *src_offset);
            o.num("size", *size);
            o.num("dst", u64::from(*dst));
            o.num("dst_offset", *dst_offset);
            encode_outcome(&mut o, outcome);
        }
        TraceOp::CreateFence { initial, outcome } => {
            if let Ok(id) = outcome {
                o.num("id", u64::from(*id));
            }
            o.num("initial", *initial);
            encode_outcome(&mut o, outcome);
        }
        TraceOp::DestroyFence { fence } => o.num("fence", u64::from(*fence)),
        TraceOp::FenceValue { fence, outcome } => {
            o.num("fence", u64::from(*fence));
            encode_outcome(&mut o, outcome);
            if let Ok(value) = outcome {
                o.num("value", *value);
            }
        }
        TraceOp::Submit {
            lists,
            wait,
            signal,
            outcome,
        } => {
            let array = o.key("lists");
            array.push('[');
            for (index, list) in lists.iter().enumerate() {
                if index > 0 {
                    array.push(',');
                }
                let _ = write!(array, "{list}");
            }
            array.push(']');
            encode_fence_value(&mut o, "wait", wait);
            encode_fence_value(&mut o, "signal", signal);
            encode_outcome(&mut o, outcome);
        }
        TraceOp::WaitFence {
            fence,
            value,
            timeout_ns,
            outcome,
        } => {
            o.num("fence", u64::from(*fence));
            o.num("value", *value);
            if let Some(timeout) = timeout_ns {
                o.num("timeout_ns", *timeout);
            }
            encode_outcome(&mut o, outcome);
        }
        TraceOp::WaitIdle { outcome } => encode_outcome(&mut o, outcome),
    }
    o.close();
    out.push('\n');
}

// ── reading ─────────────────────────────────────────────────────────────────

/// One fully parsed JSON object, consumed field by field.
///
/// Every field read is marked; [`Record::finish`] rejects whatever was not
/// read, which is how an unknown field becomes a named error.
struct Record {
    line: usize,
    fields: Vec<(String, Value)>,
    used: Vec<bool>,
}

impl Record {
    fn new(line: usize, fields: Vec<(String, Value)>) -> Self {
        let used = vec![false; fields.len()];
        Self { line, fields, used }
    }

    fn error(&self, what: &'static str, field: &str) -> TraceError {
        TraceError::malformed(self.line, what, field)
    }

    fn take(&mut self, name: &str) -> Option<Value> {
        let index = self.fields.iter().position(|(key, _)| key == name)?;
        self.used[index] = true;
        Some(core::mem::replace(&mut self.fields[index].1, Value::Null))
    }

    fn need(&mut self, name: &str) -> Result<Value, TraceError> {
        self.take(name)
            .ok_or_else(|| self.error("missing field", name))
    }

    fn u64(&mut self, name: &str) -> Result<u64, TraceError> {
        match self.need(name)? {
            Value::Number(value) => Ok(value),
            _ => Err(self.error("field is not an unsigned integer", name)),
        }
    }

    fn opt_u64(&mut self, name: &str) -> Result<Option<u64>, TraceError> {
        match self.take(name) {
            None => Ok(None),
            Some(Value::Number(value)) => Ok(Some(value)),
            Some(_) => Err(self.error("field is not an unsigned integer", name)),
        }
    }

    fn id_of(&self, value: u64, name: &str) -> Result<Logical, TraceError> {
        Logical::try_from(value).map_err(|_| self.error("logical id does not fit u32", name))
    }

    fn id(&mut self, name: &str) -> Result<Logical, TraceError> {
        let value = self.u64(name)?;
        self.id_of(value, name)
    }

    fn opt_id(&mut self, name: &str) -> Result<Option<Logical>, TraceError> {
        match self.opt_u64(name)? {
            Some(value) => self.id_of(value, name).map(Some),
            None => Ok(None),
        }
    }

    fn string_of(&self, value: Value, name: &str) -> Result<String, TraceError> {
        match value {
            Value::String(text) => Ok(text),
            _ => Err(self.error("field is not a string", name)),
        }
    }

    fn str(&mut self, name: &str) -> Result<String, TraceError> {
        let value = self.need(name)?;
        self.string_of(value, name)
    }

    fn named<T: Copy>(
        &mut self,
        name: &str,
        table: &[(T, &'static str)],
        what: &'static str,
    ) -> Result<T, TraceError> {
        let text = self.str(name)?;
        table
            .iter()
            .find(|(_, entry)| *entry == text)
            .map(|(value, _)| *value)
            .ok_or_else(|| self.error(what, name))
    }

    fn array(&mut self, name: &str) -> Result<Vec<Value>, TraceError> {
        match self.need(name)? {
            Value::Array(items) => Ok(items),
            _ => Err(self.error("field is not an array", name)),
        }
    }

    fn record_of(&self, value: Value, name: &str) -> Result<Record, TraceError> {
        match value {
            Value::Object(fields) => Ok(Record::new(self.line, fields)),
            _ => Err(self.error("field is not an object", name)),
        }
    }

    fn object(&mut self, name: &str) -> Result<Record, TraceError> {
        let value = self.need(name)?;
        self.record_of(value, name)
    }

    fn opt_object(&mut self, name: &str) -> Result<Option<Record>, TraceError> {
        match self.take(name) {
            None => Ok(None),
            Some(value) => self.record_of(value, name).map(Some),
        }
    }

    fn hex(&self, value: Value, name: &str) -> Result<Vec<u8>, TraceError> {
        let text = self.string_of(value, name)?;
        decode_hex(&text).ok_or_else(|| self.error("field is not lowercase hex", name))
    }

    fn digest(&self, value: Value, name: &str) -> Result<[u8; 32], TraceError> {
        let bytes = self.hex(value, name)?;
        bytes
            .try_into()
            .map_err(|_| self.error("digest is not 32 bytes", name))
    }

    fn finish(self) -> Result<(), TraceError> {
        match self.used.iter().position(|used| !used) {
            Some(index) => Err(TraceError::malformed(
                self.line,
                "unknown field",
                &self.fields[index].0,
            )),
            None => Ok(()),
        }
    }
}

fn decode_hex(text: &str) -> Option<Vec<u8>> {
    fn nibble(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        }
    }
    let bytes = text.as_bytes();
    if bytes.len() % 2 != 0 {
        return None;
    }
    bytes
        .chunks_exact(2)
        .map(|pair| Some((nibble(pair[0])? << 4) | nibble(pair[1])?))
        .collect()
}

/// Parse one line into its top-level record.
fn record(line: usize, text: &str) -> Result<Record, TraceError> {
    match parse(text) {
        Ok(Value::Object(fields)) => Ok(Record::new(line, fields)),
        Ok(_) => Err(TraceError::malformed(line, "record is not an object", "")),
        Err(what) => Err(TraceError::malformed(line, what, "")),
    }
}

fn decode_header(text: &str) -> Result<Header, TraceError> {
    let mut r = record(1, text)?;
    if r.str("trace")? != FORMAT {
        return Err(r.error("not a gantry-hostgpu trace", "trace"));
    }
    // The version decides every other field, so it is checked before them:
    // a later version's header is an unknown version, not an unknown field.
    let version = r.u64("version")?;
    if version != SCHEMA_VERSION {
        return Err(TraceError::UnknownVersion { version });
    }
    let source_api = r.named("source_api", &APIS, "unknown source api")?;
    if r.str("payload")? != PAYLOAD_ENCODING {
        return Err(r.error("unknown payload encoding", "payload"));
    }
    let mut requires = Vec::new();
    for item in r.array("requires")? {
        let name = r.string_of(item, "requires")?;
        let capability = Capability::from_name(&name)
            .ok_or_else(|| r.error("unknown capability", "requires"))?;
        requires.push(capability);
    }
    r.finish()?;
    Ok(Header {
        source_api,
        requires,
    })
}

fn decode_desc(r: &mut Record) -> Result<BufferDesc, TraceError> {
    let size = r.u64("size")?;
    let mut flags = [false; 8];
    for item in r.array("usage")? {
        let name = r.string_of(item, "usage")?;
        let index = USAGE
            .iter()
            .position(|flag| *flag == name)
            .ok_or_else(|| r.error("unknown usage flag", "usage"))?;
        if core::mem::replace(&mut flags[index], true) {
            return Err(r.error("usage flag is repeated", "usage"));
        }
    }
    let memory = r.named("memory", &MEMORY, "unknown memory class")?;
    let initial_state = r.named("state", &STATES, "unknown resource state")?;
    Ok(BufferDesc {
        size,
        usage: usage_from(flags),
        memory,
        initial_state,
    })
}

fn decode_outcome(r: &mut Record) -> Result<Outcome<()>, TraceError> {
    match r.need("outcome")? {
        Value::String(text) if text == "ok" => Ok(Ok(())),
        Value::Object(fields) => {
            let mut wrapper = Record::new(r.line, fields);
            let mut error = wrapper.object("error")?;
            let kind = error.str("kind")?;
            let kind = ErrorKind::from_name(&kind)
                .ok_or_else(|| error.error("unknown error kind", "kind"))?;
            let what = error.str("what")?;
            error.finish()?;
            wrapper.finish()?;
            Ok(Err(Refusal { kind, what }))
        }
        _ => Err(r.error("outcome is neither \"ok\" nor an error", "outcome")),
    }
}

/// A creating operation's outcome: `ok` with an `id`, or a refusal without.
fn decode_created(r: &mut Record) -> Result<Outcome<Logical>, TraceError> {
    let id = r.opt_id("id")?;
    match (decode_outcome(r)?, id) {
        (Ok(()), Some(id)) => Ok(Ok(id)),
        (Ok(()), None) => Err(r.error("a successful create needs an id", "id")),
        (Err(refusal), None) => Ok(Err(refusal)),
        (Err(_), Some(_)) => Err(r.error("a refused create has no id", "id")),
    }
}

/// An outcome whose success carries a value read by `value`.
fn decode_valued<T>(
    r: &mut Record,
    value: impl FnOnce(&mut Record) -> Result<T, TraceError>,
) -> Result<Outcome<T>, TraceError> {
    match decode_outcome(r)? {
        Ok(()) => value(r).map(Ok),
        Err(refusal) => Ok(Err(refusal)),
    }
}

fn decode_payload(r: &mut Record) -> Result<Payload, TraceError> {
    match (r.take("hex"), r.take("pattern")) {
        (Some(hex), None) => Ok(Payload::Hex(r.hex(hex, "hex")?)),
        (None, Some(kind)) => {
            if r.string_of(kind, "pattern")? != PATTERN_XORSHIFT32 {
                return Err(r.error("unknown pattern", "pattern"));
            }
            let seed = r.u64("seed")?;
            let seed = u32::try_from(seed)
                .map_err(|_| r.error("pattern seed does not fit u32", "seed"))?;
            let len = r.u64("len")?;
            if len > MAX_PAYLOAD_BYTES {
                return Err(r.error("payload is too large", "len"));
            }
            let digest = r.need("sha256")?;
            let digest = r.digest(digest, "sha256")?;
            let pattern = Pattern::xorshift32(seed, len);
            if sha256(&pattern.bytes()) != digest {
                return Err(r.error("pattern digest does not match its bytes", "sha256"));
            }
            Ok(Payload::Pattern(pattern))
        }
        (None, None) => Err(r.error("a write needs hex or a pattern", "hex")),
        (Some(_), Some(_)) => Err(r.error("a write has one payload", "pattern")),
    }
}

fn decode_expect(r: &mut Record) -> Result<Expect, TraceError> {
    match (r.take("expect_hex"), r.take("expect_sha256")) {
        (Some(hex), None) => Ok(Expect::Hex(r.hex(hex, "expect_hex")?)),
        (None, Some(digest)) => Ok(Expect::Sha256(r.digest(digest, "expect_sha256")?)),
        (None, None) => Err(r.error(
            "a successful read needs expect_hex or expect_sha256",
            "expect_hex",
        )),
        (Some(_), Some(_)) => Err(r.error("a read has one expectation", "expect_sha256")),
    }
}

fn decode_fence_value(r: &mut Record, name: &str) -> Result<Option<FenceValue>, TraceError> {
    let Some(mut inner) = r.opt_object(name)? else {
        return Ok(None);
    };
    let fence = inner.id("fence")?;
    let value = inner.u64("value")?;
    inner.finish()?;
    Ok(Some(FenceValue { fence, value }))
}

fn decode_op(line: usize, text: &str) -> Result<TraceOp, TraceError> {
    let mut r = record(line, text)?;
    let name = r.str("op")?;
    let op = match name.as_str() {
        "create_buffer" => TraceOp::CreateBuffer {
            desc: decode_desc(&mut r)?,
            outcome: decode_created(&mut r)?,
        },
        "destroy_buffer" => TraceOp::DestroyBuffer {
            buffer: r.id("buffer")?,
        },
        "buffer_desc" => TraceOp::BufferDesc {
            buffer: r.id("buffer")?,
            outcome: decode_valued(&mut r, |r| {
                let mut desc = r.object("desc")?;
                let decoded = decode_desc(&mut desc)?;
                desc.finish()?;
                Ok(decoded)
            })?,
        },
        "buffer_address" => TraceOp::BufferAddress {
            buffer: r.id("buffer")?,
            outcome: decode_outcome(&mut r)?,
        },
        "map_buffer" => TraceOp::Map {
            buffer: r.id("buffer")?,
            offset: r.u64("offset")?,
            size: r.u64("size")?,
            outcome: decode_outcome(&mut r)?,
        },
        "write" => TraceOp::Write {
            buffer: r.id("buffer")?,
            offset: r.u64("offset")?,
            data: decode_payload(&mut r)?,
            outcome: decode_outcome(&mut r)?,
        },
        "read" => TraceOp::Read {
            buffer: r.id("buffer")?,
            offset: r.u64("offset")?,
            size: r.u64("size")?,
            outcome: decode_valued(&mut r, decode_expect)?,
        },
        "unmap_buffer" => TraceOp::Unmap {
            buffer: r.id("buffer")?,
        },
        "create_command_list" => TraceOp::CreateCommandList {
            kind: r.named("kind", &LIST_KINDS, "unknown command list kind")?,
            outcome: decode_created(&mut r)?,
        },
        "destroy_command_list" => TraceOp::DestroyCommandList {
            list: r.id("list")?,
        },
        "begin_command_list" => TraceOp::BeginCommandList {
            list: r.id("list")?,
            outcome: decode_outcome(&mut r)?,
        },
        "end_command_list" => TraceOp::EndCommandList {
            list: r.id("list")?,
            outcome: decode_outcome(&mut r)?,
        },
        "reset_command_list" => TraceOp::ResetCommandList {
            list: r.id("list")?,
            outcome: decode_outcome(&mut r)?,
        },
        "barriers" => {
            let list = r.id("list")?;
            let mut barriers = Vec::new();
            for item in r.array("barriers")? {
                let mut barrier = r.record_of(item, "barriers")?;
                barriers.push(BufferBarrier {
                    buffer: barrier.id("buffer")?,
                    before: barrier.named("before", &STATES, "unknown resource state")?,
                    after: barrier.named("after", &STATES, "unknown resource state")?,
                });
                barrier.finish()?;
            }
            TraceOp::Barriers {
                list,
                barriers,
                outcome: decode_outcome(&mut r)?,
            }
        }
        "copy_buffer" => TraceOp::CopyBuffer {
            list: r.id("list")?,
            src: r.id("src")?,
            src_offset: r.u64("src_offset")?,
            size: r.u64("size")?,
            dst: r.id("dst")?,
            dst_offset: r.u64("dst_offset")?,
            outcome: decode_outcome(&mut r)?,
        },
        "create_fence" => TraceOp::CreateFence {
            initial: r.u64("initial")?,
            outcome: decode_created(&mut r)?,
        },
        "destroy_fence" => TraceOp::DestroyFence {
            fence: r.id("fence")?,
        },
        "fence_value" => TraceOp::FenceValue {
            fence: r.id("fence")?,
            outcome: decode_valued(&mut r, |r| r.u64("value"))?,
        },
        "submit" => {
            let mut lists = Vec::new();
            for item in r.array("lists")? {
                match item {
                    Value::Number(value) => lists.push(r.id_of(value, "lists")?),
                    _ => return Err(r.error("field is not an unsigned integer", "lists")),
                }
            }
            TraceOp::Submit {
                lists,
                wait: decode_fence_value(&mut r, "wait")?,
                signal: decode_fence_value(&mut r, "signal")?,
                outcome: decode_outcome(&mut r)?,
            }
        }
        "wait_fence" => TraceOp::WaitFence {
            fence: r.id("fence")?,
            value: r.u64("value")?,
            timeout_ns: r.opt_u64("timeout_ns")?,
            outcome: decode_outcome(&mut r)?,
        },
        "wait_idle" => TraceOp::WaitIdle {
            outcome: decode_outcome(&mut r)?,
        },
        _ => return Err(r.error("unknown op", "op")),
    };
    r.finish()?;
    Ok(op)
}

// ── JSON ────────────────────────────────────────────────────────────────────

/// A parsed JSON value of the subset the schema uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Value {
    Null,
    Bool(bool),
    Number(u64),
    String(String),
    Array(Vec<Value>),
    /// Fields in input order; the parser refuses duplicate keys.
    Object(Vec<(String, Value)>),
}

/// Parse one JSON value that spans the whole of `text`.
pub(super) fn parse(text: &str) -> Result<Value, &'static str> {
    let mut parser = Parser {
        text: text.as_bytes(),
        at: 0,
    };
    let value = parser.value(0)?;
    parser.skip_whitespace();
    if parser.at != parser.text.len() {
        return Err("trailing characters after the record");
    }
    Ok(value)
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        let found = self.peek() == Some(byte);
        if found {
            self.at += 1;
        }
        found
    }

    fn skip_whitespace(&mut self) {
        while let Some(b' ' | b'\t' | b'\r' | b'\n') = self.peek() {
            self.at += 1;
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, &'static str> {
        if depth > MAX_DEPTH {
            return Err("record nests too deeply");
        }
        self.skip_whitespace();
        match self.peek() {
            None => Err("unexpected end of record"),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Value::String),
            Some(b'0'..=b'9') => self.number(),
            Some(b'-') => Err("number is not an unsigned integer"),
            Some(b't') => self.literal("true", Value::Bool(true)),
            Some(b'f') => self.literal("false", Value::Bool(false)),
            Some(b'n') => self.literal("null", Value::Null),
            Some(_) => Err("unexpected character"),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, &'static str> {
        self.at += 1;
        let mut fields: Vec<(String, Value)> = Vec::new();
        self.skip_whitespace();
        if self.eat(b'}') {
            return Ok(Value::Object(fields));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                return Err("object key is not a string");
            }
            let key = self.string()?;
            if fields.iter().any(|(existing, _)| *existing == key) {
                return Err("duplicate field");
            }
            self.skip_whitespace();
            if !self.eat(b':') {
                return Err("expected ':' after an object key");
            }
            let value = self.value(depth + 1)?;
            fields.push((key, value));
            self.skip_whitespace();
            if self.eat(b'}') {
                return Ok(Value::Object(fields));
            }
            if !self.eat(b',') {
                return Err("expected ',' or '}' in an object");
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, &'static str> {
        self.at += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.eat(b']') {
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.skip_whitespace();
            if self.eat(b']') {
                return Ok(Value::Array(items));
            }
            if !self.eat(b',') {
                return Err("expected ',' or ']' in an array");
            }
        }
    }

    fn number(&mut self) -> Result<Value, &'static str> {
        let start = self.at;
        while let Some(b'0'..=b'9') = self.peek() {
            self.at += 1;
        }
        if let Some(b'.' | b'e' | b'E') = self.peek() {
            return Err("number is not an unsigned integer");
        }
        let digits = &self.text[start..self.at];
        if digits.len() > 1 && digits[0] == b'0' {
            return Err("number has a leading zero");
        }
        let mut value: u64 = 0;
        for digit in digits {
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add(u64::from(digit - b'0')))
                .ok_or("number does not fit u64")?;
        }
        Ok(Value::Number(value))
    }

    fn literal(&mut self, word: &str, value: Value) -> Result<Value, &'static str> {
        if self.text[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            Err("unexpected character")
        }
    }

    fn string(&mut self) -> Result<String, &'static str> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while let Some(byte) = self.peek() {
                if byte == b'"' || byte == b'\\' || byte < 0x20 {
                    break;
                }
                self.at += 1;
            }
            // The run stops at an ASCII byte or the end, so it is whole UTF-8
            // characters of the input `&str`.
            out.push_str(
                core::str::from_utf8(&self.text[start..self.at]).map_err(|_| "invalid UTF-8")?,
            );
            match self.peek() {
                None => return Err("unterminated string"),
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    self.escape(&mut out)?;
                }
                Some(_) => return Err("control character in a string"),
            }
        }
    }

    fn escape(&mut self, out: &mut String) -> Result<(), &'static str> {
        let Some(byte) = self.peek() else {
            return Err("unterminated string");
        };
        self.at += 1;
        let c = match byte {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let first = self.hex4()?;
                let code = if (0xd800..0xdc00).contains(&first) {
                    if !(self.eat(b'\\') && self.eat(b'u')) {
                        return Err("unpaired surrogate in a string");
                    }
                    let second = self.hex4()?;
                    if !(0xdc00..0xe000).contains(&second) {
                        return Err("unpaired surrogate in a string");
                    }
                    0x1_0000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                } else {
                    first
                };
                char::from_u32(code).ok_or("unpaired surrogate in a string")?
            }
            _ => return Err("unknown escape in a string"),
        };
        out.push(c);
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, &'static str> {
        let digits = self
            .text
            .get(self.at..self.at + 4)
            .ok_or("short \\u escape in a string")?;
        let mut value = 0;
        for digit in digits {
            let nibble = (*digit as char)
                .to_digit(16)
                .ok_or("short \\u escape in a string")?;
            value = (value << 4) | nibble;
        }
        self.at += 4;
        Ok(value)
    }
}
