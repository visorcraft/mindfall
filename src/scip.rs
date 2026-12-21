use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use mongreldb_core::query::{Condition, Query};
use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::schema::{mem_col, MEMORIES_TABLE};
use crate::store::{MemoryRecord, MindfallStore};

/// Resource limits for pure-Rust SCIP protobuf decoding (Codex R9 P2-02).
pub const MAX_SCIP_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SCIP_DOCS: usize = 100_000;
const MAX_SCIP_OCCURRENCES: usize = 2_000_000;
const MAX_SCIP_SYMBOLS: usize = 500_000;
const MAX_SCIP_STRING_BYTES: usize = 65_536;
const MAX_SCIP_DOC_STRINGS_PER_SYMBOL: usize = 64;
const MAX_SCIP_DOC_BYTES_TOTAL: usize = 8 * 1024 * 1024;
const MAX_SCIP_RELATIONSHIPS_TOTAL: usize = 200_000;
const MAX_PROTO_FIELD_NUMBER: u64 = (1 << 29) - 1;

/// Edge kinds owned and bi-temporally reconciled by SCIP import.
///
/// Structural sync (`defines`, `parent_of`, `imports`) and historical
/// `supersedes` edges are never modified by SCIP import.
pub const SCIP_EDGE_KINDS: [&str; 6] = [
    "calls",
    "references",
    "implements",
    "type_of",
    "scip_imports",
    "enclosed_by",
];

const MAX_PROTO_NESTING_DEPTH: usize = 16;

// SCIP SymbolRole bitflags (from sourcegraph/scip scip.proto).
pub const SCIP_ROLE_DEFINITION: i32 = 0x1;
pub const SCIP_ROLE_IMPORT: i32 = 0x2;

// SCIP SyntaxKind values used for call classification.
const SCIP_SYNTAX_IDENTIFIER_FUNCTION: i32 = 15;
const SCIP_SYNTAX_IDENTIFIER_MACRO: i32 = 17;

/// Decoded subset of a SCIP `Index` protobuf message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipIndex {
    pub project_root: String,
    pub tool_name: String,
    pub tool_version: String,
    pub documents: Vec<ScipDocument>,
    pub external_symbols: Vec<ScipSymbolInfo>,
}

/// Decoded subset of a SCIP `Document` protobuf message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipDocument {
    pub relative_path: String,
    pub language: String,
    pub occurrences: Vec<ScipOccurrence>,
    pub symbols: Vec<ScipSymbolInfo>,
}

/// Decoded subset of a SCIP `Occurrence` protobuf message.
///
/// Line numbers follow the SCIP specification (0-based inclusive).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipOccurrence {
    pub start_line: i32,
    pub end_line: i32,
    pub symbol: String,
    pub symbol_roles: i32,
    pub syntax_kind: i32,
}

/// Decoded subset of a SCIP `SymbolInformation` protobuf message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipSymbolInfo {
    pub symbol: String,
    pub display_name: String,
    pub documentation: Vec<String>,
    pub relationships: Vec<ScipRelationship>,
    pub enclosing_symbol: String,
}

/// Decoded subset of a SCIP `Relationship` protobuf message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipRelationship {
    pub symbol: String,
    pub is_reference: bool,
    pub is_implementation: bool,
    pub is_type_definition: bool,
    pub is_definition: bool,
}

/// Summary report returned after importing a SCIP index into `memory_edges`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipImportReport {
    pub tool_name: String,
    pub tool_version: String,
    pub documents_parsed: usize,
    pub definitions_mapped: usize,
    pub occurrences_scanned: usize,
    pub edges_added: usize,
    pub edges_unchanged: usize,
    pub edges_closed: usize,
    pub unresolved_symbols: usize,
}

// ============================================================================
// Bounds-checked pure-Rust Protobuf wire reader & encoder
// ============================================================================

struct PbReader<'a> {
    buf: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> PbReader<'a> {
    fn new(buf: &'a [u8], depth: usize) -> Result<Self> {
        if depth > MAX_PROTO_NESTING_DEPTH {
            return Err(MindfallError::Validation(format!(
                "SCIP protobuf nesting depth exceeded {MAX_PROTO_NESTING_DEPTH}"
            )));
        }
        Ok(Self { buf, pos: 0, depth })
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            if self.pos >= self.buf.len() {
                return Err(MindfallError::Validation(
                    "SCIP protobuf truncated varint".into(),
                ));
            }
            if shift >= 64 {
                return Err(MindfallError::Validation(
                    "SCIP protobuf varint overflow (>= 64 bits)".into(),
                ));
            }
            let byte = self.buf[self.pos];
            self.pos += 1;
            let payload = u64::from(byte & 0x7F);
            if shift == 63 && payload > 1 {
                return Err(MindfallError::Validation(
                    "SCIP protobuf varint exceeds u64 range".into(),
                ));
            }
            result |= payload << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }

    fn read_tag(&mut self) -> Result<(u32, u32)> {
        let raw = self.read_varint()?;
        let field_u64 = raw >> 3;
        let wire_type = (raw & 0x7) as u32;
        if field_u64 == 0 || field_u64 > MAX_PROTO_FIELD_NUMBER {
            return Err(MindfallError::Validation(format!(
                "SCIP protobuf invalid field number {field_u64}"
            )));
        }
        Ok((field_u64 as u32, wire_type))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8]> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| MindfallError::Validation("SCIP protobuf length overflow".into()))?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| MindfallError::Validation("SCIP protobuf length overflow".into()))?;
        if end > self.buf.len() {
            return Err(MindfallError::Validation(format!(
                "SCIP protobuf truncated length-delimited field (need {len} bytes, have {})",
                self.buf.len() - self.pos
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<String> {
        let bytes = self.read_bytes()?;
        if bytes.len() > MAX_SCIP_STRING_BYTES {
            return Err(MindfallError::Validation(format!(
                "SCIP protobuf string exceeds limit ({} > {MAX_SCIP_STRING_BYTES})",
                bytes.len()
            )));
        }
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| MindfallError::Validation(format!("SCIP protobuf invalid UTF-8: {e}")))
    }

    fn read_packed_varints(&mut self) -> Result<Vec<i32>> {
        let raw = self.read_bytes()?;
        let mut sub = PbReader::new(raw, self.depth + 1)?;
        let mut out = Vec::new();
        while !sub.is_eof() {
            let v = sub.read_varint()?;
            let iv = i32::try_from(v).map_err(|_| {
                MindfallError::Validation(format!("SCIP range element out of i32 range: {v}"))
            })?;
            out.push(iv);
            if out.len() > 8 {
                return Err(MindfallError::Validation(
                    "SCIP occurrence range has too many elements".into(),
                ));
            }
        }
        Ok(out)
    }

    fn skip_field(&mut self, wire_type: u32) -> Result<()> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            1 => {
                let end = self.pos.checked_add(8).ok_or_else(|| {
                    MindfallError::Validation("SCIP protobuf fixed64 overflow".into())
                })?;
                if end > self.buf.len() {
                    return Err(MindfallError::Validation(
                        "SCIP protobuf truncated fixed64".into(),
                    ));
                }
                self.pos = end;
                Ok(())
            }
            2 => {
                let _ = self.read_bytes()?;
                Ok(())
            }
            5 => {
                let end = self.pos.checked_add(4).ok_or_else(|| {
                    MindfallError::Validation("SCIP protobuf fixed32 overflow".into())
                })?;
                if end > self.buf.len() {
                    return Err(MindfallError::Validation(
                        "SCIP protobuf truncated fixed32".into(),
                    ));
                }
                self.pos = end;
                Ok(())
            }
            other => Err(MindfallError::Validation(format!(
                "SCIP protobuf unsupported wire type {other}"
            ))),
        }
    }
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn encode_tag(field_number: u32, wire_type: u32, out: &mut Vec<u8>) {
    encode_varint((u64::from(field_number) << 3) | u64::from(wire_type), out);
}

fn encode_bytes(field_number: u32, data: &[u8], out: &mut Vec<u8>) {
    encode_tag(field_number, 2, out);
    encode_varint(data.len() as u64, out);
    out.extend_from_slice(data);
}

fn encode_string(field_number: u32, s: &str, out: &mut Vec<u8>) {
    if !s.is_empty() {
        encode_bytes(field_number, s.as_bytes(), out);
    }
}

fn encode_varint_field(field_number: u32, v: u64, out: &mut Vec<u8>) {
    if v != 0 {
        encode_tag(field_number, 0, out);
        encode_varint(v, out);
    }
}

fn encode_bool_field(field_number: u32, v: bool, out: &mut Vec<u8>) {
    if v {
        encode_tag(field_number, 0, out);
        out.push(1);
    }
}

/// Decode a binary SCIP protobuf `Index` payload into `ScipIndex`.
pub fn decode_scip_index(bytes: &[u8]) -> Result<ScipIndex> {
    if (bytes.len() as u64) > MAX_SCIP_FILE_BYTES {
        return Err(MindfallError::Validation(format!(
            "SCIP payload exceeds {MAX_SCIP_FILE_BYTES} bytes (got {})",
            bytes.len()
        )));
    }
    let mut r = PbReader::new(bytes, 0)?;
    let mut index = ScipIndex::default();
    let mut total_occ = 0usize;
    let mut total_syms = 0usize;
    let mut total_doc_bytes = 0usize;
    let mut total_rels = 0usize;
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => {
                let raw = r.read_bytes()?;
                decode_metadata(raw, r.depth + 1, &mut index)?;
            }
            (2, 2) => {
                if index.documents.len() >= MAX_SCIP_DOCS {
                    return Err(MindfallError::Validation(format!(
                        "SCIP document count exceeds {MAX_SCIP_DOCS}"
                    )));
                }
                let raw = r.read_bytes()?;
                let doc = decode_document(
                    raw,
                    r.depth + 1,
                    &mut total_occ,
                    &mut total_syms,
                    &mut total_doc_bytes,
                    &mut total_rels,
                )?;
                index.documents.push(doc);
            }
            (3, 2) => {
                total_syms = total_syms.saturating_add(1);
                if total_syms > MAX_SCIP_SYMBOLS {
                    return Err(MindfallError::Validation(format!(
                        "SCIP symbol count exceeds {MAX_SCIP_SYMBOLS}"
                    )));
                }
                let raw = r.read_bytes()?;
                index.external_symbols.push(decode_symbol_info(
                    raw,
                    r.depth + 1,
                    &mut total_doc_bytes,
                    &mut total_rels,
                )?);
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(index)
}

fn decode_metadata(bytes: &[u8], depth: usize, out: &mut ScipIndex) -> Result<()> {
    let mut r = PbReader::new(bytes, depth)?;
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (2, 2) => {
                let raw = r.read_bytes()?;
                decode_tool_info(raw, r.depth + 1, out)?;
            }
            (3, 2) => out.project_root = r.read_string()?,
            _ => r.skip_field(wt)?,
        }
    }
    Ok(())
}

fn decode_tool_info(bytes: &[u8], depth: usize, out: &mut ScipIndex) -> Result<()> {
    let mut r = PbReader::new(bytes, depth)?;
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => out.tool_name = r.read_string()?,
            (2, 2) => out.tool_version = r.read_string()?,
            _ => r.skip_field(wt)?,
        }
    }
    Ok(())
}

fn decode_document(
    bytes: &[u8],
    depth: usize,
    total_occ: &mut usize,
    total_syms: &mut usize,
    total_doc_bytes: &mut usize,
    total_rels: &mut usize,
) -> Result<ScipDocument> {
    let mut r = PbReader::new(bytes, depth)?;
    let mut doc = ScipDocument::default();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => doc.relative_path = r.read_string()?,
            (2, 2) => {
                // P2-08: Enforce global occurrence budget BEFORE allocating/pushing each item.
                *total_occ = total_occ.saturating_add(1);
                if *total_occ > MAX_SCIP_OCCURRENCES {
                    return Err(MindfallError::Validation(format!(
                        "SCIP occurrence count exceeds {MAX_SCIP_OCCURRENCES}"
                    )));
                }
                let raw = r.read_bytes()?;
                doc.occurrences.push(decode_occurrence(raw, r.depth + 1)?);
            }
            (3, 2) => {
                // P2-08: Enforce global symbol budget BEFORE allocating/pushing each item.
                *total_syms = total_syms.saturating_add(1);
                if *total_syms > MAX_SCIP_SYMBOLS {
                    return Err(MindfallError::Validation(format!(
                        "SCIP symbol count exceeds {MAX_SCIP_SYMBOLS}"
                    )));
                }
                let raw = r.read_bytes()?;
                doc.symbols.push(decode_symbol_info(
                    raw,
                    r.depth + 1,
                    total_doc_bytes,
                    total_rels,
                )?);
            }
            (4, 2) => doc.language = r.read_string()?,
            _ => r.skip_field(wt)?,
        }
    }
    Ok(doc)
}

fn decode_single_line_range(bytes: &[u8], depth: usize) -> Result<(i32, i32)> {
    let mut r = PbReader::new(bytes, depth)?;
    let mut line: i32 = 0;
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 0) => {
                let v = r.read_varint()?;
                line = i32::try_from(v).map_err(|_| {
                    MindfallError::Validation(format!("SCIP single_line_range.line overflow: {v}"))
                })?;
            }
            _ => r.skip_field(wt)?,
        }
    }
    if line < 0 {
        return Err(MindfallError::Validation(format!(
            "SCIP single_line_range.line must be >= 0 (got {line})"
        )));
    }
    Ok((line, line))
}

fn decode_multi_line_range(bytes: &[u8], depth: usize) -> Result<(i32, i32)> {
    let mut r = PbReader::new(bytes, depth)?;
    let mut start_line: i32 = 0;
    let mut end_line: i32 = 0;
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 0) => {
                let v = r.read_varint()?;
                start_line = i32::try_from(v).map_err(|_| {
                    MindfallError::Validation(format!(
                        "SCIP multi_line_range.start_line overflow: {v}"
                    ))
                })?;
            }
            (3, 0) => {
                let v = r.read_varint()?;
                end_line = i32::try_from(v).map_err(|_| {
                    MindfallError::Validation(format!(
                        "SCIP multi_line_range.end_line overflow: {v}"
                    ))
                })?;
            }
            _ => r.skip_field(wt)?,
        }
    }
    if start_line < 0 || end_line < start_line {
        return Err(MindfallError::Validation(format!(
            "SCIP multi_line_range invalid lines ({start_line}..={end_line})"
        )));
    }
    Ok((start_line, end_line))
}

fn decode_occurrence(bytes: &[u8], depth: usize) -> Result<ScipOccurrence> {
    let mut r = PbReader::new(bytes, depth)?;
    let mut occ = ScipOccurrence::default();
    let mut deprecated_range: Vec<i32> = Vec::new();
    let mut typed_range: Option<(i32, i32)> = None;

    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => deprecated_range.extend(r.read_packed_varints()?),
            (1, 0) => {
                let v = r.read_varint()?;
                let iv = i32::try_from(v).map_err(|_| {
                    MindfallError::Validation(format!("SCIP range element overflow: {v}"))
                })?;
                deprecated_range.push(iv);
            }
            (2, 2) => occ.symbol = r.read_string()?,
            (3, 0) => occ.symbol_roles = r.read_varint()? as i32,
            (5, 0) => occ.syntax_kind = r.read_varint()? as i32,
            (8, 2) => {
                let raw = r.read_bytes()?;
                typed_range = Some(decode_single_line_range(raw, r.depth + 1)?);
            }
            (9, 2) => {
                let raw = r.read_bytes()?;
                typed_range = Some(decode_multi_line_range(raw, r.depth + 1)?);
            }
            _ => r.skip_field(wt)?,
        }
    }

    // Per scip.proto, typed_range (fields 8/9) takes precedence over deprecated range (field 1).
    if let Some((sl, el)) = typed_range {
        occ.start_line = sl;
        occ.end_line = el;
    } else if deprecated_range.is_empty() {
        // P2-09: Refuse missing ranges instead of silently attaching occurrences to line 0.
        return Err(MindfallError::Validation(
            "SCIP occurrence missing range (neither typed single/multi-line nor deprecated range)"
                .into(),
        ));
    } else if deprecated_range.len() == 3 {
        if deprecated_range[0] < 0 {
            return Err(MindfallError::Validation(format!(
                "SCIP range start line must be >= 0 (got {})",
                deprecated_range[0]
            )));
        }
        occ.start_line = deprecated_range[0];
        occ.end_line = deprecated_range[0];
    } else if deprecated_range.len() == 4 {
        let (sl, el) = (deprecated_range[0], deprecated_range[2]);
        if sl < 0 || el < sl {
            return Err(MindfallError::Validation(format!(
                "SCIP 4-elem range invalid lines ({sl}..={el})"
            )));
        }
        occ.start_line = sl;
        occ.end_line = el;
    } else {
        return Err(MindfallError::Validation(format!(
            "SCIP deprecated range must have 3 or 4 elements (got {})",
            deprecated_range.len()
        )));
    }
    Ok(occ)
}

fn decode_symbol_info(
    bytes: &[u8],
    depth: usize,
    total_doc_bytes: &mut usize,
    total_rels: &mut usize,
) -> Result<ScipSymbolInfo> {
    let mut r = PbReader::new(bytes, depth)?;
    let mut info = ScipSymbolInfo::default();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => info.symbol = r.read_string()?,
            (3, 2) => {
                // Codex R11 P2-02: bound per-symbol documentation count and global doc bytes.
                if info.documentation.len() >= MAX_SCIP_DOC_STRINGS_PER_SYMBOL {
                    return Err(MindfallError::Validation(format!(
                        "SCIP symbol documentation entries exceed {MAX_SCIP_DOC_STRINGS_PER_SYMBOL}"
                    )));
                }
                let doc_str = r.read_string()?;
                *total_doc_bytes = total_doc_bytes.saturating_add(doc_str.len());
                if *total_doc_bytes > MAX_SCIP_DOC_BYTES_TOTAL {
                    return Err(MindfallError::Validation(format!(
                        "SCIP total documentation bytes exceed {MAX_SCIP_DOC_BYTES_TOTAL}"
                    )));
                }
                info.documentation.push(doc_str);
            }
            (4, 2) => {
                // Codex R11 P2-02: bound global relationship count.
                *total_rels = total_rels.saturating_add(1);
                if *total_rels > MAX_SCIP_RELATIONSHIPS_TOTAL {
                    return Err(MindfallError::Validation(format!(
                        "SCIP total relationship count exceeds {MAX_SCIP_RELATIONSHIPS_TOTAL}"
                    )));
                }
                let raw = r.read_bytes()?;
                info.relationships
                    .push(decode_relationship(raw, r.depth + 1)?);
            }
            (6, 2) => info.display_name = r.read_string()?,
            (8, 2) => info.enclosing_symbol = r.read_string()?,
            _ => r.skip_field(wt)?,
        }
    }
    Ok(info)
}

fn decode_relationship(bytes: &[u8], depth: usize) -> Result<ScipRelationship> {
    let mut r = PbReader::new(bytes, depth)?;
    let mut rel = ScipRelationship::default();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => rel.symbol = r.read_string()?,
            (2, 0) => rel.is_reference = r.read_varint()? != 0,
            (3, 0) => rel.is_implementation = r.read_varint()? != 0,
            (4, 0) => rel.is_type_definition = r.read_varint()? != 0,
            (5, 0) => rel.is_definition = r.read_varint()? != 0,
            _ => r.skip_field(wt)?,
        }
    }
    Ok(rel)
}

/// Encode a `ScipIndex` into valid binary SCIP protobuf bytes (using `SingleLineRange`/`MultiLineRange`).
pub fn encode_scip_index(index: &ScipIndex) -> Vec<u8> {
    let mut out = Vec::new();

    if !index.project_root.is_empty()
        || !index.tool_name.is_empty()
        || !index.tool_version.is_empty()
    {
        let mut meta = Vec::new();
        if !index.tool_name.is_empty() || !index.tool_version.is_empty() {
            let mut tool = Vec::new();
            encode_string(1, &index.tool_name, &mut tool);
            encode_string(2, &index.tool_version, &mut tool);
            encode_bytes(2, &tool, &mut meta);
        }
        encode_string(3, &index.project_root, &mut meta);
        encode_bytes(1, &meta, &mut out);
    }

    for doc in &index.documents {
        let mut dbuf = Vec::new();
        encode_string(1, &doc.relative_path, &mut dbuf);
        encode_string(4, &doc.language, &mut dbuf);
        for occ in &doc.occurrences {
            let mut obuf = Vec::new();
            if occ.start_line == occ.end_line {
                let mut sbuf = Vec::new();
                encode_varint_field(1, occ.start_line as u64, &mut sbuf);
                encode_bytes(8, &sbuf, &mut obuf);
            } else {
                let mut mbuf = Vec::new();
                encode_varint_field(1, occ.start_line as u64, &mut mbuf);
                encode_varint_field(3, occ.end_line as u64, &mut mbuf);
                encode_bytes(9, &mbuf, &mut obuf);
            }
            encode_string(2, &occ.symbol, &mut obuf);
            encode_varint_field(3, occ.symbol_roles as u64, &mut obuf);
            encode_varint_field(5, occ.syntax_kind as u64, &mut obuf);
            encode_bytes(2, &obuf, &mut dbuf);
        }
        for sym in &doc.symbols {
            encode_bytes(3, &encode_symbol_info(sym), &mut dbuf);
        }
        encode_bytes(2, &dbuf, &mut out);
    }

    for sym in &index.external_symbols {
        encode_bytes(3, &encode_symbol_info(sym), &mut out);
    }

    out
}

fn encode_symbol_info(info: &ScipSymbolInfo) -> Vec<u8> {
    let mut sbuf = Vec::new();
    encode_string(1, &info.symbol, &mut sbuf);
    for doc in &info.documentation {
        encode_string(3, doc, &mut sbuf);
    }
    for rel in &info.relationships {
        let mut rbuf = Vec::new();
        encode_string(1, &rel.symbol, &mut rbuf);
        encode_bool_field(2, rel.is_reference, &mut rbuf);
        encode_bool_field(3, rel.is_implementation, &mut rbuf);
        encode_bool_field(4, rel.is_type_definition, &mut rbuf);
        encode_bool_field(5, rel.is_definition, &mut rbuf);
        encode_bytes(4, &rbuf, &mut sbuf);
    }
    encode_string(6, &info.display_name, &mut sbuf);
    encode_string(8, &info.enclosing_symbol, &mut sbuf);
    sbuf
}

// ============================================================================
// SCIP -> Mindfall `memory_edges` bi-temporal importer
// ============================================================================

fn normalize_rel_path(path: &str) -> String {
    let mut s = path.replace('\\', "/");
    while let Some(stripped) = s.strip_prefix("./") {
        s = stripped.to_string();
    }
    s.trim_start_matches('/').to_string()
}

fn base_file_path(symbol_path: &str) -> &str {
    let without_hash = symbol_path
        .split_once('#')
        .map(|(a, _)| a)
        .unwrap_or(symbol_path);
    without_hash
        .split_once("::")
        .map(|(a, _)| a)
        .unwrap_or(without_hash)
}

/// Parse `(rel_path, start_line_1based, end_line_1based)` from a stored Mindfall chunk.
///
/// Matches the `file: <rel_path> (lines <start>-<end>)` header emitted by
/// `ingest_repo`, `sync_repo`, and `sync_repo_structural_with_edges`. Falls back
/// to the normalized file path from `symbol_path` covering lines `(1, i32::MAX)`
/// for manually inserted `code` records lacking the header.
pub fn parse_chunk_file_and_lines(rec: &MemoryRecord) -> Option<(String, i32, i32)> {
    if let Some(first_line) = rec.content.lines().next() {
        if let Some(rest) = first_line.strip_prefix("file: ") {
            if let Some((path_part, span_part)) = rest.rsplit_once(" (lines ") {
                if let Some(span_inner) = span_part.strip_suffix(')') {
                    if let Some((start_s, end_s)) = span_inner.split_once('-') {
                        if let (Ok(start), Ok(end)) =
                            (start_s.trim().parse::<i32>(), end_s.trim().parse::<i32>())
                        {
                            let norm = normalize_rel_path(path_part.trim());
                            if !norm.is_empty() && start >= 1 && end >= start {
                                return Some((norm, start, end));
                            }
                        }
                    }
                }
            }
        }
    }
    let fallback = normalize_rel_path(base_file_path(&rec.symbol_path));
    if fallback.is_empty() {
        None
    } else {
        Some((fallback, 1, i32::MAX))
    }
}

#[derive(Debug, Clone)]
struct ChunkSpan {
    memory_id: i64,
    start_line: i32,
    end_line: i32,
}

impl ChunkSpan {
    fn width(&self) -> i64 {
        i64::from(self.end_line) - i64::from(self.start_line)
    }
}

struct FileSpanIndex {
    chunks_by_file: HashMap<String, Vec<ChunkSpan>>,
    file_node_ids: HashMap<String, i64>,
}

impl FileSpanIndex {
    fn resolve(&self, rel_path: &str, line_1based: i32) -> Option<(i64, i64)> {
        if let Some(chunks) = self.chunks_by_file.get(rel_path) {
            let best = chunks
                .iter()
                .filter(|c| line_1based >= c.start_line && line_1based <= c.end_line)
                .min_by_key(|c| (c.width(), c.memory_id));
            if let Some(c) = best {
                return Some((c.memory_id, c.width()));
            }
        }
        self.file_node_ids
            .get(rel_path)
            .map(|&fid| (fid, i64::from(i32::MAX)))
    }
}

fn classify_occurrence_edge(occ: &ScipOccurrence) -> (&'static str, f64) {
    if (occ.symbol_roles & SCIP_ROLE_IMPORT) != 0 {
        ("scip_imports", 0.70)
    } else if occ.syntax_kind == SCIP_SYNTAX_IDENTIFIER_FUNCTION
        || occ.syntax_kind == SCIP_SYNTAX_IDENTIFIER_MACRO
        || occ.symbol.ends_with("().")
    {
        ("calls", 1.0)
    } else {
        ("references", 0.85)
    }
}

/// Import a binary SCIP protobuf file from disk into `memory_edges`.
///
/// Enforces `MAX_SCIP_FILE_BYTES` before reading and refuses empty/unresolved
/// imports (`allow_clear = false`).
pub fn import_scip_file(
    store: &MindfallStore,
    path: impl AsRef<Path>,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
) -> Result<ScipImportReport> {
    let meta = fs::metadata(path.as_ref()).map_err(|e| {
        MindfallError::Runtime(format!(
            "stat SCIP index '{}': {e}",
            path.as_ref().display()
        ))
    })?;
    if meta.len() > MAX_SCIP_FILE_BYTES {
        return Err(MindfallError::Validation(format!(
            "SCIP file '{}' exceeds {MAX_SCIP_FILE_BYTES} bytes (got {})",
            path.as_ref().display(),
            meta.len()
        )));
    }
    let bytes = fs::read(path.as_ref()).map_err(|e| {
        MindfallError::Runtime(format!(
            "read SCIP index '{}': {e}",
            path.as_ref().display()
        ))
    })?;
    import_scip_bytes(store, &bytes, tenant_id, repo_id, now_ns)
}

/// Decode binary SCIP protobuf bytes and atomically reconcile SCIP edges in `memory_edges`.
pub fn import_scip_bytes(
    store: &MindfallStore,
    bytes: &[u8],
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
) -> Result<ScipImportReport> {
    let index = decode_scip_index(bytes)?;
    import_scip_index_with_options(store, &index, tenant_id, repo_id, now_ns, false)
}

/// Reconcile a decoded `ScipIndex` into `memory_edges` for `(tenant_id, repo_id)`.
pub fn import_scip_index(
    store: &MindfallStore,
    index: &ScipIndex,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
) -> Result<ScipImportReport> {
    import_scip_index_with_options(store, index, tenant_id, repo_id, now_ns, false)
}

/// Reconcile a decoded `ScipIndex` with explicit control over clearing an empty/unresolved graph.
pub fn import_scip_index_with_options(
    store: &MindfallStore,
    index: &ScipIndex,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
    allow_clear: bool,
) -> Result<ScipImportReport> {
    if !allow_clear && index.documents.is_empty() {
        return Err(MindfallError::Validation(
            "SCIP index contains zero documents; refusing to clear existing SCIP edges".into(),
        ));
    }
    store.enable_edges_table()?;

    // Load active scoped `code` and `file` records to build the line-span lookup index.
    let mem_rows = store.db().query_for_current_principal(
        MEMORIES_TABLE,
        &Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::REPO_ID,
                    value: repo_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                },
            ],
            limit: None,
            offset: 0,
        },
        None,
    )?;

    let mut chunks_by_file: HashMap<String, Vec<ChunkSpan>> = HashMap::new();
    let mut file_node_ids: HashMap<String, i64> = HashMap::new();
    for row in &mem_rows {
        let Some(rec) = MemoryRecord::from_row(row) else {
            continue;
        };
        if rec.tenant_id != tenant_id || rec.repo_id != repo_id || rec.state != "active" {
            continue;
        }
        if rec.memory_kind == "file" {
            let norm = normalize_rel_path(&rec.symbol_path);
            if !norm.is_empty() {
                file_node_ids.insert(norm, rec.id);
            }
        } else if rec.memory_kind == "code" || rec.memory_kind == "symbol" {
            if let Some((path, start_line, end_line)) = parse_chunk_file_and_lines(&rec) {
                chunks_by_file.entry(path).or_default().push(ChunkSpan {
                    memory_id: rec.id,
                    start_line,
                    end_line,
                });
            }
        }
    }
    let span_idx = FileSpanIndex {
        chunks_by_file,
        file_node_ids,
    };

    // Pass 1: Map every non-local SCIP symbol definition to its narrowest enclosing memory node.
    let mut sym_to_def_mem: HashMap<String, (i64, i64)> = HashMap::new();
    for doc in &index.documents {
        let rel = normalize_rel_path(&doc.relative_path);
        for occ in &doc.occurrences {
            if (occ.symbol_roles & SCIP_ROLE_DEFINITION) == 0
                || occ.symbol.is_empty()
                || occ.symbol.starts_with("local ")
            {
                continue;
            }
            let line_1based = occ.start_line.saturating_add(1).max(1);
            if let Some((mem_id, width)) = span_idx.resolve(&rel, line_1based) {
                sym_to_def_mem
                    .entry(occ.symbol.clone())
                    .and_modify(|cur| {
                        if (width, mem_id) < (cur.1, cur.0) {
                            *cur = (mem_id, width);
                        }
                    })
                    .or_insert((mem_id, width));
            }
        }
    }

    // Pass 2: Extract deduplicated typed directed edges from occurrences and SymbolInformation.
    let mut desired: BTreeMap<(i64, i64, String), f64> = BTreeMap::new();
    let mut record_edge = |src: i64, dst: i64, kind: &str, weight: f64| {
        if src == dst {
            return;
        }
        desired
            .entry((src, dst, kind.to_string()))
            .and_modify(|w| {
                if weight > *w {
                    *w = weight;
                }
            })
            .or_insert(weight);
    };

    let mut occurrences_scanned = 0usize;
    let mut unresolved_symbols = 0usize;

    for doc in &index.documents {
        let rel = normalize_rel_path(&doc.relative_path);
        for occ in &doc.occurrences {
            occurrences_scanned += 1;
            if (occ.symbol_roles & SCIP_ROLE_DEFINITION) != 0
                || occ.symbol.is_empty()
                || occ.symbol.starts_with("local ")
            {
                continue;
            }
            let Some(&(dst_id, _)) = sym_to_def_mem.get(&occ.symbol) else {
                unresolved_symbols += 1;
                continue;
            };
            let line_1based = occ.start_line.saturating_add(1).max(1);
            let Some((src_id, _)) = span_idx.resolve(&rel, line_1based) else {
                continue;
            };
            let (kind, weight) = classify_occurrence_edge(occ);
            record_edge(src_id, dst_id, kind, weight);
        }
    }

    let all_sym_infos = index
        .documents
        .iter()
        .flat_map(|d| d.symbols.iter())
        .chain(index.external_symbols.iter());
    for info in all_sym_infos {
        let Some(&(src_id, _)) = sym_to_def_mem.get(&info.symbol) else {
            continue;
        };
        for rel in &info.relationships {
            let Some(&(dst_id, _)) = sym_to_def_mem.get(&rel.symbol) else {
                continue;
            };
            if rel.is_implementation {
                record_edge(src_id, dst_id, "implements", 0.95);
            }
            if rel.is_type_definition {
                record_edge(src_id, dst_id, "type_of", 0.85);
            }
            if rel.is_reference {
                record_edge(src_id, dst_id, "references", 0.85);
            }
        }
        if !info.enclosing_symbol.is_empty() {
            if let Some(&(enc_id, _)) = sym_to_def_mem.get(&info.enclosing_symbol) {
                record_edge(src_id, enc_id, "enclosed_by", 0.75);
            }
        }
    }

    // Fail closed if an index maps zero definitions to this repo (e.g. wrong checkout) (P1-07).
    if !allow_clear && sym_to_def_mem.is_empty() {
        return Err(MindfallError::Validation(
            "SCIP index mapped zero symbol definitions to active repo memories; refusing destructive reconciliation"
                .into(),
        ));
    }

    // Pass 3: Single atomic serialized reconciliation under mutation_lock with in-lock empty-clear guard (P1-06 / P2-01 / R10B P1-04).
    let (edges_added, edges_unchanged, edges_closed) = store.reconcile_edges_atomic_checked(
        tenant_id,
        repo_id,
        &SCIP_EDGE_KINDS,
        &desired,
        now_ns,
        allow_clear,
    )?;

    Ok(ScipImportReport {
        tool_name: index.tool_name.clone(),
        tool_version: index.tool_version.clone(),
        documents_parsed: index.documents.len(),
        definitions_mapped: sym_to_def_mem.len(),
        occurrences_scanned,
        edges_added,
        edges_unchanged,
        edges_closed,
        unresolved_symbols,
    })
}
