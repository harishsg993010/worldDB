//! Content-addressed hashes. Blake3-256, represented as 64-char lowercase hex.
//!
//! Per §3.1, a node's id is a hash over (type, content, children_ids, edges_ids,
//! created_at). Editing any of those — or any descendant — yields a new hash
//! at the mutated node and every ancestor.

use serde::{Deserialize, Serialize};
use std::fmt;

use crate::error::{Error, Result};

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Hash(String);

impl Hash {
    pub fn from_hex(s: impl Into<String>) -> Result<Self> {
        let s = s.into();
        if s.len() != 64 || !s.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(Error::InvalidHash(s));
        }
        Ok(Self(s.to_ascii_lowercase()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn short(&self) -> &str {
        &self.0[..12]
    }
}

impl fmt::Debug for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hash({})", self.short())
    }
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Incremental hasher that writes length-prefixed fields to blake3.
///
/// Length-prefixing prevents field-boundary collisions
/// (e.g. ("ab","c") vs ("a","bc")).
pub struct Hasher {
    inner: blake3::Hasher,
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher {
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    pub fn write_field(&mut self, bytes: &[u8]) -> &mut Self {
        self.inner.update(&(bytes.len() as u64).to_le_bytes());
        self.inner.update(bytes);
        self
    }

    pub fn write_str(&mut self, s: &str) -> &mut Self {
        self.write_field(s.as_bytes())
    }

    pub fn write_i64(&mut self, n: i64) -> &mut Self {
        self.write_field(&n.to_le_bytes())
    }

    pub fn finalize(self) -> Hash {
        Hash(self.inner.finalize().to_hex().to_string())
    }
}
