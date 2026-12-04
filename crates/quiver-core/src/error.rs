use std::fmt;
use std::io;
use std::path::PathBuf;

use crate::metric::Metric;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    // Bad input
    DimensionMismatch { expected: usize, actual: usize },
    InvalidDimension,
    ZeroVector,
    NonFiniteValue { index: usize },
    InvalidK,

    // Lookup
    IdNotFound(u64),
    IdAlreadyExists(u64),

    // Limits
    CapacityExceeded,

    // Config
    ModelMismatch { expected: String, actual: String },
    MetricMismatch { expected: Metric, actual: Metric },
    InvalidConfig(String),
    DatabaseExists(PathBuf),
    DatabaseNotFound(PathBuf),

    // Persistence
    Io(io::Error),
    Corrupt(String),
    UnsupportedVersion { found: u32, supported: u32 },
    Serialization(String),

    // Metadata
    InvalidMetadata(String),
    InvalidFilter(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Error::InvalidDimension => write!(f, "dimension must be greater than zero"),
            Error::ZeroVector => write!(f, "zero vector cannot be normalized"),
            Error::NonFiniteValue { index } => {
                write!(f, "vector has a NaN or infinite value at position {index}")
            }
            Error::InvalidK => write!(f, "k must be greater than zero"),
            Error::IdNotFound(id) => write!(f, "id {id} not found"),
            Error::IdAlreadyExists(id) => write!(f, "id {id} already exists"),
            Error::CapacityExceeded => write!(f, "database is full (row limit reached)"),
            Error::ModelMismatch { expected, actual } => {
                write!(f, "model mismatch: database uses '{expected}', got '{actual}'")
            }
            Error::MetricMismatch { expected, actual } => {
                write!(f, "metric mismatch: database uses '{expected}', got '{actual}'")
            }
            Error::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Error::DatabaseExists(p) => write!(f, "database already exists at {}", p.display()),
            Error::DatabaseNotFound(p) => write!(f, "no database found at {}", p.display()),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Corrupt(msg) => write!(f, "corrupt data: {msg}"),
            Error::UnsupportedVersion { found, supported } => {
                write!(f, "unsupported format version {found} (supported: {supported})")
            }
            Error::Serialization(msg) => write!(f, "serialization error: {msg}"),
            Error::InvalidMetadata(msg) => write!(f, "invalid metadata: {msg}"),
            Error::InvalidFilter(msg) => write!(f, "invalid filter: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn display_includes_the_numbers() {
        let e = Error::DimensionMismatch { expected: 384, actual: 3 };
        assert_eq!(e.to_string(), "dimension mismatch: expected 384, got 3");
    }

    #[test]
    fn metric_mismatch_names_both_metrics() {
        let e = Error::MetricMismatch { expected: Metric::Cosine, actual: Metric::L2 };
        assert_eq!(e.to_string(), "metric mismatch: database uses 'cosine', got 'l2'");
    }

    #[test]
    fn io_error_converts_and_keeps_source() {
        let io_err = io::Error::new(io::ErrorKind::NotFound, "missing");
        let e: Error = io_err.into();
        assert!(matches!(e, Error::Io(_)));
        assert!(e.source().is_some());
    }

    #[test]
    fn non_io_errors_have_no_source() {
        assert!(Error::InvalidK.source().is_none());
    }
}