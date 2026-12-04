mod distance;
mod error;
mod metric;

pub use distance::{normalize, validate};
pub use error::{Error, Result};
pub use metric::Metric;