mod distance;
mod error;
mod metric;
mod store;

pub use distance::{normalize, validate};
pub use error::{Error, Result};
pub use metric::Metric;
pub use store::VectorStore;