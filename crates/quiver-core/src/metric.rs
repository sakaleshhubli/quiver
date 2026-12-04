use std::fmt;
use std::str::FromStr;

use crate::error::Error;

/// How closeness between two vectors is measured.
///
/// Fixed when a database is created. Whatever the metric, search treats a
/// higher score as a better match: L2 is scored as the negated squared
/// distance, so top-k never needs to know which metric it is ranking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Angle between vectors, ignoring length. Vectors are normalized on insert.
    Cosine,
    /// Sum of element-wise products. Length matters.
    Dot,
    /// Straight-line distance between points, scored as `-L2²`. euclidean distance but squared and mutipled by -1
    L2,
}

impl Metric {
    /// Every metric, in a fixed order.
    pub const ALL: [Metric; 3] = [Metric::Cosine, Metric::Dot, Metric::L2];

    /// The stable name used in the config file and the CLI.
    ///
    /// These strings are part of the on-disk format. Never rename them.
    pub fn as_str(self) -> &'static str {
        match self {
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
            Metric::L2 => "l2",
        }
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Metric {
    type Err = Error;

    /// Parses a metric name, ignoring case.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let name = s.to_ascii_lowercase();
        Metric::ALL
            .into_iter()
            .find(|m| m.as_str() == name)
            .ok_or_else(|| {
                let valid: Vec<&str> = Metric::ALL.iter().map(|m| m.as_str()).collect();
                Error::InvalidConfig(format!(
                    "unknown metric '{s}' (expected one of: {})",
                    valid.join(", ")
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_round_trips_for_every_metric() {
        for metric in Metric::ALL {
            let parsed: Metric = metric.as_str().parse().unwrap();
            assert_eq!(parsed, metric);
        }
    }

    #[test]
    fn on_disk_names_are_stable() {
        assert_eq!(Metric::Cosine.as_str(), "cosine");
        assert_eq!(Metric::Dot.as_str(), "dot");
        assert_eq!(Metric::L2.as_str(), "l2");
    }

    #[test]
    fn parsing_ignores_case() {
        assert_eq!("Cosine".parse::<Metric>().unwrap(), Metric::Cosine);
        assert_eq!("L2".parse::<Metric>().unwrap(), Metric::L2);
    }

    #[test]
    fn unknown_name_lists_the_valid_ones() {
        let err = "euclid".parse::<Metric>().unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)));
        assert_eq!(
            err.to_string(),
            "invalid config: unknown metric 'euclid' (expected one of: cosine, dot, l2)"
        );
    }

    #[test]
    fn display_matches_as_str() {
        assert_eq!(Metric::Dot.to_string(), "dot");
    }
}