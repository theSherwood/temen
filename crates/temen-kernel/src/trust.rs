//! Path-scoped interface trust & delegated attestation (`#3263`, Invariants #3 & #10).
//!
//! A domain can ask the non-interposable platform (`CAP_ATTEST_TYPE_ID`) whether an interface it
//! was provided is trusted by the host/user, without being able to tell whether it is root or a
//! nested child:
//! - Host-provided capabilities default to `TrustLabel::Trusted(TrustPattern::Exact(grant_name))`
//!   (or a host-chosen pattern) and preserve their `TrustLabel` on unwrapped pass-through.
//! - Guest-implemented offers (including wrappers around host capabilities) and guest pipes default
//!   to `TrustLabel::Untrusted`.
//! - A domain granted an `Attester` capability (`cap_id::ATTESTER`) carrying a [`TrustSet`] can:
//!   1. Explicitly attest a live handle for a matching path (`attester.attest(h, path)` → mints a
//!      new immutable handle carrying `TrustLabel::Trusted(TrustPattern::Exact(path))`), and
//!   2. Monotonically attenuate its own patterns (`attester.narrow(patterns)` → child `Attester`
//!      where every requested pattern is covered by at least one pattern in the parent).
//!
//! ## Canonical path & pattern grammar (fail-closed)
//! - A **segment** is non-empty ASCII `[A-Za-z0-9_-]+`.
//! - A **path** is one or more segments separated by `.`, length `1..=MAX_TRUST_PATH_LEN` (128).
//!   No leading/trailing/double dots, no whitespace, no wildcards.
//! - A **pattern** is one of:
//!   - `"*"` ([`TrustPattern::Any`]) — matches every valid path and covers every valid pattern.
//!   - `"<prefix>.*"` ([`TrustPattern::Prefix`]) — matches strict descendants `"<prefix>.<seg>..."`
//!     only (does **not** match `"<prefix>"` itself; a domain needing both holds `["foo", "foo.*"]`).
//!   - `"<exact>"` ([`TrustPattern::Exact`]) — matches only `"<exact>"`.

/// Maximum byte length of a single canonical trust path or pattern.
pub const MAX_TRUST_PATH_LEN: usize = 128;

/// Maximum number of patterns in a single [`TrustSet`] (prevents host-memory DoS via `narrow`).
pub const MAX_TRUST_PATTERNS: usize = 64;

/// Maximum byte length accepted for a newline-separated pattern list buffer.
pub const MAX_TRUST_LIST_BYTES: usize = MAX_TRUST_PATTERNS * (MAX_TRUST_PATH_LEN + 1);

/// True iff `seg` is a non-empty ASCII `[A-Za-z0-9_-]+` path segment.
#[inline]
fn is_valid_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// True iff `path` conforms to the canonical dot-separated interface path grammar.
pub fn is_valid_trust_path(path: &str) -> bool {
    if path.is_empty() || path.len() > MAX_TRUST_PATH_LEN {
        return false;
    }
    path.split('.').all(is_valid_segment)
}

/// A single validated trust pattern (`"*"`, `"foo.*"`, or `"foo.bar"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustPattern {
    /// Universal wildcard `"*"` — covers every valid path and pattern.
    Any,
    /// Prefix wildcard `"<prefix>.*"` — covers strict descendants `"<prefix>.<rest>"`.
    Prefix(String),
    /// Exact path `"<path>"` — covers only `"<path>"`.
    Exact(String),
}

impl TrustPattern {
    /// Parse a single pattern string fail-closed.
    pub fn parse(raw: &str) -> Option<TrustPattern> {
        if raw.is_empty() || raw.len() > MAX_TRUST_PATH_LEN {
            return None;
        }
        if raw == "*" {
            return Some(TrustPattern::Any);
        }
        if let Some(prefix) = raw.strip_suffix(".*") {
            if is_valid_trust_path(prefix) {
                return Some(TrustPattern::Prefix(prefix.to_string()));
            }
            return None;
        }
        if is_valid_trust_path(raw) {
            return Some(TrustPattern::Exact(raw.to_string()));
        }
        None
    }

    /// Canonical string representation of this pattern.
    pub fn to_canonical_string(&self) -> String {
        match self {
            TrustPattern::Any => "*".to_string(),
            TrustPattern::Prefix(p) => format!("{p}.*"),
            TrustPattern::Exact(e) => e.clone(),
        }
    }

    /// True iff `path` is a valid canonical path matched by this pattern.
    pub fn matches_path(&self, path: &str) -> bool {
        if !is_valid_trust_path(path) {
            return false;
        }
        match self {
            TrustPattern::Any => true,
            TrustPattern::Exact(e) => path == e,
            TrustPattern::Prefix(p) => path
                .strip_prefix(p.as_str())
                .is_some_and(|rest| rest.starts_with('.')),
        }
    }

    /// True iff every path matched by `child` is also matched by `self` (monotonic attenuation).
    pub fn covers_pattern(&self, child: &TrustPattern) -> bool {
        match (self, child) {
            (TrustPattern::Any, _) => true,
            (TrustPattern::Prefix(_), TrustPattern::Any) => false,
            (TrustPattern::Prefix(p), TrustPattern::Prefix(c)) => {
                c == p
                    || c.strip_prefix(p.as_str())
                        .is_some_and(|rest| rest.starts_with('.'))
            }
            (TrustPattern::Prefix(p), TrustPattern::Exact(c)) => c
                .strip_prefix(p.as_str())
                .is_some_and(|rest| rest.starts_with('.')),
            (TrustPattern::Exact(e), TrustPattern::Exact(c)) => e == c,
            (TrustPattern::Exact(_), TrustPattern::Any | TrustPattern::Prefix(_)) => false,
        }
    }
}

/// Canonical, deduplicated set of [`TrustPattern`]s held by an `Attester` capability.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TrustSet {
    patterns: Vec<TrustPattern>,
}

impl TrustSet {
    /// Build a canonical [`TrustSet`] from validated patterns (deduplicated & sorted; subsumed
    /// patterns pruned so `"*"` collapses to `["*"]`). Returns `None` if empty or over cap.
    pub fn from_patterns(mut patterns: Vec<TrustPattern>) -> Option<TrustSet> {
        if patterns.is_empty() || patterns.len() > MAX_TRUST_PATTERNS {
            return None;
        }
        patterns.sort();
        patterns.dedup();
        // Prune patterns strictly subsumed by another pattern in the same set.
        let mut minimal = Vec::with_capacity(patterns.len());
        for (i, p) in patterns.iter().enumerate() {
            let subsumed = patterns
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && other.covers_pattern(p));
            if !subsumed {
                minimal.push(p.clone());
            }
        }
        Some(TrustSet { patterns: minimal })
    }

    /// Convenience constructor from string slices (fail-closed if any pattern is invalid).
    pub fn parse_slice<S: AsRef<str>>(items: &[S]) -> Option<TrustSet> {
        if items.is_empty() || items.len() > MAX_TRUST_PATTERNS {
            return None;
        }
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(TrustPattern::parse(item.as_ref())?);
        }
        TrustSet::from_patterns(out)
    }

    /// Parse a `\n`-separated pattern list (allows a single optional trailing `\n`; rejects empty
    /// lines, empty lists, non-UTF8, or malformed patterns).
    pub fn parse_lines(bytes: &[u8]) -> Option<TrustSet> {
        if bytes.is_empty() || bytes.len() > MAX_TRUST_LIST_BYTES {
            return None;
        }
        let s = std::str::from_utf8(bytes).ok()?;
        let body = s.strip_suffix('\n').unwrap_or(s);
        if body.is_empty() {
            return None;
        }
        let mut out = Vec::new();
        for line in body.split('\n') {
            if out.len() >= MAX_TRUST_PATTERNS {
                return None;
            }
            out.push(TrustPattern::parse(line)?);
        }
        TrustSet::from_patterns(out)
    }

    /// Serialize to canonical `\n`-separated UTF-8 lines.
    pub fn encode_lines(&self) -> String {
        self.patterns
            .iter()
            .map(TrustPattern::to_canonical_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Patterns held by this set.
    pub fn patterns(&self) -> &[TrustPattern] {
        &self.patterns
    }

    /// True iff `path` is valid and covered by at least one pattern in this set.
    pub fn covers_path(&self, path: &str) -> bool {
        if !is_valid_trust_path(path) {
            return false;
        }
        self.patterns.iter().any(|p| p.matches_path(path))
    }

    /// True iff every pattern in `child` is covered by at least one pattern in `self`.
    pub fn covers_set(&self, child: &TrustSet) -> bool {
        child
            .patterns
            .iter()
            .all(|c| self.patterns.iter().any(|p| p.covers_pattern(c)))
    }

    /// Monotonically attenuate `self` to `requested` (returns `None` if any requested pattern is
    /// not covered by `self`).
    pub fn narrow(&self, requested: &TrustSet) -> Option<TrustSet> {
        if self.covers_set(requested) {
            Some(requested.clone())
        } else {
            None
        }
    }
}

/// Kernel-owned, unforgeable trust label stamped onto a capability handle (`CapEntry`).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum TrustLabel {
    /// Untrusted (default for guest-implemented offers, wrapped handles, and guest pipes).
    #[default]
    Untrusted,
    /// Trusted by the host (or an ancestor holding matching `Attester` authority) for `pattern`.
    Trusted(TrustPattern),
}

impl TrustLabel {
    /// Host grant default for a named capability: `Trusted(Exact(name))` if `name` is a valid
    /// canonical path, else `Untrusted`.
    pub fn for_host_name(name: &str) -> TrustLabel {
        match TrustPattern::parse(name) {
            Some(pat) => TrustLabel::Trusted(pat),
            None => TrustLabel::Untrusted,
        }
    }

    /// True iff this handle is trusted when used as `path`.
    pub fn is_trusted_for(&self, path: &str) -> bool {
        match self {
            TrustLabel::Untrusted => false,
            TrustLabel::Trusted(pat) => pat.matches_path(path),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_path_validation_rejects_malformed_inputs() {
        for good in [
            "fs",
            "foo.bar",
            "foo.bar.baz",
            "a_1.b-2",
            "A.B",
            "__px_open",
        ] {
            assert!(is_valid_trust_path(good), "expected valid path: {good:?}");
        }
        for bad in [
            "", ".", "..", ".foo", "foo.", "foo..bar", "foo.*", "*", "foo*", "foo bar", "foo/bar",
            "foo\0bar", "foo\nbar",
        ] {
            assert!(!is_valid_trust_path(bad), "expected invalid path: {bad:?}");
        }
        let too_long = "a".repeat(MAX_TRUST_PATH_LEN + 1);
        assert!(!is_valid_trust_path(&too_long));
    }

    #[test]
    fn prefix_wildcard_matches_strict_descendants_only() {
        let p = TrustPattern::parse("foo.*").unwrap();
        assert!(p.matches_path("foo.bar"));
        assert!(p.matches_path("foo.bar.baz"));
        // Red-team pins: does NOT match `foo` itself, `foobar`, `foo.`, `foo..bar`, or `foo.*`.
        assert!(!p.matches_path("foo"));
        assert!(!p.matches_path("foobar"));
        assert!(!p.matches_path("foobar.baz"));
        assert!(!p.matches_path("foo."));
        assert!(!p.matches_path("foo..bar"));
        assert!(!p.matches_path("foo.*"));
        assert!(!p.matches_path("bar.foo"));
    }

    #[test]
    fn pattern_parsing_rejects_midpath_and_partial_wildcards() {
        assert_eq!(TrustPattern::parse("*"), Some(TrustPattern::Any));
        assert_eq!(
            TrustPattern::parse("foo.bar.*"),
            Some(TrustPattern::Prefix("foo.bar".into()))
        );
        assert_eq!(
            TrustPattern::parse("foo.bar"),
            Some(TrustPattern::Exact("foo.bar".into()))
        );
        for bad in ["a.*.b", "foo*", "*foo", ".*", "foo..*", "foo.*.*", ""] {
            assert_eq!(TrustPattern::parse(bad), None, "must reject {bad:?}");
        }
    }

    #[test]
    fn monotonic_narrow_prevents_escalation() {
        let root = TrustSet::parse_slice(&["*"]).unwrap();
        let foo_wild = TrustSet::parse_slice(&["foo.*"]).unwrap();
        let foo_exact = TrustSet::parse_slice(&["foo"]).unwrap();
        let foo_sub = TrustSet::parse_slice(&["foo.sub.*", "foo.bar"]).unwrap();
        let bar_wild = TrustSet::parse_slice(&["bar.*"]).unwrap();
        let foo_bar_exact = TrustSet::parse_slice(&["foo.bar"]).unwrap();
        let foo_bar_wild = TrustSet::parse_slice(&["foo.bar.*"]).unwrap();

        assert!(root.narrow(&foo_wild).is_some());
        assert!(root.narrow(&foo_sub).is_some());
        assert!(foo_wild.narrow(&foo_sub).is_some());
        assert!(foo_wild.narrow(&foo_bar_exact).is_some());
        assert!(foo_wild.narrow(&foo_bar_wild).is_some());

        // Escalation attempts MUST fail closed:
        assert!(foo_wild.narrow(&root).is_none());
        assert!(foo_wild.narrow(&bar_wild).is_none());
        assert!(foo_wild.narrow(&foo_exact).is_none());
        assert!(foo_bar_exact.narrow(&foo_bar_wild).is_none());
        assert!(foo_exact.narrow(&foo_wild).is_none());
    }

    #[test]
    fn trust_set_lines_roundtrip_and_subsumption_pruning() {
        let ts = TrustSet::parse_lines(b"foo.bar\nfoo.*\nnet.http\n").unwrap();
        // `foo.bar` is subsumed by `foo.*`, leaving `["foo.*", "net.http"]`.
        assert_eq!(ts.encode_lines(), "foo.*\nnet.http");
        assert!(ts.covers_path("foo.bar"));
        assert!(ts.covers_path("foo.baz.qux"));
        assert!(ts.covers_path("net.http"));
        assert!(!ts.covers_path("foo"));
        assert!(!ts.covers_path("net.https"));

        // Reject empty lines / empty input.
        assert!(TrustSet::parse_lines(b"").is_none());
        assert!(TrustSet::parse_lines(b"\n").is_none());
        assert!(TrustSet::parse_lines(b"foo.*\n\nbar.*").is_none());
    }

    #[test]
    fn trust_label_blocks_name_substitution() {
        let log = TrustLabel::for_host_name("log");
        assert!(log.is_trusted_for("log"));
        assert!(!log.is_trusted_for("audit"));
        assert!(!TrustLabel::Untrusted.is_trusted_for("log"));
    }
}
