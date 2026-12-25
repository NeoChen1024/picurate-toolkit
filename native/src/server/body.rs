//! Bounded reading of JSON request bodies.
//!
//! A route reads its body with hand-written `serde` visitors instead of a generic JSON tree. The
//! visitors keep only the values that request validation uses:
//!
//! - A value that validation never reads is parsed and dropped ([`Skip`]).
//! - A field that holds one value keeps its JSON type and, for a string, the text ([`Scalar`]).
//! - A collection whose length the client chooses either stops storing at a fixed entry count, or
//!   charges each stored entry to the request ([`ReadCtx::charge`]).
//!
//! The visitors report no data error. They record what the body contains, and the route validates
//! that record afterwards in its own field order. So the error that a request gets does not depend
//! on the key order of the body. Only two kinds of error leave the parser: a JSON syntax error and
//! the structure charge limit.
//!
//! Every value is parsed through `deserialize_any`, also the dropped ones. This keeps the syntax
//! rules of `serde_json` for the whole body: UTF-8 validation of every string and the nesting
//! limit.

use super::budget::{IngressBudget, IngressGuard};
use super::error::ApiError;
use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt;

/// Estimated allocator cost of one small heap block: header plus size-class rounding.
pub(super) const SMALL_ALLOC_BYTES: usize = 32;

/// The ingress permit grows in steps of this size while the structure charge rises.
const STRUCTURE_CHARGE_STEP: usize = 64 * 1024;

struct Meter<'a> {
    body_bytes: usize,
    max_body_bytes: usize,
    structure_bytes: usize,
    covered_bytes: usize,
    ingress: Option<(&'a IngressBudget, &'a mut IngressGuard)>,
    failure: Option<ApiError>,
}

/// Limits and accounting for the read of one request body.
pub(super) struct ReadCtx<'a> {
    pub(super) max_samples: usize,
    meter: RefCell<Meter<'a>>,
}

impl<'a> ReadCtx<'a> {
    /// `ingress_guard` already covers the `body_bytes` that Stage 0 received.
    pub(super) fn new(
        max_samples: usize,
        body_bytes: usize,
        max_body_bytes: usize,
        ingress: &'a IngressBudget,
        ingress_guard: &'a mut IngressGuard,
    ) -> Self {
        Self {
            max_samples,
            meter: RefCell::new(Meter {
                body_bytes,
                max_body_bytes,
                structure_bytes: 0,
                covered_bytes: body_bytes,
                ingress: Some((ingress, ingress_guard)),
                failure: None,
            }),
        }
    }

    #[cfg(test)]
    pub(super) fn unmetered(max_samples: usize) -> Self {
        Self {
            max_samples,
            meter: RefCell::new(Meter {
                body_bytes: 0,
                max_body_bytes: usize::MAX,
                structure_bytes: 0,
                covered_bytes: usize::MAX,
                ingress: None,
                failure: None,
            }),
        }
    }

    /// Charge the memory that one stored collection entry needs in addition to the bytes it copies
    /// from the body.
    ///
    /// The body bytes plus all charges count against `--max-body-bytes` and against the ingress
    /// budget. So a body cannot make the server hold more structure than the body limit permits,
    /// however small its entries are. A charge stays when a later duplicate key replaces the value
    /// that caused it.
    pub(super) fn charge<E: de::Error>(&self, bytes: usize) -> Result<(), E> {
        let mut guard = self.meter.borrow_mut();
        let meter = &mut *guard;
        meter.structure_bytes = meter.structure_bytes.saturating_add(bytes);
        let accounted = meter.body_bytes.saturating_add(meter.structure_bytes);
        if accounted > meter.max_body_bytes {
            meter.failure = Some(ApiError::payload_too_large(
                format!(
                    "request body with its parsed structure ({accounted} bytes) exceeds server limit ({})",
                    meter.max_body_bytes
                ),
                None,
            ));
            return Err(E::custom("request structure exceeds the body limit"));
        }
        if accounted > meter.covered_bytes
            && let Some((budget, ingress_guard)) = meter.ingress.as_mut()
        {
            let target = accounted
                .saturating_add(STRUCTURE_CHARGE_STEP)
                .min(meter.max_body_bytes);
            if let Err(err) = budget.try_grow(ingress_guard, target) {
                meter.failure = Some(err);
                return Err(E::custom("ingress memory budget reached"));
            }
            meter.covered_bytes = target;
        }
        Ok(())
    }

    /// Bytes charged for stored collection entries so far.
    pub(super) fn structure_bytes(&self) -> usize {
        self.meter.borrow().structure_bytes
    }

    fn take_failure(&self) -> Option<ApiError> {
        self.meter.borrow_mut().failure.take()
    }
}

/// Parse `raw` as one JSON document with `seed`.
pub(super) fn read_body<'de, S>(
    raw: &'de [u8],
    ctx: &ReadCtx<'_>,
    seed: S,
) -> std::result::Result<S::Value, ApiError>
where
    S: DeserializeSeed<'de>,
{
    let mut de = serde_json::Deserializer::from_slice(raw);
    seed.deserialize(&mut de)
        .and_then(|value| de.end().map(|()| value))
        .map_err(|err| {
            ctx.take_failure()
                .unwrap_or_else(|| ApiError::bad_request(format!("invalid JSON body: {err}"), None))
        })
}

/// One JSON value by kind. `serde_json` calls exactly one method for each value.
pub(super) trait JsonVisit<'de>: Sized {
    type Out;

    /// `null`, a boolean, a number or a string. The argument is never `Array` or `Object`.
    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<Self::Out, E>;
    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Out, A::Error>;
    fn map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Out, A::Error>;
}

struct Adapter<V>(V);

impl<'de, V: JsonVisit<'de>> Visitor<'de> for Adapter<V> {
    type Value = V::Out;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::Null)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::Bool(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::U64(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::I64(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::F64(v))
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::Str(Cow::Borrowed(v)))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::Str(Cow::Owned(v.to_owned())))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        self.0.scalar(Scalar::Str(Cow::Owned(v)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        self.0.seq(seq)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.map(map)
    }
}

pub(super) fn visit_json<'de, D, V>(deserializer: D, visit: V) -> Result<V::Out, D::Error>
where
    D: Deserializer<'de>,
    V: JsonVisit<'de>,
{
    deserializer.deserialize_any(Adapter(visit))
}

/// A value that is parsed and dropped. It allocates nothing.
pub(super) struct Skip;

impl<'de> Visitor<'de> for Skip {
    type Value = Skip;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Skip, E> {
        Ok(Skip)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Skip, E> {
        Ok(Skip)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Skip, E> {
        Ok(Skip)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Skip, E> {
        Ok(Skip)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Skip, E> {
        Ok(Skip)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Skip, E> {
        Ok(Skip)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Skip, A::Error> {
        skip_seq(seq).map(|_| Skip)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Skip, A::Error> {
        skip_map(map).map(|()| Skip)
    }
}

impl<'de> Deserialize<'de> for Skip {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Skip)
    }
}

/// Drop the remaining elements of an array. Returns how many there were.
pub(super) fn skip_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<usize, A::Error> {
    let mut count = 0usize;
    while seq.next_element::<Skip>()?.is_some() {
        count += 1;
    }
    Ok(count)
}

/// Drop the remaining entries of an object.
pub(super) fn skip_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<(), A::Error> {
    while map.next_key::<Skip>()?.is_some() {
        map.next_value::<Skip>()?;
    }
    Ok(())
}

/// An object key. It borrows from the body unless the key has an escape sequence.
pub(super) struct Key<'de>(pub(super) Cow<'de, str>);

impl<'de> Deserialize<'de> for Key<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = Key<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object key")
            }

            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Borrowed(v)))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Owned(v.to_owned())))
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

/// The JSON type of a value and, for a scalar, the value itself. The content of an array or an
/// object is dropped.
#[derive(Debug)]
pub(super) enum Scalar<'de> {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    Str(Cow<'de, str>),
    Array,
    Object,
}

impl<'de> Scalar<'de> {
    pub(super) fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub(super) fn into_string(self) -> Option<String> {
        match self {
            Self::Str(s) => Some(s.into_owned()),
            _ => None,
        }
    }

    /// A non-negative integer that was written without fraction or exponent.
    pub(super) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(n) => Some(*n),
            _ => None,
        }
    }

    pub(super) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::U64(n) => Some(*n as f64),
            Self::I64(n) => Some(*n as f64),
            Self::F64(n) => Some(*n),
            _ => None,
        }
    }
}

struct ScalarVisit;

impl<'de> JsonVisit<'de> for ScalarVisit {
    type Out = Scalar<'de>;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<Scalar<'de>, E> {
        Ok(value)
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Scalar<'de>, A::Error> {
        skip_seq(seq).map(|_| Scalar::Array)
    }

    fn map<A: MapAccess<'de>>(self, map: A) -> Result<Scalar<'de>, A::Error> {
        skip_map(map).map(|()| Scalar::Object)
    }
}

impl<'de> Deserialize<'de> for Scalar<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        visit_json(deserializer, ScalarVisit)
    }
}

/// A media reference: a string, or an object with a payload key (`url` or `data`) and `format`.
pub(super) enum MediaField<'de> {
    Str(Cow<'de, str>),
    Object {
        payload: Option<Scalar<'de>>,
        format: Option<Scalar<'de>>,
    },
    Other,
}

/// Reads a [`MediaField`] whose object form keeps its payload under `payload_key`.
pub(super) struct MediaFieldSeed {
    pub(super) payload_key: &'static str,
}

impl<'de> JsonVisit<'de> for MediaFieldSeed {
    type Out = MediaField<'de>;

    fn scalar<E: de::Error>(self, value: Scalar<'de>) -> Result<MediaField<'de>, E> {
        Ok(match value {
            Scalar::Str(s) => MediaField::Str(s),
            _ => MediaField::Other,
        })
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<MediaField<'de>, A::Error> {
        skip_seq(seq).map(|_| MediaField::Other)
    }

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<MediaField<'de>, A::Error> {
        let mut payload = None;
        let mut format = None;
        while let Some(Key(key)) = map.next_key()? {
            if key == self.payload_key {
                payload = Some(map.next_value()?);
            } else if key == "format" {
                format = Some(map.next_value()?);
            } else {
                map.next_value::<Skip>()?;
            }
        }
        Ok(MediaField::Object { payload, format })
    }
}

impl<'de> DeserializeSeed<'de> for MediaFieldSeed {
    type Value = MediaField<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        visit_json(deserializer, self)
    }
}
