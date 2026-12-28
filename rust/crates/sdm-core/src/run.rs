// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The single Run state machine.
//!
//! An operation's body is plain `async` code over an [`Asker`]: it awaits
//! [`Asker::fetch`] for each data request and [`Asker::call_model`] for each
//! model call. [`Run::next`] polls the body once; the requests it stopped on
//! become the step, and requests awaited together (with a join) are asked in
//! one fetch step. No executor and no thread is involved: the body only ever
//! waits on its own requests, so one poll per step is enough.
//!
//! States are `Ready`, `AwaitingFetch`, `AwaitingModel`, `Finished`,
//! `Cancelled` and `Poisoned`. A call the state does not allow returns a
//! `protocol` error (`cancelled` once cancelled) and changes nothing; no call
//! panics because of the order the host makes them in. A run is poisoned
//! when its body panics: the state is set to `Poisoned` before every poll
//! and replaced only when the poll returns.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::mem;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use sdm_contract::catalog::CatalogAnswer;
use sdm_contract::data::{
    AttachmentId, DataRequest, ExpectedSchema, FetchPlan, Filter, FilterKind, KeyData,
    NeighborLimit, ProviderCapabilities, ProviderError, Relation, RelationColumn,
};
use sdm_contract::ops::{OperationResult, SAMPLER_STATE_VERSION, SamplerMemo, SamplerState};
use sdm_contract::run::{Endpoint, FetchStep, ModelCall, ReplyId};
use sdm_contract::{ColumnType, CoreError, CoreWarning, Detail, ErrorKind, Sentence, Step};

use crate::compose::{DataAccess, Route};

/// Data that travels beside a control message.
#[derive(Debug, Clone)]
pub enum Attachment {
    FrameGraph(crate::materialize::frames::FrameGraph),
    Bytes(Vec<u8>),
    Arrow(ArrowData),
}

/// The attachments one message carries, by the ids it names them with.
pub type Attachments = BTreeMap<AttachmentId, Attachment>;

/// Arrow record batches of one schema.
#[derive(Debug, Clone)]
pub struct ArrowData {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    /// The schema as the source handed it over, before admission widened
    /// it, so inference sees what the source returned; the same as `schema`
    /// for data nothing admitted.
    pub received: SchemaRef,
}

impl ArrowData {
    /// Data of `schema`, as it was received.
    pub fn new(schema: SchemaRef, batches: Vec<RecordBatch>) -> Self {
        ArrowData {
            received: Arc::clone(&schema),
            schema,
            batches,
        }
    }
}

/// The host's answer to one fetch.
#[derive(Debug, Clone)]
pub enum FetchResult {
    Data(ArrowData),
    /// One page of the answer, more following: the run asks again with the
    /// provider's `continuation` and gives the
    /// body the pages as one answer, so a body never sees a page.
    Page {
        data: ArrowData,
        continuation: String,
    },
    Error(ProviderError),
    /// A core-computed fallback refusal, returned to its requesting operation.
    Refused(CoreError),
}

/// The host's answer to one model call.
#[derive(Debug, Clone)]
pub enum ModelResult {
    Response {
        status: u16,
        content_type: String,
        body: Vec<u8>,
    },
    /// The transport failed before an answer; its message stays in the
    /// host.
    TransportError { kind: ErrorKind, retryable: bool },
    /// The endpoint failed with no body, as the host's transport reported
    /// it (`ModelOutcome::Failed`): its status, the error's text or
    /// body, read only for codes, and the codes the transport carried
    /// apart from it.
    Failed {
        status: u16,
        detail: Option<Vec<u8>>,
        provider_code: Option<String>,
        provider_error: Option<String>,
    },
}

/// What an awaited request resolves to.
#[derive(Debug, Clone)]
pub enum Reply {
    Fetch(FetchResult),
    Model(ModelResult),
}

/// Where a run is; see the module documentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunState {
    Ready,
    /// The fetches still unanswered, in id order.
    AwaitingFetch(Vec<ReplyId>),
    AwaitingModel(ReplyId),
    Finished,
    Cancelled,
    Poisoned,
}

enum State {
    Ready,
    /// Each unanswered fetch, with the schema it expects back.
    AwaitingFetch(BTreeMap<ReplyId, ExpectedSchema>),
    AwaitingModel(ReplyId),
    Finished,
    Cancelled,
    Poisoned,
}

/// What the body and the run share.
#[derive(Default)]
struct Shared {
    /// Per-run zone lookup supplied by the host at dispatch.
    zones: Option<Arc<dyn crate::Zones>>,
    /// The last ids given; ids start at 1 in each run.
    next_reply: u32,
    next_attachment: u32,
    /// Set when the body asked for more ids than a `u32` holds, or a
    /// provider's pages of one answer did not match; the run then finishes
    /// with that error at its next step.
    exhausted: Option<CoreError>,
    /// Asked by the body since the last step.
    fetches: Vec<FetchStep>,
    calls: Vec<ModelCall>,
    /// Attached by the body (key sets, model bodies), not yet taken by the
    /// host.
    attachments: BTreeMap<AttachmentId, Attachment>,
    warnings: Vec<CoreWarning>,
    /// The sampler memo the operation leaves for the host,
    /// as it last kept it.
    memo: Option<SamplerMemo>,
    /// Answered, not yet taken by the body.
    replies: BTreeMap<ReplyId, Reply>,
    /// The fetches whose answers are kept as the provider handed them over,
    /// a chunk's ([`Ask::raw`]), read once the request's chunks are joined.
    raw: BTreeSet<ReplyId>,
    /// Each table's columns as the source's catalog read them, by the
    /// relation the run names the table by ([`Asker::guard`]).
    guarded: BTreeMap<Relation, Vec<String>>,
    /// Each table of one part read under a namespace of its own, by the
    /// relation the run names it by ([`Asker::pin`]).
    pinned: BTreeMap<Relation, Relation>,
    /// The schema as the source holds it at this run, once its tables are
    /// read ([`Asker::located`]), for each later part of the run.
    located: Option<sdm_contract::ops::SourceDescription>,
    /// Why the run asks its fetches now ([`Asker::asking_for`]).
    purpose: Option<sdm_contract::run::FetchPurpose>,
    /// The time since the run started as the host last told it
    /// ([`Run::tell_elapsed`]); the core reads no clock of its own.
    elapsed: std::time::Duration,
    elapsed_ns: Option<Arc<dyn Fn() -> u64 + Send + Sync>>,
    /// The memory the host's process may still take, as the host read it
    /// when the run started ([`Run::held_to`]); none where it cannot tell.
    memory: Option<sdm_contract::facts::MemoryFact>,
    /// The relations the run holds in memory, by the relation a request
    /// names them by ([`Asker::hold`]): every request naming one is
    /// answered from its rows, never by the host.
    held: BTreeMap<Relation, RecordBatch>,
    /// The tables whose time the run derives, by the relation a request
    /// names them by ([`Asker::derive_time`]).
    derived: BTreeMap<Relation, Arc<crate::materialize::derived::DerivedTime>>,
    /// The hidden columns the run's schema folds keys of several columns
    /// into ([`Asker::fold`]), which every request is read through.
    folds: Option<Arc<crate::folding::Folds>>,
    /// One duplicate example found while streaming a schema key count.
    /// Consumed by its immediately following repeated-key check.
    repeated_keys: BTreeMap<(Relation, Vec<String>), ArrowData>,
    schema_keys: BTreeMap<Relation, Vec<String>>,
    counted_keys: BTreeMap<(Relation, Vec<String>), crate::fallback::KeySummary>,
    /// The links whose unlinked rows the run has counted, by the names its
    /// report gives them ([`Asker::first_count`]).
    counted_links: BTreeSet<(String, String)>,
    /// The tables whose key repeats and the row kept of each key read
    /// ([`Asker::keep_first`]).
    repeated: BTreeMap<Relation, crate::kept::Repeated>,
    /// Primary keys with missing parts, or whose completeness is unknown.
    required_keys: BTreeMap<Relation, crate::kept::RequiredKey>,
    /// The tables whose time column may hold no date in some rows, by
    /// their relation ([`Asker::drop_undated`]).
    undated: BTreeMap<Relation, crate::kept::Undated>,
}

/// The relation the run's tables with no date are held by: `relation` as
/// the description names it, not as the source's catalog located it.
fn undated_key(relation: &Relation) -> Relation {
    if !relation.found {
        return relation.clone();
    }
    Relation {
        columns: Vec::new(),
        found: false,
        ..relation.clone()
    }
}

/// A derived date or a masked link does not change the table's primary key.
fn key_relation(relation: &Relation) -> Relation {
    Relation {
        derived_time: None,
        mask: None,
        ..undated_key(relation)
    }
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    // A panic while the lock is held panics the body, and that poisons the
    // run, so a poisoned lock is never read in a half-changed state that
    // matters.
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What an operation's body asks its host through.
#[derive(Clone)]
pub struct Asker {
    shared: Arc<Mutex<Shared>>,
    /// The run's data access, for an operation that names a provider.
    data: Option<DataAccess>,
    /// Memory retained by callers while this scope reads more rows.
    /// Clone-local so a recursive read cannot spend its parent's allowance
    /// again, and dropping it restores the parent's unchanged allowance.
    retained_memory: u64,
    /// Whether this scope reads every row of a table whose key repeats, as
    /// the source holds them, not one a key ([`crate::kept`]): a count of
    /// the table's rows ([`Asker::say_dropped`]). Clone-local.
    whole: bool,
    /// Whether this scope reads rows with no date as any row
    /// ([`Asker::with_undated`]). Clone-local.
    with_undated: bool,
    /// Missing links and dates are reported on the original source rows.
    with_incomplete_keys: bool,
}

impl crate::Zones for Asker {
    fn zone(&self, name: &str) -> Result<jiff::tz::TimeZone, crate::UnknownZone> {
        let zones = lock(&self.shared).zones.clone().ok_or(crate::UnknownZone)?;
        zones.zone(name)
    }
}

impl Asker {
    pub(crate) fn schema_key(&self, table: Relation, key: Vec<String>) {
        lock(&self.shared).schema_keys.insert(table, key);
    }

    pub(crate) fn take_schema_key(&self, table: &Relation) -> Option<Vec<String>> {
        lock(&self.shared).schema_keys.remove(table)
    }

    pub(crate) fn remember_counted(
        &self,
        table: Relation,
        key: Vec<String>,
        summary: crate::fallback::KeySummary,
    ) {
        lock(&self.shared)
            .counted_keys
            .insert((table, key), summary);
    }

    pub(crate) fn take_counted(
        &self,
        table: &Relation,
        key: &[String],
    ) -> Option<crate::fallback::KeySummary> {
        lock(&self.shared)
            .counted_keys
            .remove(&(table.clone(), key.to_vec()))
    }
    pub(crate) fn remember_repeated(&self, table: Relation, key: Vec<String>, rows: ArrowData) {
        lock(&self.shared).repeated_keys.insert((table, key), rows);
    }

    pub(crate) fn take_repeated(&self, table: &Relation, key: &[String]) -> Option<ArrowData> {
        lock(&self.shared)
            .repeated_keys
            .remove(&(table.clone(), key.to_vec()))
    }
    /// The run's data access, for an operation that names a provider.
    pub(crate) fn data(&self) -> Option<&DataAccess> {
        self.data.as_ref()
    }

    /// Names `columns`, the columns the source's catalog read for the
    /// table `relation` names, on every later read of it, for a provider
    /// declaring derived relations: each read of the table then reads it
    /// as those columns of the source, so that one since dropped or
    /// renamed fails the read rather than reading another value of its
    /// name, as the reference reads a Databricks table (a column named
    /// like a session word, `user`, read as the session's value;
    /// `_quoted_source_name`). The provider renders it, or reads the
    /// table whole where no column needs it.
    pub(crate) fn guard(&self, relation: &Relation, columns: Vec<String>) {
        if self
            .data
            .as_ref()
            .is_some_and(|data| data.capabilities().derived_relations)
            && !relation.is_derived()
            && !columns.is_empty()
        {
            // The catalog says which columns the table holds, whatever the
            // schema said before.
            lock(&self.shared).guarded.insert(relation.clone(), columns);
        }
    }

    /// Names the columns the schema holds of the table `relation` names on
    /// its later reads, as [`Asker::guard`] does, until a catalog read says
    /// which it holds: a guard from the catalog is never replaced by one from
    /// the schema, which may name a column the source does not hold.
    pub(crate) fn guard_held(&self, relation: &Relation, columns: Vec<String>) {
        if self
            .data
            .as_ref()
            .is_some_and(|data| data.capabilities().derived_relations)
            && !relation.is_derived()
            && !columns.is_empty()
        {
            lock(&self.shared)
                .guarded
                .entry(relation.clone())
                .or_insert(columns);
        }
    }

    /// `request` with each table it names read where the run pinned it
    /// ([`Asker::pin`]), and each it reads whole read as the columns the
    /// catalog read for it ([`Asker::guard`]).
    fn guarded(&self, mut request: DataRequest) -> DataRequest {
        let shared = lock(&self.shared);
        let catalog = matches!(request, DataRequest::Describe { .. });
        for relation in request.relations_mut() {
            Self::guard_all(&shared, relation, catalog);
        }
        request
    }

    /// [`Asker::guard_one`] for `relation` and every relation read inside
    /// it, at any depth: a grouped relation's sides, and the tables a
    /// membership relation or a derived time reads.
    fn guard_all(shared: &Shared, relation: &mut Relation, catalog: bool) {
        Self::guard_one(shared, relation, catalog);
        for nested in relation.nested_mut() {
            Self::guard_all(shared, nested, catalog);
        }
    }

    /// `relation` read where the run pinned it, and as the columns the
    /// catalog read for it, by the relation as the source names it.
    fn guard_one(shared: &Shared, relation: &mut Relation, catalog: bool) {
        if relation.group.is_some() {
            return;
        }
        let named = relation.plain();
        if let Some(pinned) = shared.pinned.get(&named) {
            relation.source = pinned.source.clone();
        }
        // A catalog read names the table itself.
        if catalog {
            return;
        }
        if let Some(columns) = shared.guarded.get(&named) {
            relation.found = true;
            relation.columns = columns
                .iter()
                .map(|name| RelationColumn {
                    name: name.clone(),
                    column: Some(name.clone()),
                    expression: None,
                })
                .collect();
        }
    }

    /// The schema as the source holds it at this run, once the run has read
    /// its tables ([`Asker::locate`]); none before.
    pub(crate) fn located(&self) -> Option<sdm_contract::ops::SourceDescription> {
        lock(&self.shared).located.clone()
    }

    /// Marks every fetch the run asks from now on with `purpose`, until it
    /// is cleared (`None`).
    pub(crate) fn asking_for(&self, purpose: Option<sdm_contract::run::FetchPurpose>) {
        lock(&self.shared).purpose = purpose;
    }

    /// Keeps `located`, the schema as the source holds it at this run, for
    /// the run's later parts.
    pub(crate) fn locate(&self, located: sdm_contract::ops::SourceDescription) {
        lock(&self.shared).located = Some(located);
    }

    /// Reads the table `relation` names as `read` on every later read of
    /// the run: where the run found it (a table of one part under the
    /// namespace the session gave, whatever namespace the run's provider
    /// reads other tables under), and by the spelling its catalog resolved
    /// (`ProviderCapabilities::spellings`). Nothing pinned outlives the run.
    pub(crate) fn pin(&self, relation: &Relation, read: Relation) {
        lock(&self.shared).pinned.insert(relation.clone(), read);
    }

    /// The asker with `data` its run's data access from here on.
    pub(crate) fn with_access(mut self, data: DataAccess) -> Asker {
        self.data = Some(data);
        self
    }

    /// The answer to one data request, planned by the run's data layer for
    /// its provider and bound as the provider binds it, one
    /// fetch or several asked in one step, their answers joined in order
    ///; a request the plan refuses, or an operation that names no
    /// provider, is the error.
    pub fn fetch(&self, request: DataRequest) -> Result<Ask, CoreError> {
        self.fetch_budgeted(request, None)
    }

    fn fetch_budgeted(
        &self,
        mut request: DataRequest,
        budget: Option<Box<Budget>>,
    ) -> Result<Ask, CoreError> {
        if Self::bound_as_held(&mut request) {
            return self.fallback(&request);
        }
        let count_all =
            matches!(&request, DataRequest::CountRows { filters, .. } if filters.is_empty());
        if !self.whole
            && let DataRequest::CountRows { table, filters }
            | DataRequest::SampleEntities { table, filters, .. } = &mut request
            && let Some(key) = self.required_key(table)
        {
            for column in key.parts {
                let present = Filter::NotNull { column };
                if !filters.contains(&present) {
                    filters.push(present);
                }
            }
        }
        // A table whose key repeats is read with every column, each key
        // given the row kept of it; one whose time column is empty in some
        // rows is read with that column, those rows left out
        // ([`crate::kept`]).
        if let Some((read, relation, asked)) = crate::kept::Read::of(&request)
            && !self.whole
            && !self.holds(relation)
        {
            let kept = self.kept_columns(relation);
            let key = self.required_key(relation);
            let undated = (!self.with_undated)
                .then(|| self.undated_column(relation, &request))
                .flatten();
            if kept.is_some() || undated.is_some() || key.is_some() {
                let mut columns = kept.unwrap_or_default();
                if let Some(key) = &key {
                    columns.extend(key.parts.iter().cloned());
                }
                columns.extend(undated.clone());
                let (relation, asked) = (relation.clone(), asked.to_vec());
                let request = crate::kept::widened(request, &columns);
                // Each seed's first rows, held to a number: a seed left fewer
                // by a row dropped is read again for more.
                if (undated.is_none() || key.is_some())
                    && budget.is_none()
                    && let Some(seeds) =
                        crate::kept::Limited::seeds_named(&request).and_then(|id| self.attached(id))
                    && let Some(limited) = crate::kept::Limited::new(&request, seeds)
                {
                    return Ok(self.kept_limited(limited, request, relation, asked));
                }
                let inner = self.fetch_read(request, budget.clone())?;
                return Ok(self.kept_pages(inner, budget, read, relation, asked, undated));
            }
        }
        // A count of every row of a table whose key repeats, which the
        // provider answers itself, is of its rows kept: the source's count
        // less the rows the schema counted as repeating a key. The
        // in-memory fallback counts the rows its scans keep, a table whose
        // time the run derives among them.
        if let DataRequest::CountRows { table, .. } = &request
            && count_all
            && budget.is_none()
            && !self.whole
            && !self.holds(table)
            && !self.derives(table)
            && let Some(repeats) = self.repeats(table)
            && self
                .capabilities()?
                .optional
                .contains(&sdm_contract::data::OptionalRequest::CountRows)
        {
            let inner = self.fetch_read(request, None)?;
            return Ok(Ask {
                shared: Arc::clone(&self.shared),
                state: AskState::Fallback(Box::pin(async move {
                    match inner.await {
                        Reply::Fetch(FetchResult::Data(data)) => {
                            match crate::kept::rows_kept(data, repeats) {
                                Ok(data) => Reply::Fetch(FetchResult::Data(data)),
                                Err(error) => Reply::Fetch(FetchResult::Refused(error)),
                            }
                        }
                        other => other,
                    }
                })),
                budget: None,
                raw: false,
            });
        }
        self.fetch_read(request, budget)
    }

    /// Reads a served membership relation's neighbors
    /// (`Relation::membership`) by the bounds the in-memory fallback applies
    /// to a held one: a negative bound keeps no row. True for a bound that is
    /// the caller's expression: the fallback refuses it, so it is never
    /// written into a statement.
    fn bound_as_held(request: &mut DataRequest) -> bool {
        let DataRequest::Neighbors {
            table,
            per_seed: Some(bound),
            ..
        } = request
        else {
            return false;
        };
        if table.membership.is_none() {
            return false;
        }
        match bound {
            NeighborLimit::Expression { .. } => true,
            NeighborLimit::Negative { .. } => {
                *bound = NeighborLimit::Unsigned(0);
                false
            }
            NeighborLimit::Unsigned(_) => false,
        }
    }

    fn fetch_read(
        &self,
        request: DataRequest,
        budget: Option<Box<Budget>>,
    ) -> Result<Ask, CoreError> {
        if let Some(ask) = self.derived_time(&request, budget.as_deref())? {
            return Ok(Ask { budget, ..ask });
        }
        // A request naming a hidden column of a key of several columns is
        // asked with the key's columns, and its answer folded back
        // (`composite-keys.md`); a relation the run holds holds the hidden
        // columns itself.
        let folds = lock(&self.shared).folds.clone();
        if let Some(folds) = folds
            && !self.holds_any(&request)
            && let Some((asked, unfold)) = crate::folding::rewrite(self, &folds, &request)?
        {
            // Hold raw pages to the limit before collecting or folding them.
            let inner = Ask {
                budget: budget.clone(),
                ..self.fetch_unfolded(asked)?
            };
            return Ok(match unfold {
                None => inner,
                Some(unfold) if budget.is_some() => self.map_pages(
                    inner,
                    *budget.expect("matched a budget"),
                    PageMode::Single,
                    move |data, _| {
                        let reply = unfold.apply(Reply::Fetch(FetchResult::Data(data)));
                        Box::pin(async move { (reply, false) })
                    },
                ),
                Some(unfold) => Ask {
                    shared: Arc::clone(&self.shared),
                    state: AskState::Fallback(Box::pin(async move { unfold.apply(inner.await) })),
                    budget,
                    raw: false,
                },
            });
        }
        Ok(Ask {
            budget,
            ..self.fetch_unfolded(request)?
        })
    }

    /// Reads the table `relation` names, whose key repeats, keeping the
    /// first row given of each key for the rest of the run
    /// ([`crate::kept`]); a table already kept stays as it is.
    pub(crate) fn keep_first(&self, relation: Relation, repeated: crate::kept::Repeated) {
        lock(&self.shared)
            .repeated
            .entry(relation)
            .or_insert(repeated);
    }

    /// Reads the table `relation` names, whose time column may hold no
    /// date in some rows, without those rows for the rest of the run
    /// ([`crate::kept::Undated`]); a table already so read, a forecast's
    /// later step's, stays as it is.
    pub(crate) fn drop_undated(&self, relation: Relation, undated: crate::kept::Undated) {
        lock(&self.shared)
            .undated
            .entry(undated_key(&relation))
            .or_insert(undated);
    }

    /// Leaves out of the later reads of the table `relation` names, as its
    /// rows with no date are, its rows whose date is too far to hold, told
    /// apart by `far`; a table whose rows with no date the run never leaves
    /// out stays as it is.
    pub(crate) fn leave_out_far(&self, relation: &Relation, far: crate::kept::FarDates) {
        if let Some(undated) = lock(&self.shared).undated.get_mut(&undated_key(relation)) {
            undated.far.get_or_insert(far);
        }
    }

    /// How the rows of the table `relation` names whose date is too far to
    /// hold are told apart, where the run leaves them out.
    fn far_dates(&self, relation: &Relation) -> Option<crate::kept::FarDates> {
        lock(&self.shared)
            .undated
            .get(&undated_key(relation))
            .and_then(|undated| undated.far.clone())
    }

    /// Whether the run may leave rows of the table `relation` names out for
    /// their date ([`crate::kept::drop_undated`]).
    pub(crate) fn dates_rows_of(&self, relation: &Relation) -> bool {
        lock(&self.shared)
            .undated
            .contains_key(&undated_key(relation))
    }

    /// Whether the run keeps one row a key of the table `relation` names.
    pub(crate) fn keeps_first(&self, relation: &Relation) -> bool {
        lock(&self.shared).repeated.contains_key(relation)
    }

    pub(crate) fn require_key(
        &self,
        relation: &Relation,
        table: &str,
        parts: &[String],
        reported: bool,
    ) {
        lock(&self.shared).required_keys.insert(
            key_relation(relation),
            crate::kept::RequiredKey {
                table: table.to_owned(),
                parts: parts.to_vec(),
                reported,
            },
        );
    }

    /// Once per table, even when a partial source repeats rows across reads.
    pub(crate) fn report_key(&self, relation: &Relation) -> bool {
        lock(&self.shared)
            .required_keys
            .get_mut(&key_relation(relation))
            .is_some_and(|key| !mem::replace(&mut key.reported, true))
    }

    pub(crate) fn required_key(&self, relation: &Relation) -> Option<crate::kept::RequiredKey> {
        if self.with_incomplete_keys {
            return None;
        }
        let shared = lock(&self.shared);
        if shared.required_keys.is_empty() {
            return None;
        }
        shared.required_keys.get(&key_relation(relation)).cloned()
    }

    /// Whether the run leaves rows of the table `relation` names out of
    /// every read: incomplete or repeated keys, the rows with no date its
    /// schema counted, or rows whose date is too far to hold.
    pub(crate) fn drops_rows(&self, relation: &Relation) -> bool {
        let shared = lock(&self.shared);
        shared.repeated.contains_key(relation)
            || (!shared.required_keys.is_empty()
                && shared.required_keys.contains_key(&key_relation(relation)))
            || shared
                .undated
                .get(&undated_key(relation))
                .is_some_and(|undated| {
                    undated.rows.is_some_and(|rows| rows > 0) || undated.far.is_some()
                })
    }

    /// Whether the source counts a column's rows with no value itself, in
    /// one count it declares (`count_rows` with `is_null`): the one way the
    /// run counts rows with no date, so a source is sent no request or
    /// filter it did not declare, and at most one count a table.
    pub(crate) fn counts_nulls(&self) -> Result<bool, CoreError> {
        let can = self.capabilities()?;
        Ok(can
            .optional
            .contains(&sdm_contract::data::OptionalRequest::CountRows)
            && can.filters.contains(&FilterKind::IsNull))
    }

    /// The rows with no date of the table `relation` names. Where its schema
    /// did not count them, they are counted once a run: none, and the table
    /// is read as any other; some, and it is read as one whose schema
    /// counted them.
    pub(crate) async fn count_undated(
        &self,
        relation: &Relation,
    ) -> Result<Option<u64>, CoreError> {
        let column = match lock(&self.shared).undated.get(&undated_key(relation)) {
            None => return Ok(Some(0)),
            Some(undated) => match undated.rows {
                Some(rows) => return Ok(Some(rows)),
                None => undated.column.clone(),
            },
        };
        let whole = self.whole();
        let count = |filters: Vec<Filter>| {
            let counted = DataRequest::CountRows {
                table: relation.clone(),
                filters,
            };
            let whole = whole.clone();
            async move { crate::materialize::row_count(&crate::describe::ask(&whole, counted).await?) }
        };
        // A source that does not count them itself leaves them uncounted.
        if !self.counts_nulls()? {
            return Ok(None);
        }
        let rows = count(vec![Filter::IsNull { column }]).await?;
        if let Some(undated) = lock(&self.shared).undated.get_mut(&undated_key(relation)) {
            undated.rows = Some(rows);
        }
        Ok(Some(rows))
    }

    /// The column `request` leaves out the rows holding no value of, where
    /// its table may hold rows with no date: every read of a table whose
    /// schema counted them, and every read but a window by its time column,
    /// which no such row enters, of one whose schema did not, or that holds
    /// a date too far to hold, on every source. The reads of the run's
    /// entities' own rows and of the report of a link's unlinked rows keep
    /// them ([`Asker::with_undated`]).
    fn undated_column(&self, relation: &Relation, request: &DataRequest) -> Option<String> {
        let shared = lock(&self.shared);
        let undated = shared.undated.get(&undated_key(relation))?;
        let windowed = matches!(
            request,
            DataRequest::Neighbors { window: Some(window), .. } if window.column == undated.time
        );
        match undated.rows {
            Some(0) if undated.far.is_none() => None,
            Some(rows) if rows > 0 => Some(undated.column.clone()),
            _ => (!windowed).then(|| undated.column.clone()),
        }
    }

    /// Says, once a run, the rows with no date the run leaves out of the
    /// table `relation` names, as frames say them: where its schema counted
    /// them, at its first read, with the rows a repeated key drops where it
    /// keeps one row a key; where not, once a read `met` one, counted then.
    async fn say_undated(&self, relation: &Relation, met: bool) {
        let (table, rows) = {
            let mut shared = lock(&self.shared);
            let kept = shared.repeated.contains_key(relation);
            let Some(undated) = shared.undated.get_mut(&undated_key(relation)) else {
                return;
            };
            if undated.said || (undated.rows.is_none() && !met) {
                return;
            }
            undated.said = true;
            // Read only for its dates too far to hold, which are said apart.
            if undated.rows == Some(0) {
                return;
            }
            let (table, rows) = (undated.table.clone(), undated.rows);
            if kept && let Some(rows) = rows {
                if let Some(repeated) = shared.repeated.get_mut(relation) {
                    repeated.undated = rows;
                }
                return;
            }
            (table, rows)
        };
        // Said with counts the source makes itself, as it declares them;
        // else said uncounted, where a read met such a row, and nothing is
        // sent.
        let counts = self.capabilities().is_ok_and(|can| {
            can.optional
                .contains(&sdm_contract::data::OptionalRequest::CountRows)
        });
        if !counts || (rows.is_none() && !self.counts_nulls().unwrap_or(false)) {
            if rows.is_none() && met {
                self.say_uncounted(relation, table);
            }
            return;
        }
        let whole = self.whole();
        let count = |filters: Vec<Filter>| {
            let whole = whole.clone();
            let relation = relation.clone();
            async move {
                let counted = DataRequest::CountRows {
                    table: relation,
                    filters,
                };
                match whole.fetch(counted) {
                    Ok(ask) => match ask.await {
                        Reply::Fetch(FetchResult::Data(data)) => {
                            crate::materialize::row_count(&data).ok()
                        }
                        _ => None,
                    },
                    Err(_) => None,
                }
            }
        };
        let Some(total) = count(Vec::new()).await else {
            return;
        };
        let undated = match rows {
            Some(rows) => rows,
            None => {
                let column = lock(&self.shared)
                    .undated
                    .get(&undated_key(relation))
                    .map(|undated| undated.column.clone());
                let Some(column) = column else {
                    return;
                };
                match count(vec![Filter::NotNull { column }]).await {
                    Some(dated) => total.saturating_sub(dated),
                    None => return,
                }
            }
        };
        self.say_dropped_rows(table, total, 0, undated);
    }

    /// This asker reading every row a source gives, the rows the run
    /// leaves out too: for a count of them, or a read of one stored value.
    pub(crate) fn whole(&self) -> Asker {
        Asker {
            whole: true,
            ..self.clone()
        }
    }

    /// Marks the table `relation` names as the run's entities': its rows
    /// with no date are never said dropped, as an entity's own such row is
    /// still scored ([`Asker::with_undated`]); other reads of it still
    /// leave them out.
    pub(crate) fn scores_entities_of(&self, relation: &Relation) {
        if let Some(undated) = lock(&self.shared).undated.get_mut(&undated_key(relation)) {
            undated.said = true;
        }
    }

    /// This asker reading rows with no date as any row, as before such rows
    /// were left out of other reads ([`crate::kept::Undated`]): the run's
    /// entities' own rows, an entity whose own date is empty still scored,
    /// drawn or looked up; and the reads of the report of a link's unlinked
    /// rows, which counts them as frames do.
    pub(crate) fn with_undated(&self) -> Asker {
        Asker {
            with_undated: true,
            ..self.clone()
        }
    }

    pub(crate) fn with_incomplete_keys(&self) -> Asker {
        Asker {
            with_incomplete_keys: true,
            ..self.clone()
        }
    }

    fn kept_columns(&self, relation: &Relation) -> Option<Vec<String>> {
        lock(&self.shared)
            .repeated
            .get(relation)
            .map(|repeated| repeated.columns.clone())
    }

    /// The rows the schema counted as repeating a key of the table
    /// `relation` names, where the run keeps one row a key of it.
    fn repeats(&self, relation: &Relation) -> Option<u64> {
        lock(&self.shared)
            .repeated
            .get(relation)
            .map(|repeated| repeated.repeats)
    }

    /// The Arrow data the body attached as `id`, left attached.
    fn attached(&self, id: AttachmentId) -> Option<ArrowData> {
        match lock(&self.shared).attachments.get(&id) {
            Some(Attachment::Arrow(data)) => Some(data.clone()),
            _ => None,
        }
    }

    /// `request`, a read of each seed's first rows of a table whose key
    /// repeats held to a number ([`crate::kept::Limited`]): the rows kept
    /// of each seed, a seed left short read again.
    fn kept_limited(
        &self,
        limited: crate::kept::Limited,
        request: DataRequest,
        relation: Relation,
        asked: Vec<String>,
    ) -> Ask {
        let asker = self.clone();
        Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::Fallback(Box::pin(async move {
                asker
                    .limited(limited, request, &relation, &asked)
                    .await
                    .unwrap_or_else(|reply| reply)
            })),
            budget: None,
            raw: false,
        }
    }

    /// The answer of [`Asker::kept_limited`]; any reply but data is the
    /// error.
    async fn limited(
        &self,
        mut limited: crate::kept::Limited,
        request: DataRequest,
        relation: &Relation,
        asked: &[String],
    ) -> Result<Reply, Reply> {
        let refused = |error: CoreError| Reply::Fetch(FetchResult::Refused(error));
        let undated = (!self.with_undated)
            .then(|| self.undated_column(relation, &request))
            .flatten();
        let raw = self.read_data(request).await?;
        let kept = self
            .kept_data(relation, raw.clone(), asked, undated.as_ref())
            .await?;
        let received = Arc::clone(&kept.received);
        limited.take(&raw, kept.clone()).map_err(refused)?;
        let Some(mut retry) = limited.again().map_err(refused)? else {
            return Ok(Reply::Fetch(FetchResult::Data(kept)));
        };
        loop {
            let (seeds, original) = retry;
            let id = self.attach(Attachment::Arrow(seeds)).map_err(refused)?;
            let mut raw = self.read_data(limited.request(id)).await?;
            crate::kept::Limited::restore(&mut raw, &original).map_err(refused)?;
            let kept = self
                .kept_data(relation, raw.clone(), asked, undated.as_ref())
                .await?;
            limited.take(&raw, kept).map_err(refused)?;
            match limited.again().map_err(refused)? {
                Some(next) => retry = next,
                None => break,
            }
        }
        limited
            .data(received)
            .map(|data| Reply::Fetch(FetchResult::Data(data)))
            .map_err(refused)
    }

    /// The data `request` reads as the source answers it; any other reply
    /// is the error.
    async fn read_data(&self, request: DataRequest) -> Result<ArrowData, Reply> {
        match self.fetch_read(request, None) {
            Ok(ask) => match ask.await {
                Reply::Fetch(FetchResult::Data(data)) => Ok(data),
                other => Err(other),
            },
            Err(error) => Err(Reply::Fetch(FetchResult::Refused(error))),
        }
    }

    /// `raw`, a `neighbors` read of the table `relation` names, kept to its
    /// rows kept ([`Asker::kept_reply`]); any other reply is the error.
    async fn kept_data(
        &self,
        relation: &Relation,
        raw: ArrowData,
        asked: &[String],
        undated: Option<&String>,
    ) -> Result<ArrowData, Reply> {
        let seen = Mutex::new(BTreeSet::new());
        match self
            .kept_page(
                crate::kept::Read::Neighbors,
                relation,
                raw,
                asked,
                &seen,
                undated,
            )
            .await
        {
            Reply::Fetch(FetchResult::Data(data)) => Ok(data),
            other => Err(other),
        }
    }

    /// `inner`, a read of a table whose key repeats, each page kept to the
    /// rows kept ([`crate::kept::Repeated::keep`]), or of one whose time
    /// column `undated` holds no date in some rows, without those rows; with
    /// only the columns `asked` of the table.
    fn kept_pages(
        &self,
        inner: Ask,
        budget: Option<Box<Budget>>,
        read: crate::kept::Read,
        relation: Relation,
        asked: Vec<String>,
        undated: Option<String>,
    ) -> Ask {
        // A cached value can widen one lookup page. Assemble the bounded
        // lookup before substitution so every row gets the same types.
        // The inner fetch still checks each raw page against the budget.
        let combine = read == crate::kept::Read::Lookup && self.keeps_first(&relation);
        let seen = Arc::new(Mutex::new(BTreeSet::new()));
        let asker = self.clone();
        let keep = move |data: ArrowData| -> Pin<Box<dyn Future<Output = Reply> + Send>> {
            let (asker, relation, asked, seen, undated) = (
                asker.clone(),
                relation.clone(),
                asked.clone(),
                Arc::clone(&seen),
                undated.clone(),
            );
            Box::pin(async move {
                asker
                    .kept_page(read, &relation, data, &asked, &seen, undated.as_ref())
                    .await
            })
        };
        match budget {
            Some(budget) if !combine => {
                self.map_pages(inner, *budget, PageMode::Single, move |data, _| {
                    let kept = keep(data);
                    Box::pin(async move { (kept.await, false) })
                })
            }
            budget => Ask {
                shared: Arc::clone(&self.shared),
                state: AskState::Fallback(Box::pin(async move {
                    match inner.await {
                        Reply::Fetch(FetchResult::Data(data)) => keep(data).await,
                        other => other,
                    }
                })),
                budget,
                raw: false,
            },
        }
    }

    /// A repeated key keeps its first row even if the date check then drops it.
    async fn kept_page(
        &self,
        read: crate::kept::Read,
        relation: &Relation,
        data: ArrowData,
        asked: &[String],
        seen: &Mutex<BTreeSet<(i64, Vec<u8>)>>,
        undated: Option<&String>,
    ) -> Reply {
        let Some(column) = undated else {
            return self.kept_reply(read, relation, data, asked, seen).await;
        };
        self.say_undated(relation, false).await;
        let mut keep = asked.to_vec();
        keep.extend((!asked.contains(column)).then(|| column.clone()));
        let reply = self.kept_reply(read, relation, data, &keep, seen).await;
        let Reply::Fetch(FetchResult::Data(data)) = reply else {
            return reply;
        };
        match crate::kept::dated(data, column, asked, self.far_dates(relation).as_ref()) {
            Ok((data, left)) => {
                if left > 0 {
                    self.say_undated(relation, true).await;
                }
                Reply::Fetch(FetchResult::Data(data))
            }
            Err(error) => Reply::Fetch(FetchResult::Refused(error)),
        }
    }

    /// `data` kept to the rows kept of the table `relation` names; the
    /// first time the run reads that table, its dropped rows said.
    async fn kept_reply(
        &self,
        read: crate::kept::Read,
        relation: &Relation,
        data: ArrowData,
        asked: &[String],
        seen: &Mutex<BTreeSet<(i64, Vec<u8>)>>,
    ) -> Reply {
        let data = if let Some(key) = self.required_key(relation) {
            let columns = self.kept_columns(relation);
            match key.complete(data, columns.as_deref().unwrap_or(asked)) {
                Ok((data, dropped)) => {
                    if dropped && self.report_key(relation) {
                        self.warn(CoreWarning::new(Sentence::FrameRowsDropped, "incomplete primary key")
                            .with_field("summary", Detail::text(format!(
                                "{}: rows missing part of the primary key ({}) were dropped",
                                key.table, key.parts.join(", ")
                            ))));
                    }
                    data
                }
                Err(error) => return Reply::Fetch(FetchResult::Refused(error)),
            }
        } else {
            data
        };
        let kept = {
            let mut shared = lock(&self.shared);
            let Some(repeated) = shared.repeated.get_mut(relation) else {
                return Reply::Fetch(FetchResult::Data(data));
            };
            let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
            repeated.keep(read, data, asked, &mut seen).map(|data| {
                let first = !mem::replace(&mut repeated.said, true);
                (
                    data,
                    first.then(|| (repeated.table.clone(), repeated.repeats, repeated.undated)),
                )
            })
        };
        match kept {
            Ok((data, first)) => {
                if let Some((table, repeats, undated)) = first {
                    self.say_dropped(relation, table, repeats, undated).await;
                }
                Reply::Fetch(FetchResult::Data(data))
            }
            Err(error) => Reply::Fetch(FetchResult::Refused(error)),
        }
    }

    /// The warning frames give of a table's dropped rows, for the table
    /// `relation` names: `repeats` rows of its rows, which one count of the
    /// source gives, drop as repeating a key, and `undated` as holding no
    /// date. Unsaid where the count fails. The count reads every row, the
    /// in-memory fallback's scans too.
    async fn say_dropped(&self, relation: &Relation, table: String, repeats: u64, undated: u64) {
        let counted = DataRequest::CountRows {
            table: relation.clone(),
            filters: Vec::new(),
        };
        let rows = match self.whole().fetch(counted) {
            Ok(ask) => match ask.await {
                Reply::Fetch(FetchResult::Data(data)) => crate::materialize::row_count(&data).ok(),
                _ => None,
            },
            Err(_) => None,
        };
        if let Some(rows) = rows {
            self.say_dropped_rows(table, rows, repeats, undated);
        }
    }

    /// The warning that the rows with no date of the table `relation` names,
    /// `table`, were left out and not counted, the source counting no such
    /// rows itself.
    fn say_uncounted(&self, relation: &Relation, table: String) {
        let column = lock(&self.shared)
            .undated
            .get(&undated_key(relation))
            .map(|undated| undated.column.clone())
            .unwrap_or_default();
        self.warn(
            CoreWarning::new(
                Sentence::UndatedRowsUncounted,
                "rows with no date left out, not counted",
            )
            .with_field("table", Detail::text(table))
            .with_field("column", Detail::text(column)),
        );
    }

    /// The warning frames give of a table's dropped rows: of its `rows`
    /// rows, `repeats` repeat a key and `undated` hold no date.
    fn say_dropped_rows(&self, table: String, rows: u64, repeats: u64, undated: u64) {
        let size = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
        let dropped = sdm_engine::frames::DroppedRows {
            table,
            input: size(rows),
            null_keys: 0,
            duplicate_keys: size(repeats),
            null_times: size(undated),
        };
        if let Some(summary) = sdm_engine::frames::DroppedRows::summary(&[dropped]) {
            self.warn(
                CoreWarning::new(Sentence::FrameRowsDropped, "source rows dropped")
                    .with_field("summary", Detail::text(summary)),
            );
        }
    }

    /// Reads the table `relation` names with the hidden time column `time`
    /// derives for the rest of the run (`materialize::derived`).
    pub(crate) fn derive_time(
        &self,
        relation: Relation,
        time: Arc<crate::materialize::derived::DerivedTime>,
    ) {
        lock(&self.shared).derived.insert(relation, time);
    }

    /// Whether the run derives the time of the table `relation` names
    /// ([`Asker::derive_time`]).
    pub(crate) fn derives(&self, relation: &Relation) -> bool {
        lock(&self.shared).derived.contains_key(relation)
    }

    /// The time the run derives of the table `relation` names, where it
    /// derives one ([`Asker::derive_time`]).
    pub(crate) fn derived(
        &self,
        relation: &Relation,
    ) -> Option<Arc<crate::materialize::derived::DerivedTime>> {
        lock(&self.shared).derived.get(relation).cloned()
    }

    /// The answer to `request` where it names a table whose time the run
    /// derives and the source cannot answer it as asked: a `scan` or a
    /// `lookup` naming the time asked without it and the time computed on
    /// the rows returned; a `neighbors` naming the time, and any other
    /// request, by the in-memory fallback, which reads the table by such
    /// scans. None where the source answers it as asked.
    fn derived_time(
        &self,
        request: &DataRequest,
        budget: Option<&Budget>,
    ) -> Result<Option<Ask>, CoreError> {
        // A later forecast step or ranking candidate may inspect this table
        // again. Derived clocks change its rows, never its source catalog.
        if matches!(request, DataRequest::Describe { .. }) {
            return Ok(None);
        }
        let shared = lock(&self.shared);
        if shared.derived.is_empty()
            || !request
                .relations()
                .iter()
                .any(|(_, relation)| shared.derived.contains_key(*relation))
        {
            return Ok(None);
        }
        // A count of a link's empty rows, which keeps the rows with no date
        // (the report's), is the source's: no filter names the time the run
        // derives, and the in-memory fallback would read every row it counts.
        if self.with_undated
            && let DataRequest::CountRows { table, filters } = request
            && let Some(time) = shared.derived.get(table)
            && filters
                .iter()
                .all(|f| matches!(f, Filter::IsNull { column } if column != time.column()))
        {
            return Ok(None);
        }
        let own = match request {
            DataRequest::Scan { table, .. }
            | DataRequest::Lookup { table, .. }
            | DataRequest::SampleEntities { table, .. }
            | DataRequest::Neighbors { table, .. } => shared.derived.get(table).cloned(),
            _ => None,
        };
        drop(shared);
        let answer = |answer: std::pin::Pin<Box<dyn Future<Output = Reply> + Send>>| Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::Fallback(answer),
            budget: None,
            raw: false,
        };
        match (request, own) {
            (
                DataRequest::Scan {
                    columns, filters, ..
                },
                Some(time),
            ) => {
                let hidden = time.column();
                let named = columns.iter().any(|c| c == hidden)
                    || filters.iter().any(|f| f.columns().contains(&hidden));
                if named {
                    crate::materialize::derived::scan(
                        self.clone(),
                        time,
                        request.clone(),
                        budget.cloned(),
                    )
                    .map(Some)
                } else {
                    Ok(None)
                }
            }
            // A scan of another table naming this one in a nested filter
            // is the source's, as the core sends no such filter on a time
            // it derives.
            (DataRequest::Scan { .. }, None) => Ok(None),
            // A native draw keeps the provider's reservoir and order.
            (DataRequest::SampleEntities { filters, .. }, Some(time))
                if !time.native_sample(self, filters)? =>
            {
                self.fallback(request).map(Some)
            }
            (
                DataRequest::Lookup { columns, .. } | DataRequest::SampleEntities { columns, .. },
                Some(time),
            ) => Ok(columns.iter().any(|c| c == time.column()).then(|| {
                answer(Box::pin(crate::materialize::derived::project(
                    self.clone(),
                    time,
                    request.clone(),
                )))
            })),
            (
                DataRequest::Neighbors {
                    columns,
                    window,
                    order,
                    ..
                },
                Some(time),
            ) if !columns.iter().any(|c| c == time.column())
                && window.as_ref().is_none_or(|w| w.column != time.column())
                && order
                    .as_ref()
                    .is_none_or(|o| o.0.iter().all(|t| t.column != time.column())) =>
            {
                Ok(None)
            }
            _ => self.fallback(request).map(Some),
        }
    }

    /// Whether `request` reads a relation the run holds ([`Asker::hold`]).
    fn holds_any(&self, request: &DataRequest) -> bool {
        let shared = lock(&self.shared);
        !shared.held.is_empty()
            && request
                .relations()
                .iter()
                .any(|(_, relation)| shared.held.contains_key(*relation))
    }

    /// Reads every later request through `folds`, the hidden columns of the
    /// run's schema (`composite-keys.md`).
    pub(crate) fn fold(&self, folds: crate::folding::Folds) {
        lock(&self.shared).folds = (!folds.is_empty()).then(|| Arc::new(folds));
    }

    /// The Arrow data attached as `id`, taken from the run.
    pub(crate) fn taken(&self, id: AttachmentId) -> Result<ArrowData, CoreError> {
        self.take_attached(id)
    }

    fn fetch_unfolded(&self, request: DataRequest) -> Result<Ask, CoreError> {
        let Some(data) = &self.data else {
            return Err(internal(
                "the operation asked for data and names no provider",
            ));
        };
        if let Some(ask) = self.in_memory(&request)? {
            return Ok(ask);
        }
        let request = self.guarded(request);
        let limits = match data.route(&request)? {
            Route::Plan(plan) => {
                let plans = self.bind(data, &request, plan)?;
                return Ok(self.ask_bound(plans));
            }
            Route::Fallback(limits) => self.remaining_limits(limits),
        };
        // The in-memory fallback: the request is never the host's;
        // its seeds, attached for the host, come back to the core.
        let seeds = match &request {
            DataRequest::Neighbors { seeds, .. } | DataRequest::Lookup { seeds, .. } => {
                Some(self.take_attached(seeds.attachment)?)
            }
            _ => None,
        };
        Ok(Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::Fallback(Box::pin(crate::fallback::answer(
                self.clone(),
                request,
                limits,
                seeds,
            ))),
            budget: None,
            raw: false,
        })
    }

    /// Holds `rows` as the relation `relation` for the rest of the run:
    /// a table the run made itself, such as a table of a column's values,
    /// or a table it reads through a filter of its own
    /// (`per-value-entities.md`, the `Scan` fallback). Every request naming
    /// it is answered from these rows, a `scan` directly and any other by
    /// the in-memory fallback over them, whatever the provider declares.
    pub(crate) fn hold(&self, relation: Relation, rows: RecordBatch) {
        lock(&self.shared).held.insert(relation, rows);
    }

    /// Whether the run holds `relation` in memory ([`Asker::hold`]).
    /// Whether the run's schema folds a key of several columns of any of
    /// `relations` into a hidden column (`composite-keys.md`).
    pub(crate) fn folds_any<'r>(&self, mut relations: impl Iterator<Item = &'r Relation>) -> bool {
        let folds = lock(&self.shared).folds.clone();
        folds.is_some_and(|folds| relations.any(|relation| folds.folds(relation)))
    }

    /// Whether `column` of `relation` is a hidden column of a folded key.
    pub(crate) fn folds_column(&self, relation: &Relation, column: &str) -> bool {
        let folds = lock(&self.shared).folds.clone();
        folds.is_some_and(|folds| folds.folds_column(relation, column))
    }

    pub(crate) fn holds(&self, relation: &Relation) -> bool {
        self.held_rows(relation).is_some()
    }

    pub(crate) fn held_rows(&self, relation: &Relation) -> Option<usize> {
        lock(&self.shared)
            .held
            .get(relation)
            .map(RecordBatch::num_rows)
    }

    /// The answer to `request` from the relations the run holds, where it
    /// names one: a `scan`'s rows, projected and cut to its limit; any
    /// other request by the in-memory fallback over them, which reads
    /// them by scans answered here.
    fn in_memory(&self, request: &DataRequest) -> Result<Option<Ask>, CoreError> {
        let shared = lock(&self.shared);
        if shared.held.is_empty()
            || !request
                .relations()
                .iter()
                .any(|(_, relation)| shared.held.contains_key(*relation))
        {
            return Ok(None);
        }
        if let DataRequest::Scan {
            table,
            columns,
            filters,
            limit,
        } = request
        {
            let rows = shared
                .held
                .get(table)
                .ok_or_else(|| internal("a scan names a held relation beside another"))?;
            let mut rows = rows.clone();
            if !filters.is_empty() {
                let mask = crate::value_filter::may_hold(&rows, filters)?;
                rows = arrow_select::filter::filter_record_batch(&rows, &mask.into())
                    .map_err(|_| internal("a held relation's filters do not apply"))?;
            }
            if let Some(limit) = limit {
                let most = usize::try_from(*limit).unwrap_or(usize::MAX);
                rows = rows.slice(0, rows.num_rows().min(most));
            }
            let indices: Vec<usize> = columns
                .iter()
                .map(|name| {
                    rows.schema()
                        .index_of(name)
                        .map_err(|_| internal("a scan of a held relation names a column it lacks"))
                })
                .collect::<Result<_, _>>()?;
            let rows = rows
                .project(&indices)
                .map_err(|_| internal("a held relation's columns do not project"))?;
            let data = ArrowData::new(rows.schema(), vec![rows]);
            return Ok(Some(Ask {
                shared: Arc::clone(&self.shared),
                state: AskState::Fallback(Box::pin(std::future::ready(Reply::Fetch(
                    FetchResult::Data(data),
                )))),
                budget: None,
                raw: false,
            }));
        }
        drop(shared);
        self.fallback(request).map(Some)
    }

    /// `request` answered by the in-memory fallback, whatever the provider
    /// declares.
    pub(crate) fn fallback(&self, request: &DataRequest) -> Result<Ask, CoreError> {
        let seeds = match request {
            DataRequest::Neighbors { seeds, .. } | DataRequest::Lookup { seeds, .. } => {
                Some(self.take_attached(seeds.attachment)?)
            }
            _ => None,
        };
        let limits = self.fallback_limits()?;
        Ok(Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::Fallback(Box::pin(crate::fallback::answer(
                self.clone(),
                request.clone(),
                limits,
                seeds,
            ))),
            budget: None,
            raw: false,
        })
    }

    /// Limits also apply to source reads used to derive an in-memory clock.
    pub(crate) fn fallback_limits(&self) -> Result<sdm_contract::data::FallbackLimits, CoreError> {
        let memory = lock(&self.shared).memory;
        let limits = self
            .capabilities()?
            .fallback
            .unwrap_or(sdm_contract::data::FallbackLimits {
                max_rows: u64::MAX,
                max_bytes: memory.map_or(u64::MAX, |memory| memory.available),
            });
        Ok(self.remaining_limits(limits))
    }

    /// A byte refusal may be retried on a smaller batch only when
    /// host memory is tighter than the provider's remaining allowance.
    pub(crate) fn host_limits_fallback(&self) -> Result<bool, CoreError> {
        let Some(host) = lock(&self.shared).memory else {
            return Ok(false);
        };
        // Enclosing reads subtract the same retained bytes from both.
        Ok(self.capabilities()?.fallback.is_none_or(|limits| {
            limits.max_bytes.saturating_sub(self.cached_key_bytes()) > host.available
        }))
    }

    fn cached_key_bytes(&self) -> u64 {
        let shared = lock(&self.shared);
        shared
            .repeated_keys
            .values()
            .chain(
                shared
                    .counted_keys
                    .values()
                    .filter_map(|summary| summary.example.as_ref()),
            )
            .flat_map(|data| &data.batches)
            .fold(0u64, |bytes, batch| {
                bytes.saturating_add(crate::memory::batch_bytes(batch).unwrap_or(u64::MAX))
            })
            .saturating_add(
                shared
                    .repeated
                    .values()
                    .fold(0u64, |bytes, kept| bytes.saturating_add(kept.bytes())),
            )
    }

    fn remaining_limits(
        &self,
        mut limits: sdm_contract::data::FallbackLimits,
    ) -> sdm_contract::data::FallbackLimits {
        limits.max_bytes = limits.max_bytes.saturating_sub(self.cached_key_bytes());
        if self.retained_memory != 0 {
            limits.max_bytes = limits.max_bytes.saturating_sub(self.retained_memory);
            if let Some(memory) = self.memory() {
                limits.max_bytes = limits.max_bytes.min(memory.available);
            }
        }
        limits
    }

    /// [`Asker::fetch`], the answer held to `budget` as each page arrives.
    pub(crate) fn fetch_within(
        &self,
        request: DataRequest,
        budget: Budget,
    ) -> Result<Ask, CoreError> {
        self.fetch_budgeted(request, Some(Box::new(budget)))
    }

    /// Transform admitted pages asynchronously while preserving the single
    /// fetch protocol. `true` stops after the transformed page (for a scan's
    /// accepted-row limit); raw rows remain cumulative across input pages.
    pub(crate) fn map_pages(
        &self,
        inner: Ask,
        budget: Budget,
        mode: PageMode,
        map: impl Fn(ArrowData, Budget) -> Pin<Box<dyn Future<Output = (Reply, bool)> + Send>>
        + Send
        + Sync
        + 'static,
    ) -> Ask {
        Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::Mapped(Box::new(Mapped {
                input: Some(Box::new(mode.pages(inner))),
                map: Arc::new(map),
                active: None,
                pages: None,
                budget: budget.clone(),
                rows: 0,
            })),
            budget: Some(Box::new(budget)),
            raw: false,
        }
    }

    /// `plan` bound as the run's provider binds it (`DataAccess::bind`):
    /// the key sets it names handed over as the core made them; each batch
    /// a fetch binds installed as one of the run's attachments, its fetch's
    /// plan naming it by that id; and each key set the core made that no
    /// fetch names any longer taken back, so the host is handed only what
    /// it binds. The plans of the fetches, in order.
    fn bind(
        &self,
        data: &DataAccess,
        request: &DataRequest,
        plan: FetchPlan,
    ) -> Result<Vec<PlannedFetch>, CoreError> {
        let named: BTreeSet<AttachmentId> = plan.key_sets.iter().copied().collect();
        let keys: BTreeMap<AttachmentId, KeyData> = {
            let shared = lock(&self.shared);
            named
                .iter()
                .filter_map(|id| match shared.attachments.get(id) {
                    Some(Attachment::Arrow(made)) => Some((
                        *id,
                        KeyData {
                            schema: Arc::clone(&made.schema),
                            batches: made.batches.clone(),
                        },
                    )),
                    _ => None,
                })
                .collect()
        };
        let bound = data.bind(request, plan, &keys)?;
        let mut shared = lock(&self.shared);
        let mut plans = Vec::with_capacity(bound.fetches.len());
        for fetch in bound.fetches {
            let mut installed = BTreeMap::new();
            for (local, batch) in fetch.batches {
                let id = attach(
                    &mut shared,
                    Attachment::Arrow(ArrowData::new(batch.schema, batch.batches)),
                )?;
                installed.insert(local, id);
            }
            let mut plan = fetch.plan;
            plan.rename_attachments(&installed);
            let mut asked = fetch.request;
            asked.rename_attachments(&installed);
            let known =
                |id: &AttachmentId| named.contains(id) || installed.values().any(|made| made == id);
            if !plan.key_sets.iter().all(known) {
                return Err(internal("a bound fetch binds a batch it does not hold"));
            }
            plans.push(PlannedFetch {
                plan,
                request: asked,
            });
        }
        let still: BTreeSet<AttachmentId> = plans
            .iter()
            .flat_map(|fetch| fetch.plan.key_sets.iter().copied())
            .collect();
        for id in named.difference(&still) {
            shared.attachments.remove(id);
        }
        Ok(plans)
    }

    /// The Arrow data the body attached as `id`, taken back before the host
    /// took it: the seeds of a request the fallback answers.
    fn take_attached(&self, id: AttachmentId) -> Result<ArrowData, CoreError> {
        match lock(&self.shared).attachments.remove(&id) {
            Some(Attachment::Arrow(data)) => Ok(data),
            _ => Err(internal("a request's seeds are not attached as Arrow")),
        }
    }

    /// What the run's provider declared it answers, for an operation that
    /// names one.
    pub fn capabilities(&self) -> Result<&ProviderCapabilities, CoreError> {
        self.data
            .as_ref()
            .map(DataAccess::capabilities)
            .ok_or_else(|| internal("the operation asked what its provider answers and names none"))
    }

    /// Whether the run's provider compares a window's bounds with the
    /// stored text of the window's column (`ProviderCapabilities::compares_stored_times`);
    /// `false` for an operation that names no provider.
    pub fn compares_stored_times(&self) -> bool {
        self.data
            .as_ref()
            .is_some_and(DataAccess::compares_stored_times)
    }

    /// Whether the run's provider orders a seeded sample by the key's data
    /// type (`ProviderCapabilities::samples_by_key_dtype`); `false` for an operation
    /// that names no provider.
    pub fn samples_by_key_dtype(&self) -> bool {
        self.data
            .as_ref()
            .is_some_and(DataAccess::samples_by_key_dtype)
    }

    /// Whether the reference reads the run's provider's floats with a NaN
    /// missing and `-0.0` as `0.0` (`ProviderCapabilities::reads_nan_as_missing`);
    /// `false` for an operation that names no provider.
    pub fn reads_nan_as_missing(&self) -> bool {
        self.data
            .as_ref()
            .is_some_and(DataAccess::reads_nan_as_missing)
    }

    /// The database the run's provider reads (`DataAccess::source_database`);
    /// `None` for a host provider or an operation that names no provider.
    pub fn source_database(&self) -> Option<String> {
        self.data.as_ref().and_then(DataAccess::source_database)
    }

    /// What the run's provider's failure says (`DataAccess::failure`); no
    /// fact where the run names no provider.
    pub fn failure(&self, error: &ProviderError) -> sdm_contract::data::FailureFacts {
        self.data
            .as_ref()
            .map(|data| data.failure(error))
            .unwrap_or_default()
    }

    /// The name forms the catalog read of `relation` tries, in order
    /// (`DataAccess::spellings`): `relation` as the run reads it alone
    /// where the run names no provider.
    pub fn spellings(&self, relation: &Relation) -> Vec<Relation> {
        let read = self.read_as(relation);
        match &self.data {
            Some(data) => data.spellings(&read),
            None => vec![read],
        }
    }

    /// `relation` as the run's provider reads it (`DataAccess::read_as`);
    /// as it is where the run names no provider.
    pub fn read_as(&self, relation: &Relation) -> Relation {
        // A table the run pinned is read where it pinned it (`Asker::pin`).
        if let Some(pinned) = lock(&self.shared).pinned.get(relation) {
            return pinned.clone();
        }
        self.data
            .as_ref()
            .map_or_else(|| relation.clone(), |data| data.read_as(relation))
    }

    /// The catalog answer `data` holds, the admitted answer to `request`,
    /// a `describe`: read by the run's data layer into the contract's
    /// dialect-neutral shape, so the operation reads no
    /// dialect's catalog.
    pub fn read(
        &self,
        request: &DataRequest,
        data: &ArrowData,
    ) -> Result<CatalogAnswer, CoreError> {
        let Some(access) = &self.data else {
            return Err(internal(
                "the operation read a catalog answer and names no provider",
            ));
        };
        access.read(request, &data.batches)
    }

    /// The answer to `request`, asked with `plan` in place of the data
    /// layer's: for the test-only operations, which drive plans of any size
    /// or shape.
    #[cfg(feature = "test-ops")]
    pub(crate) fn fetch_planned(&self, request: DataRequest, plan: FetchPlan) -> Ask {
        self.ask_planned(request, plan)
    }

    /// The answer to `request`, asked as the fetches `plans` bind it into,
    /// in one step: their answers joined in order, and the first that
    /// failed, in order, failing it.
    fn ask_bound(&self, mut plans: Vec<PlannedFetch>) -> Ask {
        if plans.len() == 1
            && let Some(fetch) = plans.pop()
        {
            return self.ask_planned(fetch.request, fetch.plan);
        }
        let expect = plans.first().map_or(ExpectedSchema::Discover {}, |fetch| {
            fetch.plan.expect.clone()
        });
        let parts = plans
            .into_iter()
            .map(|fetch| {
                let mut part = self.ask_planned(fetch.request, fetch.plan);
                part.raw = true;
                Part::Asking(Box::new(part))
            })
            .collect();
        Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::Chunks(Box::new(Chunked {
                parts,
                expect,
                schema: None,
            })),
            budget: None,
            raw: false,
        }
    }

    fn ask_planned(&self, request: DataRequest, plan: FetchPlan) -> Ask {
        Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::New(Asked::Fetch(Box::new((request, plan)))),
            budget: None,
            raw: false,
        }
    }

    /// The model's answer to `body`, sent to `endpoint` as it is.
    pub fn call_model(&self, endpoint: Endpoint, content_type: String, body: Vec<u8>) -> Ask {
        Ask {
            shared: Arc::clone(&self.shared),
            state: AskState::New(Asked::Call {
                endpoint,
                content_type,
                body,
            }),
            budget: None,
            raw: false,
        }
    }

    /// Attaches data a request names, such as a key set, and returns its id,
    /// or `INTERNAL_ERROR` once the run's ids are used up.
    pub fn attach(&self, attachment: Attachment) -> Result<AttachmentId, CoreError> {
        let mut shared = lock(&self.shared);
        attach(&mut shared, attachment)
    }

    /// The time since the run started, as the host last told it with a reply.
    pub fn elapsed(&self) -> std::time::Duration {
        lock(&self.shared).elapsed
    }

    /// Elapsed time supplied by the host, including work between replies.
    pub fn current_elapsed(&self) -> std::time::Duration {
        let (elapsed, read) = {
            let shared = lock(&self.shared);
            (shared.elapsed, shared.elapsed_ns.clone())
        };
        read.map_or(elapsed, |read| {
            elapsed.max(std::time::Duration::from_nanos(read()))
        })
    }

    /// The memory the host's process may still take, as the host read it
    /// when the run started; none where it cannot tell.
    pub fn memory(&self) -> Option<sdm_contract::facts::MemoryFact> {
        lock(&self.shared).memory.map(|mut memory| {
            memory.available = memory.available.saturating_sub(self.retained_memory);
            memory
        })
    }

    /// A child scope whose reads share the allowance with `bytes` its
    /// caller keeps alive. Descendants inherit all prior reservations.
    pub(crate) fn with_retained_memory(&self, bytes: u64) -> Self {
        let mut child = self.clone();
        child.retained_memory = child.retained_memory.saturating_add(bytes);
        child
    }

    /// Whether a recursive caller is keeping rows alive during this read.
    pub(crate) fn has_retained_memory(&self) -> bool {
        self.retained_memory != 0
    }

    /// Gives a warning, after every warning given before it.
    /// Gives `warning`, once a run: a call made of parts, such as a
    /// ranking's question per candidate, says each thing it notices once,
    /// not once a part.
    pub fn warn(&self, warning: CoreWarning) {
        let mut shared = lock(&self.shared);
        if !shared.warnings.contains(&warning) {
            shared.warnings.push(warning);
        }
    }

    /// Whether the rows `source` leaves unlinked from `target` are yet to
    /// be counted in this run, marking them counted: a call made of parts,
    /// such as a forecast's steps, counts them once.
    pub fn first_count(&self, source: &str, target: &str) -> bool {
        lock(&self.shared)
            .counted_links
            .insert((source.to_owned(), target.to_owned()))
    }

    /// Keeps `memo` as what the run leaves the host, in place of any kept
    /// before: what a `materialize` run has read of its source, which the
    /// host takes once the run ends, done or failed.
    pub fn keep(&self, memo: SamplerMemo) {
        lock(&self.shared).memo = Some(memo);
    }
}

fn attach(shared: &mut Shared, attachment: Attachment) -> Result<AttachmentId, CoreError> {
    let id = reserve(shared)?;
    shared.attachments.insert(id, attachment);
    Ok(id)
}

/// The run's next attachment id, or `INTERNAL_ERROR` once they are used up.
fn reserve(shared: &mut Shared) -> Result<AttachmentId, CoreError> {
    let Some(next) = shared.next_attachment.checked_add(1) else {
        return Err(exhausted(&mut *shared, "attachment"));
    };
    shared.next_attachment = next;
    Ok(AttachmentId(next))
}

/// A run's attachment numbering, shared with its host: the host layer
/// numbers what it sends on the run's behalf (a message carried whole as an
/// attachment) from the same sequence, so ids stay unique within the run.
/// It can be used while another call holds the run.
#[derive(Clone)]
pub struct AttachmentIds {
    shared: Arc<Mutex<Shared>>,
}

impl AttachmentIds {
    /// The run's next attachment id, or `INTERNAL_ERROR` once they are
    /// used up, which also ends the run at its next step.
    pub fn reserve(&self) -> Result<AttachmentId, CoreError> {
        reserve(&mut lock(&self.shared))
    }
}

/// Records that the run's ids of one kind are used up, and the error.
fn exhausted(shared: &mut Shared, what: &str) -> CoreError {
    let err = internal(&format!("the run used up its {what} ids"));
    shared.exhausted.get_or_insert_with(|| err.clone());
    err
}

enum Asked {
    /// Boxed: a request and its plan are far larger than a model call.
    Fetch(Box<(DataRequest, FetchPlan)>),
    Call {
        endpoint: Endpoint,
        content_type: String,
        body: Vec<u8>,
    },
}

/// One request, answered once the host replies to it.
#[must_use = "a request is only asked when it is awaited"]
pub struct Ask {
    shared: Arc<Mutex<Shared>>,
    state: AskState,
    /// What the answer may hold, checked as each page arrives.
    budget: Option<Box<Budget>>,
    /// A chunk of a request asked as several: its answer is kept as
    /// the provider handed it over, and held
    /// to its schema only once the request's chunks are joined.
    raw: bool,
}

/// What one fetch's answer may hold, the in-memory fallback's limits on a
/// scan it asks: checked as each page arrives, so past either the
/// run ends with that limit's error, at once, and no later page is asked
/// for or its failure awaited.
#[derive(Clone)]
pub(crate) struct Budget {
    pub(crate) rows: u64,
    pub(crate) bytes: u64,
    /// What the answer holds, in bytes, counted as its Arrow data's bytes
    /// times `copies`, and `per_row` for each row: the memory its reader
    /// goes on to hold for it. 1 and 0 hold the Arrow data alone.
    pub(crate) copies: u64,
    pub(crate) per_row: u64,
    pub(crate) past_rows: CoreError,
    pub(crate) past_bytes: CoreError,
}

impl Budget {
    fn usage(&self, data: &ArrowData) -> Result<(u64, u64, u64), CoreError> {
        let rows = data
            .batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>() as u64;
        if rows > self.rows {
            return Err(self.past_rows.clone());
        }
        let bytes = data.batches.iter().try_fold(0u64, |bytes, batch| {
            crate::memory::batch_bytes(batch).map(|size| bytes.saturating_add(size))
        })?;
        let held = bytes
            .saturating_mul(self.copies)
            .saturating_add(rows.saturating_mul(self.per_row));
        if held > self.bytes {
            return Err(self.past_bytes.clone());
        }
        Ok((rows, held, bytes))
    }

    fn charge(&mut self, data: &ArrowData) -> Result<(), CoreError> {
        let (rows, bytes, _) = self.usage(data)?;
        self.rows -= rows;
        self.bytes -= bytes;
        Ok(())
    }
}

/// The error of the limit `data` is past, where `budget` is given.
fn past(budget: &Option<Box<Budget>>, data: &ArrowData) -> Option<CoreError> {
    budget.as_ref().and_then(|budget| budget.usage(data).err())
}

/// One fetch of a request the data layer bound into several
/// ([`Asker::ask_bound`]): asked, or answered and kept until all are.
enum Part {
    Asking(Box<Ask>),
    Answered(Reply),
}

/// One fetch of a bound request ([`Asker::bind`]): its plan, and the
/// request it asks, the request bound or one part of it (a host provider's
/// request for some of its seeds).
struct PlannedFetch {
    plan: FetchPlan,
    request: DataRequest,
}

/// A request asked as several fetches ([`AskState::Chunks`]).
struct Chunked {
    parts: Vec<Part>,
    expect: ExpectedSchema,
    schema: Option<ArrowData>,
}

enum AskState {
    New(Asked),
    NextPage {
        fetch: Box<(DataRequest, FetchPlan)>,
        continuation: String,
        schema: ArrowData,
    },
    Mapped(Box<Mapped>),

    /// Asked as several fetches in one step, each a chunk of the request's
    /// key set, whose answers, joined in order, are the request's
    /// one answer: read as the run reads an answer (`data`, its
    /// `conform`) and held to `expect`, once, over the whole.
    Chunks(Box<Chunked>),
    /// Answered by the in-memory fallback, which asks its own
    /// requests of the host through the run.
    Fallback(Pin<Box<dyn Future<Output = Reply> + Send>>),
    /// Asked under the id; a fetch keeps its request and plan, to ask for
    /// the next page, and the pages read so far.
    Asked {
        id: ReplyId,
        fetch: Option<Box<(DataRequest, FetchPlan)>>,
        pages: Option<ArrowData>,
    },
    Answered,
}

type PageMap = Arc<
    dyn Fn(ArrowData, Budget) -> Pin<Box<dyn Future<Output = (Reply, bool)> + Send>> + Send + Sync,
>;
type Mapping = Pin<Box<dyn Future<Output = (Box<PageInput>, Reply, bool, u64)> + Send>>;

struct Mapped {
    input: Option<Box<PageInput>>,
    map: PageMap,
    active: Option<Mapping>,
    pages: Option<ArrowData>,
    budget: Budget,
    rows: u64,
}

/// The run's next reply id, or `None` once they are used up, which ends the
/// run with `INTERNAL_ERROR` at its next step.
fn next_reply(shared: &mut Shared) -> Option<ReplyId> {
    let Some(next) = shared.next_reply.checked_add(1) else {
        exhausted(shared, "reply");
        return None;
    };
    shared.next_reply = next;
    Some(ReplyId(next))
}

/// `page` added to the pages read before it, which it must match in
/// schema: a provider's pages are one answer.
fn add_page(pages: Option<ArrowData>, page: ArrowData) -> Result<ArrowData, CoreError> {
    add_part(pages, page, "page")
}

/// `more`, a `part` of an answer (a page, a chunk's answer), added to the
/// parts read before it, which it must match in schema.
fn add_part(
    earlier: Option<ArrowData>,
    more: ArrowData,
    part: &str,
) -> Result<ArrowData, CoreError> {
    let Some(mut earlier) = earlier else {
        return Ok(more);
    };
    if earlier.schema != more.schema || earlier.received != more.received {
        return Err(schema_mismatch(
            &format!("{part}s"),
            None,
            &format!("a {part} of the answer has another schema than the {part}s before it"),
        ));
    }
    earlier.batches.extend(more.batches);
    Ok(earlier)
}

/// A request asked as several fetches, `parts`, polled: pending until
/// every part is answered; then the first answer, in order, that is not
/// data, else every answer's data joined in order and held to `budget`.
fn poll_parts(
    parts: &mut Vec<Part>,
    expect: &ExpectedSchema,
    shared: &Mutex<Shared>,
    budget: &Option<Box<Budget>>,
    context: &mut Context<'_>,
) -> Poll<Reply> {
    let mut pending = false;
    let mut remaining = budget.clone();
    for part in parts.iter_mut() {
        if let Part::Asking(ask) = part {
            // A budgeted request reads chunks in order. A later child
            // cannot collect a whole answer outside the parent's allowance.
            if remaining.is_some() {
                ask.budget = remaining.clone();
            }
            match Pin::new(ask.as_mut()).poll(context) {
                Poll::Ready(reply) => *part = Part::Answered(reply),
                Poll::Pending if budget.is_some() => return Poll::Pending,
                Poll::Pending => pending = true,
            }
        }
        if budget.is_some()
            && let Part::Answered(reply) = part
            && !matches!(reply, Reply::Fetch(FetchResult::Data(_)))
        {
            return Poll::Ready(reply.clone());
        }
        if let (Some(remaining), Part::Answered(Reply::Fetch(FetchResult::Data(data)))) =
            (&mut remaining, part)
            && let Err(error) = remaining.charge(data)
        {
            return Poll::Ready(Reply::Fetch(FetchResult::Refused(error)));
        }
    }
    if pending {
        return Poll::Pending;
    }
    let mut joined = None;
    for part in mem::take(parts) {
        let Part::Answered(reply) = part else {
            unreachable!("every part is answered")
        };
        match reply {
            Reply::Fetch(FetchResult::Data(data)) => match add_part(joined, data, "chunk") {
                Ok(more) => joined = Some(more),
                Err(err) => {
                    lock(shared).exhausted.get_or_insert(err);
                    return Poll::Pending;
                }
            },
            other => return Poll::Ready(other),
        }
    }
    let Some(whole) = joined else {
        lock(shared)
            .exhausted
            .get_or_insert_with(|| internal("a request bound into no fetch"));
        return Poll::Pending;
    };
    // The whole answer held to the schema expected, once.
    let whole = match check_expected(expect, &whole).map(|()| whole) {
        Ok(whole) => whole,
        Err(err) => {
            lock(shared).exhausted.get_or_insert(err);
            return Poll::Pending;
        }
    };
    if let Some(err) = past(budget, &whole) {
        return Poll::Ready(Reply::Fetch(FetchResult::Refused(err)));
    }
    Poll::Ready(Reply::Fetch(FetchResult::Data(whole)))
}

impl Future for Ask {
    type Output = Reply;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Reply> {
        self.get_mut().poll_reply(context, false)
    }
}

impl Ask {
    /// Consume one admitted page without retaining prior pages. The caller
    /// carries its cumulative row count and retained-state allowance forward
    /// in `budget`. Ordinary fetches keep their existing whole-answer API.
    pub(crate) async fn next_page(&mut self, budget: Budget) -> Option<Reply> {
        if matches!(self.state, AskState::Answered) {
            return None;
        }
        self.budget = Some(Box::new(budget));
        Some(std::future::poll_fn(|context| self.poll_reply(context, true)).await)
    }

    fn poll_reply(&mut self, context: &mut Context<'_>, streamed: bool) -> Poll<Reply> {
        let this = self;
        if let AskState::Mapped(mapped) = &mut this.state {
            return match mapped.poll(&this.budget, context, streamed) {
                Poll::Ready((reply, done)) => {
                    if done {
                        this.state = AskState::Answered;
                    }
                    Poll::Ready(reply)
                }
                Poll::Pending => Poll::Pending,
            };
        }

        // The fallback's own asks, and a chunked request's fetches, lock the
        // run's state as they are polled.
        if let AskState::Fallback(answer) = &mut this.state {
            let result = answer.as_mut().poll(context).map(|reply| {
                if let Reply::Fetch(FetchResult::Data(data)) = &reply
                    && let Some(error) = past(&this.budget, data)
                {
                    return Reply::Fetch(FetchResult::Refused(error));
                }
                reply
            });
            if streamed && result.is_ready() {
                this.state = AskState::Answered;
            }
            return result;
        }
        if let AskState::Chunks(chunked) = &mut this.state {
            if streamed {
                return match chunked.poll_page(&this.budget, context) {
                    Poll::Ready((reply, done)) => {
                        if done {
                            this.state = AskState::Answered;
                        }
                        Poll::Ready(reply)
                    }
                    Poll::Pending => Poll::Pending,
                };
            }
            let Chunked { parts, expect, .. } = chunked.as_mut();
            let result = poll_parts(parts, expect, &this.shared, &this.budget, context);
            if streamed && result.is_ready() {
                this.state = AskState::Answered;
            }
            return result;
        }
        let mut shared = lock(&this.shared);
        match mem::replace(&mut this.state, AskState::Answered) {
            AskState::NextPage {
                fetch,
                continuation,
                schema,
            } => {
                let Some(id) = next_reply(&mut shared) else {
                    return Poll::Pending;
                };
                if this.raw {
                    shared.raw.insert(id);
                }
                let (request, plan) = (*fetch).clone();
                let purpose = shared.purpose;
                shared.fetches.push(FetchStep {
                    id,
                    request,
                    plan,
                    continuation: Some(continuation),
                    purpose,
                });
                this.state = AskState::Asked {
                    id,
                    fetch: Some(fetch),
                    pages: Some(schema),
                };
                Poll::Pending
            }
            AskState::New(asked) => {
                // Out of ids, the request is never asked; the run finishes
                // with the error at its next step.
                let Some(id) = next_reply(&mut shared) else {
                    return Poll::Pending;
                };
                let mut fetch = None;
                match asked {
                    Asked::Fetch(asked) => {
                        let (request, plan) = (*asked).clone();
                        if this.raw {
                            shared.raw.insert(id);
                        }
                        let purpose = shared.purpose;
                        shared.fetches.push(FetchStep {
                            id,
                            request,
                            plan,
                            continuation: None,
                            purpose,
                        });
                        fetch = Some(asked);
                    }
                    Asked::Call {
                        endpoint,
                        content_type,
                        body,
                    } => {
                        let Ok(body) = attach(&mut shared, Attachment::Bytes(body)) else {
                            return Poll::Pending;
                        };
                        shared.calls.push(ModelCall {
                            id,
                            endpoint,
                            content_type,
                            body,
                        });
                    }
                }
                this.state = AskState::Asked {
                    id,
                    fetch,
                    pages: None,
                };
                Poll::Pending
            }
            AskState::Asked { id, fetch, pages } => match shared.replies.remove(&id) {
                None => {
                    this.state = AskState::Asked { id, fetch, pages };
                    Poll::Pending
                }
                // A page: kept, and the next one asked for with the
                // provider's continuation, under a new id.
                Some(Reply::Fetch(FetchResult::Page { data, continuation })) => {
                    let pages = match add_page(pages, data) {
                        Ok(pages) => pages,
                        Err(err) => {
                            shared.exhausted.get_or_insert(err);
                            return Poll::Pending;
                        }
                    };
                    // Past the budget: no next page is asked for.
                    if let Some(err) = past(&this.budget, &pages) {
                        return Poll::Ready(Reply::Fetch(FetchResult::Refused(err)));
                    }
                    let Some(asked) = fetch else {
                        shared
                            .exhausted
                            .get_or_insert_with(|| internal("a page answered no fetch"));
                        return Poll::Pending;
                    };
                    if streamed {
                        this.state = AskState::NextPage {
                            fetch: asked,
                            continuation,
                            schema: ArrowData {
                                schema: Arc::clone(&pages.schema),
                                received: Arc::clone(&pages.received),
                                batches: Vec::new(),
                            },
                        };
                        return Poll::Ready(Reply::Fetch(FetchResult::Data(pages)));
                    }
                    let Some(next) = next_reply(&mut shared) else {
                        return Poll::Pending;
                    };
                    if this.raw {
                        shared.raw.insert(next);
                    }
                    let (request, plan) = (*asked).clone();
                    let purpose = shared.purpose;
                    shared.fetches.push(FetchStep {
                        id: next,
                        request,
                        plan,
                        continuation: Some(continuation),
                        purpose,
                    });
                    this.state = AskState::Asked {
                        id: next,
                        fetch: Some(asked),
                        pages: Some(pages),
                    };
                    Poll::Pending
                }
                // The last page, or the only one: the pages read as one
                // answer, held to the budget.
                Some(Reply::Fetch(FetchResult::Data(data))) => match add_page(pages, data) {
                    Ok(whole) => match past(&this.budget, &whole) {
                        Some(err) => Poll::Ready(Reply::Fetch(FetchResult::Refused(err))),
                        None => Poll::Ready(Reply::Fetch(FetchResult::Data(whole))),
                    },
                    Err(err) => {
                        shared.exhausted.get_or_insert(err);
                        Poll::Pending
                    }
                },
                Some(reply) => Poll::Ready(reply),
            },
            AskState::Fallback(_) | AskState::Chunks(_) | AskState::Mapped(_) => {
                unreachable!("polled above")
            }
            AskState::Answered => panic!("a request's reply was awaited after it was taken"),
        }
    }
}

impl Chunked {
    fn poll_page(
        &mut self,
        budget: &Option<Box<Budget>>,
        context: &mut Context<'_>,
    ) -> Poll<(Reply, bool)> {
        for part in &mut self.parts {
            let Part::Asking(ask) = part else {
                continue;
            };
            ask.budget = budget.clone();
            let Poll::Ready(reply) = ask.poll_reply(context, true) else {
                return Poll::Pending;
            };
            let Reply::Fetch(FetchResult::Data(data)) = reply else {
                return Poll::Ready((reply, true));
            };
            if let Err(error) = check_expected(&self.expect, &data) {
                return Poll::Ready((Reply::Fetch(FetchResult::Refused(error)), true));
            }
            let data = match add_page(self.schema.take(), data) {
                Ok(data) => data,
                Err(error) => {
                    return Poll::Ready((Reply::Fetch(FetchResult::Refused(error)), true));
                }
            };
            let schema = ArrowData {
                schema: Arc::clone(&data.schema),
                received: Arc::clone(&data.received),
                batches: Vec::new(),
            };
            self.schema = Some(schema.clone());
            if matches!(ask.state, AskState::Answered) {
                *part = Part::Answered(Reply::Fetch(FetchResult::Data(schema)));
            }
            let done = self
                .parts
                .iter()
                .all(|part| matches!(part, Part::Answered(_)));
            return Poll::Ready((Reply::Fetch(FetchResult::Data(data)), done));
        }
        Poll::Ready((
            Reply::Fetch(FetchResult::Refused(internal(
                "a request bound into no fetch",
            ))),
            true,
        ))
    }
}

pub(crate) enum PageMode {
    Single,
    Lookup { parent_scan_bytes: u64 },
}

impl PageMode {
    pub(crate) fn lookup_allowance(bytes: u64) -> u64 {
        (bytes / 32).min(16 * 1024 * 1024)
    }

    pub(crate) fn pages(self, ask: Ask) -> PageInput {
        PageInput {
            ask,
            mode: self,
            pending: None,
        }
    }
}

pub(crate) struct PageInput {
    ask: Ask,
    mode: PageMode,
    pending: Option<ArrowData>,
}

impl PageInput {
    pub(crate) async fn read(&mut self, budget: &mut Budget) -> Option<Reply> {
        let PageMode::Lookup { parent_scan_bytes } = self.mode else {
            return self.ask.next_page(budget.clone()).await;
        };
        let mut remaining = budget.clone();
        // A pending page can hold half the allowance. Keep room for a
        // parent scan even if the source returns every row.
        let available = budget
            .bytes
            .saturating_sub(parent_scan_bytes.saturating_mul(2));
        let mut bytes_left = PageMode::lookup_allowance(available);
        // A fallback can reread the whole parent for each batch. Coalesce
        // fixed-width pages only when there is room for the lookup workspace.
        let target = if parent_scan_bytes == 0 {
            bytes_left = bytes_left.min(256 * 1024);
            1024
        } else {
            (available / 2048).clamp(1024, 65_536)
        };
        let row_floor = budget.rows.saturating_sub(target);
        let mut pages = None;
        loop {
            let data = match self.pending.take() {
                Some(data) => data,
                None => match self.ask.next_page(remaining.clone()).await {
                    Some(Reply::Fetch(FetchResult::Data(data))) => data,
                    other => return other,
                },
            };
            let (rows, held, raw) = match remaining.usage(&data) {
                Ok(usage) => usage,
                Err(error) => return Some(Reply::Fetch(FetchResult::Refused(error))),
            };
            // A large page gets its own turn. While mapping the earlier pages
            // reserve only the buffered Arrow data, not a second working copy.
            if pages.is_some() && held > bytes_left {
                budget.bytes -= raw;
                self.pending = Some(data);
                break;
            }
            pages = match add_page(pages, data) {
                Ok(data) => Some(data),
                Err(error) => return Some(Reply::Fetch(FetchResult::Refused(error))),
            };
            remaining.rows -= rows;
            if rows == 0
                || remaining.rows <= row_floor
                || held >= bytes_left
                || matches!(self.ask.state, AskState::Answered)
            {
                break;
            }
            bytes_left -= held;
        }
        pages.map(|data| Reply::Fetch(FetchResult::Data(data)))
    }
}

impl Mapped {
    fn poll(
        &mut self,
        outer: &Option<Box<Budget>>,
        context: &mut Context<'_>,
        streamed: bool,
    ) -> Poll<(Reply, bool)> {
        loop {
            if self.active.is_none() {
                let mut input = self
                    .input
                    .take()
                    .expect("a mapped request retains its input");
                let mut budget = self.budget.clone();
                budget.rows = budget.rows.saturating_sub(self.rows);
                if let Some(outer) = outer {
                    budget.bytes = budget.bytes.min(outer.bytes);
                }
                if !streamed && let Some(pages) = &self.pages {
                    for batch in &pages.batches {
                        match crate::memory::batch_bytes(batch) {
                            Ok(bytes) => budget.bytes = budget.bytes.saturating_sub(bytes),
                            Err(error) => {
                                return Poll::Ready((
                                    Reply::Fetch(FetchResult::Refused(error)),
                                    true,
                                ));
                            }
                        }
                    }
                }
                let map = Arc::clone(&self.map);
                self.active = Some(Box::pin(async move {
                    let reply = input
                        .read(&mut budget)
                        .await
                        .expect("a mapped input has another page");
                    let done =
                        input.pending.is_none() && matches!(input.ask.state, AskState::Answered);
                    match reply {
                        Reply::Fetch(FetchResult::Data(data)) => {
                            let rows = data
                                .batches
                                .iter()
                                .map(|batch| batch.num_rows() as u64)
                                .sum();
                            let (reply, stop) = map(data, budget).await;
                            (input, reply, done || stop, rows)
                        }
                        other => (input, other, true, 0),
                    }
                }));
            }
            let Poll::Ready((input, reply, done, rows)) =
                self.active.as_mut().unwrap().as_mut().poll(context)
            else {
                return Poll::Pending;
            };
            self.active = None;
            self.input = Some(input);
            self.rows = self.rows.saturating_add(rows);
            let Reply::Fetch(FetchResult::Data(data)) = reply else {
                return Poll::Ready((reply, true));
            };
            let joined = match add_page(self.pages.take(), data) {
                Ok(data) => data,
                Err(error) => {
                    return Poll::Ready((Reply::Fetch(FetchResult::Refused(error)), true));
                }
            };
            if let Some(error) = past(outer, &joined) {
                return Poll::Ready((Reply::Fetch(FetchResult::Refused(error)), true));
            }
            if streamed {
                self.pages = Some(ArrowData {
                    schema: Arc::clone(&joined.schema),
                    received: Arc::clone(&joined.received),
                    batches: Vec::new(),
                });
                return Poll::Ready((Reply::Fetch(FetchResult::Data(joined)), done));
            }
            if done {
                return Poll::Ready((Reply::Fetch(FetchResult::Data(joined)), true));
            }
            self.pages = Some(joined);
        }
    }
}

type Body = Pin<Box<dyn Future<Output = Result<OperationResult, CoreError>> + Send>>;

/// One run of one operation; see the module documentation.
pub struct Run {
    state: State,
    /// `None` once the run has finished, been cancelled or poisoned.
    body: Option<Body>,
    shared: Arc<Mutex<Shared>>,
    /// The opaque vendor the run's provider hands over, as its data layer
    /// declares it ([`DataAccess::opaque_vendor`]).
    opaque_vendor: Option<String>,
}

fn protocol(sentence: Sentence, message: impl Into<String>) -> CoreError {
    CoreError::protocol(sentence, message)
}

impl Run {
    /// The run of the body `make` returns, given the [`Asker`] it asks
    /// through, for an operation that names no provider. Nothing of the
    /// body runs before the first [`Run::next`].
    pub fn new<F>(make: impl FnOnce(Asker) -> F) -> Self
    where
        F: Future<Output = Result<OperationResult, CoreError>> + Send + 'static,
    {
        Run::build(None, make)
    }

    /// [`Run::new`], for an operation whose data requests `data` plans.
    pub fn with_data<F>(data: DataAccess, make: impl FnOnce(Asker) -> F) -> Self
    where
        F: Future<Output = Result<OperationResult, CoreError>> + Send + 'static,
    {
        Run::build(Some(data), make)
    }

    fn build<F>(data: Option<DataAccess>, make: impl FnOnce(Asker) -> F) -> Self
    where
        F: Future<Output = Result<OperationResult, CoreError>> + Send + 'static,
    {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let opaque_vendor = data
            .as_ref()
            .and_then(DataAccess::opaque_vendor)
            .map(str::to_owned);
        let body = make(Asker {
            shared: Arc::clone(&shared),
            data,
            retained_memory: 0,
            whole: false,
            with_undated: false,
            with_incomplete_keys: false,
        });
        Self {
            state: State::Ready,
            body: Some(Box::pin(body)),
            shared,
            opaque_vendor,
        }
    }

    /// The vendor of the opaque Arrow extension types the run's provider
    /// hands over, as its data layer declares it; `None` for a provider
    /// that declares none, or an operation that names no provider. The host
    /// layer reads an opaque column by its vendor's layout only when the
    /// column names this vendor (B-43).
    pub fn opaque_vendor(&self) -> Option<&str> {
        self.opaque_vendor.as_deref()
    }

    /// The run's attachment numbering; see [`AttachmentIds`].
    pub fn attachment_ids(&self) -> AttachmentIds {
        AttachmentIds {
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn state(&self) -> RunState {
        match &self.state {
            State::Ready => RunState::Ready,
            State::AwaitingFetch(ids) => RunState::AwaitingFetch(ids.keys().copied().collect()),
            State::AwaitingModel(id) => RunState::AwaitingModel(*id),
            State::Finished => RunState::Finished,
            State::Cancelled => RunState::Cancelled,
            State::Poisoned => RunState::Poisoned,
        }
    }

    /// The error a run in a terminal state answers every call with.
    fn terminal(&self) -> Option<CoreError> {
        match self.state {
            State::Finished => Some(protocol(Sentence::RunFinished, "the run has finished")),
            State::Cancelled => Some(CoreError::new(
                Sentence::RunCancelled,
                "the run was cancelled",
            )),
            State::Poisoned => Some(protocol(
                Sentence::RunPoisoned,
                "the run panicked and can no longer be used",
            )),
            _ => None,
        }
    }

    /// What the run needs next: a batch of fetches, a model call, or its
    /// result. An error finishes the run.
    // The run protocol names this call `next`; a run is not an iterator.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Step, CoreError> {
        if let Some(err) = self.terminal() {
            return Err(err);
        }
        match &self.state {
            State::AwaitingFetch(ids) => {
                return Err(protocol(
                    Sentence::ReplyMissing,
                    format!("{} fetches have no reply yet", ids.len()),
                ));
            }
            State::AwaitingModel(id) => {
                return Err(protocol(
                    Sentence::ReplyMissing,
                    format!("model call {} has no reply yet", id.0),
                ));
            }
            _ => {}
        }
        let Some(mut body) = self.body.take() else {
            self.state = State::Poisoned;
            return Err(internal("a ready run has no body"));
        };
        // Poisoned until the poll returns: a panic in the body leaves it so.
        self.state = State::Poisoned;
        let polled = body.as_mut().poll(&mut Context::from_waker(Waker::noop()));
        match polled {
            Poll::Ready(Ok(result)) => {
                self.state = State::Finished;
                Ok(Step::Done { result })
            }
            Poll::Ready(Err(err)) => {
                self.state = State::Finished;
                // No message shows a hidden column of a key of several
                // columns (`composite-keys.md`, point 10).
                Err(sdm_contract::names::shown_error(err))
            }
            Poll::Pending => {
                let mut shared = lock(&self.shared);
                if let Some(err) = shared.exhausted.take() {
                    drop(shared);
                    self.state = State::Finished;
                    return Err(err);
                }
                let fetches = mem::take(&mut shared.fetches);
                let mut calls = mem::take(&mut shared.calls);
                drop(shared);
                let step = match (fetches.is_empty(), calls.len()) {
                    (false, 0) => {
                        self.state = State::AwaitingFetch(
                            fetches
                                .iter()
                                .map(|f| (f.id, f.plan.expect.clone()))
                                .collect(),
                        );
                        Step::Fetch { requests: fetches }
                    }
                    (true, 1) => {
                        let call = calls.pop().expect("one call");
                        self.state = State::AwaitingModel(call.id);
                        Step::CallModel(call)
                    }
                    (true, 0) => {
                        self.state = State::Finished;
                        return Err(internal("the operation waited on nothing it asked for"));
                    }
                    _ => {
                        self.state = State::Finished;
                        return Err(internal(
                            "the operation waited on a model call together with other requests",
                        ));
                    }
                };
                self.body = Some(body);
                Ok(step)
            }
        }
    }

    /// Use the host resolver for named timestamp formats in this run.
    pub(crate) fn with_zones(self, zones: Arc<dyn crate::Zones>) -> Run {
        lock(&self.shared).zones = Some(zones);
        self
    }

    /// The host's answer to fetch `id`. Data must match the schema the
    /// request expects back, stored with the request (check
    /// (b)): the same columns in the same order, by name, each of the
    /// expected closed-set type, holding the field metadata the request
    /// requires, and no nulls where it expects none. A mismatch is
    /// `PROVIDER_SCHEMA_MISMATCH`, and ends the run, as a refusal of data
    /// does; nothing is dropped, relabelled or filled. Each page of a paged
    /// answer is held to it as it arrives, as a whole answer is. A
    /// discovery request takes the schema the data declares.
    /// The run, its reads held to `memory`, the memory the host read its
    /// process may still take when the run started (`HostFacts::memory`).
    pub fn held_to(self, memory: Option<sdm_contract::facts::MemoryFact>) -> Run {
        lock(&self.shared).memory = memory;
        self
    }

    /// The time since the run started, in nanoseconds by the host's
    /// monotonic clock, as the host reads it with a reply: the core reads
    /// no clock. A time earlier than one told before leaves it as it was.
    pub fn tell_elapsed(&mut self, elapsed_ns: u64) {
        let mut shared = lock(&self.shared);
        shared.elapsed = shared
            .elapsed
            .max(std::time::Duration::from_nanos(elapsed_ns));
    }

    /// Supply elapsed time without making the core own a platform clock.
    pub fn with_elapsed(self, read: Arc<dyn Fn() -> u64 + Send + Sync>) -> Run {
        lock(&self.shared).elapsed_ns = Some(read);
        self
    }

    pub fn submit_fetch(&mut self, id: ReplyId, result: FetchResult) -> Result<(), CoreError> {
        if let Some(err) = self.terminal() {
            return Err(err);
        }
        match &mut self.state {
            State::AwaitingFetch(pending) if pending.contains_key(&id) => {
                // A chunk's answer is read with the request's other chunks,
                // once they are joined ([`poll_parts`]).
                if lock(&self.shared).raw.remove(&id) {
                    pending.remove(&id);
                    if pending.is_empty() {
                        self.state = State::Ready;
                    }
                    lock(&self.shared).replies.insert(id, Reply::Fetch(result));
                    return Ok(());
                }

                let State::AwaitingFetch(pending) = &mut self.state else {
                    unreachable!("matched above")
                };
                if let FetchResult::Data(data) | FetchResult::Page { data, .. } = &result
                    && let Err(mismatch) = check_expected(&pending[&id], data)
                {
                    self.end()?;
                    return Err(mismatch);
                }
                pending.remove(&id);
                if pending.is_empty() {
                    self.state = State::Ready;
                }
                lock(&self.shared).replies.insert(id, Reply::Fetch(result));
                Ok(())
            }
            State::AwaitingModel(call) if *call == id => Err(protocol(
                Sentence::WrongReply,
                format!("{} is a model call, not a fetch", id.0),
            )),
            _ => Err(unknown(id)),
        }
    }

    /// The host's answer to model call `id`.
    pub fn submit_model(&mut self, id: ReplyId, result: ModelResult) -> Result<(), CoreError> {
        if let Some(err) = self.terminal() {
            return Err(err);
        }
        match &self.state {
            State::AwaitingModel(call) if *call == id => {
                self.state = State::Ready;
                lock(&self.shared).replies.insert(id, Reply::Model(result));
                Ok(())
            }
            State::AwaitingFetch(pending) if pending.contains_key(&id) => Err(protocol(
                Sentence::WrongReply,
                format!("{} is a fetch, not a model call", id.0),
            )),
            _ => Err(unknown(id)),
        }
    }

    /// Cancels the run: its body is dropped and every later call is refused
    /// with `RUN_CANCELLED`.
    pub fn cancel(&mut self) -> Result<(), CoreError> {
        if let Some(err) = self.terminal() {
            return Err(err);
        }
        self.body = None;
        self.state = State::Cancelled;
        let mut shared = lock(&self.shared);
        shared.replies.clear();
        shared.attachments.clear();
        Ok(())
    }

    /// Ends the run because the host cannot hand it what it asked for, such
    /// as data the admission table refuses: its body is dropped, the
    /// replies it holds are discarded, and every later call is refused with
    /// `RUN_FINISHED`. Attachments it made stay until the host takes them.
    pub fn end(&mut self) -> Result<(), CoreError> {
        if let Some(err) = self.terminal() {
            return Err(err);
        }
        self.body = None;
        self.state = State::Finished;
        lock(&self.shared).replies.clear();
        Ok(())
    }

    /// Marks the run unusable after a panic the host contained outside it.
    pub fn poison(&mut self) {
        self.body = None;
        self.state = State::Poisoned;
    }

    /// The warnings given since this was last called, in order. A host takes
    /// them after every call, whether it succeeded or not.
    pub fn take_warnings(&mut self) -> Vec<CoreWarning> {
        mem::take(&mut lock(&self.shared).warnings)
            .into_iter()
            .map(sdm_contract::names::shown_warning)
            .collect()
    }

    /// Takes an attachment a step names (a key set, a model call's body).
    pub fn take_attachment(&mut self, id: AttachmentId) -> Option<Attachment> {
        lock(&self.shared).attachments.remove(&id)
    }

    /// Takes the sampler state the run left, its memo
    /// attached as JSON under the run's next id, for the host to take; none
    /// when the run kept none, or it was taken. A host takes it once the
    /// run has ended, whether it finished or failed.
    pub fn take_sampler_state(&mut self) -> Result<Option<SamplerState>, CoreError> {
        let mut shared = lock(&self.shared);
        let Some(memo) = shared.memo.take() else {
            return Ok(None);
        };
        let bytes =
            serde_json::to_vec(&memo).map_err(|_| internal("a sampler memo does not serialize"))?;
        let id = attach(&mut shared, Attachment::Bytes(bytes))?;
        Ok(Some(SamplerState {
            version: SAMPLER_STATE_VERSION,
            memo: id,
        }))
    }
}

/// The refusal of fetched data whose schema is not the one asked for:
/// `check` names which check found it, `declared` (a batch against its
/// attachment's schema) or `expected` (the data against its request's).
pub fn schema_mismatch(check: &str, column: Option<&str>, reason: &str) -> CoreError {
    let mut error = CoreError::new(
        Sentence::ProviderSchemaMismatch,
        format!("the provider's data does not match the {check} schema: {reason}"),
    )
    .with_field("check", Detail::text(check))
    .with_field("reason", Detail::text(reason));
    if let Some(column) = column {
        error = error.with_field("column", Detail::text(column));
    }
    error
}

/// Check (b): `data` against the schema its request expects back.
fn check_expected(expect: &ExpectedSchema, data: &ArrowData) -> Result<(), CoreError> {
    let ExpectedSchema::Schema { fields, optional } = expect else {
        return Ok(());
    };
    let mismatch = |column: Option<&str>, reason: &str| schema_mismatch("expected", column, reason);
    let got = data.schema.fields();
    if got.len() < fields.len() {
        return Err(mismatch(None, "the number of columns differs"));
    }
    // The columns past those every source sends are some of the optional
    // ones, in their order (contract v76).
    let mut wanted = fields.iter().collect::<Vec<_>>();
    let mut rest = optional.iter();
    for field in got.iter().skip(fields.len()) {
        match rest
            .by_ref()
            .find(|optional| optional.name == *field.name())
        {
            Some(optional) => wanted.push(optional),
            None => return Err(mismatch(None, "the number of columns differs")),
        }
    }
    for (index, (field, expected)) in got.iter().zip(wanted).enumerate() {
        let name = expected.name.as_str();
        if field.name() != name {
            return Err(mismatch(Some(name), "a column's name differs"));
        }
        match ColumnType::from_arrow(name, field.data_type()) {
            Ok(column_type) if column_type == expected.column_type => {}
            _ => return Err(mismatch(Some(name), "a column's type differs")),
        }
        if expected
            .metadata
            .iter()
            .any(|(key, value)| field.metadata().get(key) != Some(value))
        {
            return Err(mismatch(
                Some(name),
                "a column lacks metadata the request requires",
            ));
        }
        if !expected.nullable
            && data
                .batches
                .iter()
                .any(|b| b.column(index).null_count() > 0)
        {
            return Err(mismatch(
                Some(name),
                "a column holds nulls the request does not take",
            ));
        }
    }
    Ok(())
}

fn unknown(id: ReplyId) -> CoreError {
    protocol(
        Sentence::UnknownReply,
        format!(
            "the run is not waiting on {}: it is unknown, stale or already answered",
            id.0
        ),
    )
}

pub(crate) fn internal(message: &str) -> CoreError {
    CoreError::new(Sentence::Internal, message)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use sdm_contract::data::{DataRequest, DescribePart, ExpectedSchema, FetchPlan, field};
    use sdm_contract::run::Endpoint;
    use sdm_contract::{ColumnType, ErrorCode};

    use super::{ArrowData, Attachment, FetchResult, Run, RunState, Step, lock};

    fn describe() -> DataRequest {
        DataRequest::Describe {
            tables: vec![],
            part: DescribePart::Tables,
        }
    }

    #[test]
    fn candidate_clock_advances_without_replies_or_changing_sampling_time() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let now = Arc::new(AtomicU64::new(10));
        let read = now.clone();
        let mut run = Run::new(move |asker| async move {
            assert_eq!(asker.current_elapsed().as_nanos(), 10);
            now.store(50, Ordering::Relaxed);
            assert_eq!(asker.current_elapsed().as_nanos(), 50);
            assert_eq!(asker.elapsed().as_nanos(), 0);
            Ok(sdm_contract::ops::OperationResult::ValidateQuery(
                sdm_contract::ops::QueryValidation {
                    accepted: true,
                    diagnostics: vec![],
                    query: None,
                },
            ))
        })
        .with_elapsed(Arc::new(move || read.load(Ordering::Relaxed)));
        assert!(matches!(run.next().unwrap(), Step::Done { .. }));
    }

    #[test]
    fn retained_memory_is_inherited_without_changing_the_parent_scope() {
        use sdm_contract::facts::{MemoryFact, MemoryReading};
        let mut run = Run::new(|asker| async move {
            let child = asker.with_retained_memory(300);
            let grandchild = child.with_retained_memory(500);
            assert_eq!(asker.memory().unwrap().available, 1000);
            assert_eq!(child.memory().unwrap().available, 700);
            assert_eq!(grandchild.memory().unwrap().available, 200);
            assert_eq!(grandchild.clone().memory().unwrap().available, 200);
            assert_eq!(
                grandchild
                    .with_retained_memory(u64::MAX)
                    .memory()
                    .unwrap()
                    .available,
                0
            );
            Ok(sdm_contract::ops::OperationResult::ValidateQuery(
                sdm_contract::ops::QueryValidation {
                    accepted: true,
                    diagnostics: vec![],
                    query: None,
                },
            ))
        })
        .held_to(Some(MemoryFact {
            available: 1000,
            read_from: MemoryReading::Cgroup,
        }));
        assert!(matches!(run.next().unwrap(), Step::Done { .. }));
    }

    #[test]
    fn a_runs_error_and_warning_name_tables_of_values_as_the_callers_columns() {
        // Registered in the CHANGELOG: run errors and warnings name a table
        // of values as the column whose values it holds, as the query's
        // diagnostics already did.
        let values = sdm_contract::names::value_table("customers", "city");
        let mut run = Run::new(move |asker| async move {
            asker.warn(sdm_contract::CoreWarning::new(
                sdm_contract::Sentence::SessionCleanup,
                format!("a warning about {values}"),
            ));
            Err(sdm_contract::CoreError::new(
                sdm_contract::Sentence::SchemaLinkUnread,
                format!("an error about {values}"),
            ))
        });
        let err = run.next().unwrap_err();
        assert_eq!(err.message, "an error about values of customers.city");
        let warnings = run.take_warnings();
        assert_eq!(
            warnings[0].message,
            "a warning about values of customers.city"
        );
    }

    #[test]
    fn running_out_of_reply_ids_is_an_internal_error() {
        let mut run = Run::new(|asker| async move {
            let plan = FetchPlan {
                key_sets: Vec::new(),
                expect: ExpectedSchema::Discover {},
            };
            asker.ask_planned(describe(), plan).await;
            unreachable!("never answered")
        });
        lock(&run.shared).next_reply = u32::MAX;
        let err = run.next().unwrap_err();
        assert_eq!(err.code, ErrorCode::InternalError);
        assert_eq!(run.state(), RunState::Finished);
    }

    #[test]
    fn running_out_of_attachment_ids_is_an_internal_error() {
        let mut run = Run::new(|asker| async move {
            asker
                .call_model(Endpoint::Predict, "application/json".into(), vec![])
                .await;
            unreachable!("never answered")
        });
        lock(&run.shared).next_attachment = u32::MAX;
        let err = run.next().unwrap_err();
        assert_eq!(err.code, ErrorCode::InternalError);
        assert_eq!(run.state(), RunState::Finished);

        // Through attach, the body sees the error itself.
        let mut run = Run::new(|asker| async move {
            asker.attach(Attachment::Bytes(vec![1]))?;
            unreachable!("the attach fails")
        });
        lock(&run.shared).next_attachment = u32::MAX;
        let err = run.next().unwrap_err();
        assert_eq!(err.code, ErrorCode::InternalError);
        assert_eq!(run.state(), RunState::Finished);
    }

    /// A page of one nullable `a` column holding `values`, more following.
    fn page(values: Vec<Option<i64>>) -> FetchResult {
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "a",
            arrow_schema::DataType::Int64,
            true,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(values))],
        )
        .unwrap();
        FetchResult::Page {
            data: ArrowData::new(schema, vec![batch]),
            continuation: "more".into(),
        }
    }

    #[test]
    fn every_page_is_held_to_the_expected_schema() {
        // A null where the request takes none fails on the page that holds
        // it, first or later, as it fails in an answer of one page.
        for valid_before in [0, 1] {
            let mut run = Run::new(|asker| async move {
                let plan = FetchPlan {
                    key_sets: Vec::new(),
                    expect: ExpectedSchema::Schema {
                        fields: vec![field("a", ColumnType::Int64, false)],
                        optional: Vec::new(),
                    },
                };
                asker.ask_planned(describe(), plan).await;
                unreachable!("the run ends on the page with a null")
            });
            for _ in 0..valid_before {
                let Step::Fetch { requests } = run.next().unwrap() else {
                    panic!("not a fetch")
                };
                run.submit_fetch(requests[0].id, page(vec![Some(1)]))
                    .unwrap();
            }
            let Step::Fetch { requests } = run.next().unwrap() else {
                panic!("not a fetch")
            };
            let err = run
                .submit_fetch(requests[0].id, page(vec![None]))
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::ProviderSchemaMismatch, "{err:?}");
            assert_eq!(run.state(), RunState::Finished);
        }
    }

    /// Data whose columns are named `names`, each a nullable `int64`.
    fn columns(names: &[&str]) -> ArrowData {
        let schema = Arc::new(arrow_schema::Schema::new(
            names
                .iter()
                .map(|name| arrow_schema::Field::new(*name, arrow_schema::DataType::Int64, true))
                .collect::<Vec<_>>(),
        ));
        ArrowData::new(schema, Vec::new())
    }

    /// A table the run pinned is read where it pinned it inside a grouping
    /// of a membership relation: the summed table and the table of a step.
    ///
    /// Assumptions:
    /// - `sales` and `customers` are pinned to their names in full, as a run
    ///   pins a table of one part under the namespace its session gave or by
    ///   the spelling its catalog resolved.
    /// - The scan is the served route's grouping of a membership relation
    ///   summing `sales`, its one part `customers.gender`.
    #[test]
    fn a_pinned_table_is_read_where_it_was_pinned_inside_a_grouped_membership() {
        use sdm_contract::data::{
            Grouped, GroupedSide, Membership, MembershipPart, MembershipStep, Relation,
        };
        let full = |name: &str| Relation::of(vec!["DB".into(), "SHOP".into(), name.into()]);
        let mut run = Run::new(move |asker| async move {
            asker.pin(&Relation::named("sales"), full("SALES"));
            asker.pin(&Relation::named("customers"), full("CUSTOMERS"));
            let members = Relation {
                membership: Some(Box::new(Membership {
                    summed: Relation::named("sales"),
                    key: "sale_id".into(),
                    time: None,
                    parts: vec![MembershipPart {
                        steps: vec![MembershipStep {
                            from: "customer_id".into(),
                            table: Relation::named("customers"),
                            to: "customer_id".into(),
                        }],
                        column: "gender".into(),
                    }],
                    columns: vec!["__kumo_member_row".into(), "__kumo_member_group".into()],
                })),
                ..Relation::named("__kumo_members_x")
            };
            let grouping = Relation {
                group: Some(Box::new(Grouped {
                    columns: vec!["__kumo_member_group".into(), "__kumo_rows".into()],
                    sides: vec![GroupedSide {
                        table: members,
                        columns: vec!["__kumo_member_group".into()],
                        members: true,
                    }],
                    cutoff: None,
                    stored: None,
                    binary_order: true,
                    floats: false,
                    parts: Vec::new(),
                })),
                ..Relation::named("__kumo_groups_x")
            };
            let DataRequest::Scan { table, .. } = asker.guarded(DataRequest::Scan {
                table: grouping,
                columns: vec!["__kumo_member_group".into(), "__kumo_rows".into()],
                filters: Vec::new(),
                limit: None,
            }) else {
                unreachable!("a scan stays a scan")
            };
            let read = table.group.unwrap().sides[0]
                .table
                .membership
                .clone()
                .unwrap();
            assert_eq!(read.summed, full("SALES"));
            assert_eq!(read.parts[0].steps[0].table, full("CUSTOMERS"));
            Ok(sdm_contract::ops::OperationResult::ValidateQuery(
                sdm_contract::ops::QueryValidation {
                    accepted: true,
                    diagnostics: vec![],
                    query: None,
                },
            ))
        });
        assert!(matches!(run.next().unwrap(), Step::Done { .. }));
    }

    #[test]
    fn an_answer_may_add_the_optional_columns_in_their_order_and_no_others() {
        let int = |name: &str| field(name, ColumnType::Int64, true);
        let expect = ExpectedSchema::Schema {
            fields: vec![int("a")],
            optional: vec![int("b"), int("c")],
        };
        for given in [&["a"][..], &["a", "b"], &["a", "c"], &["a", "b", "c"]] {
            assert!(
                crate::run::check_expected(&expect, &columns(given)).is_ok(),
                "{given:?}"
            );
        }
        for given in [
            &[][..],
            &["a", "c", "b"],
            &["a", "d"],
            &["b"],
            &["a", "b", "b"],
        ] {
            let err = crate::run::check_expected(&expect, &columns(given)).unwrap_err();
            assert_eq!(err.code, ErrorCode::ProviderSchemaMismatch, "{given:?}");
        }
    }
}
