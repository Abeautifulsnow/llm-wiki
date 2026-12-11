#![forbid(unsafe_code)]
//! SQLite state layer (PRD §7.5, §18, §42): registries, sections, builds.
//!
//! Every query that touches external input uses bound parameters — string
//! assembly of SQL from user-controlled values is forbidden (PRD §42 and the
//! project security constraint).

pub mod analysis;
pub mod builds;
pub mod cache;
pub mod chunks;
pub mod connection;
pub mod decisions;
pub mod embeddings;
pub mod graph;
pub mod insights;
pub mod jobs;
pub mod knowledge;
pub mod migrations;
pub mod page_id_map;
pub mod registry;
pub mod search_index;
pub mod sections;
pub mod sources;
pub mod state;
pub mod version_guard;
pub mod wiki;

pub use analysis::{
    list_source_active_node_sections, persist_analysis, retire_source_knowledge,
    AnalysisPersistence, AnalysisRecord, EvidenceRange, PersistedAnalysis, PersistedClaim,
    PersistedRejectedClaim, PersistedRelation, RetiredSourceKnowledge, SourceNodeSection,
};
pub use builds::{
    build_snapshot_hash, finish_build, latest_build, latest_completed_build,
    set_build_snapshot_hash, start_build, BuildDraft, BuildRecord,
};
pub use cache::{count_cache_entries, get_cached_response, put_cached_response, CacheRow};
pub use chunks::{
    carry_source_chunks, ensure_source_fts_matches_active, rebuild_source_fts,
    replace_source_chunks, search_source_fts, ChunkInput, ReplaceStats, SourceFtsHit,
};
pub use connection::{open, open_in_memory, Connection};
pub use decisions::{
    insert_plan_decision, list_plan_decisions, list_recent_plan_decisions_by_outcome, PlanDecision,
    PlanDecisionRow, OUTCOME_FAST_PATH, OUTCOME_LOCAL_UPDATE, OUTCOME_REPLAN_DRY_RUN,
    OUTCOME_REPLAN_EXECUTED, OUTCOME_REPLAN_REQUIRED, TRIGGER_FINGERPRINT_CHANGED,
    TRIGGER_PAGE_EMPTIED, TRIGGER_STRUCTURAL_CHANGE, TRIGGER_UNMAPPABLE_NODE,
};
pub use embeddings::{
    embeddings_revision, has_any_section_embedding, insert_section_embeddings,
    section_embeddings_by_hash,
};
pub use graph::{
    ensure_graph_matches_active, graph_expand, graph_expand_from_page, page_node_id, rebuild_graph,
    GraphNeighbor, GraphStats, NeighborDirection, EXPAND_MAX_NODES, NODE_TYPE_CONCEPT,
    NODE_TYPE_ENTITY, NODE_TYPE_PAGE, RELATION_LINKS_TO,
};
pub use insights::{
    insert_insight, insight_exists, list_insights, list_insights_paged, InsightCitation,
    InsightRecord,
};
pub use jobs::{
    attach_job_build, cancel_superseded_job, count_jobs_by_status, finish_job, get_job,
    get_job_by_idempotency_key, insert_job, insert_job_idempotent, list_jobs, list_resumable_jobs,
    mark_stale_jobs_interrupted, requeue_job, set_job_phase, set_job_progress, set_job_running,
    ServerJobRecord, FAILURE_CANCELLED, FAILURE_INTERNAL, FAILURE_INTERRUPTED, FAILURE_LLM,
    FAILURE_PLANNING, FAILURE_PUBLISH, FAILURE_REPLAN_REQUIRED, JOB_STATUSES,
};
pub use knowledge::{list_active_relation_pairs, load_knowledge_base, load_plan_input};
pub use page_id_map::{
    insert_page_id_maps, list_page_id_maps_by_predecessor, list_page_id_maps_by_successor,
    list_page_id_maps_for_build, PageIdMapEntry, PageIdMapRow, MAP_KIND_KEEP, MAP_KIND_MERGE,
    MAP_KIND_RETIRE, MAP_KIND_SPLIT,
};
pub use registry::{
    canonical_key, current_revision, get_entry, get_or_create, get_or_create_batch,
    load_active_labels, merge, resolve, retire, NodeDraft, NodeKind, RegistryEntry,
};
pub use search_index::{
    activate_build_with_search_index, active_section_hashes, clear_search_index, default_tokenizer,
    ensure_search_index_matches_active, probe_fts5, rebuild_search_index, search_index,
    DefaultSearchTokenizer, SearchIndexRow, SearchIndexStats, SearchTokenizer, FTS5_UNAVAILABLE,
};
pub use sections::{apply_section_matches, load_active_sections, SectionApplyStats, StoredSection};
pub use sources::{
    count_sources, get_by_locator, list_sources, mark_removed, upsert_source, upsert_sources_batch,
    SourceRecord, SourceUpsert,
};
pub use state::{
    activate_build, get_active_build_id, get_state, list_generation_build_ids,
    mark_stale_builds_interrupted, set_active_build, set_state, update_build_status,
    ACTIVE_BUILD_KEY, BUILD_STATUSES,
};
pub use version_guard::{check_workspace_versions, WorkspaceVersions};
pub use wiki::{
    generation_page_sources, generation_stats, load_generation_page_view, load_generation_pages,
    load_generation_view, persist_generation, GenerationPageView, GenerationStats,
    PageCitationRecord, PageLinkRecord, WikiPageRecord,
};
