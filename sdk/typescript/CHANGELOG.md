# Changelog

## Unreleased (target 1.1.0)

### Changed

- `build()` now returns `BuildResponse` (`BuildAccepted | BuildReplay`). A
  `200` idempotent replay repeats the top-level `job_id` and carries the live
  `job` record. Source-breaking only for code that read `ack.status` without
  narrowing — on a replay that field was always `undefined`, so such code was
  already broken at runtime.

### Added

- `build()` responses include `protocol_version` (the version guard now
  applies to this endpoint) and `request_id`.
- `JobRecord.request_id`: the request that created the job (`null` on rows
  written before the field existed).
- `JobRecord.progress`: typed for embed jobs (`total`, `covered_before`,
  `embedded`), matching what `/v1/jobs` has always returned.

### Notes

- Older servers are still supported: the new fields are optional in the types,
  and `assertProtocolVersion` only enforces `protocol_version` when present.
