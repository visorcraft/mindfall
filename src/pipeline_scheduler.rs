use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// Specification for a speculative/overlapped retrieval prefetch task (P6.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchTaskSpec {
    pub task_id: u64,
    pub scope_epoch: u64,
    pub tenant_id: u64,
    pub repo_id: u64,
    pub query_key: String,
    pub estimated_cost_us: u64,
}

/// Lifecycle state of an in-flight or completed prefetch task (P6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefetchTaskState {
    InFlight,
    Completed,
    CancelledScopeChange,
    CancelledExplicit,
}

#[derive(Debug, Clone)]
struct TrackedTask {
    spec: PrefetchTaskSpec,
    state: PrefetchTaskState,
    started_at_us: u64,
    finished_at_us: Option<u64>,
    decode_overlapped_us: u64,
}

/// Aggregated overlap savings telemetry (P6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OverlapTelemetry {
    pub admitted_count: u64,
    pub completed_count: u64,
    pub cancelled_scope_count: u64,
    pub cancelled_explicit_count: u64,
    pub rejected_cap_count: u64,
    pub total_overlapped_us: u64,
    pub in_flight_count: usize,
    pub current_scope_epoch: u64,
}

/// Overlapped retrieval/decode prefetch coordinator with bounded in-flight cap
/// and fail-closed scope-change cancellation (P6.1).
#[derive(Debug, Clone)]
pub struct PipelineScheduler {
    max_in_flight: usize,
    current_scope_epoch: u64,
    tasks: BTreeMap<u64, TrackedTask>,
    telemetry: OverlapTelemetry,
}

impl PipelineScheduler {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            max_in_flight: max_in_flight.max(1),
            current_scope_epoch: 1,
            tasks: BTreeMap::new(),
            telemetry: OverlapTelemetry {
                current_scope_epoch: 1,
                ..OverlapTelemetry::default()
            },
        }
    }

    pub fn telemetry(&self) -> OverlapTelemetry {
        let mut t = self.telemetry;
        t.in_flight_count = self.in_flight_count();
        t.current_scope_epoch = self.current_scope_epoch;
        t
    }

    pub fn in_flight_count(&self) -> usize {
        self.tasks
            .values()
            .filter(|t| t.state == PrefetchTaskState::InFlight)
            .count()
    }

    pub fn task_state(&self, task_id: u64) -> Option<PrefetchTaskState> {
        self.tasks.get(&task_id).map(|t| t.state)
    }

    /// Admit a prefetch task if it matches the active scope epoch and fits under the cap.
    pub fn submit(&mut self, spec: PrefetchTaskSpec, now_us: u64) -> Result<()> {
        if spec.scope_epoch != self.current_scope_epoch {
            return Err(MindfallError::Protocol(format!(
                "stale scope_epoch {} rejected (active={})",
                spec.scope_epoch, self.current_scope_epoch
            )));
        }
        if self.tasks.contains_key(&spec.task_id) {
            return Err(MindfallError::Protocol(format!(
                "duplicate prefetch task_id: {}",
                spec.task_id
            )));
        }
        if self.in_flight_count() >= self.max_in_flight {
            self.telemetry.rejected_cap_count += 1;
            return Err(MindfallError::Protocol(format!(
                "prefetch in-flight cap reached ({})",
                self.max_in_flight
            )));
        }
        let id = spec.task_id;
        self.tasks.insert(
            id,
            TrackedTask {
                spec,
                state: PrefetchTaskState::InFlight,
                started_at_us: now_us,
                finished_at_us: None,
                decode_overlapped_us: 0,
            },
        );
        self.telemetry.admitted_count += 1;
        Ok(())
    }

    /// Mark an active task complete and credit bounded overlapped decode savings.
    pub fn complete(&mut self, task_id: u64, now_us: u64, decode_busy_us: u64) -> Result<u64> {
        let task = self.tasks.get_mut(&task_id).ok_or_else(|| {
            MindfallError::Protocol(format!("unknown prefetch task_id: {task_id}"))
        })?;
        if task.state != PrefetchTaskState::InFlight {
            return Err(MindfallError::Protocol(format!(
                "prefetch task {task_id} is not in-flight ({:?})",
                task.state
            )));
        }
        let wall_us = now_us.saturating_sub(task.started_at_us);
        let saved = wall_us.min(decode_busy_us).min(task.spec.estimated_cost_us);
        task.state = PrefetchTaskState::Completed;
        task.finished_at_us = Some(now_us);
        task.decode_overlapped_us = saved;
        self.telemetry.completed_count += 1;
        self.telemetry.total_overlapped_us =
            self.telemetry.total_overlapped_us.saturating_add(saved);
        Ok(saved)
    }

    /// Explicitly cancel an in-flight task.
    pub fn cancel(&mut self, task_id: u64, now_us: u64) -> bool {
        let Some(task) = self.tasks.get_mut(&task_id) else {
            return false;
        };
        if task.state != PrefetchTaskState::InFlight {
            return false;
        }
        task.state = PrefetchTaskState::CancelledExplicit;
        task.finished_at_us = Some(now_us);
        self.telemetry.cancelled_explicit_count += 1;
        true
    }

    /// Advance the authorization/tenant/repo scope epoch and cancel every stale in-flight task.
    pub fn advance_scope_epoch(&mut self, now_us: u64) -> Vec<u64> {
        self.current_scope_epoch = self.current_scope_epoch.saturating_add(1);
        let mut cancelled = Vec::new();
        for (id, task) in &mut self.tasks {
            if task.state == PrefetchTaskState::InFlight
                && task.spec.scope_epoch < self.current_scope_epoch
            {
                task.state = PrefetchTaskState::CancelledScopeChange;
                task.finished_at_us = Some(now_us);
                self.telemetry.cancelled_scope_count += 1;
                cancelled.push(*id);
            }
        }
        cancelled
    }
}
