use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use thiserror::Error;
use tokio::sync::oneshot;

/// Priority tiers ordered from most latency-critical (`0`) to optional (`3`) (§5.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WorkloadClass {
    /// Imminent TTS synthesis needed to prevent playback underrun.
    TtsDeadline = 0,
    /// Streaming ASR chunk step preserving per-session RNNT cache progress.
    AsrStreamingChunk = 1,
    /// Fast dialogue time-to-first-token / clause continuation (Gemma 4 E2B).
    DialoguePlanning = 2,
    /// Optional Stage 2 semantic endpoint re-evaluation (fail-open).
    EndpointEvaluation = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Metal,
    CpuOrCuda,
}

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub backend: ComputeBackend,
    /// Dedicated OS worker threads outside Tokio's async pool (default `1` for serialized Metal command submission, configurable).
    pub worker_threads: usize,
    pub max_queued_jobs: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            backend: if cfg!(target_os = "macos") {
                ComputeBackend::Metal
            } else {
                ComputeBackend::CpuOrCuda
            },
            worker_threads: 1,
            max_queued_jobs: 64,
        }
    }
}

/// Lightweight cancellation handle checked before & between bounded GPU dispatches.
#[derive(Debug, Clone, Default)]
pub struct CancellationHandle {
    cancelled: Arc<AtomicBool>,
}

impl CancellationHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, AtomicOrdering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(AtomicOrdering::Acquire)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobTelemetry {
    pub class: WorkloadClass,
    pub queue_wait_us: u64,
    pub exec_us: u64,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SchedulerError {
    #[error("inference job cancelled before execution")]
    Cancelled,
    #[error("inference queue saturated (max {max_queued_jobs} pending jobs)")]
    QueueFull { max_queued_jobs: usize },
    #[error("inference scheduler shut down")]
    ShutDown,
}

struct QueuedJob {
    class: WorkloadClass,
    deadline_ms: u64,
    seq: u64,
    task: Box<dyn FnOnce(Instant) + Send + 'static>,
}

impl PartialEq for QueuedJob {
    fn eq(&self, other: &Self) -> bool {
        self.seq == other.seq
    }
}

impl Eq for QueuedJob {}

impl PartialOrd for QueuedJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedJob {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; reverse comparisons so smallest (WorkloadClass, deadline_ms, seq) wins!
        other
            .class
            .cmp(&self.class)
            .then_with(|| other.deadline_ms.cmp(&self.deadline_ms))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct SharedQueue {
    heap: BinaryHeap<QueuedJob>,
    shutting_down: bool,
}

/// Deadline-aware priority scheduler executing blocking GPU/FFI workloads outside Tokio's worker pool.
pub struct InferenceScheduler {
    cfg: RuntimeConfig,
    next_seq: AtomicU64,
    state: Arc<(Mutex<SharedQueue>, Condvar)>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl InferenceScheduler {
    pub fn spawn(cfg: RuntimeConfig) -> Arc<Self> {
        let worker_count = cfg.worker_threads.max(1);
        let state = Arc::new((
            Mutex::new(SharedQueue {
                heap: BinaryHeap::with_capacity(cfg.max_queued_jobs),
                shutting_down: false,
            }),
            Condvar::new(),
        ));

        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let state_clone = Arc::clone(&state);
            let handle = thread::Builder::new()
                .name(format!("qv-gpu-worker-{idx}"))
                .spawn(move || Self::worker_loop(state_clone))
                .expect("failed to spawn qv-gpu-worker thread");
            workers.push(handle);
        }

        Arc::new(Self {
            cfg,
            next_seq: AtomicU64::new(1),
            state,
            workers: Mutex::new(workers),
        })
    }

    fn worker_loop(state: Arc<(Mutex<SharedQueue>, Condvar)>) {
        let (lock, cvar) = &*state;
        loop {
            let job = {
                let mut guard = lock.lock().unwrap();
                while guard.heap.is_empty() && !guard.shutting_down {
                    guard = cvar.wait(guard).unwrap();
                }
                if guard.shutting_down && guard.heap.is_empty() {
                    return;
                }
                guard.heap.pop()
            };

            if let Some(job) = job {
                let started_at = Instant::now();
                (job.task)(started_at);
            }
        }
    }

    /// Enqueues a job onto the priority heap immediately (even before the returned future is awaited)
    /// and resolves once the dedicated GPU worker finishes or skips the job.
    pub fn submit<F, T>(
        &self,
        class: WorkloadClass,
        deadline_ms: u64,
        cancel: CancellationHandle,
        work: F,
    ) -> impl std::future::Future<Output = Result<(T, JobTelemetry), SchedulerError>> + Send + 'static
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let enqueue_result = if cancel.is_cancelled() {
            Err(SchedulerError::Cancelled)
        } else {
            let (tx, rx) = oneshot::channel();
            let enqueued_at = Instant::now();
            let seq = self.next_seq.fetch_add(1, AtomicOrdering::Relaxed);
            let job = QueuedJob {
                class,
                deadline_ms,
                seq,
                task: Box::new(move |started_at| {
                    if cancel.is_cancelled() {
                        let _ = tx.send(Err(SchedulerError::Cancelled));
                        return;
                    }
                    let queue_wait_us = started_at.duration_since(enqueued_at).as_micros() as u64;
                    let exec_start = Instant::now();
                    let output = work();
                    let exec_us = exec_start.elapsed().as_micros() as u64;
                    let _ = tx.send(Ok((
                        output,
                        JobTelemetry {
                            class,
                            queue_wait_us,
                            exec_us,
                        },
                    )));
                }),
            };

            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap();
            if guard.shutting_down {
                Err(SchedulerError::ShutDown)
            } else if guard.heap.len() >= self.cfg.max_queued_jobs {
                Err(SchedulerError::QueueFull {
                    max_queued_jobs: self.cfg.max_queued_jobs,
                })
            } else {
                guard.heap.push(job);
                cvar.notify_one();
                Ok(rx)
            }
        };

        async move {
            match enqueue_result {
                Ok(rx) => rx.await.unwrap_or(Err(SchedulerError::ShutDown)),
                Err(err) => Err(err),
            }
        }
    }

    pub fn shutdown(&self) {
        let (lock, cvar) = &*self.state;
        {
            let mut guard = lock.lock().unwrap();
            guard.shutting_down = true;
            cvar.notify_all();
        }
        let mut workers = self.workers.lock().unwrap();
        for handle in workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for InferenceScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    #[tokio::test]
    async fn prioritizes_tts_deadline_ahead_of_lower_classes_and_skips_cancelled() {
        let sched = InferenceScheduler::spawn(RuntimeConfig {
            worker_threads: 1,
            max_queued_jobs: 16,
            ..RuntimeConfig::default()
        });

        // Hold the single GPU worker busy while we enqueue out-of-order jobs.
        let started = Arc::new(Barrier::new(2));
        let started_worker = Arc::clone(&started);
        let gate = Arc::new(Barrier::new(2));
        let gate_worker = Arc::clone(&gate);
        let blocker = sched.submit(
            WorkloadClass::AsrStreamingChunk,
            0,
            CancellationHandle::new(),
            move || {
                started_worker.wait();
                gate_worker.wait();
            },
        );
        started.wait();

        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let o1 = Arc::clone(&order);
        let low_dialogue = sched.submit(
            WorkloadClass::DialoguePlanning,
            500,
            CancellationHandle::new(),
            move || o1.lock().unwrap().push("dialogue"),
        );

        let cancelled_handle = CancellationHandle::new();
        let o_cancel = Arc::clone(&order);
        let cancelled_job = sched.submit(
            WorkloadClass::TtsDeadline,
            50,
            cancelled_handle.clone(),
            move || o_cancel.lock().unwrap().push("should_never_run"),
        );
        cancelled_handle.cancel();

        let o2 = Arc::clone(&order);
        let urgent_tts = sched.submit(
            WorkloadClass::TtsDeadline,
            100,
            CancellationHandle::new(),
            move || o2.lock().unwrap().push("tts"),
        );

        let o3 = Arc::clone(&order);
        let mid_asr = sched.submit(
            WorkloadClass::AsrStreamingChunk,
            200,
            CancellationHandle::new(),
            move || o3.lock().unwrap().push("asr"),
        );

        // Release blocker so queued jobs execute in strict priority order.
        gate.wait();
        blocker.await.unwrap();
        assert_eq!(cancelled_job.await, Err(SchedulerError::Cancelled));
        urgent_tts.await.unwrap();
        mid_asr.await.unwrap();
        low_dialogue.await.unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["tts", "asr", "dialogue"]);
    }
}
