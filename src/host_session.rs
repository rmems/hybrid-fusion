// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared lifecycle for the forward, reverse and spiking routing hosts.

use crate::execution_session::{
    ExecutionSession, ResetDirective, SessionId, SessionPolicy, SessionTransition,
};

/// The compatibility facades treat construction and each successful reset as
/// the start of an implicit, unbounded sequence. Their stage implementations
/// retain responsibility for backend calls and validation.
pub(crate) struct HostSession(ExecutionSession);

impl HostSession {
    pub(crate) fn new(id: &'static str) -> Self {
        let id = SessionId::new(id).expect("host session name must be valid");
        let mut lifecycle = Self(ExecutionSession::new(id, SessionPolicy::default()));
        lifecycle.start_sequence();
        lifecycle
    }

    fn start_sequence(&mut self) {
        let transition = self.0.start_sequence().expect("host sequence must be idle");
        assert_eq!(transition, SessionTransition::Ready);
    }

    pub(crate) fn global_step(&self) -> u64 {
        self.0.position().session_ticks
    }

    /// Check the lifecycle before running any stage. The public facades have
    /// always continued executing at counter saturation.
    pub(crate) fn prepare_tick(&mut self) {
        if self.global_step() < u64::MAX {
            let transition = self.0.prepare_tick().expect("host sequence must be active");
            assert_eq!(transition, SessionTransition::Ready);
        }
    }

    /// Commit only after the final stage output passes validation.
    pub(crate) fn record_tick(&mut self) -> u64 {
        if self.global_step() < u64::MAX {
            self.0.record_tick().expect("host tick must be ready");
        }
        self.global_step()
    }

    pub(crate) fn reset<E>(
        &mut self,
        reset_backends: impl FnOnce() -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let SessionTransition::ResetRequired(directive) =
            self.0.reset().expect("host reset must be available")
        else {
            unreachable!("explicit reset always requires backend confirmation");
        };
        let pending = PendingHostReset {
            session: &mut self.0,
            directive: Some(directive),
        };
        let result = reset_backends();
        pending.complete(result.is_ok());
        if result.is_ok() {
            self.start_sequence();
        }
        result
    }
}

struct PendingHostReset<'a> {
    session: &'a mut ExecutionSession,
    directive: Option<ResetDirective>,
}

impl PendingHostReset<'_> {
    fn complete(mut self, success: bool) {
        let directive = self.directive.take().expect("host reset must be pending");
        self.session
            .complete_reset(&directive, success)
            .expect("host must complete the pending reset");
    }
}

impl Drop for PendingHostReset<'_> {
    fn drop(&mut self) {
        if let Some(directive) = self.directive.take() {
            // A backend panic may unwind through the facade. Discard the
            // uncommitted transition so the caller can reset again.
            let _ = self.session.complete_reset(&directive, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    #[cfg(panic = "unwind")]
    fn unwinding_reset_can_be_retried() {
        let mut host = HostSession::new("test-host");
        host.prepare_tick();
        assert_eq!(host.record_tick(), 1);

        let result = catch_unwind(AssertUnwindSafe(|| {
            host.reset::<Infallible>(|| panic!("backend reset panicked"))
        }));
        assert!(result.is_err());
        assert_eq!(host.global_step(), 1);

        host.reset(|| Ok::<(), Infallible>(())).unwrap();
        assert_eq!(host.global_step(), 0);
        host.prepare_tick();
        assert_eq!(host.record_tick(), 1);
    }
}
