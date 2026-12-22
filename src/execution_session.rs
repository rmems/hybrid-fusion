// SPDX-License-Identifier: MIT OR Apache-2.0

//! The lifecycle of a logical execution sequence.
//!
//! The caller owns backend state and reports successful resets and ticks.
//! Session bookkeeping cannot roll back backend work or guarantee backend replay.
//!
//! # Transitions
//!
//! An idle session starts with zero ticks and a clean recurrent-state epoch.
//! While a directive is pending, only completion of that directive is accepted.
//! A failed completion clears the directive and retains the committed metadata.
//! The caller must recover any partially changed backend before continuing.
//!
//! | Operation | Preconditions and directives | Committed changes |
//! | --- | --- | --- |
//! | [Start](ExecutionSession::start_sequence) | Idle. Requests a reset under [ResetPolicy::OnSequenceStart]. | Opens a sequence at position zero. |
//! | [Prepare tick](ExecutionSession::prepare_tick) | Active sequence, available capacity. Requests a reset before reuse of expired state. | Positions stay the same. |
//! | [Record tick](ExecutionSession::record_tick) | Active sequence, available capacity, required reset confirmed. | Counts one successful tick. |
//! | [End](ExecutionSession::end_sequence) | Active sequence. | Clears sequence positions and expires window- and sequence-scoped state. |
//! | [Reset](ExecutionSession::reset) | Idle or active. Always requests a reset. | On confirmation, closes any active sequence and clears all tick positions. |
//!
//! Invalid event order, counter exhaustion, and a full window under
//! [WindowOverflow::Reject] return a [SessionError] before backend work.
//! A window counts successful ticks independently of backend context limits.
//! For a window of size N, the first through Nth ticks are accepted. Under
//! rollover the next successful tick starts a new window at position one.
//!
//! # State lifetime
//!
//! | Lifetime | Next tick in the same window | First tick after rollover | First tick of the next sequence |
//! | --- | --- | --- | --- |
//! | [Tick](StateLifetime::Tick) | Reset | Reset | Reset |
//! | [Window](StateLifetime::Window) | Carry | Reset | Reset |
//! | [Sequence](StateLifetime::Sequence) | Carry | Carry | Reset |
//! | [Session](StateLifetime::Session) | Carry | Carry | Carry |
//!
//! The table assumes a prior successful tick, no explicit reset, and
//! [ResetPolicy::Explicit]. With [ResetPolicy::OnSequenceStart], the reset at
//! sequence start supersedes the lifetime check for its first tick. A confirmed
//! explicit reset closes the sequence, clears all tick counts, and advances the
//! recurrent-state generation while retaining identity and policy.
//!
//! # Example
//!
//! ```
//! use hybrid_fusion::{ExecutionSession, SessionError, SessionId, SessionPolicy, SessionTransition};
//!
//! # fn main() -> Result<(), SessionError> {
//! let mut session = ExecutionSession::new(SessionId::new("forward-1")?, SessionPolicy::default());
//! assert_eq!(session.start_sequence()?, SessionTransition::Ready);
//! assert_eq!(session.prepare_tick()?, SessionTransition::Ready);
//! // Run one backend tick here. Record it only if the output was accepted.
//! session.record_tick()?;
//! assert_eq!(session.position().sequence_ticks, Some(1));
//! session.end_sequence()?;
//!
//! if let SessionTransition::ResetRequired(reset) = session.reset()? {
//!     // Report true only after the caller has successfully reset its backend.
//!     session.complete_reset(&reset, true)?;
//! }
//! assert_eq!(session.position().session_ticks, 0);
//! # Ok(())
//! # }
//! ```

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Caller-supplied identity. Use distinct IDs for independently live sessions.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Deserialize)]
#[serde(try_from = "String")]
pub struct SessionId(String);

impl Serialize for SessionId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl SessionId {
    /// Create an identity. Empty and whitespace-only values are invalid.
    pub fn new(value: impl Into<String>) -> Result<Self, SessionError> {
        Self::try_from(value.into())
    }

    /// Return the identifier as supplied by the caller.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for SessionId {
    type Error = SessionError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.trim().is_empty() {
            return Err(SessionError::InvalidIdentity);
        }
        Ok(Self(value))
    }
}

/// The longest interval over which a successful tick's recurrent state can carry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateLifetime {
    /// State expires after every accepted tick.
    Tick,
    /// State expires at rollover or when the sequence ends.
    Window,
    /// State expires when the sequence ends.
    Sequence,
    /// State can carry across sequences until reset.
    #[default]
    Session,
}

/// Reset behavior at sequence start, in addition to state-lifetime requirements.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResetPolicy {
    /// Explicit resets and state expiration require backend confirmation.
    #[default]
    Explicit,
    /// Also reset before opening each new sequence.
    OnSequenceStart,
}

/// What happens when the next tick would exceed a bounded window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowOverflow {
    /// Reject the tick. The caller can end the sequence and start another one.
    Reject,
    /// Advance to a new window inside the same sequence.
    RollOver,
}

/// A window of successful ticks scoped to a sequence.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalWindow {
    /// Window position advances with the sequence position.
    #[default]
    Unbounded,
    /// Limit the number of ticks in a window.
    Bounded {
        /// Maximum successful ticks per window.
        ticks: NonZeroU64,
        /// Policy for a tick beyond the limit.
        overflow: WindowOverflow,
    },
}

impl TemporalWindow {
    /// Build a bounded window, rejecting a zero limit.
    pub fn bounded(ticks: u64, overflow: WindowOverflow) -> Result<Self, SessionError> {
        Ok(Self::Bounded {
            ticks: NonZeroU64::new(ticks).ok_or(SessionError::InvalidWindow)?,
            overflow,
        })
    }
}

/// Immutable policy for a session. Defaults to unbounded, session-scoped state
/// and no unconditional boundary reset.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPolicy {
    /// How long recurrent state can carry.
    pub state_lifetime: StateLifetime,
    /// Additional reset behavior at sequence start.
    pub reset: ResetPolicy,
    /// Successful tick accounting within the active sequence.
    pub window: TemporalWindow,
}

/// Committed successful tick counts. A new active sequence starts at zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SessionPosition {
    /// Successful ticks since construction or the last explicit reset.
    pub session_ticks: u64,
    /// Successful ticks in the active sequence, or absent while idle.
    pub sequence_ticks: Option<u64>,
    /// Successful ticks in the current window, or absent while idle.
    pub window_ticks: Option<u64>,
}

/// A description of what the session knows about its caller's recurrent state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RecurrentState {
    /// Increases after each successfully confirmed backend reset.
    pub generation: u64,
    /// True when accepted work has produced state that can still carry. At a
    /// full window, a rollover may prevent carry into the next tick.
    pub is_live: bool,
}

/// Why a backend reset must complete before execution can proceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResetReason {
    /// The caller explicitly requested a reset.
    Explicit,
    /// The sequence-start reset policy requires it.
    SequenceStart,
    /// A prior tick's state is no longer eligible to carry.
    StateExpired,
    /// The next tick would cross a window with window-scoped state.
    WindowRollover,
}

/// A request to reset backend state before committing a pending transition.
///
/// Complete this directive on the session that issued it. If a session is
/// replaced, discard all its outstanding directives before reusing its ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResetDirective {
    session: SessionId,
    serial: u64,
    reason: ResetReason,
}

impl ResetDirective {
    /// The session whose backend state must be reset.
    pub fn session_id(&self) -> &SessionId {
        &self.session
    }

    /// The reason for this reset.
    pub fn reason(&self) -> ResetReason {
        self.reason
    }
}

/// Whether an accepted operation can proceed or awaits backend reset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionTransition {
    /// No backend reset is needed for this operation.
    Ready,
    /// Complete the reset before executing further backend work in this session.
    ResetRequired(ResetDirective),
}

/// A rejected session operation. A rejection leaves committed state unchanged.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionError {
    #[error("session identity must contain a non-whitespace character")]
    InvalidIdentity,
    #[error("a bounded temporal window must allow at least one tick")]
    InvalidWindow,
    #[error("a sequence is already active")]
    SequenceAlreadyActive,
    #[error("no sequence is active")]
    NoActiveSequence,
    #[error("a backend reset is pending")]
    ResetPending,
    #[error("the reset directive is stale or belongs to another session")]
    InvalidResetDirective,
    #[error("a backend reset is required before this tick ({0:?})")]
    ResetRequired(ResetReason),
    #[error("the temporal window is full (limit {limit})")]
    WindowFull { limit: u64 },
    #[error("the {0} counter is exhausted")]
    CounterExhausted(&'static str),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SequenceProgress {
    ticks: u64,
    window_ticks: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Carry {
    Clean,
    Live,
    Expired,
}

/// Backend-agnostic metadata and lifecycle for one live execution session.
///
/// The session starts idle with a clean backend epoch. Once accepted work has
/// produced state, the lifetime policy determines when that state expires. The
/// first tick that would reuse expired state requires a confirmed backend reset.
#[derive(Debug)]
pub struct ExecutionSession {
    id: SessionId,
    policy: SessionPolicy,
    sequence: Option<SequenceProgress>,
    session_ticks: u64,
    generation: u64,
    carry: Carry,
    reset_serial: u64,
    pending: Option<ResetDirective>,
}

impl ExecutionSession {
    /// Start idle with zero positions and a backend assumed to be clean.
    pub fn new(id: SessionId, policy: SessionPolicy) -> Self {
        Self {
            id,
            policy,
            sequence: None,
            session_ticks: 0,
            generation: 0,
            carry: Carry::Clean,
            reset_serial: 0,
            pending: None,
        }
    }

    /// The caller-supplied session identifier.
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// The policy this session uses.
    pub fn policy(&self) -> SessionPolicy {
        self.policy
    }

    /// Whether the session is inside a committed sequence.
    pub fn is_sequence_active(&self) -> bool {
        self.sequence.is_some()
    }

    /// The current position. A pending reset never changes these counts.
    pub fn position(&self) -> SessionPosition {
        SessionPosition {
            session_ticks: self.session_ticks,
            sequence_ticks: self.sequence.map(|seq| seq.ticks),
            window_ticks: self.sequence.map(|seq| seq.window_ticks),
        }
    }

    /// The committed recurrent-state generation and carry eligibility.
    pub fn recurrent_state(&self) -> RecurrentState {
        RecurrentState {
            generation: self.generation,
            is_live: self.carry == Carry::Live,
        }
    }

    /// Open a sequence now or after the required reset is confirmed.
    pub fn start_sequence(&mut self) -> Result<SessionTransition, SessionError> {
        self.ensure_no_reset_pending()?;
        if self.is_sequence_active() {
            return Err(SessionError::SequenceAlreadyActive);
        }
        if self.policy.reset == ResetPolicy::OnSequenceStart {
            return self.request_reset(ResetReason::SequenceStart);
        }
        self.sequence = Some(SequenceProgress::default());
        Ok(SessionTransition::Ready)
    }

    /// End the active sequence and discard its progress.
    pub fn end_sequence(&mut self) -> Result<SessionTransition, SessionError> {
        self.ensure_no_reset_pending()?;
        if self.sequence.take().is_none() {
            return Err(SessionError::NoActiveSequence);
        }
        if self.carry == Carry::Live
            && matches!(
                self.policy.state_lifetime,
                StateLifetime::Sequence | StateLifetime::Window
            )
        {
            self.carry = Carry::Expired;
        }
        Ok(SessionTransition::Ready)
    }

    /// Check the next tick before running backend work.
    ///
    /// If a reset is required, run it and call [Self::complete_reset] before
    /// the tick. Completion cleans the backend epoch without counting a tick
    /// or rolling over the committed window position.
    pub fn prepare_tick(&mut self) -> Result<SessionTransition, SessionError> {
        let (_, reason) = self.next_tick()?;
        match reason {
            Some(reason) => self.request_reset(reason),
            None => Ok(SessionTransition::Ready),
        }
    }

    /// Commit one tick after the caller has validated a successful result.
    ///
    /// Prepare the tick before running it. Record only successful backend work.
    /// Any recovery of partially changed backend state is the caller's responsibility.
    pub fn record_tick(&mut self) -> Result<(), SessionError> {
        let (next, reset) = self.next_tick()?;
        if let Some(reason) = reset {
            return Err(SessionError::ResetRequired(reason));
        }
        self.sequence = Some(next);
        self.session_ticks += 1;
        self.carry = if self.policy.state_lifetime == StateLifetime::Tick {
            Carry::Expired
        } else {
            Carry::Live
        };
        Ok(())
    }

    /// Request an explicit backend reset. Clears all positions on confirmation.
    pub fn reset(&mut self) -> Result<SessionTransition, SessionError> {
        self.ensure_no_reset_pending()?;
        self.request_reset(ResetReason::Explicit)
    }

    /// Resolve the current reset directive.
    ///
    /// On success, advances the recurrent generation and commits the dependent
    /// transition. On failure, abandons it and leaves committed metadata intact.
    /// The caller can request a fresh directive once backend recovery permits.
    /// Stale and foreign directives are rejected without consuming the live one.
    pub fn complete_reset(
        &mut self,
        directive: &ResetDirective,
        success: bool,
    ) -> Result<(), SessionError> {
        if self.pending.as_ref() != Some(directive) {
            return Err(SessionError::InvalidResetDirective);
        }
        self.pending = None;
        if !success {
            return Ok(());
        }

        // request_reset checks this counter before issuing a directive.
        self.generation += 1;
        self.carry = Carry::Clean;
        match directive.reason {
            ResetReason::Explicit => {
                self.sequence = None;
                self.session_ticks = 0;
            }
            ResetReason::SequenceStart => self.sequence = Some(SequenceProgress::default()),
            ResetReason::StateExpired | ResetReason::WindowRollover => {}
        }
        Ok(())
    }

    fn ensure_no_reset_pending(&self) -> Result<(), SessionError> {
        if self.pending.is_some() {
            return Err(SessionError::ResetPending);
        }
        Ok(())
    }

    fn request_reset(&mut self, reason: ResetReason) -> Result<SessionTransition, SessionError> {
        increment(self.generation, "recurrent-state generation")?;
        let serial = increment(self.reset_serial, "reset request")?;
        let directive = ResetDirective {
            session: self.id.clone(),
            serial,
            reason,
        };
        self.reset_serial = serial;
        self.pending = Some(directive.clone());
        Ok(SessionTransition::ResetRequired(directive))
    }

    fn next_tick(&self) -> Result<(SequenceProgress, Option<ResetReason>), SessionError> {
        self.ensure_no_reset_pending()?;
        let sequence = self.sequence.ok_or(SessionError::NoActiveSequence)?;
        let mut rollover = false;
        if let TemporalWindow::Bounded { ticks, overflow } = self.policy.window
            && sequence.window_ticks == ticks.get()
        {
            match overflow {
                WindowOverflow::Reject => {
                    return Err(SessionError::WindowFull { limit: ticks.get() });
                }
                WindowOverflow::RollOver => rollover = true,
            }
        }

        increment(self.session_ticks, "session tick")?;
        let next = SequenceProgress {
            ticks: increment(sequence.ticks, "sequence tick")?,
            window_ticks: if rollover {
                1
            } else {
                increment(sequence.window_ticks, "window tick")?
            },
        };
        let reset = match self.carry {
            Carry::Expired => Some(ResetReason::StateExpired),
            Carry::Live if rollover && self.policy.state_lifetime == StateLifetime::Window => {
                Some(ResetReason::WindowRollover)
            }
            _ => None,
        };
        Ok((next, reset))
    }
}

fn increment(value: u64, counter: &'static str) -> Result<u64, SessionError> {
    value
        .checked_add(1)
        .ok_or(SessionError::CounterExhausted(counter))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new(id: &str, policy: SessionPolicy) -> ExecutionSession {
        ExecutionSession::new(SessionId::new(id).unwrap(), policy)
    }

    fn committed(session: &ExecutionSession) -> (SessionPosition, RecurrentState) {
        (session.position(), session.recurrent_state())
    }

    fn directive(transition: SessionTransition, reason: ResetReason) -> ResetDirective {
        let SessionTransition::ResetRequired(reset) = transition else {
            panic!("expected a reset for {reason:?}");
        };
        assert_eq!(reset.reason(), reason);
        reset
    }

    fn ready_tick(session: &mut ExecutionSession) {
        assert_eq!(session.prepare_tick().unwrap(), SessionTransition::Ready);
        session.record_tick().unwrap();
    }

    #[test]
    fn session_lifetime_retains_state_across_sequences() {
        let mut session = new("sequence-pair", SessionPolicy::default());
        assert!(!session.is_sequence_active());
        assert_eq!(session.position().sequence_ticks, None);
        assert_eq!(session.start_sequence().unwrap(), SessionTransition::Ready);
        assert_eq!(session.position().sequence_ticks, Some(0));
        ready_tick(&mut session);
        ready_tick(&mut session);
        assert_eq!(session.position().sequence_ticks, Some(2));
        assert_eq!(session.position().window_ticks, Some(2));

        assert_eq!(session.end_sequence().unwrap(), SessionTransition::Ready);
        assert_eq!(session.position().sequence_ticks, None);
        assert_eq!(session.position().window_ticks, None);
        assert_eq!(session.position().session_ticks, 2);
        assert!(session.recurrent_state().is_live);

        session.start_sequence().unwrap();
        ready_tick(&mut session);
        assert_eq!(
            committed(&session),
            (
                SessionPosition {
                    session_ticks: 3,
                    sequence_ticks: Some(1),
                    window_ticks: Some(1),
                },
                RecurrentState {
                    generation: 0,
                    is_live: true,
                },
            )
        );
    }

    #[test]
    fn rejected_event_order_preserves_committed_state() {
        let mut session = new("order", SessionPolicy::default());
        let before = committed(&session);
        assert_eq!(session.prepare_tick(), Err(SessionError::NoActiveSequence));
        assert_eq!(session.record_tick(), Err(SessionError::NoActiveSequence));
        assert_eq!(session.end_sequence(), Err(SessionError::NoActiveSequence));
        assert_eq!(committed(&session), before);

        session.start_sequence().unwrap();
        ready_tick(&mut session);
        let before = committed(&session);
        assert_eq!(
            session.start_sequence(),
            Err(SessionError::SequenceAlreadyActive)
        );
        assert_eq!(committed(&session), before);

        session.end_sequence().unwrap();
        let before = committed(&session);
        assert_eq!(session.end_sequence(), Err(SessionError::NoActiveSequence));
        assert_eq!(committed(&session), before);
    }

    #[test]
    fn pending_explicit_reset_commits_only_on_success() {
        let mut session = new("reset", SessionPolicy::default());
        session.start_sequence().unwrap();
        ready_tick(&mut session);
        let before = committed(&session);

        let first = directive(session.reset().unwrap(), ResetReason::Explicit);
        assert_eq!(first.session_id(), session.id());
        assert_eq!(session.start_sequence(), Err(SessionError::ResetPending));
        assert_eq!(session.end_sequence(), Err(SessionError::ResetPending));
        assert_eq!(session.prepare_tick(), Err(SessionError::ResetPending));
        assert_eq!(session.record_tick(), Err(SessionError::ResetPending));
        assert_eq!(session.reset(), Err(SessionError::ResetPending));
        assert_eq!(committed(&session), before);

        session.complete_reset(&first, false).unwrap();
        assert_eq!(committed(&session), before);
        assert_eq!(session.prepare_tick(), Ok(SessionTransition::Ready));
        let retry = directive(session.reset().unwrap(), ResetReason::Explicit);
        assert_eq!(
            session.complete_reset(&first, true),
            Err(SessionError::InvalidResetDirective)
        );
        assert_eq!(committed(&session), before);

        session.complete_reset(&retry, true).unwrap();
        assert_eq!(session.position().session_ticks, 0);
        assert!(!session.is_sequence_active());
        assert_eq!(session.position().sequence_ticks, None);
        assert_eq!(session.recurrent_state().generation, 1);
        assert!(!session.recurrent_state().is_live);
        assert_eq!(
            session.complete_reset(&retry, true),
            Err(SessionError::InvalidResetDirective)
        );
        assert_eq!(session.record_tick(), Err(SessionError::NoActiveSequence));
        assert_eq!(session.start_sequence(), Ok(SessionTransition::Ready));
        ready_tick(&mut session);
    }

    #[test]
    fn sequence_start_policy_resets_before_opening_each_sequence() {
        let policy = SessionPolicy {
            reset: ResetPolicy::OnSequenceStart,
            ..SessionPolicy::default()
        };
        let mut session = new("start-reset", policy);
        let before = committed(&session);
        let first = directive(
            session.start_sequence().unwrap(),
            ResetReason::SequenceStart,
        );
        assert!(!session.is_sequence_active());
        session.complete_reset(&first, false).unwrap();
        assert_eq!(committed(&session), before);
        assert_eq!(session.prepare_tick(), Err(SessionError::NoActiveSequence));

        for generation in 1..=2 {
            let reset = directive(
                session.start_sequence().unwrap(),
                ResetReason::SequenceStart,
            );
            session.complete_reset(&reset, true).unwrap();
            assert_eq!(session.position().session_ticks, generation - 1);
            assert_eq!(session.position().sequence_ticks, Some(0));
            assert_eq!(session.recurrent_state().generation, generation);
            assert!(!session.recurrent_state().is_live);
            ready_tick(&mut session);
            session.end_sequence().unwrap();
        }
    }

    #[test]
    fn tick_and_sequence_lifetimes_reset_before_reusing_expired_state() {
        for lifetime in [
            StateLifetime::Tick,
            StateLifetime::Sequence,
            StateLifetime::Window,
        ] {
            let mut session = new(
                "short-lifetime",
                SessionPolicy {
                    state_lifetime: lifetime,
                    ..SessionPolicy::default()
                },
            );
            session.start_sequence().unwrap();
            ready_tick(&mut session);
            if lifetime == StateLifetime::Tick {
                assert!(!session.recurrent_state().is_live);
                assert_eq!(
                    session.record_tick(),
                    Err(SessionError::ResetRequired(ResetReason::StateExpired))
                );
            } else {
                assert!(session.recurrent_state().is_live);
                ready_tick(&mut session);
                session.end_sequence().unwrap();
                assert!(!session.recurrent_state().is_live);
                session.start_sequence().unwrap();
                assert_eq!(session.position().sequence_ticks, Some(0));
            }

            let before = committed(&session);
            let reset = directive(session.prepare_tick().unwrap(), ResetReason::StateExpired);
            session.complete_reset(&reset, true).unwrap();
            assert_eq!(session.position(), before.0);
            assert_eq!(session.recurrent_state().generation, 1);
            ready_tick(&mut session);
        }
    }

    #[test]
    fn bounded_window_accepts_exact_capacity_and_rejects_the_next_tick() {
        let mut session = new(
            "reject",
            SessionPolicy {
                window: TemporalWindow::bounded(1, WindowOverflow::Reject).unwrap(),
                ..SessionPolicy::default()
            },
        );
        session.start_sequence().unwrap();
        ready_tick(&mut session);
        let before = committed(&session);
        assert_eq!(
            session.prepare_tick(),
            Err(SessionError::WindowFull { limit: 1 })
        );
        assert_eq!(
            session.record_tick(),
            Err(SessionError::WindowFull { limit: 1 })
        );
        assert_eq!(committed(&session), before);
        session.end_sequence().unwrap();
        session.start_sequence().unwrap();
        ready_tick(&mut session);
        assert_eq!(session.position().session_ticks, 2);
        assert_eq!(session.position().window_ticks, Some(1));
    }

    #[test]
    fn rollover_prepares_reset_before_counting_another_tick() {
        let mut session = new(
            "rollover",
            SessionPolicy {
                state_lifetime: StateLifetime::Window,
                window: TemporalWindow::bounded(2, WindowOverflow::RollOver).unwrap(),
                ..SessionPolicy::default()
            },
        );
        session.start_sequence().unwrap();
        ready_tick(&mut session);
        ready_tick(&mut session);
        let before = committed(&session);

        let reset = directive(session.prepare_tick().unwrap(), ResetReason::WindowRollover);
        session.complete_reset(&reset, false).unwrap();
        assert_eq!(committed(&session), before);
        let retry = directive(session.prepare_tick().unwrap(), ResetReason::WindowRollover);
        session.complete_reset(&retry, true).unwrap();

        assert_eq!(session.position(), before.0);
        assert_eq!(session.recurrent_state().generation, 1);
        assert!(!session.recurrent_state().is_live);
        ready_tick(&mut session);
        assert_eq!(session.position().sequence_ticks, Some(3));
        assert_eq!(session.position().window_ticks, Some(1));
        assert!(session.recurrent_state().is_live);
    }

    #[test]
    fn rollover_keeps_longer_lived_state() {
        for lifetime in [StateLifetime::Sequence, StateLifetime::Session] {
            let mut session = new(
                "rollover-carry",
                SessionPolicy {
                    state_lifetime: lifetime,
                    window: TemporalWindow::bounded(1, WindowOverflow::RollOver).unwrap(),
                    ..SessionPolicy::default()
                },
            );
            session.start_sequence().unwrap();
            ready_tick(&mut session);
            ready_tick(&mut session);
            assert_eq!(session.position().window_ticks, Some(1));
            assert_eq!(session.position().sequence_ticks, Some(2));
            assert_eq!(session.recurrent_state().generation, 0);
        }
    }

    #[test]
    fn reset_directives_and_state_are_isolated_across_live_sessions() {
        let mut a = new("a", SessionPolicy::default());
        let mut b = new("b", SessionPolicy::default());
        a.start_sequence().unwrap();
        b.start_sequence().unwrap();
        ready_tick(&mut a);
        ready_tick(&mut b);
        let first = directive(a.reset().unwrap(), ResetReason::Explicit);
        ready_tick(&mut b);
        let second = directive(b.reset().unwrap(), ResetReason::Explicit);
        let before = committed(&b);
        assert_eq!(
            b.complete_reset(&first, true),
            Err(SessionError::InvalidResetDirective)
        );
        a.complete_reset(&first, true).unwrap();
        assert_eq!(a.position().session_ticks, 0);
        assert_eq!(committed(&b), before);
        b.complete_reset(&second, false).unwrap();
        assert_eq!(committed(&b), before);
    }

    #[test]
    fn the_same_trace_replays_the_same_metadata_and_directives() {
        fn replay() -> (
            ResetDirective,
            ResetDirective,
            SessionPosition,
            RecurrentState,
        ) {
            let mut session = new(
                "trace",
                SessionPolicy {
                    state_lifetime: StateLifetime::Tick,
                    ..SessionPolicy::default()
                },
            );
            session.start_sequence().unwrap();
            ready_tick(&mut session);
            let first = directive(session.prepare_tick().unwrap(), ResetReason::StateExpired);
            session.complete_reset(&first, false).unwrap();
            let second = directive(session.prepare_tick().unwrap(), ResetReason::StateExpired);
            session.complete_reset(&second, true).unwrap();
            ready_tick(&mut session);
            (first, second, session.position(), session.recurrent_state())
        }

        assert_eq!(replay(), replay());
    }

    #[test]
    fn counter_exhaustion_is_detected_before_backend_work() {
        let mut session = new("exhausted", SessionPolicy::default());
        session.start_sequence().unwrap();
        session.session_ticks = u64::MAX - 1;
        ready_tick(&mut session);
        let before = committed(&session);
        assert_eq!(before.0.session_ticks, u64::MAX);
        assert_eq!(
            session.prepare_tick(),
            Err(SessionError::CounterExhausted("session tick"))
        );
        assert_eq!(
            session.record_tick(),
            Err(SessionError::CounterExhausted("session tick"))
        );
        assert_eq!(committed(&session), before);

        session.reset_serial = u64::MAX;
        assert_eq!(
            session.reset(),
            Err(SessionError::CounterExhausted("reset request"))
        );
        assert_eq!(committed(&session), before);
        assert!(session.pending.is_none());

        session.generation = u64::MAX;
        assert_eq!(
            session.reset(),
            Err(SessionError::CounterExhausted("recurrent-state generation"))
        );
        assert_eq!(session.position(), before.0);
        assert!(session.pending.is_none());
    }

    #[test]
    fn constructors_and_serde_preserve_policy_invariants() {
        assert_eq!(SessionId::new(""), Err(SessionError::InvalidIdentity));
        assert_eq!(SessionId::new(" \t"), Err(SessionError::InvalidIdentity));
        assert_eq!(
            TemporalWindow::bounded(0, WindowOverflow::RollOver),
            Err(SessionError::InvalidWindow)
        );
        let identity = SessionId::new("trial-7").unwrap();
        let json = serde_json::to_string(&identity).unwrap();
        assert_eq!(serde_json::from_str::<SessionId>(&json).unwrap(), identity);
        assert!(serde_json::from_str::<SessionId>(r#"" ""#).is_err());

        let policy = SessionPolicy {
            state_lifetime: StateLifetime::Window,
            reset: ResetPolicy::OnSequenceStart,
            window: TemporalWindow::bounded(3, WindowOverflow::RollOver).unwrap(),
        };
        let mut json = serde_json::to_value(policy).unwrap();
        assert_eq!(
            serde_json::from_value::<SessionPolicy>(json.clone()).unwrap(),
            policy
        );
        json["window"]["bounded"]["ticks"] = 0.into();
        assert!(serde_json::from_value::<SessionPolicy>(json).is_err());
    }
}
