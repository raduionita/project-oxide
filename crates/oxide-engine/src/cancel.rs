//! Cooperative cancellation.
//!
//! A decode loop that cannot be stopped is a decode loop that cannot be
//! cancelled, and a UI cancel button that only takes effect after a 4K-token
//! prefill is not a cancel button. [`CancelToken`] is a shared flag checked at
//! every token boundary and at the top of every speculative cycle; the cost is
//! one relaxed atomic load per token, which is noise next to a forward pass.
//!
//! Cancellation is cooperative and leaves state consistent: the loop returns
//! [`EngineError::Cancelled`] with the KV cache holding exactly the tokens it
//! has already produced, so a caller can resume, release, or drop the slot.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{EngineError, Result};

/// A shared cancellation flag.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    /// A token that is not cancelled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cancellation. Any thread holding a clone sees it.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation was requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Returns [`EngineError::Cancelled`] when cancellation was requested.
    ///
    /// # Errors
    /// Always returns an error once [`Self::cancel`] has been called.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(EngineError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Resets a token for reuse between turns.
///
/// Kept explicit rather than making `Clone` reset the flag: two owners of one
/// token must observe the same cancellation.
pub fn reset(token: &CancelToken) {
    token.flag.store(false, Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancelled_token_stops_a_loop_and_a_clone_shares_the_flag() {
        let token = CancelToken::new();
        let remote = token.clone();
        assert!(!token.is_cancelled());
        token.check().expect("clear");

        let mut steps = 0usize;
        let outcome: Result<()> = loop {
            if let Err(error) = remote.check() {
                break Err(error);
            }
            steps += 1;
            if steps == 5 {
                // The "other thread" cancels while the loop runs.
                token.cancel();
            }
            if steps > 1000 {
                break Ok(());
            }
        };
        assert!(matches!(outcome, Err(EngineError::Cancelled)));
        assert_eq!(steps, 5, "the loop stops at the next boundary");

        reset(&token);
        assert!(!token.is_cancelled());
        assert!(!remote.is_cancelled());
        remote.check().expect("reset");
    }
}
