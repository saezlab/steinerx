use std::{fmt, sync::Arc};

use super::{Arborescence, DirectedProblem};
use crate::{Orientation, forest::NonnegExactSum, storage::EpochSet};

/// Returns the order-independent exact rounded objective of `selection` for
/// `problem`.
///
/// The objective is the sum of selected arc costs plus the prizes of all
/// omitted vertices, accumulated together via exact Shewchuk expansion
/// arithmetic ([`NonnegExactSum`]). Returns
/// [`DirectedScoreError::ObjectiveOverflow`] if and only if the exact
/// mathematical sum exceeds the finite `f64` rounding threshold.
///
/// Validates graph identity (`Arc::ptr_eq`), [`Orientation`] match, root
/// admissibility under `problem.root()`, and inclusion of all
/// `problem.required_terminals()`.
pub fn score_directed(
    selection: &Arborescence,
    problem: &DirectedProblem,
) -> Result<f64, DirectedScoreError> {
    if !Arc::ptr_eq(selection.graph_arc(), problem.graph_arc()) {
        return Err(DirectedScoreError::GraphMismatch);
    }
    if selection.orientation() != problem.orientation() {
        return Err(DirectedScoreError::OrientationMismatch {
            expected: problem.orientation(),
            actual: selection.orientation(),
        });
    }
    if !problem.root_contains(selection.root()) {
        return Err(DirectedScoreError::InvalidRoot(selection.root()));
    }

    // Both `required_terminals` and `selection.node_indices()` are strictly ascending.
    let mut sel_cursor = 0usize;
    let selected = selection.node_indices();
    for &terminal in problem.required_terminals() {
        while sel_cursor < selected.len() && selected[sel_cursor] < terminal {
            sel_cursor += 1;
        }
        if sel_cursor == selected.len() || selected[sel_cursor] != terminal {
            return Err(DirectedScoreError::MissingRequiredTerminal(terminal));
        }
    }

    let mut remaining_selected = selected;
    let mut total = NonnegExactSum::new();
    for (node_index, &prize) in problem.prizes().iter().enumerate() {
        if remaining_selected.first() == Some(&node_index) {
            remaining_selected = &remaining_selected[1..];
        } else {
            total.add(prize);
        }
    }

    let costs = selection.graph().edge_costs();
    for &arc in selection.edge_indices() {
        total.add(costs[arc]);
    }
    total.finish().ok_or(DirectedScoreError::ObjectiveOverflow)
}

/// Scores an already-validated [`Arborescence`] against sparse positive
/// `(node, prize)` entries using a reusable generation-stamped mark set,
/// returning `(objective_rounded, lower_bound_floor)` where `objective_rounded`
/// is correctly rounded-to-nearest-even (`finish()`) and `lower_bound_floor`
/// is strictly `<= exact_sum` in real arithmetic (`finish_floor()`).
pub(crate) fn score_directed_sparse_validated_with_floor(
    selection: &Arborescence,
    positive_prizes: &[(usize, f64)],
    node_marks: &mut EpochSet,
) -> Result<(f64, f64), DirectedScoreError> {
    node_marks.reset();
    for &node in selection.node_indices() {
        node_marks.mark(node);
    }
    let mut total = NonnegExactSum::new();
    for &(node, prize) in positive_prizes {
        if !node_marks.contains(node) {
            total.add(prize);
        }
    }
    let costs = selection.graph().edge_costs();
    for &arc in selection.edge_indices() {
        total.add(costs[arc]);
    }
    let floor_lb = total.finish_floor();
    let objective = total
        .finish()
        .ok_or(DirectedScoreError::ObjectiveOverflow)?;
    Ok((objective, floor_lb))
}

/// Scores an already-validated [`Arborescence`] against sparse positive
/// `(node, prize)` entries using a reusable generation-stamped mark set,
/// avoiding `O(num_nodes)` scans on sparse queries.
pub(crate) fn score_directed_sparse_validated(
    selection: &Arborescence,
    positive_prizes: &[(usize, f64)],
    node_marks: &mut EpochSet,
) -> Result<f64, DirectedScoreError> {
    score_directed_sparse_validated_with_floor(selection, positive_prizes, node_marks)
        .map(|(obj, _)| obj)
}

/// Invalid selection for a [`DirectedProblem`] or an objective outside the finite `f64` range.
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum DirectedScoreError {
    /// The selection and problem reference different [`crate::DiGraph`] instances.
    GraphMismatch,
    /// The selection's orientation did not match the problem's orientation.
    OrientationMismatch {
        /// Orientation requested by the problem.
        expected: Orientation,
        /// Orientation of the selection.
        actual: Orientation,
    },
    /// The selection's root is not allowed by the problem's [`crate::RootSpec`].
    InvalidRoot(usize),
    /// A mandatory terminal required by the problem was absent from the selection.
    MissingRequiredTerminal(usize),
    /// The exact sum of selected arc costs and omitted prizes exceeded the finite `f64` range.
    ObjectiveOverflow,
}

impl fmt::Display for DirectedScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphMismatch => {
                write!(f, "arborescence does not belong to the problem digraph")
            }
            Self::OrientationMismatch { expected, actual } => {
                write!(
                    f,
                    "expected arborescence orientation {expected:?}, got {actual:?}"
                )
            }
            Self::InvalidRoot(root) => {
                write!(
                    f,
                    "arborescence root {root} is not allowed by the problem root specification"
                )
            }
            Self::MissingRequiredTerminal(node) => {
                write!(f, "arborescence is missing required terminal vertex {node}")
            }
            Self::ObjectiveOverflow => {
                write!(f, "arborescence objective exceeds the finite f64 range")
            }
        }
    }
}

impl std::error::Error for DirectedScoreError {}
