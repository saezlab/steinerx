//! Reusable multi-source Dijkstra shortest-path primitive.
//!
//! Powers Mehlhorn Steiner tree approximation, Voronoi terminal partitions, and
//! fast repeated distance / proximity queries on an immutable [`crate::Graph`].

mod dijkstra;

pub(crate) use dijkstra::{
    DijkstraWorkspace, Dist, TwoTerminalSearch, VoronoiEarlyObserver, validate_dijkstra_capacity,
};
pub use dijkstra::{MultiSourceDistances, ShortestPathError, multi_source_distances};
