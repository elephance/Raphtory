//! A data structure for efficiently storing and querying the temporal adjacency set of a node in a temporal graph.
use raphtory_api::iter::BoxedLIter;
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, collections::BTreeMap, hash::Hash};

const SMALL_SET: usize = 1024;

/**
 * Temporal adjacency set can track when adding edge v -> u
 * does u exist already
 * and if it does what is the edge metadata
 *
 *  */
/// `Small`'s arrays are `Cow` so that an attached page can point them at bytes
/// it does not own. Every constructor here produces `Owned`; the borrowed form
/// arrives with the mapped storage that will build it. `Cow<'static, [K]>` and
/// `Vec<K>` are both 24 bytes, so this costs nothing per node — measured, not
/// assumed, and the reason the change is affordable at all given adjacency is
/// per-node.
///
/// `'static` is a claim about the *storage*, not about anything reachable at
/// compile time: borrowed storage will outlive the set only because whatever
/// holds the mapping alive is dropped after it.
#[derive(Debug, Default, Serialize, Deserialize, PartialEq)]
pub enum AdjSet<
    K: Ord + Copy + Hash + Send + Sync + 'static,
    V: Into<usize> + Copy + Send + Sync + 'static,
> {
    #[default]
    Empty,
    One(K, V),
    Small {
        vs: Cow<'static, [K]>,    // the neighbours
        edges: Cow<'static, [V]>, // edge metadata
    },
    Large {
        vs: BTreeMap<K, V>, // this is equiv to vs and edges
    },
    // TODO: if we use BTreeSet<(K, Option<V>)> we could implement intersections and support edge label queries such as a && b
}

impl<
    K: Ord + Copy + Hash + Send + Sync + 'static,
    V: Into<usize> + Copy + Send + Sync + 'static,
> AdjSet<K, V>
{
    pub fn len(&self) -> usize {
        match self {
            AdjSet::Empty => 0,
            AdjSet::One(_, _) => 1,
            AdjSet::Small { vs, .. } => vs.len(),
            AdjSet::Large { vs } => vs.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            AdjSet::Empty => true,
            AdjSet::One(_, _) => false,
            AdjSet::Small { vs, .. } => vs.is_empty(),
            AdjSet::Large { vs } => vs.is_empty(),
        }
    }
    pub fn new(v: K, e: V) -> Self {
        Self::One(v, e)
    }

    /// Build a set over arrays this set does not own.
    ///
    /// The frozen form of an adjacency set is a sorted array with binary-search
    /// lookup, which is exactly what `Small` already is — so an attached page
    /// needs no new lookup code, only a different backing store. It builds
    /// `Small` at *any* degree: `Large`'s `BTreeMap` exists for insert speed
    /// above [`SMALL_SET`] and a read-only page never inserts. `push` promotes
    /// such a set on first write, which is why its size check is `<` and not
    /// `==`.
    ///
    /// `vs` must be sorted and the two arrays must be the same length, or
    /// lookups return wrong answers rather than failing. Checked in debug
    /// builds; in release this is the caller's contract, and the caller is a
    /// format decoder validating its own image.
    pub fn borrowed(vs: &'static [K], edges: &'static [V]) -> Self {
        debug_assert_eq!(vs.len(), edges.len(), "adjacency arrays must be parallel");
        debug_assert!(vs.windows(2).all(|w| w[0] < w[1]), "vs must be sorted");
        match vs.len() {
            0 => Self::Empty,
            _ => Self::Small {
                vs: Cow::Borrowed(vs),
                edges: Cow::Borrowed(edges),
            },
        }
    }

    /// The arrays, if this set borrows them rather than owning them.
    ///
    /// The no-copy claim is the entire point of the borrowed form, so it has to
    /// be checkable from outside: a set that silently fell back to `Owned` is
    /// indistinguishable from one that borrowed on every functional test, and
    /// would show up only as a missing number.
    pub fn borrowed_arrays(&self) -> Option<(&[K], &[V])> {
        match self {
            AdjSet::Small {
                vs: Cow::Borrowed(vs),
                edges: Cow::Borrowed(edges),
            } => Some((vs, edges)),
            _ => None,
        }
    }

    /// Bytes of array storage this set borrows rather than owns.
    ///
    /// Zero for every set built by `push`. The footprint claim this project
    /// exists to make is invisible unless borrowed bytes are *not* counted as
    /// resident, so this is the quantity that has to be reportable.
    pub fn borrowed_bytes(&self) -> usize {
        self.borrowed_arrays()
            .map_or(0, |(vs, edges)| size_of_val(vs) + size_of_val(edges))
    }

    /// Push a new node and edge into the adjacency set.
    ///
    /// If the node already exists, it will not be added again.
    /// Returns `true` if the node was added, `false` if it already existed
    pub fn push(&mut self, v: K, e: V) -> bool {
        match self {
            AdjSet::Empty => {
                *self = Self::new(v, e);
                true
            }
            AdjSet::One(vv, ee) => {
                if *vv < v {
                    *self = Self::Small {
                        vs: Cow::Owned(vec![*vv, v]),
                        edges: Cow::Owned(vec![*ee, e]),
                    };
                    true
                } else if *vv > v {
                    *self = Self::Small {
                        vs: Cow::Owned(vec![v, *vv]),
                        edges: Cow::Owned(vec![e, *ee]),
                    };
                    true
                } else {
                    // already exists
                    false
                }
            }
            AdjSet::Small { vs, edges } => match vs.binary_search(&v) {
                Ok(_) => false,
                Err(i) => {
                    // `<`, not `==`: an attached page builds `Small` at any
                    // degree, so a set arriving here may already be longer than
                    // `SMALL_SET` and must promote rather than trip an
                    // assertion. `to_mut` un-borrows exactly this set and
                    // leaves every other node borrowed.
                    if vs.len() < SMALL_SET {
                        vs.to_mut().insert(i, v);
                        edges.to_mut().insert(i, e);
                    } else {
                        let mut map =
                            BTreeMap::from_iter(vs.iter().copied().zip(edges.iter().copied()));
                        map.insert(v, e);
                        *self = Self::Large { vs: map }
                    }
                    true
                }
            },
            AdjSet::Large { vs } => vs.insert(v, e).is_none(),
        }
    }

    pub fn iter(&self) -> BoxedLIter<'_, (K, V)> {
        match self {
            AdjSet::Empty => Box::new(std::iter::empty()),
            AdjSet::One(v, e) => Box::new(std::iter::once((*v, *e))),
            AdjSet::Small { vs, edges } => Box::new(vs.iter().copied().zip(edges.iter().copied())),
            AdjSet::Large { vs } => Box::new(vs.iter().map(|(k, v)| (*k, *v))),
        }
    }

    pub fn nodes(&self) -> Box<dyn Iterator<Item = K> + Send + '_> {
        match self {
            AdjSet::Empty => Box::new(std::iter::empty()),
            AdjSet::One(v, ..) => Box::new(std::iter::once(*v)),
            AdjSet::Small { vs, .. } => Box::new(vs.iter().copied()),
            AdjSet::Large { vs } => Box::new(vs.keys().copied()),
        }
    }

    pub fn find(&self, v: K) -> Option<V> {
        match self {
            AdjSet::Empty => None,
            AdjSet::One(vv, e) => (*vv == v).then_some(*e),
            AdjSet::Small { vs, edges } => vs.binary_search(&v).ok().map(|i| edges[i]),
            AdjSet::Large { vs } => vs.get(&v).copied(),
        }
    }

    /// puts elements into page and returns number of returned elements
    pub fn fill_page<const P: usize>(&self, last: Option<K>, page: &mut [(K, V); P]) -> usize {
        match self {
            AdjSet::Empty => 0,
            AdjSet::One(v, i) => {
                if let Some(l) = last {
                    if l < *v {
                        page[0] = (*v, *i);
                        1
                    } else {
                        0
                    }
                } else {
                    page[0] = (*v, *i);
                    1
                }
            }
            AdjSet::Small { vs, edges } => {
                if let Some(l) = last {
                    let i = match vs.binary_search(&l) {
                        Ok(i) => i + 1,
                        Err(i) => i,
                    };

                    if i >= vs.len() {
                        return 0;
                    }

                    let mut index = 0;
                    vs[i..]
                        .iter()
                        .zip(edges[i..].iter())
                        .take(P)
                        .for_each(|(a, b)| {
                            page[index] = (*a, *b);
                            index += 1;
                        });
                    index
                } else {
                    let mut index = 0;
                    vs.iter().zip(edges.iter()).take(P).for_each(|(a, b)| {
                        page[index] = (*a, *b);
                        index += 1;
                    });
                    index
                }
            }
            AdjSet::Large { vs } => {
                if let Some(l) = last {
                    let mut index = 0;
                    vs.range(l..).skip(1).take(P).for_each(|(a, b)| {
                        page[index] = (*a, *b);
                        index += 1;
                    });
                    index
                } else {
                    let mut index = 0;
                    vs.iter().take(P).for_each(|(a, b)| {
                        page[index] = (*a, *b);
                        index += 1
                    });
                    index
                }
            }
        }
    }
    pub fn get_page_vec(&self, last: Option<K>, page_size: usize) -> Vec<(K, V)> {
        match self {
            AdjSet::Empty => vec![],
            AdjSet::One(v, i) => {
                if let Some(l) = last {
                    if l < *v {
                        vec![(*v, *i)]
                    } else {
                        vec![]
                    }
                } else {
                    vec![(*v, *i)]
                }
            }
            AdjSet::Small { vs, edges } => {
                if let Some(l) = last {
                    let i = match vs.binary_search(&l) {
                        Ok(i) => i + 1,
                        Err(i) => i,
                    };

                    if i >= vs.len() {
                        return vec![];
                    }

                    vs[i..]
                        .iter()
                        .zip(edges[i..].iter())
                        .take(page_size)
                        .map(|(a, b)| (*a, *b))
                        .collect()
                } else {
                    vs.iter()
                        .zip(edges.iter())
                        .take(page_size)
                        .map(|(a, b)| (*a, *b))
                        .collect()
                }
            }
            AdjSet::Large { vs } => {
                if let Some(l) = last {
                    vs.range(l..)
                        .skip(1)
                        .take(page_size)
                        .map(|(a, b)| (*a, *b))
                        .collect()
                } else {
                    vs.iter().take(page_size).map(|(a, b)| (*a, *b)).collect()
                }
            }
        }
    }
}

#[cfg(test)]
mod tadjset_tests {
    use super::*;
    use proptest::{arbitrary::any, prop_assert, proptest};

    #[test]
    fn insert_fuzz_proptest() {
        proptest!(|(input in any::<Vec<usize>>())| {
            let mut ts: AdjSet<usize, usize> = AdjSet::default();
            for (e, i) in input.iter().enumerate() {
                ts.push(*i, e);
            }
            prop_assert!(input.iter().all(|i| ts.find(*i).is_some()));
        })
    }

    #[test]
    fn insert() {
        let mut ts: AdjSet<usize, usize> = AdjSet::default();

        ts.push(7, 5);
        let actual = ts.iter().collect::<Vec<_>>();
        let expected: Vec<(usize, usize)> = vec![(7, 5)];
        assert_eq!(actual, expected)
    }

    #[test]
    fn insert_large() {
        let mut ts: AdjSet<usize, usize> = AdjSet::default();

        for i in 0..SMALL_SET + 2 {
            ts.push(i, i);
        }

        for i in 0..SMALL_SET + 2 {
            assert_eq!(ts.find(i), Some(i));
        }
    }

    #[test]
    fn insert_twice() {
        let mut ts: AdjSet<usize, usize> = AdjSet::default();

        ts.push(7, 9);
        ts.push(7, 9);

        let actual = ts.iter().collect::<Vec<_>>();
        let expected: Vec<(usize, usize)> = vec![(7, 9)];
        assert_eq!(actual, expected);
    }

    #[test]
    fn insert_two_different() {
        let mut ts: AdjSet<usize, usize> = AdjSet::default();

        ts.push(1, 0);
        ts.push(7, 1);

        let actual = ts.iter().collect::<Vec<_>>();
        let expected: Vec<(usize, usize)> = vec![(1, 0), (7, 1)];
        assert_eq!(actual, expected);
    }
}
