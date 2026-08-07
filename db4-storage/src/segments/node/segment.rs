use crate::{
    LocalPOS,
    api::nodes::{LockedNSSegment, NodeSegmentOps},
    error::StorageError,
    loop_lock_write,
    persist::{config::ConfigOps, strategy::PersistenceStrategy},
    segments::{
        HasRow, Keepalive, SegmentContainer,
        node::{
            entry::{MemNodeEntry, MemNodeRef},
            mapped::{MappedLayer, MappedNodePage},
        },
    },
    wal::LSN,
};
use either::Either;
use parking_lot::{RwLock, lock_api::ArcRwLockReadGuard};
use raphtory_api::core::{
    Direction,
    entities::{
        EID, LayerId, VID,
        properties::{
            meta::Meta,
            prop::{AsPropRef, Prop},
        },
    },
};
use raphtory_core::{
    entities::{ELID, nodes::structure::adj::Adj},
    storage::timeindex::{AsTime, EventTime},
};
use std::{
    ops::{Deref, DerefMut},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU32, AtomicUsize, Ordering},
    },
};

#[derive(Debug)]
pub struct MemNodeSegment {
    segment_id: usize,
    max_page_len: u32,
    layers: Vec<SegmentContainer<AdjEntry>>,
    global_mem_tracker: Arc<AtomicUsize>,
    est_size: usize,
    lsn: LSN,
    /// The borrowed form of this page, when it has one.
    ///
    /// `Some` means every question about adjacency is answered from storage
    /// rather than from `layers`, which is empty. A write materialises this back
    /// into `layers` and clears it — see [`materialise`](Self::materialise).
    mapped: Option<MappedNodePage>,
    /// **Must stay the last field.** `mapped` and `layers` may borrow from this,
    /// and fields drop in declaration order, so anything declared after it here
    /// would release the storage while the borrows are still live. `None` for
    /// every segment built by inserting.
    keepalive: Option<Keepalive>,
}

impl Drop for MemNodeSegment {
    fn drop(&mut self) {
        self.global_mem_tracker
            .fetch_sub(self.est_size, Ordering::Relaxed);
    }
}

#[derive(Debug, Default, serde::Serialize)]
pub struct AdjEntry {
    row: usize,
    adj: Adj,
}

impl AdjEntry {
    pub fn degree(&self, d: Direction) -> usize {
        self.adj.degree(d)
    }

    pub fn edges(&self, d: Direction) -> impl Iterator<Item = (VID, EID)> + '_ {
        match d {
            Direction::IN => Either::Left(self.adj.inb_iter()),
            Direction::OUT => Either::Right(self.adj.out_iter()),
            Direction::BOTH => panic!("AdjEntry::edges: BOTH direction is not supported"),
        }
    }
}

impl HasRow for AdjEntry {
    fn row(&self) -> usize {
        self.row
    }

    fn row_mut(&mut self) -> &mut usize {
        &mut self.row
    }
}

impl AsRef<[SegmentContainer<AdjEntry>]> for MemNodeSegment {
    fn as_ref(&self) -> &[SegmentContainer<AdjEntry>] {
        &self.layers
    }
}

impl AsMut<[SegmentContainer<AdjEntry>]> for MemNodeSegment {
    fn as_mut(&mut self) -> &mut [SegmentContainer<AdjEntry>] {
        &mut self.layers
    }
}

impl MemNodeSegment {
    pub fn segment_id(&self) -> usize {
        self.segment_id
    }

    pub fn est_size(&self) -> usize {
        self.est_size
    }

    pub fn memory_tracker(&self) -> &Arc<AtomicUsize> {
        &self.global_mem_tracker
    }

    pub(crate) fn increment_global_est_size(&self, increment: usize) {
        self.global_mem_tracker
            .fetch_add(increment, Ordering::Relaxed);
    }

    pub(crate) fn increment_est_size(&mut self, increment: usize) {
        self.est_size += increment;
    }

    pub fn swap_out_layers(&mut self) -> Vec<SegmentContainer<AdjEntry>> {
        // A borrowed layer is only valid while this segment's keepalive is
        // alive, and handing the container out loses that tie — the compiler
        // cannot see it, because the borrow claims `'static`. No caller exists
        // in this tree at `d72ceb0d`; if a rebase adds one, it has to decide
        // what owns the mapping before this can return.
        assert!(
            self.keepalive.is_none() && self.mapped.is_none(),
            "swap_out_layers would hand out layers borrowed from this segment's mapping"
        );
        self.layers
            .iter_mut()
            .map(|head_guard| {
                let mut old_head = SegmentContainer::new(
                    head_guard.segment_id(),
                    head_guard.max_page_len(),
                    head_guard.meta().clone(),
                );
                std::mem::swap(&mut *head_guard, &mut old_head);
                old_head
            })
            .collect::<Vec<_>>()
    }

    pub fn get_or_create_layer(&mut self, layer_id: LayerId) -> &mut SegmentContainer<AdjEntry> {
        // The one write path into a layer, so the one place a borrowed page has
        // to give up being borrowed.
        self.materialise();
        let layer_id = layer_id.0;
        if layer_id >= self.layers.len() {
            let max_page_len = self.layers[0].max_page_len();
            let segment_id = self.layers[0].segment_id();
            let meta = self.layers[0].meta().clone();

            self.layers.resize_with(layer_id + 1, || {
                SegmentContainer::new(segment_id, max_page_len, meta.clone())
            });
        }

        &mut self.layers[layer_id]
    }

    pub fn node_meta(&self) -> &Arc<Meta> {
        self.layers[0].meta()
    }

    /// Number of layers held by this segment.
    ///
    /// `layers` is private, so a segment type outside this module cannot
    /// implement `NodeSegmentOps::num_layers` without it.
    pub fn num_layers(&self) -> usize {
        match &self.mapped {
            Some(mapped) => mapped.layers.len(),
            None => self.layers.len(),
        }
    }

    /// Rows in a layer. `get_layer` cannot answer this for a borrowed page:
    /// there is no `SegmentContainer` to hand back.
    pub fn layer_len(&self, layer_id: LayerId) -> u32 {
        match self.mapped_layer(layer_id) {
            Some(layer) => layer.len(),
            None => self.get_layer(layer_id).map_or(0, |l| l.len()),
        }
    }

    /// Filled positions in a layer, whichever representation is live.
    ///
    /// `get_layer(..).filled_positions()` answers *zero* for a borrowed page --
    /// there is no container -- and a caller enumerating that way silently
    /// traverses an empty graph rather than failing.
    pub fn filled_positions(&self, layer_id: LayerId) -> Either<
        impl Iterator<Item = LocalPOS> + '_,
        impl Iterator<Item = LocalPOS> + '_,
    > {
        match self.mapped_layer(layer_id) {
            Some(layer) => Either::Left(layer.filled_positions()),
            None => Either::Right(
                self.get_layer(layer_id)
                    .into_iter()
                    .flat_map(|c| c.filled_positions()),
            ),
        }
    }

    /// The borrowed page, for a writer flattening it back into an image.
    pub(crate) fn mapped_page(&self) -> Option<&MappedNodePage> {
        self.mapped.as_ref()
    }

    pub fn get_layer(&self, layer_id: LayerId) -> Option<&SegmentContainer<AdjEntry>> {
        self.layers.get(layer_id.0)
    }

    pub fn degree(&self, n: LocalPOS, layer_id: LayerId, dir: Direction) -> usize {
        if let Some(layer) = self.mapped_layer(layer_id) {
            return layer.degree(n, dir);
        }
        self.get_adj(n, layer_id).map_or(0, |adj| adj.degree(dir))
    }

    /// The borrowed form of a layer, when this page has one.
    ///
    /// Every adjacency question goes through here first. A mapped page cannot
    /// answer with `&Adj` — its entries hold offsets, so there is no `Adj` to
    /// lend — which is why these five methods answer questions rather than
    /// handing out structure.
    #[inline(always)]
    fn mapped_layer(&self, layer_id: LayerId) -> Option<&MappedLayer> {
        self.mapped.as_ref()?.layer(layer_id.0)
    }

    pub fn lsn(&self) -> LSN {
        self.lsn
    }

    pub fn set_lsn(&mut self, lsn: LSN) {
        if lsn > self.lsn {
            self.lsn = lsn;
        }
    }

    /// Replaces this segment with an empty instance, returning the old segment
    /// with its data.
    ///
    /// The new segment will have the same number of layers as the original.
    pub fn take(&mut self) -> Self {
        let layers = self.layers.iter_mut().map(|layer| layer.take()).collect();
        let est_size = self.est_size;
        self.est_size = 0;
        Self {
            segment_id: self.segment_id,
            max_page_len: self.max_page_len,
            est_size,
            global_mem_tracker: self.global_mem_tracker.clone(),
            layers,
            lsn: self.lsn,
            // The borrowed page goes with the data, and so must the mapping.
            mapped: self.mapped.take(),
            // The borrowing layers go with the data, so the mapping must too.
            // `self` keeps freshly-built empty containers and borrows nothing.
            keepalive: self.keepalive.take(),
        }
    }

    pub fn to_vid(&self, pos: LocalPOS) -> VID {
        pos.as_vid(self.segment_id, self.max_page_len)
    }

    #[inline(always)]
    fn get_adj(&self, n: LocalPOS, layer_id: LayerId) -> Option<&Adj> {
        let layer_id = layer_id.0;
        self.layers
            .get(layer_id)?
            .get(n)
            .map(|AdjEntry { adj, .. }| adj)
    }

    pub fn has_node(&self, n: LocalPOS, layer_id: LayerId) -> bool {
        if let Some(layer) = self.mapped_layer(layer_id) {
            return layer.has_item(n);
        }
        let layer_id = layer_id.0;
        self.layers
            .get(layer_id)
            .is_some_and(|layer| layer.has_item(n))
    }

    pub fn get_out_edge(&self, n: LocalPOS, dst: VID, layer_id: LayerId) -> Option<EID> {
        if let Some(layer) = self.mapped_layer(layer_id) {
            return layer.find_edge(n, dst, Direction::OUT);
        }
        self.get_adj(n, layer_id)
            .and_then(|adj| adj.get_edge(dst, Direction::OUT))
    }

    pub fn get_inb_edge(&self, n: LocalPOS, src: VID, layer_id: LayerId) -> Option<EID> {
        if let Some(layer) = self.mapped_layer(layer_id) {
            return layer.find_edge(n, src, Direction::IN);
        }
        self.get_adj(n, layer_id)
            .and_then(|adj| adj.get_edge(src, Direction::IN))
    }

    pub fn out_edges(
        &self,
        n: LocalPOS,
        layer_id: LayerId,
    ) -> impl Iterator<Item = (VID, EID)> + '_ {
        match self.mapped_layer(layer_id) {
            Some(layer) => Either::Left(layer.edges(n, Direction::OUT)),
            None => Either::Right(
                self.get_adj(n, layer_id)
                    .into_iter()
                    .flat_map(|adj| adj.out_iter()),
            ),
        }
    }

    pub fn inb_edges(
        &self,
        n: LocalPOS,
        layer_id: LayerId,
    ) -> impl Iterator<Item = (VID, EID)> + '_ {
        match self.mapped_layer(layer_id) {
            Some(layer) => Either::Left(layer.edges(n, Direction::IN)),
            None => Either::Right(
                self.get_adj(n, layer_id)
                    .into_iter()
                    .flat_map(|adj| adj.inb_iter()),
            ),
        }
    }

    pub fn new(
        segment_id: usize,
        max_page_len: u32,
        meta: Arc<Meta>,
        global_mem_tracker: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            segment_id,
            max_page_len,
            layers: vec![SegmentContainer::new(segment_id, max_page_len, meta)],
            global_mem_tracker,
            est_size: 0,
            lsn: 0,
            mapped: None,
            keepalive: None,
        }
    }

    /// Assemble a segment that borrows a whole page — spine included.
    ///
    /// `est_size` is zero: nothing here is resident. The per-edge term in the
    /// memory estimate is added by `add_outbound_edge`'s return value, so a
    /// segment that never replays inserts never accrues it, which is what makes
    /// the saving visible in `estimated_size` rather than merely true.
    ///
    /// # Safety
    ///
    /// Every array the page borrows must be owned by `keepalive` and must stay
    /// valid and immutable for as long as this segment is reachable.
    #[cfg_attr(not(feature = "twizzler"), allow(dead_code))]
    pub(crate) unsafe fn from_mapped(
        segment_id: usize,
        max_page_len: u32,
        meta: Arc<Meta>,
        mapped: MappedNodePage,
        global_mem_tracker: Arc<AtomicUsize>,
        keepalive: Keepalive,
    ) -> Self {
        Self {
            segment_id,
            max_page_len,
            // Empty, and kept only so a write has somewhere to materialise into
            // and so `node_meta()` still has a `layers[0]` to answer from.
            layers: vec![SegmentContainer::new(segment_id, max_page_len, meta)],
            global_mem_tracker,
            est_size: 0,
            lsn: 0,
            mapped: Some(mapped),
            keepalive: Some(keepalive),
        }
    }

    /// Bytes of storage this segment borrows rather than owns.
    ///
    /// Zero for a segment built by inserting. The N× → 1× claim is about
    /// exactly these bytes: they are resident once per *object*, not once per
    /// process holding a segment.
    pub fn borrowed_bytes(&self) -> usize {
        self.mapped.as_ref().map_or(0, MappedNodePage::borrowed_bytes)
    }

    /// Whether this page is answering from borrowed storage.
    pub fn is_mapped(&self) -> bool {
        self.mapped.is_some()
    }

    /// Give up the borrowed form and rebuild owned containers from it.
    ///
    /// Whole-page, not per-node. `Cow` un-borrows one node at a time, which is
    /// right when each node owns its arrays; here the spine itself is storage,
    /// and a per-node escape hatch would mean keeping a fat spine permanently to
    /// serve a write that the sharing story says is rare — one writer seals a
    /// page, N readers attach it.
    ///
    /// The keepalive is deliberately *not* dropped: releasing the mapping the
    /// instant the last borrow goes would be correct and is not worth the risk
    /// of being subtly wrong about "the last". It costs one `Arc`.
    fn materialise(&mut self) {
        let Some(mapped) = self.mapped.take() else {
            return;
        };
        let meta = self.layers[0].meta().clone();
        let (segment_id, max_page_len) = (self.segment_id, self.max_page_len);
        self.layers = Vec::with_capacity(mapped.layers.len());
        let mut grew = 0usize;

        for (layer_id, layer) in mapped.layers.iter().enumerate() {
            self.layers.push(SegmentContainer::new(
                segment_id,
                max_page_len,
                meta.clone(),
            ));
            for pos in layer.filled_positions() {
                for (dst, eid) in layer.edges(pos, Direction::OUT) {
                    let (_, added) =
                        self.add_outbound_edge(None::<i64>, pos, dst, ELID::new(eid, LayerId(layer_id)));
                    grew += added;
                }
                for (src, eid) in layer.edges(pos, Direction::IN) {
                    let (_, added) =
                        self.add_inbound_edge(None::<i64>, pos, src, ELID::new(eid, LayerId(layer_id)));
                    grew += added;
                }
            }
        }

        // The per-edge term in the estimate comes from these return values, and
        // is normally applied by `NodeWriter`. Materialising bypasses the writer,
        // so a page that gave up its borrow would otherwise stay accounted as if
        // it were still free -- the saving would look permanent when it is not.
        // Both counters move together, because `Drop` subtracts `est_size` from
        // the tracker.
        self.est_size += grew;
        self.global_mem_tracker.fetch_add(grew, Ordering::Relaxed);
    }

    pub fn add_outbound_edge<T: AsTime>(
        &mut self,
        t: Option<T>,
        src_pos: LocalPOS,
        dst: impl Into<VID>,
        e_id: impl Into<ELID>,
    ) -> (bool, usize) {
        let dst = dst.into();
        let e_id = e_id.into();
        let layer_id = e_id.layer();
        let layer = self.get_or_create_layer(layer_id);
        let est_size = layer.est_size();

        let (is_new_edge, row, new_entry) = {
            let add_out = layer.reserve_local_row(src_pos);
            let new_entry = add_out.is_new();
            let add_out = add_out.inner();
            let is_new_edge = add_out.adj.add_edge_out(dst, e_id.eid());
            let row = add_out.row;
            (is_new_edge, row, new_entry)
        };
        layer.inc_out_count(is_new_edge as usize);
        if let Some(t) = t {
            self.update_timestamp_inner(t, row, e_id);
        }
        let layer_est_size = self.layers[layer_id.0].est_size();
        let added_size =
            (layer_est_size - est_size) + (is_new_edge as usize * size_of::<(VID, VID)>());
        (new_entry, added_size)
    }

    pub fn add_inbound_edge(
        &mut self,
        t: Option<impl AsTime>,
        dst_pos: impl Into<LocalPOS>,
        src: impl Into<VID>,
        e_id: impl Into<ELID>,
    ) -> (bool, usize) {
        let src = src.into();
        let e_id = e_id.into();
        let layer_id = e_id.layer();
        let dst_pos = dst_pos.into();

        let layer = self.get_or_create_layer(layer_id);
        let est_size = layer.est_size();

        let (is_new_edge, row, new_entry) = {
            let add_in = layer.reserve_local_row(dst_pos);
            let new_entry = add_in.is_new();
            let add_in = add_in.inner();
            let is_new_edge = add_in.adj.add_edge_into(src, e_id.eid());
            let row = add_in.row;
            (is_new_edge, row, new_entry)
        };

        layer.inc_inb_count(is_new_edge as usize);

        if let Some(t) = t {
            self.update_timestamp_inner(t, row, e_id);
        }
        let layer_est_size = self.layers[layer_id.0].est_size();
        let added_size =
            (layer_est_size - est_size) + (is_new_edge as usize * size_of::<(VID, VID)>());
        (new_entry, added_size)
    }

    fn update_timestamp_inner<T: AsTime>(&mut self, t: T, row: usize, e_id: ELID) {
        let mut prop_mut_entry = self.layers[e_id.layer().0]
            .properties_mut()
            .get_mut_entry(row);
        let ts = EventTime::new(t.t(), t.i());

        prop_mut_entry.addition_timestamp(ts, e_id);
    }

    pub fn update_timestamp<T: AsTime>(&mut self, t: T, node_pos: LocalPOS, e_id: ELID) -> usize {
        let layer_id = e_id.layer();
        let (est_size, row) = {
            let segment_container = self.get_or_create_layer(layer_id); //&mut self.layers[e_id.layer()];
            let est_size = segment_container.est_size();
            let row = segment_container.reserve_local_row(node_pos).inner().row();
            (est_size, row)
        };
        self.update_timestamp_inner(t, row, e_id);
        let layer_est_size = self.layers[layer_id.0].est_size();
        layer_est_size - est_size
    }

    pub fn add_props<T: AsTime, P: AsPropRef>(
        &mut self,
        t: T,
        node_pos: LocalPOS,
        layer_id: LayerId,
        props: impl IntoIterator<Item = (usize, P)>,
    ) -> (bool, usize) {
        let layer = self.get_or_create_layer(layer_id);
        let est_size = layer.est_size();
        let row = layer.reserve_local_row(node_pos);
        let is_new = row.is_new();
        let row = row.inner().row;
        let mut prop_mut_entry = layer.properties_mut().get_mut_entry(row);
        let ts = EventTime::new(t.t(), t.i());
        prop_mut_entry.append_t_props(ts, props);
        let layer_est_size = layer.est_size();
        (is_new, layer_est_size - est_size)
    }

    pub fn check_metadata<P: AsPropRef>(
        &self,
        node_pos: LocalPOS,
        layer_id: LayerId,
        props: &[(usize, P)],
    ) -> Result<(), StorageError> {
        if let Some(layer) = self.layers.get(layer_id.0) {
            layer.check_metadata(node_pos, props)?;
        }
        Ok(())
    }

    pub fn update_metadata<P: AsPropRef>(
        &mut self,
        node_pos: LocalPOS,
        layer_id: LayerId,
        props: impl IntoIterator<Item = (usize, P)>,
    ) -> (bool, usize) {
        let segment_container = self.get_or_create_layer(layer_id);
        let est_size = segment_container.est_size();

        let row = segment_container.reserve_local_row(node_pos).map(|a| a.row);
        let is_new = row.is_new();
        let row = row.inner();
        let mut prop_mut_entry = segment_container.properties_mut().get_mut_entry(row);
        prop_mut_entry.append_const_props(props);

        let layer_est_size = segment_container.est_size();
        let added_size = (layer_est_size - est_size) + 8; // random estimate for constant properties
        (is_new, added_size)
    }

    pub fn get_metadata(
        &self,
        node_pos: LocalPOS,
        layer_id: LayerId,
        prop_id: usize,
    ) -> Option<Prop> {
        let segment_container = &self.layers[layer_id.0];
        segment_container.c_prop(node_pos, prop_id)
    }

    pub fn latest(&self) -> Option<EventTime> {
        Iterator::max(self.layers.iter().filter_map(|seg| seg.latest()))
    }

    pub fn earliest(&self) -> Option<EventTime> {
        Iterator::min(self.layers.iter().filter_map(|seg| seg.earliest()))
    }

    pub fn t_len(&self) -> usize {
        self.layers.iter().map(|seg| seg.t_len()).sum()
    }

    pub fn node_ref(&self, pos: LocalPOS) -> MemNodeRef<'_> {
        MemNodeRef::new(pos, self)
    }

    pub fn max_page_len(&self) -> u32 {
        self.max_page_len
    }
}

#[derive(Debug)]
pub struct NodeSegmentView<EXT> {
    inner: Arc<RwLock<MemNodeSegment>>,
    segment_id: usize,
    max_num_node: AtomicU32,
    _ext: EXT,
}

#[derive(Debug)]
pub struct ArcLockedSegmentView {
    inner: ArcRwLockReadGuard<parking_lot::RawRwLock, MemNodeSegment>,
    num_nodes: u32,
}

impl ArcLockedSegmentView {
    pub fn new(
        inner: ArcRwLockReadGuard<parking_lot::RawRwLock, MemNodeSegment>,
        num_nodes: u32,
    ) -> Self {
        Self { inner, num_nodes }
    }
}

impl LockedNSSegment for ArcLockedSegmentView {
    type EntryRef<'a> = MemNodeRef<'a>;

    fn num_nodes(&self) -> u32 {
        self.num_nodes
    }

    fn entry_ref<'a>(&'a self, pos: impl Into<LocalPOS>) -> Self::EntryRef<'a> {
        let pos = pos.into();
        MemNodeRef::new(pos, &self.inner)
    }
}

impl<P: PersistenceStrategy<NS = NodeSegmentView<P>>> NodeSegmentOps for NodeSegmentView<P> {
    type Extension = P;

    type Entry<'a> = MemNodeEntry<'a, parking_lot::RwLockReadGuard<'a, MemNodeSegment>>;

    type ArcLockedSegment = ArcLockedSegmentView;

    fn latest(&self) -> Option<EventTime> {
        self.head().latest()
    }

    fn earliest(&self) -> Option<EventTime> {
        self.head().latest()
    }

    fn t_len(&self) -> usize {
        self.head().t_len()
    }

    fn load(
        _segment_id: usize,
        _node_meta: Arc<Meta>,
        _edge_meta: Arc<Meta>,
        _path: impl AsRef<std::path::Path>,
        _ext: Self::Extension,
    ) -> Result<Self, StorageError>
    where
        Self: Sized,
    {
        Err(StorageError::GenericFailure(
            "load not supported".to_string(),
        ))
    }

    fn new(
        segment_id: usize,
        meta: Arc<Meta>,
        _edge_meta: Arc<Meta>,
        _path: Option<PathBuf>,
        ext: Self::Extension,
    ) -> Self {
        let max_page_len = ext.config().max_node_page_len();
        let inner = RwLock::new(MemNodeSegment::new(
            segment_id,
            max_page_len,
            meta,
            ext.memory_tracker().clone(),
        ));
        let inner = Arc::new(inner);

        Self {
            inner,
            segment_id,
            _ext: ext,
            max_num_node: AtomicU32::new(0),
        }
    }

    fn segment_id(&self) -> usize {
        self.segment_id
    }

    fn is_dirty(&self) -> bool {
        true
    }

    #[inline(always)]
    fn head_arc(&self) -> ArcRwLockReadGuard<parking_lot::RawRwLock, MemNodeSegment> {
        self.inner.read_arc_recursive()
    }

    #[inline(always)]
    fn head(&self) -> parking_lot::RwLockReadGuard<'_, MemNodeSegment> {
        self.inner.read_recursive()
    }

    #[inline(always)]
    fn head_mut(&self) -> parking_lot::RwLockWriteGuard<'_, MemNodeSegment> {
        loop_lock_write(&self.inner)
    }

    #[inline(always)]
    fn try_head_mut(&self) -> Option<parking_lot::RwLockWriteGuard<'_, MemNodeSegment>> {
        self.inner.try_write()
    }

    fn notify_write(
        &self,
        _head_lock: impl DerefMut<Target = MemNodeSegment>,
    ) -> Result<(), StorageError> {
        Ok(())
    }

    fn set_dirty(&self, _dirty: bool) {}

    fn has_node(&self, _pos: LocalPOS, _layer_id: LayerId) -> bool {
        false
    }

    fn get_out_edge(
        &self,
        pos: LocalPOS,
        dst: impl Into<VID>,
        layer_id: LayerId,
        locked_head: impl Deref<Target = MemNodeSegment>,
    ) -> Option<EID> {
        MemNodeSegment::get_out_edge(&locked_head, pos, dst.into(), layer_id) // rust-analyzer
    }

    fn get_inb_edge(
        &self,
        pos: LocalPOS,
        src: impl Into<VID>,
        layer_id: LayerId,
        locked_head: impl Deref<Target = MemNodeSegment>,
    ) -> Option<EID> {
        MemNodeSegment::get_inb_edge(&locked_head, pos, src.into(), layer_id) // rust-analyzer
    }

    fn entry<'a>(&'a self, pos: impl Into<LocalPOS>) -> Self::Entry<'a> {
        let pos = pos.into();
        MemNodeEntry::new(pos, self.head())
    }

    fn locked(&self) -> Self::ArcLockedSegment {
        ArcLockedSegmentView::new(self.inner.read_arc(), self.num_nodes())
    }

    fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }

    fn vacuum(
        &self,
        _locked_head: impl DerefMut<Target = MemNodeSegment>,
    ) -> Result<(), StorageError> {
        Ok(())
    }

    fn immut_lsn(&self) -> LSN {
        0
    }

    fn nodes_counter(&self) -> &AtomicU32 {
        &self.max_num_node
    }

    fn num_layers(&self) -> usize {
        self.head().layers.len()
    }

    fn layer_count(&self, layer_id: LayerId) -> u32 {
        self.head()
            .get_layer(layer_id)
            .map_or(0, |layer| layer.len())
    }

    fn check_metadata_immut<PR: AsPropRef>(
        &self,
        _pos: LocalPOS,
        _layer_id: LayerId,
        _props: &[(usize, PR)],
    ) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use crate::{
        LocalPOS, NodeSegmentView,
        api::nodes::NodeSegmentOps,
        pages::{layer_counter::GraphStats, node_page::writer::NodeWriter},
        persist::{
            config::BaseConfig,
            strategy::{NoOpStrategy, PersistenceStrategy},
        },
    };
    use raphtory_api::core::entities::properties::{
        meta::{Meta, STATIC_GRAPH_LAYER_ID},
        prop::{Prop, PropType},
    };
    use raphtory_core::entities::{EID, ELID, VID};
    use std::sync::Arc;
    use tempfile::tempdir;

    #[test]
    fn est_size_changes() {
        let node_meta = Arc::new(Meta::default());
        let edge_meta = Arc::new(Meta::default());
        let path = tempdir().unwrap();
        let config = BaseConfig::new(10, 10);
        let ext = NoOpStrategy::new(config, None).unwrap();
        let segment_id = 0;
        let segment = NodeSegmentView::new(
            segment_id,
            node_meta.clone(),
            edge_meta,
            Some(path.path().to_path_buf()),
            ext.clone(),
        );
        let stats = GraphStats::default();

        let mut writer = NodeWriter::new(&segment, &stats, segment.head_mut());

        let est_size1 = writer.mut_segment.est_size();
        assert_eq!(est_size1, 0);

        writer.add_outbound_edge(
            Some(1),
            LocalPOS(1),
            VID(3),
            EID(7).with_layer(STATIC_GRAPH_LAYER_ID),
        );

        let est_size2 = writer.mut_segment.est_size();
        assert!(
            est_size2 > est_size1,
            "Estimated size should be greater than 0 after adding an edge"
        );

        writer.add_inbound_edge(
            Some(1),
            LocalPOS(2),
            VID(4),
            EID(8).with_layer(STATIC_GRAPH_LAYER_ID),
        );

        let est_size3 = writer.mut_segment.est_size();
        assert!(
            est_size3 > est_size2,
            "Estimated size should increase after adding an inbound edge"
        );

        // no change when adding the same edge again

        writer.add_outbound_edge::<i64>(
            None,
            LocalPOS(1),
            VID(3),
            EID(7).with_layer(STATIC_GRAPH_LAYER_ID),
        );
        let est_size4 = writer.mut_segment.est_size();
        assert_eq!(
            est_size4, est_size3,
            "Estimated size should not change when adding the same edge again"
        );

        // add constant properties

        let prop_id = node_meta
            .metadata_mapper()
            .get_or_create_and_validate("a", PropType::U64)
            .unwrap()
            .inner();

        writer.update_c_props(
            LocalPOS(1),
            STATIC_GRAPH_LAYER_ID,
            [(prop_id, Prop::U64(73))],
        );

        let est_size5 = writer.mut_segment.est_size();
        assert!(
            est_size5 > est_size4,
            "Estimated size should increase after adding constant properties"
        );

        writer.update_timestamp(17, LocalPOS(1), ELID::new(EID(0), STATIC_GRAPH_LAYER_ID));

        let est_size6 = writer.mut_segment.est_size();
        assert!(
            est_size6 > est_size5,
            "Estimated size should increase after updating timestamp"
        );

        // add temporal properties
        let prop_id = node_meta
            .temporal_prop_mapper()
            .get_or_create_and_validate("b", PropType::F64)
            .unwrap()
            .inner();

        writer.add_props(
            42,
            LocalPOS(1),
            STATIC_GRAPH_LAYER_ID,
            [(prop_id, Prop::F64(4.13))],
        );

        let est_size7 = writer.mut_segment.est_size();
        assert!(
            est_size7 > est_size6,
            "Estimated size should increase after adding temporal properties"
        );

        writer.add_props(
            72,
            LocalPOS(1),
            STATIC_GRAPH_LAYER_ID,
            [(prop_id, Prop::F64(5.41))],
        );
        let est_size8 = writer.mut_segment.est_size();
        assert!(
            est_size8 > est_size7,
            "Estimated size should increase after adding another temporal property"
        );
        drop(writer);

        // after drop the global estimated size should be the same as the last estimated size of the writer
        assert_eq!(ext.estimated_size(), est_size8);

        drop(segment);

        // after the segment is dropped, the global estimated size should be zero (no more usage)
        assert_eq!(ext.estimated_size(), 0);
    }
}
