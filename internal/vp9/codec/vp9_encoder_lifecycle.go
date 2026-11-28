package codec

import (
	"image"

	"github.com/thesyncim/govpx/internal/vp9/common"
	vp9dec "github.com/thesyncim/govpx/internal/vp9/decoder"
	"github.com/thesyncim/govpx/internal/vp9/encoder"
	"github.com/thesyncim/govpx/internal/vpx/buffers"
)

// VP9Encoder is the public entry point for VP9 profile 0 stream encoding.
type VP9Encoder struct {
	opts     VP9EncoderOptions
	closed   bool
	twoPass  vp9TwoPassState
	cyclicAQ encoder.CyclicRefreshState
	// cyclicCountMapSnap* reuse buffers for saveVP9CyclicRefreshMapsForCounts
	// so steady-state cyclic inter frames stay allocation-free.
	cyclicCountSegMapSnap     []uint8
	cyclicCountRefreshMapSnap []int8
	perceptualAQ              encoder.PerceptualAQState
	vp9OracleTraceHolder

	activeMap []uint8
	roi       vp9ROIMapState
	denoiser  vp9DenoiserState

	// aboveSegCtx / leftSegCtx are the partition-history arrays the
	// per-SB walker stamps. Sized to the frame's mi_cols at first
	// EncodeInto.
	aboveSegCtx []int8
	leftSegCtx  []int8

	// miGrid mirrors the decoder-visible MODE_INFO grid at 8x8 granularity so
	// subsequent block mode-context probabilities see the same above/left
	// state that libvpx's decoder sees.
	miGrid []vp9dec.NeighborMi

	// varPartGrid is the per-SB choose_partitioning output grid (libvpx
	// stamps these into xd->mi[]->sb_type via set_block_size /
	// set_vt_partitioning). Indexed identically to miGrid:
	// varPartGrid[row*miCols+col].SbType is the leaf block size at the
	// 8x8 cell (row, col). Populated by encoder.ChoosePartitioning on SB
	// entry; consumed by pickVP9CBRVariancePartitionBlockSize /
	// pickVP9KeyframeVariancePartitionBlockSize to derive the
	// per-call partition decision. varPartSBComputed[(sbRow*sbCols+sbCol]]
	// tracks which 64x64 superblocks have already been populated this
	// frame so the picker fires once per SB.
	//
	// libvpx ref: vp9/encoder/vp9_encodeframe.c:1253-1763
	// (choose_partitioning) writes the partition tree; nonrd_use_partition
	// (vp9_encodeframe.c:4854) consumes it.
	varPartGrid                []vp9dec.NeighborMi
	varPartSBComputed          []bool
	varPartFrameValid          bool
	varPartSBUseMvPart         []bool
	varPartSBMvPart            []vp9dec.MV
	varPartSBPredLast          []vp9dec.MV
	varPartSBPredValid         []bool
	varPartSBVarLow            [][25]uint8
	varPartSBCopiedPartition   []bool
	varPartSBSegmentID         []uint8
	varPartSBContentState      []encoder.ContentStateSB
	varPartSBContentStateValid []bool
	varPartSBZeroTempSADSource []bool
	varPartSBColorSensitivity  [][2]bool
	// varPartSBLastHighContent caches x->last_sb_high_content per SB before
	// avg_source_sad mutates content_state_sb_fd (vp9_encodeframe.c:1346-1347
	// read precedes vp9_encodeframe.c:1238-1244 update).
	varPartSBLastHighContent      []uint8
	varPartSBLastHighContentValid []bool
	varPartPrevPartition          []common.BlockSize
	varPartPrevPartitionMiRows    int
	varPartPrevPartitionMiCols    int
	varPartPrevPartitionMiStride  int
	varPartPrevPartitionValid     []bool
	varPartPrevSegmentID          []uint8
	varPartPrevVarianceLow        [][25]uint8
	varPartCopiedFrameCnt         []uint8
	varPartCopyCommitDisabled     bool
	varPartPrevPartitionSnap      []common.BlockSize
	varPartPrevPartitionValidSnap []bool
	varPartPrevSegmentIDSnap      []uint8
	varPartPrevVarianceLowSnap    [][25]uint8
	varPartCopiedFrameCntSnap     []uint8

	// mlPartitionPaddedLast / mlPartitionPaddedSrc are per-encoder
	// scratches backing the border-padded LAST_FRAME and source plane
	// copies ML_BASED_PARTITION's int-pro motion search reads against.
	// govpx's reference / source planes have no extension border so
	// vp9MLPickPartitionEntry builds edge-replicated padded copies on
	// demand; both buffers are sized to
	// (w+2*vp9MLPartitionBorder) * (h+2*vp9MLPartitionBorder).
	//
	// libvpx counterpart: YV12_BUFFER_CONFIG's 160-pixel encoder border
	// (vpx_scale/yv12config.h:26 — VP9_ENC_BORDER_IN_PIXELS=160) padding
	// surrounding every reference / source plane.
	mlPartitionPaddedLast vp9PaddedLastFrameBuffer
	mlPartitionPaddedSrc  vp9PaddedLastFrameBuffer

	// mlPartitionCtx is the per-SB ML_BASED_PARTITION context cache.
	// Filled by vp9MLPickPartitionEntry on the first call into a 64x64
	// SB and re-read by every recursive partition-level dispatch within
	// that SB. Reset between frames via vp9ResetMLPartitionCache.
	//
	// libvpx counterpart: x->est_pred is allocated/filled once per SB
	// at the dispatcher (vp9_encodeframe.c:5314 get_estimated_pred) and
	// then re-read by ml_predict_var_partitioning at every recursive
	// level (vp9_encodeframe.c:4664).
	mlPartitionCtx     []vp9MLPartitionContext
	mlPartitionCtxLen  int
	mlPartitionCtxCols int

	// refWidth / refHeight mirror the encoder-side VP9 reference map so
	// inter headers can emit write_frame_size_with_refs without allocating.
	refWidth     [common.RefFrames]uint32
	refHeight    [common.RefFrames]uint32
	refValid     [common.RefFrames]bool
	refMap       [common.RefFrames]int
	nextRefMapID int

	// planes carries coefficient entropy contexts for source-backed frames.
	planes [vp9dec.MaxMbPlane]vp9dec.MacroblockdPlane

	// vp9SBEntropyAbove / vp9SBEntropyLeft snapshot the plane entropy context
	// (pd->above_context / pd->left_context) at 64x64 superblock entry, for the
	// libvpx x->skip_encode search-context freeze. On the deep full-RD
	// use-partition path, when sf->skip_encode_frame is set and base_qindex <
	// QIDX_SKIP_THRESH, libvpx's per-leaf intermediate encode_superblock (the
	// output_enabled==0 RD-search-phase encode) early-returns BEFORE updating
	// the entropy context (vp9/encoder/vp9_encodeframe.c:6112-6115), so every
	// leaf in the SB runs its RD search against the SB-entry context rather than
	// the running committed context. govpx fuses search+commit per leaf, so it
	// restores the live context to this SB-entry snapshot around each leaf's RD
	// search and re-threads it for the real coefficient commit. See
	// vp9SnapshotSBSearchEntropy / vp9WithSBSearchEntropy.
	vp9SBEntropyAbove   [vp9dec.MaxMbPlane][]uint8
	vp9SBEntropyLeft    [vp9dec.MaxMbPlane][]uint8
	vp9SBEntropyValid   bool
	vp9SBEntropySaveBuf [vp9dec.MaxMbPlane][]uint8

	partitionReconScratch    []byte
	partitionReconScratchTop int
	// interPredictScratch is passed through the decoder-shared inter
	// predictor so odd luma MVs can use the same chroma/subpel extension
	// path as the real decoder without per-block allocations after warmup.
	interPredictScratch []byte
	nonrdPredCtx        vp9NonrdPredBlockCtx

	reconFrame Image
	reconYFull []byte
	reconUFull []byte
	reconVFull []byte
	reconY     []byte
	reconU     []byte
	reconV     []byte

	// reconPool is the encoder-side BufferPool analog (libvpx
	// vp9_onyxc_int.h frame_bufs[FRAME_BUFFERS] + ref counts).
	// reconPoolIdx is cm->new_fb_idx: the pool buffer the working
	// reconstruction (reconYFull/UFull/VFull) is currently backed by.
	// refPoolIdx is cm->ref_frame_map: which pool buffer each reference
	// slot aliases. Nil reconPool (worker clones) keeps the historical
	// copy-based reference store. See vp9_encoder_ref_pool.go.
	reconPool    *vp9EncoderFramePool
	reconPoolIdx int
	refPoolIdx   [common.RefFrames]int

	refFrames [common.RefFrames]vp9ReferenceFrame
	// refFrameIndex stamps each reference-frame-map slot with the encoder's
	// frameIndex (current_video_frame) at the moment it was refreshed,
	// mirroring libvpx set_frame_index (vp9/encoder/vp9_encoder.c:5029-5038).
	// vp9InterRefSignBias reads it back to reproduce set_ref_sign_bias
	// (vp9_encoder.c:4806-4821): sign bias is set iff the current frame
	// references a buffer stamped with a later video-frame number.
	refFrameIndex [common.RefFrames]int

	// extRefresh mirrors the libvpx VP9_COMP ext_refresh_*_frame and
	// refresh_*_frame state machine (vp9_encoder.h:650-660). It is
	// populated by vp9ApplyEncodingFlags (libvpx vp9_encoder.c:6812-6843
	// vp9_apply_encoding_flags) at EncodeIntoWithFlagsResult entry and
	// latched onto the post-override refresh mask by setExtOverrides
	// (libvpx vp9_encoder.c:4761-4775) at the start of each per-frame
	// encode_frame_to_data_rate. See vp9_ext_overrides.go for the full
	// citation chain.
	extRefresh vp9ExtRefreshState

	// lastBordered is the per-encoder border-padded mirror of the LAST_FRAME
	// luma plane consumed by choose_partitioning's low_res inter-predictor
	// path (vp9_int_pro_motion_estimation). Lazily allocated on first
	// refreshVP9EncoderRefs after LAST is written, then reused across
	// frames. The visible plane lives at (lastBordered.Border,
	// lastBordered.Border); the surrounding common.VP9EncBorderInPixels are
	// edge-replicated by common.YV12BuildBorderedPlane.
	//
	// libvpx counterpart: the LAST_FRAME YV12_BUFFER_CONFIG always carries
	// VP9_ENC_BORDER_IN_PIXELS=160 of padding on every plane
	// (vpx_scale/yv12config.h:26, vp9/encoder/vp9_encoder.c:1297), maintained
	// by vpx_extend_frame_borders_c after each frame's reconstruction
	// (vp9/encoder/vp9_encoder.c:3102 / 3167 / 3424 / 3470).
	lastBordered           common.YV12BorderBuffer
	lastBorderedGeneration uint64
	lastBorderedValid      bool
	// lastBorderedShared marks a tile/count worker clone whose lastBordered
	// aliases the parent encoder's buffer (read-only for the epoch);
	// ensureLastBordered detaches to a private buffer before rebuilding.
	lastBorderedShared bool
	// subpelRefBordered is the on-demand YV12-border mirror for non-LAST
	// references that the nonrd subpel variance search scores against.
	// Keep one buffer per reference-map slot so GOLDEN/ALTREF scoring does
	// not thrash a single padded plane inside the block picker. LAST uses
	// lastBordered so choose_partitioning and pickmode read the same padded
	// allocation.
	subpelRefBordered           [common.RefFrames]common.YV12BorderBuffer
	subpelRefBorderedGeneration [common.RefFrames]uint64
	subpelRefBorderedValid      [common.RefFrames]bool
	// subpelRefBorderedShared marks worker clones whose non-LAST padded
	// reference cache aliases the parent encoder for the current tile epoch.
	// vp9SubpelReferencePlane detaches before any rebuild, matching the
	// lastBordered shared-buffer contract.
	subpelRefBorderedShared [common.RefFrames]bool

	// intProSrcBordered is the per-encoder border-padded mirror of the
	// current frame's source luma plane. choose_partitioning's int_pro
	// reads up to (bw>>1) pixels before the SB origin on the source as
	// well as the reference. Built lazily inside vp9EnsureSBPartitionChosen
	// when the libvpx picker fires on an inter frame.
	intProSrcBordered      common.YV12BorderBuffer
	intProSrcBorderedValid bool

	prevFrameMvs      []vp9dec.MvRef
	prevFrameMvRows   int
	prevFrameMvCols   int
	prevFrameMvsValid bool

	prevSegmentMap            []uint8
	prevSegmentMapRows        int
	prevSegmentMapCols        int
	prevSegmentMapValid       bool
	prevSegmentation          vp9dec.SegmentationParams
	prevSegmentationValid     bool
	prevFrameActiveMapEnabled bool

	// varianceAQDeltaQindex pins the qindex used to derive the
	// per-segment AltQ deltas for VP9AQVariance, refreshed on intra /
	// alt-ref / golden refresh frames to mirror libvpx's
	// vp9_aq_variance.c frame-setup gate.
	varianceAQDeltaQindex    int
	varianceAQDeltaQindexSet bool

	// blockCoeffScratch holds the per-superblock coefficient staging arrays
	// (~3MB). They live behind a pointer so the per-frame tile worker
	// preparation (*worker = *encoder) does not memcpy them: the content is
	// block-scoped scratch — produced and consumed within one block's
	// encode on one goroutine — so each worker keeps its own allocation,
	// mirroring how the slice-backed scratch fields are preserved.
	blockCoeffScratch *vp9EncoderBlockCoeffScratch
	sub8x8PredScratch []byte
	// cyclicPost{IsInter,MvRow,MvCol} back vp9_cyclic_refresh_postencode's
	// low-content walk without per-frame allocation on typical mi grids.
	cyclicPostIsInter []uint8
	cyclicPostMvRow   []int16
	cyclicPostMvCol   []int16
	// cyclicResizeState mirrors libvpx cpi->resize_pending for cyclic
	// refresh: Pending after applyVP9ResolutionChange, latched to
	// ActiveForFrame on the first post-resize inter show frame, then Idle.
	cyclicResizeState           vp9CyclicResizeState
	vp9TokenFrame               encoder.TokenFrameBuffer
	vp9TokenCollect             vp9TokenCollectState
	vp9TokenReplay              vp9TokenReplayState
	vp9ThreadedTokenReplayReady bool
	vp9CountCodingPreserved     bool
	// vp9CountLeafStoreOmitted records that the current count walk skipped at
	// least one finalized leaf-cache store because canOmitVP9FinalInterLeaf-
	// Decision predicted a packed write. If the walk then fails to preserve
	// coding state (mid-walk token-collection error), the fallback write would
	// re-pick those leaves against post-count picker state; the frame caller
	// recovers by re-running the count walk with collection disabled.
	vp9CountLeafStoreOmitted bool
	// vp9CountTokenCollectDisabled is the one-shot recovery switch for that
	// rerun: it forces vp9CountTokenCollectionEligible to false so the rerun
	// behaves exactly like the classic fallback double-walk.
	vp9CountTokenCollectDisabled bool
	// vp9TokenArenaTestCap clamps the staged-token arena length once per
	// count-collection begin. Tests use it to force a deterministic mid-walk
	// collection failure; zero (production) is a no-op.
	vp9TokenArenaTestCap int
	// vp9WriteWalkErr surfaces write-pass coefficient-walk failures on tiles
	// that run without token collection or replay. A silently truncated token
	// walk would otherwise emit corrupt tile data.
	vp9WriteWalkErr error
	// vp9DenoiserCountStateReady means the final count walk's denoiser
	// mutations are the committed single-walk state. While set, the tile walk
	// must replay every cached leaf instead of applying the denoiser again.
	vp9DenoiserCountStateReady bool
	vp9CountWorkers            []*VP9Encoder
	vp9CountCounts             []encoder.FrameCounts
	vp9CountJobs               []*vp9CountTileJob
	vp9TilePool                *vp9TileWorkerPool
	// vp9LeafInterDecisions caches the finalized leaf decision for fallback
	// writes and tx-mode-demotion count reruns. The normal packed write reads
	// committed miGrid/token state and does not populate these entries.
	// The fallback cache mirrors libvpx's mi_grid_visible[] store: the picker
	// decision is committed once, then read back without recomputation
	// (libvpx vp9/encoder/vp9_encodeframe.c encode_b; write_modes_b in
	// vp9_bitstream.c reads mbmi directly).
	// Sized to miRows*miCols on first frame; the version stamp invalidates
	// stale entries on each frame so cross-frame state never leaks.
	vp9LeafInterDecisions     []vp9LeafInterDecisionEntry
	vp9LeafInterDecisionsRows int
	vp9LeafInterDecisionsCols int
	vp9LeafInterDecisionsVer  uint32
	// vp9LeafInterRDDecisions is the SEARCH->WRITE replay cache for the
	// depth-first full-RD inter partition recursion (pickVP9InterPartitionRD).
	// Populated only while vp9InterUseDeepRDPartition is active: the search
	// commits each chosen leaf's vp9InterModeDecision as it fills the mi grid,
	// and the bitstream write descent replays the cached decision instead of
	// re-picking it with a desynced x->pred_mv context. Unused (never
	// populated) when the flag is off, so production stays byte-identical.
	vp9LeafInterRDDecisions     []vp9LeafInterRDDecisionEntry
	vp9LeafInterRDDecisionsRows int
	vp9LeafInterRDDecisionsCols int
	vp9LeafInterRDDecisionsVer  uint32
	// vp9InterPartitionRDDecisions is the partition-tree half of the deep
	// full-RD inter SEARCH->WRITE replay (the leaf-mode half is
	// vp9LeafInterRDDecisions). pickVP9InterPartitionRD records its committed
	// per-node child block size here so the writer descends the search's tree
	// instead of re-deciding each node with its divergent early-exit picker.
	// Allocated/used only under vp9InterUseDeepRDPartition; production leaves it
	// nil. Mirrors vp9KeyframePartitionDecisions.
	vp9InterPartitionRDDecisions     []vp9InterPartitionRDDecisionEntry
	vp9InterPartitionRDDecisionsRows int
	vp9InterPartitionRDDecisionsCols int
	vp9InterPartitionRDDecisionsVer  uint32
	// vp9LeafKeyframeDecisions mirrors the same count-pass to write-pass
	// replay for intra keyframe leaves. The stored values are just the mode
	// decisions; residue and entropy contexts are rebuilt in each pass.
	vp9LeafKeyframeDecisions     []vp9LeafKeyframeDecisionEntry
	vp9LeafKeyframeDecisionsRows int
	vp9LeafKeyframeDecisionsCols int
	vp9LeafKeyframeDecisionsVer  uint32
	// vp9KeyframePartitionDecisions mirrors libvpx's PC_TREE replay for
	// keyframe partition choices across the count and write passes.
	vp9KeyframePartitionDecisions     []vp9KeyframePartitionDecisionEntry
	vp9KeyframePartitionDecisionsRows int
	vp9KeyframePartitionDecisionsCols int
	vp9KeyframePartitionDecisionsVer  uint32
	// vp9RowMTSync is set when the worker is dispatched as a tile-column body
	// with RowMT enabled. The pointer aliases an entry inside
	// vp9TileWorkerPool.rowMTSyncs and lives for the duration of the per-frame
	// encode; writeVP9ModesTileBounds reads it to drive the wavefront primitive.
	vp9RowMTSync *vp9RowMTSync

	// vp9LpfReconYBackup is the encoder-owned scratch that mirrors
	// libvpx cpi->last_frame_uf.y_buffer. The full-image / sub-image
	// picker snapshots the unfiltered visible Y plane here once after
	// tile encoding, so each try_filter_frame trial can restore the
	// unfiltered luma before applying the next trial level. Sized to
	// the per-frame yStride*yHeight (allocated lazily on first use).
	// libvpx: vp9_picklpf.c:73,100 (vpx_yv12_copy_y to / from
	// cpi->last_frame_uf).
	vp9LpfReconYBackup []byte
	// vp9LoopFilterMasks is the encoder-owned scratch used by the decoder
	// loopfilter helper for final filtering and LPF search trials. It mirrors
	// libvpx's per-SB lfm storage and is reused so steady-state encode paths do
	// not allocate while filtering.
	vp9LoopFilterMasks []vp9LoopFilterMask

	lookahead      []vp9LookaheadEntry
	lookaheadRead  uint8
	lookaheadWrite uint8
	lookaheadCount uint8

	autoAltRefPending vp9LookaheadEntry
	autoAltRefState   vp9AutoAltRefState
	vp9ARNRScratch       image.YCbCr
	vp9ARNRRefs          [maxARNRFrames]encoder.TemporalFilterFrame

	vp9ModeDecisionQIndex    uint8
	vp9ModeDecisionQIndexSet bool
	vp9TwoPassFrameTarget    int

	vp9FirstPassCount uint64
	vp9FirstPassLast  image.YCbCr
	vp9FirstPassGF    image.YCbCr

	// frameParallel owns the encoder-side concurrent-frame scheduler state.
	// It is nil unless FrameParallelEncoderThreads >= 2 has been requested.
	frameParallel *vp9FrameParallelScheduler

	// tpl carries the per-encoder TPL quality-pass state when EnableTPL
	// is true.  Slabs are sized at construction or on resolution change.
	tpl encoder.TPLState

	// mvHints carries the per-SB64 motion-vector hint slab installed
	// via importVP9MVHints. The multi-resolution encoder pipeline
	// fills this from a previously-encoded lower-resolution layer's
	// MVs scaled to this encoder's resolution; the inter motion
	// search evaluates the hint MV as one extra candidate alongside
	// its (0,0)-centered search so blocks with strong cross-layer
	// motion correlation can pick a hint-derived MV that the local
	// 16-px search radius would miss. nil disables hint biasing.
	mvHints *vp9MVHintMap

	// contentStateSbFd mirrors libvpx's cpi->content_state_sb_fd: a per-SB
	// uint8 counter incremented on every SB whose tmp_sad reading falls
	// below avg_source_sad_threshold2, and reset to zero on the first SB
	// above the threshold. Allocated lazily by the speed-feature
	// configurator when sf.UseSourceSad is set on the speed >= 6 path;
	// sized (mi_stride >> 3) * ((mi_rows >> 3) + 1) bytes. A nil slice
	// means the counter is disabled, exactly as libvpx tests
	// `if (cpi->content_state_sb_fd != NULL)`.
	//
	// libvpx: vp9_encoder.h:883 cpi->content_state_sb_fd,
	// vp9_speed_features.c:676-683 allocation,
	// vp9_encodeframe.c:1238-1244 increment/reset per-SB,
	// vp9_encodeframe.c:1346-1347 read into x->last_sb_high_content,
	// vp9_encoder.c:4079-4082 SVC/resize memset reset.
	contentStateSbFd         []uint8
	contentStateSbFdMiCols   int
	contentStateSbFdMiRows   int
	contentStateSbFdMiStride int

	// lastSource mirrors libvpx's cpi->Last_Source /
	// unscaled_last_source reach for realtime avg_source_sad. It stores the
	// previous committed show-frame source, matching the
	// vp9_lookahead_peek(..., -1) frame libvpx exposes to the speed >= 5/6
	// source-SAD gates.
	lastSource      image.YCbCr
	lastSourceValid bool
	sourceScratch   image.YCbCr

	// countArfFrameUsage / countLastgoldenFrameUsage mirror libvpx's
	// cpi->count_arf_frame_usage / cpi->count_lastgolden_frame_usage.
	// Allocated lazily by the speed-feature configurator when
	// sf.UseAltrefOnepass is set; sized
	// (mi_stride >> 3) * ((mi_rows >> 3) + 1) bytes each. Per-SB picker
	// writes at vp9_encodeframe.c:5368-5371; the per-frame ARF usage
	// percentage is recomputed by update_altref_usage
	// (vp9_ratectrl.c:1802-1819) and stored in rc.percArfUsage.
	//
	// libvpx: vp9_encoder.h:891-892 cpi->count_arf_frame_usage /
	// count_lastgolden_frame_usage,
	// vp9_speed_features.c:828-844 allocation,
	// vp9_encodeframe.c:5363-5371 write,
	// vp9_ratectrl.c:1802-1819 read into rc.percArfUsage.
	countArfFrameUsage         []uint8
	countLastgoldenFrameUsage  []uint8
	highbd                     *vp9HighBDEncoderState
	countArfFrameUsageMiCols   int
	countArfFrameUsageMiRows   int
	countArfFrameUsageMiStride int

	// interPredictor lives behind a pointer so per-frame tile worker copies
	// (*w = *src) do not memcpy the 46 KiB VP9Decoder struct three times per
	// worker per pass.
	interPredictor *VP9Decoder

	// vp9NmvCostCache contains pointer fields, so keep it above rdThresh.
	vp9NmvCostCache vp9NmvCostCache

	// rdThresh is placed as the last pointer-containing field: its sole slice
	// (rowBaseThreshFreqFact) sits at offset 0 of RDThreshState, so Go's GC
	// stops scanning VP9Encoder immediately after that slice header and skips
	// both the ~5.6 KiB threshold tables inside rdThresh and the entire
	// pointer-free tail below.
	rdThresh encoder.RDThreshState

	// --- Pure value / pointer-free tail (beyond Go GC PtrBytes: 0 scan cost) ---
	spatialScalabilityLocked     bool
	temporalScalabilityLocked    bool
	svc                          encoder.SVCState
	svcRefConfig                 vp9SVCReferenceFrameConfig
	maxCopiedFrame               int
	lastFrameDropped             bool
	refFrameFlags                int
	activeMapMiRows              int
	activeMapMiCols              int
	activeMapEnabled             bool
	noiseEstimate                encoder.NoiseEstimateState
	frameIndex                   int
	sourceTS                     encoderSourceTimestampState
	vp9PTS                       uint64
	framesSinceKey               uint16
	forceKeyFrame                bool
	deadlineModePreviousFrame    vp9DeadlineMode
	deadlineModePreviousFrameSet bool
	lastVP9HeaderFrameType       common.FrameType
	lastVP9HeaderValid           bool
	vp9NonrdModeCostFcValid      bool
	vp9NonrdMvCostFcValid        bool
	vp9CoeffTokenCostsValid      bool
	prevFrameTxMode              common.TxMode
	temporal                     temporalState
	rc                           vp9RateControlState
	lfi                          vp9dec.LoopFilterInfoN
	lfRefDeltas                  [vp9dec.MaxRefLfDeltas]int8
	lfModeDeltas                 [vp9dec.MaxModeLfDeltas]int8
	vp9LastFiltLevel             uint8
	vp9FilterThreshes            [vp9dec.MaxRefFrames][vp9dec.SwitchableFilterContexts]int64
	vp9FilterThreshesPrev        [vp9dec.MaxRefFrames][vp9dec.SwitchableFilterContexts]int64
	vp9FilterDiff                [vp9dec.SwitchableFilterContexts]int64
	vp9BlockFilterRDScores       [vp9dec.SwitchableFilterContexts]uint64
	vp9BlockFilterRDValid        bool
	lastQuantizerInternal        int
	lastQuantizerPublic          int
	lastQuantizerValid           bool
	lastLoopFilterLevel          uint8
	lastLoopFilterValid          bool
	cbRdmult                     int
	fullRDPredMv                 [vp9dec.MaxRefFrames]vp9dec.MV
	sf                           SpeedFeatures
	vp9HeaderScratch             vp9dec.UncompressedHeader
	vp9InterIntraHdr             vp9dec.UncompressedHeader
	frameContexts                [common.FrameContexts]vp9dec.FrameContext
	fc                           vp9dec.FrameContext
	vp9NonrdModeCostFc           vp9dec.FrameContext
	vp9NonrdMvCostFc             vp9dec.FrameContext
	vp9CoeffTokenCosts           encoder.FrameCoeffTokenCostTable
	intraScratch                 vp9dec.IntraPredictorScratch
	modeScratch                  [1024]byte
	blockScratch                 [64 * 64]byte
	intraSkipPredScratch         [32 * 32]byte
	nonrdOrigPredScratch         [64 * 64]byte
	nonrdBestPredScratch         [64 * 64]byte
	nonrdFilterPredScratch       [64 * 64]byte
	intProEstPred                [64 * 64]uint8
	intProSrcScratch             [64 * 64]uint8
	coefScratch                  [1024]int16
	qCoefScratch                 [1024]int16
	residueScratch               [1024]int16
	coefTokenCache               [1024]uint8
	interPredHdrScratch          vp9dec.UncompressedHeader
	txCoeffScratch               [1024]int16
	qCoeffScratch                [1024]int16
	dqCoeffScratch               [1024]int16
	dqScratch                    vp9dec.DequantTables
	dqFPY                        [vp9dec.MaxSegments]encoder.QuantizeFPTables
	dqFPUv                       [vp9dec.MaxSegments]encoder.QuantizeFPTables
	frameCounts                  encoder.FrameCounts
}

// vp9EncoderBlockCoeffScratch stages one superblock's transform
// coefficients, quantized coefficients and per-4x4 EOBs between the residue
// producer and the token writer. See VP9Encoder.blockCoeffScratch for why it
// lives behind a pointer.
type vp9EncoderBlockCoeffScratch struct {
	blockQCoeffs [vp9dec.MaxMbPlane][vp9EncoderBlockCoeffSlots]int16
	blockEOBs    [vp9dec.MaxMbPlane][vp9EncoderBlockEOBSlots]int16
	// blockTokenClasses / blockTokenClassValid carry the per-raster-position
	// token energy classes the final quantizer scan produced alongside
	// blockQCoeffs (same span offsets), keyed per 4x4-origin tx block like
	// blockEOBs. Validity is cleared wherever a residue producer resets a
	// block's EOB and set only when the fused quantize+token-class kernel
	// filled that block's qcoeff span, so token staging can never pair stale
	// classes with fresh coefficients.
	blockTokenClasses    [vp9dec.MaxMbPlane][vp9EncoderBlockCoeffSlots]uint8
	blockTokenClassValid [vp9dec.MaxMbPlane][vp9EncoderBlockEOBSlots]uint8
	producerTok          vp9ProducerTokenState

	// hdrScratch is the reusable compressed-header staging buffer that
	// PackBitstream consults. Sized to 64KB so libvpx's
	// first_partition_size 16-bit cap can never overflow. Frame-scoped,
	// written only during the serial header pack.
	hdrScratch [65536]byte

	// varPartTree / varPartTreeLowRes back the per-SB variance-partition
	// tree computation (SB-scoped, single goroutine per SB).
	varPartTree       encoder.V64x64
	varPartTreeLowRes [16]encoder.V16x16

	// blockYrd backs encoder.BlockYrd's src_diff + per-tx-unit
	// coeff/qcoeff/dqcoeff scratch. Sized for the realtime nonrd worst
	// case: BLOCK_64X64 + TX_16X16 = 4096 src_diff + 16 tx units × 256
	// coeffs × 3 (coeff/qcoeff/dqcoeff) = 16384 int16. libvpx clamps
	// tx_size <= TX_16X16 for nonrd_pickmode (vp9_pickmode.c:2361) so
	// the TX_8X8 / TX_4X4 paths fit within this allocation too.
	blockYrd [16384]int16
}

type vp9CyclicResizeState uint8

const (
	vp9CyclicResizeIdle           vp9CyclicResizeState = iota // no pending resize
	vp9CyclicResizePending                                    // resize occurred; waiting for first inter show frame
	vp9CyclicResizeActiveForFrame                             // active on current inter show frame
)

type vp9AutoAltRefState uint8

const (
	vp9AutoAltRefIdle               vp9AutoAltRefState = iota // no alt-ref emitted yet
	vp9AutoAltRefEmittedWithPending                           // alt-ref emitted; buffered visible frame pending
	vp9AutoAltRefEmittedDrained                               // alt-ref emitted; pending frame drained
)

type vp9ProducerTokenPhase uint8

const (
	vp9ProducerTokenIdle vp9ProducerTokenPhase = iota
	vp9ProducerTokenBufferingEOB
	vp9ProducerTokenStreaming
	vp9ProducerTokenReady
)

type vp9ProducerTokenState struct {
	pending [vp9EncoderPendingEOBSlots]encoder.TokenExtra
	used    int
	phase   vp9ProducerTokenPhase

	miRow  int
	miCol  int
	bsize  common.BlockSize
	txSize common.TxSize

	above    [vp9dec.MaxMbPlane][16]uint8
	left     [vp9dec.MaxMbPlane][16]uint8
	aboveLen [vp9dec.MaxMbPlane]int
	leftLen  [vp9dec.MaxMbPlane]int
}

// vp9BlockCoeffScratch returns the encoder's coefficient staging scratch,
// allocating it on first use. Steady-state encode paths never allocate: the
// constructor and the tile worker preparation both pre-arm the pointer.
func (e *VP9Encoder) vp9BlockCoeffScratch() *vp9EncoderBlockCoeffScratch {
	if e.blockCoeffScratch == nil {
		e.blockCoeffScratch = &vp9EncoderBlockCoeffScratch{}
	}
	return e.blockCoeffScratch
}

// NewVP9Encoder creates a VP9 encoder with validated options.
// Width and Height must be positive; Threads / Log2TileRows / Quantizer /
// TargetBitrateKbps / MinQuantizer / MaxQuantizer / CQLevel /
// MinKeyframeInterval / MaxKeyframeInterval must be within their documented
// ranges.
func NewVP9Encoder(opts VP9EncoderOptions) (*VP9Encoder, error) {
	if err := normalizeVP9SpeedOptions(&opts); err != nil {
		return nil, err
	}
	if opts.ARNRType == 0 {
		opts.ARNRType = 3
	}
	if err := validateVP9EncoderOptions(opts); err != nil {
		return nil, err
	}
	if opts.RowMT && vp9EffectiveThreadHint(opts) <= 1 {
		return nil, ErrInvalidConfig
	}
	var temporal temporalState
	if err := temporal.configure(opts.TemporalScalability, opts.TargetBitrateKbps); err != nil {
		return nil, err
	}
	var rc vp9RateControlState
	if err := rc.applyOptions(opts, vp9TimingStateFromOptions(opts)); err != nil {
		return nil, err
	}
	spatial, err := normalizeVP9SpatialScalabilityConfig(opts.SpatialScalability,
		opts.Width, opts.Height)
	if err != nil {
		return nil, err
	}
	opts.TemporalScalability = temporal.config
	opts.SpatialScalability = spatial
	e := &VP9Encoder{
		opts:          opts,
		temporal:      temporal,
		rc:            rc,
		svc:           encoder.DefaultSVCState(),
		refFrameFlags: encoder.AllRefFlags,
		sourceTS:      newEncoderSourceTimestampState(vp9TimingStateFromOptions(opts)),
	}
	e.initVP9NmvCostCache()
	e.interPredictor = new(VP9Decoder)
	e.initVP9EncoderFramePool()
	e.blockCoeffScratch = &vp9EncoderBlockCoeffScratch{}
	e.vp9LatchDeadlineModePreviousFrame()
	e.twoPass.configureWithCorpus(opts.TwoPassStats, rc.bitsPerFrame,
		opts.TwoPassVBRBiasPct, opts.TwoPassMinPct, opts.TwoPassMaxPct,
		opts.Height, opts.VBRCorpusComplexity)
	e.initVP9Lookahead(opts.Width, opts.Height, opts.LookaheadFrames)
	// libvpx initializes rc->gfu_boost to DEFAULT_GF_BOOST (2000) outside
	// the two-pass path so adjust_arnr_filter's adaptive strength/window
	// is fed even when no first-pass stats are available. Without this
	// seed, vp9_arnr.go uses the fixed-window fallback even when
	// LookaheadFrames > 0.
	// libvpx: vp9/encoder/vp9_ratectrl.c:2082 (one-pass VBR set) and
	// vp9_ratectrl.h:31 DEFAULT_GF_BOOST.
	if opts.LookaheadFrames > 0 {
		e.rc.gfuBoost = uint16(encoder.DefaultGFBoost)
	}
	e.cyclicAQ.Configure(opts.AQMode == VP9AQCyclicRefresh, opts.Width, opts.Height)
	e.perceptualAQ.Configure(opts.AQMode == VP9AQPerceptual)
	e.tpl.Configure(opts.EnableTPL, opts.Width, opts.Height, opts.LookaheadFrames)
	e.lfi = vp9dec.NewLoopFilterInfoN()
	vp9dec.LoopFilterInit(&e.lfi, 0)
	e.initVP9TileWorkerPool()
	// libvpx: vp9_encoder.c:1528 — vp9_noise_estimate_init runs at
	// encoder setup. vp9ApplySpeedFeatures below also refreshes
	// ne->enabled via vp9NoiseEstimateRefreshEnabled (mirroring the
	// vp9_update_noise_estimate assignment that precedes
	// the speed-features dispatch in libvpx).
	e.noiseEstimate.Init(opts.Width, opts.Height)
	// Populate the SPEED_FEATURES struct so consumers can read e.sf.<field>
	// before the first frame. libvpx: vp9_encoder.c:2635 also runs the
	// framesize-independent + framesize-dependent dispatch in setup before
	// the first frame is encoded.
	e.vp9ApplySpeedFeatures(e.vp9DefaultSpeedFrameContext())
	e.prewarmVP9EncodeBuffers()
	return e, nil
}

// prewarmVP9EncodeBuffers pre-allocates steady-state frame buffers at encoder
// construction time so EncodeInto runs with zero allocations from frame 0.
func (e *VP9Encoder) prewarmVP9EncodeBuffers() {
	if e == nil || e.opts.Width <= 0 || e.opts.Height <= 0 || e.opts.Profile >= 2 {
		return
	}
	w, h := e.opts.Width, e.opts.Height
	ssX, ssY := e.opts.vp9SubsamplingShifts()
	layout := common.NewFrameLayoutSubsampled(w, h, ssX, ssY)
	e.warmVP9EncoderFramePool(layout)
	miRows := (h + 7) >> 3
	miCols := (w + 7) >> 3
	e.ensureVP9EncoderModeBuffers(miRows, miCols)
	e.prevFrameMvs = buffers.EnsureLenZeroed(e.prevFrameMvs, miRows*miCols)
	if e.vp9TilePool == nil {
		e.vp9TokenFrame.Ensure(miRows, miCols)
	}
	if e.opts.NoiseSensitivity > 0 {
		e.denoiser.sensitivity = e.opts.NoiseSensitivity
		e.denoiser.ensure(w, h)
	}
	rect := image.Rect(0, 0, w, h)
	e.lastSource = *image.NewYCbCr(rect, e.opts.vp9YCbCrSubsampleRatio())
	yPadW := w + 2*common.VP9EncBorderInPixels
	yPadH := h + 2*common.VP9EncBorderInPixels
	e.lastBordered.Pixels = buffers.EnsureCapacity(e.lastBordered.Pixels, yPadW*yPadH)
	e.intProSrcBordered.Pixels = buffers.EnsureCapacity(e.intProSrcBordered.Pixels, yPadW*yPadH)
	// Prewarm only the 3 primary reference slots (LAST/GOLDEN/ALTREF);
	// remaining slots (SVC / custom ref maps) allocate lazily on demand.
	// Saves ~8 MiB per 720p encoder (5 * 1.59 MiB) with zero steady-state allocs.
	for i := range min(len(e.subpelRefBordered), 3) {
		e.subpelRefBordered[i].Pixels = buffers.EnsureCapacity(e.subpelRefBordered[i].Pixels, yPadW*yPadH)
	}
	sbRows := (miRows + common.MiBlockSize - 1) >> common.MiBlockSizeLog2
	sbCols := (miCols + common.MiBlockSize - 1) >> common.MiBlockSizeLog2
	sbCount := sbRows * sbCols
	e.vp9LoopFilterMasks = buffers.EnsureLenZeroed(e.vp9LoopFilterMasks, sbCount)
	e.prevSegmentMap = buffers.EnsureLen(e.prevSegmentMap, miRows*miCols)
	e.varPartSBLastHighContent = buffers.EnsureLen(e.varPartSBLastHighContent, sbCount)
	e.varPartSBLastHighContentValid = buffers.EnsureLenZeroTail(e.varPartSBLastHighContentValid, sbCount)
	e.varPartSBContentStateValid = buffers.EnsureLenZeroTail(e.varPartSBContentStateValid, sbCount)
	e.varPartSBContentState = buffers.EnsureLen(e.varPartSBContentState, sbCount)
	e.varPartSBZeroTempSADSource = buffers.EnsureLen(e.varPartSBZeroTempSADSource, sbCount)
	e.interPredictScratch = buffers.EnsureLen(e.interPredictScratch, 80*80)
	if pool := e.vp9TilePool; pool != nil {
		tileInfo := vp9EncoderTileInfoForTargetLevel(miCols, w, h,
			e.vp9EffectiveThreadHint(), e.opts.Log2TileRows, e.opts.TargetLevel)
		for i := range pool.workers {
			pool.workers[i].prepareVP9CountWorker(e, w, h, miRows, miCols)
			tile := vp9EncoderTileBounds(0, i, miRows, miCols, tileInfo)
			tileMiCols := tile.MiColEnd - tile.MiColStart
			if tileMiCols <= 0 {
				tileMiCols = miCols
			}
			pool.countTokens[i].EnsureForTile(miRows, tileMiCols, 0, i)
		}
		if e.opts.RowMT {
			pool.ensureRowMTSync(sbRows)
			pool.ensureRowWorkers(e.vp9EffectiveThreadHint(), pool.workerCount, sbRows)
			for _, rw := range pool.rowWorkerPools {
				if rw == nil {
					continue
				}
				for j := range rw.workers {
					rw.workers[j].resetCountWorker(e, w, h, miRows, miCols)
				}
			}
		}
	}
}
