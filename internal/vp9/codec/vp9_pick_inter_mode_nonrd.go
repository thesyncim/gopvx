package codec

import (
	"math"

	"github.com/thesyncim/govpx/internal/vp9/common"
	vp9dec "github.com/thesyncim/govpx/internal/vp9/decoder"
	"github.com/thesyncim/govpx/internal/vp9/encoder"
)

// vp9_pick_inter_mode_nonrd.go ports libvpx v1.16.0's realtime nonrd inter-mode
// picker (vp9_pickmode.c::vp9_pick_inter_mode) verbatim. The realtime picker is
// dramatically simpler than the full RD search: it walks a small, fixed
// (ref, mode) schedule (libvpx's ref_mode_set[]), uses an SSE/SAD proxy for
// per-candidate distortion, and applies aggressive early termination once a
// "good enough" candidate is found. Speed-feature gates (use_nonrd_pick_mode,
// inter_mode_mask, default_interp_filter, etc.) prune the candidate set
// further. govpx routes through this picker when e.sf.UseNonrdPickMode != 0
// (cpu_used >= 5 in libvpx realtime mode).
//
// The libvpx C entry is ~1100 LOC and depends on many subsystems govpx has
// not yet ported (RD-mult/rddiv Lagrangian shape, denoiser SVC plumbing,
// model_rd_for_sb_y, noise_estimate, content_state_sb, encode_breakout_test,
// pred_mv_sad reference-masking, etc.). This port stays faithful to the
// libvpx control-flow shape — the (ref, mode) cross-product schedule, the
// ref_frame_skip_mask short-circuit, the inter_mode_mask gate, and the
// best_early_term shortcut — and reuses govpx's existing predictor /
// distortion / rate-cost helpers for the per-candidate inner work. Missing
// subsystems are called out inline with TODO + libvpx citations.
//
// Structural inventory (block-by-block coverage map of libvpx
// vp9_pickmode.c:1696-2488 vs the split nonrd picker files):
//
//   - vp9_pickmode.c:1706    BEST_PICKMODE init_best_pickmode →
//     vp9BestPickmode.reset
//   - vp9_pickmode.c:1731-1880 filter_ref / pred_filter_search /
//     cb_pred_filter_search → vp9NonrdFilterRef +
//     vp9NonrdPredFilterSearch
//   - vp9_pickmode.c:1779    thresh_skip_golden = 500 default →
//     const threshSkipGolden in pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2002-2012 find_predictors pre-loop population →
//     pickVP9InterReferenceModeNonRD per-ref NEAR/NEAREST pre-fill via
//     vp9dec.FindInterMvRefsFields)
//   - vp9_pickmode.c:2050-2082 ref/mode/comp_pred candidate set-up →
//     pickVP9InterReferenceModeNonRD numInterModes loop
//   - vp9_pickmode.c:2084-2128 ref-frame skip + CBR golden-skip +
//     ref_frame_flags + inter_mode_mask gates → pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2204-2228 sf->reference_masking 2× pred_mv_sad
//     ref skip → vp9NonrdPredMVSAD in vp9_pick_inter_mode_nonrd_pred.go
//   - vp9_pickmode.c:2259-2264 search_new_mv NEWMV →
//     pickVP9InterMvWithOptions*
//   - vp9_pickmode.c:2269-2278 mode_checked × zero-MV dedup →
//     pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2284-2293 pred_mv_sad[LAST] NEWMV-winner refresh,
//     ordered BEFORE the duplicate-NEARESTMV dedup →
//     pickVP9InterReferenceModeNonRD (feeds the GOLDEN reference_masking
//     2× gate at vp9_pickmode.c:2212)
//   - vp9_pickmode.c:2296-2299 duplicate-NEARESTMV dedup →
//     pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2318-2330 switchable filter sweep eligibility.
//   - vp9_pickmode.c:2336    vp9_build_inter_predictors_sby + var/sse
//     → vp9InterPredictionVarianceSSE
//   - vp9_pickmode.c:2346    model_rd_for_sb_y →
//     internal/vp9/encoder.ModelRdForSbY (verbatim port including calculate_tx_size at
//     vp9_pickmode.c:363-394)
//   - vp9_pickmode.c:2350-2354 sse_zeromv_normalized for CBR gold skip
//     → pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2358-2374 block_yrd / is_skippable + skip-vs-non-
//     skip RDCOST compare → pickVP9InterReferenceModeNonRD (encoder.BlockYrd)
//   - vp9_pickmode.c:2401-2410 ref_frame_cost + inter_mode_cost +
//     skip_bit finalize → pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2414-2422 NEWMV_diff_bias (CBR speed>=5 non-screen)
//     → encoder.NewmvDiffBias
//   - vp9_pickmode.c:2425-2435 encode_breakout_test + x->skip →
//     pickVP9InterReferenceModeNonRD (encoder.EncodeBreakoutTest)
//   - vp9_pickmode.c:2460-2462 strict-< winner + best_early_term →
//     pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2478-2480 x->skip outer-loop break →
//     pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2484-2488 best_early_term shortcut →
//     pickVP9InterReferenceModeNonRD
//   - vp9_pickmode.c:2525-2648 intra-fallback section →
//     vp9NonrdEstimateIntraFallback in vp9_pick_inter_mode_nonrd_intra.go
//
// The mode_rd_thresh state and rd_less_than_thresh gate are owned by
// internal/vp9/encoder.RDThreshState. govpx keeps the same per-frame setup as
// libvpx and collapses libvpx's segment/tile arrays to the single
// segment/tile path currently used by this encoder.

// REF_MODE pairs a reference frame with a prediction mode.
//
// libvpx: vp9_pickmode.c:1243-1246
//
//	typedef struct {
//	  MV_REFERENCE_FRAME ref_frame;
//	  PREDICTION_MODE pred_mode;
//	} REF_MODE;
type vp9RefMode struct {
	refFrame int8
	predMode common.PredictionMode
}

// RT_INTER_MODES is the number of (ref, mode) candidates in the non-SVC
// realtime schedule.
//
// libvpx: vp9_pickmode.c:1248
//
//	#define RT_INTER_MODES 12
const vp9RTInterModes = 12

// ref_mode_set is the non-SVC realtime (ref, mode) schedule. The order is
// significant: candidates are evaluated in order, and the best_early_term
// shortcut terminates the search once a "good enough" candidate is found.
// LAST is visited before GOLDEN before ALTREF because the picker biases toward
// the most-recent reference.
//
// libvpx: vp9_pickmode.c:1249-1256
//
//	static const REF_MODE ref_mode_set[RT_INTER_MODES] = {
//	  { LAST_FRAME, ZEROMV },   { LAST_FRAME, NEARESTMV },
//	  { GOLDEN_FRAME, ZEROMV }, { LAST_FRAME, NEARMV },
//	  { LAST_FRAME, NEWMV },    { GOLDEN_FRAME, NEARESTMV },
//	  { GOLDEN_FRAME, NEARMV }, { GOLDEN_FRAME, NEWMV },
//	  { ALTREF_FRAME, ZEROMV }, { ALTREF_FRAME, NEARESTMV },
//	  { ALTREF_FRAME, NEARMV }, { ALTREF_FRAME, NEWMV }
//	};
var vp9RefModeSet = [vp9RTInterModes]vp9RefMode{
	{vp9dec.LastFrame, common.ZeroMv}, {vp9dec.LastFrame, common.NearestMv},
	{vp9dec.GoldenFrame, common.ZeroMv}, {vp9dec.LastFrame, common.NearMv},
	{vp9dec.LastFrame, common.NewMv}, {vp9dec.GoldenFrame, common.NearestMv},
	{vp9dec.GoldenFrame, common.NearMv}, {vp9dec.GoldenFrame, common.NewMv},
	{vp9dec.AltrefFrame, common.ZeroMv}, {vp9dec.AltrefFrame, common.NearestMv},
	{vp9dec.AltrefFrame, common.NearMv}, {vp9dec.AltrefFrame, common.NewMv},
}

// vp9BestPickmode mirrors libvpx's BEST_PICKMODE struct, holding the winning
// (mode, ref, filter, tx) tuple across the per-candidate loop.
//
// libvpx: vp9_pickmode.c:45-54
//
//	typedef struct {
//	  PRED_BUFFER *best_pred;
//	  PREDICTION_MODE best_mode;
//	  TX_SIZE best_tx_size;
//	  TX_SIZE best_intra_tx_size;
//	  MV_REFERENCE_FRAME best_ref_frame;
//	  MV_REFERENCE_FRAME best_second_ref_frame;
//	  uint8_t best_mode_skip_txfm;
//	  INTERP_FILTER best_pred_filter;
//	} BEST_PICKMODE;
type vp9BestPickmode struct {
	bestMode           common.PredictionMode
	bestTxSize         common.TxSize
	bestIntraTxSize    common.TxSize
	bestRefFrame       int8
	bestSecondRefFrame int8
	bestModeSkipTxfm   uint8
	bestPredFilter     vp9dec.InterpFilter
	// govpx tracks the winning candidate in the caller's `best` decision rather
	// than using libvpx's reuse_inter_pred PRED_BUFFER pool. libvpx:
	// vp9_pickmode.c:46 best_pred.
}

// reset mirrors libvpx's init_best_pickmode.
//
// libvpx: vp9_pickmode.c:1685-1694
//
//	static INLINE void init_best_pickmode(BEST_PICKMODE *bp) {
//	  bp->best_mode = ZEROMV;
//	  bp->best_ref_frame = LAST_FRAME;
//	  bp->best_tx_size = TX_SIZES;
//	  bp->best_intra_tx_size = TX_SIZES;
//	  bp->best_pred_filter = EIGHTTAP;
//	  bp->best_mode_skip_txfm = SKIP_TXFM_NONE;
//	  bp->best_second_ref_frame = NO_REF_FRAME;
//	  bp->best_pred = NULL;
//	}
func (bp *vp9BestPickmode) reset() {
	bp.bestMode = common.ZeroMv
	bp.bestRefFrame = vp9dec.LastFrame
	bp.bestTxSize = common.TxSizes
	bp.bestIntraTxSize = common.TxSizes
	bp.bestPredFilter = vp9dec.InterpEighttap
	bp.bestModeSkipTxfm = 0
	bp.bestSecondRefFrame = vp9dec.NoRefFrame
}

// pickVP9InterReferenceModeNonRD ports libvpx's vp9_pick_inter_mode realtime
// nonrd entry. It walks the libvpx ref_mode_set[] schedule (verbatim order),
// applies the inter_mode_mask, ref_frame_skip_mask, and use_compound_nonrd
// gates from SPEED_FEATURES, and returns the winning (ref, mode, mv, filter)
// tuple as a vp9InterModeDecision.
//
// Differences from libvpx:
//
//   - libvpx tracks Lagrangian RD via x->rdmult / x->rddiv (vp9_rd.c::
//     vp9_compute_rd_mult). govpx routes through the libvpx-faithful
//     encoder.RDCost macro that consumes activeRDMult(qindex) + encoder.RDDivBits=7
//     (same scale as libvpx). The picker now constructs (rate, dist)
//     per candidate via the verbatim model_rd_for_sb_y port in
//     internal/vp9/encoder.ModelRdForSbY, so the RDCOST comparison
//     reproduces libvpx's quantizer-aware ordering rather than the previous
//     SSE-only proxy.
//
//   - libvpx's encode_breakout_test (vp9_pickmode.c:942) is ported in
//     internal/vp9/encoder.EncodeBreakoutTest. The gate fires for non-
//     lossless candidates when (cpi->oxcf.encode_breakout > 0 &&
//     motion_low) OR (var==0 && sse==0) (a true perfect match). The
//     deferred RefControl seed configurations run with
//     static_thresh / encode_breakout == 0 so only the perfect-match
//     path is reachable; once the StaticThreshold control is plumbed
//     through the fuzz seeds the > 0 path will exercise too.
//
//   - libvpx's pred_mv_sad reference-masking (vp9_pickmode.c:2204-2228)
//     skips a ref whose SAD is 2x worse than another. govpx ports the
//     full vp9_mv_pred candidate-set SAD (vp9_rd.c:588-639) in
//     vp9_mv_pred.go — the same {ref_mvs[0], ref_mvs[1], x->pred_mv}
//     candidate triple with INT16_MAX skip, near_same_nearest dedup,
//     zero_seen dedup, and sub-pel-to-full-pel rounding.
//
//   - libvpx's block_yrd (vp9_pickmode.c:728-854) refines (rate, dist)
//     with Hadamard + quantize_fp + satd. govpx calls
//     internal/vp9/encoder.BlockYrd when runBlockYrd is true; under
//     speed=8 with sf->use_simple_block_yrd=1 libvpx bypasses block_yrd
//     for bsize < BLOCK_32X32, matching the early-return gate here.
//
// The model_rd_for_sb_y substrate is the only non-RD scoring path here; old
// SSE-only staging code has been removed now that the libvpx-shaped path is
// covered by the default parity tests.
//
// The pickVP9InterReferenceMode entry routes to this function when
// e.sf.UseNonrdPickMode != 0 (cpu_used >= 5 realtime). At cpu_used < 5 the
// existing RD picker handles selection.
//
// libvpx: vp9_pickmode.c:1696 vp9_pick_inter_mode.
func (e *VP9Encoder) pickVP9InterReferenceModeNonRD(inter *vp9InterEncodeState,
	tile vp9dec.TileBounds, miRows, miCols, miRow, miCol int,
	bsize common.BlockSize, commitLeaf bool,
) (vp9InterModeDecision, bool) {
	if inter == nil {
		return vp9InterModeDecision{}, false
	}
	if vp9PhaseStatsEnabled {
		e.vp9PhaseIncInterModePick(inter.counts != nil)
	}
	// libvpx: vp9_pickmode.c:1706 BEST_PICKMODE best_pickmode;
	//          vp9_pickmode.c:1785 init_best_pickmode(&best_pickmode);
	var bp vp9BestPickmode
	bp.reset()

	// libvpx: vp9_pickmode.c:1700 SPEED_FEATURES *const sf = &cpi->sf;
	//          vp9_pickmode.c:2150 sf->inter_mode_mask[bsize] gate.
	interModeMask := e.vp9InterModeMaskFor(bsize)
	speedFeatureCPUUsed := e.vp9SpeedFeatureCPUUsed()

	// libvpx: vp9_pickmode.c:1771 num_inter_modes = (cpi->use_svc) ?
	//   RT_INTER_MODES_SVC : RT_INTER_MODES.
	// govpx single-layer: always RT_INTER_MODES. SVC schedule is a TODO when
	// the SVC layer-context port lands.
	numInterModes := vp9RTInterModes

	// libvpx: vp9_pickmode.c:1748 int ref_frame_skip_mask = 0;
	refFrameSkipMask := 0

	// Pre-cache per-ref slot lookups so the inner loop is a fast table read.
	// libvpx walks find_predictors per usable_ref_frame ahead of the main
	// loop (vp9_pickmode.c:2002-2012); govpx's equivalent is the
	// vp9InterReferenceSlot lookup deferred to candidate evaluation.
	var refSlots [vp9dec.MaxRefFrames]int
	var refSlotValid [vp9dec.MaxRefFrames]bool
	for r := int8(vp9dec.LastFrame); r <= int8(vp9dec.AltrefFrame); r++ {
		slot, ok := e.vp9InterReferenceSlot(inter, r)
		if ok {
			refSlots[r] = slot
			refSlotValid[r] = true
		}
	}

	// libvpx: vp9_pickmode.c:1818-1831 establishes gf_temporal_ref for
	// non-SVC, then vp9_pickmode.c:1918-1939 seeds usable_ref_frame:
	// LAST only on the first frame after GF when the block is not inside an
	// ARF/GF group and the previous frame was not a source-altref overlay;
	// otherwise GOLDEN. Active ARF groups and source-altref overlays promote
	// ALTREF so the scheduled ARF can be searched, while the VBR+lag hidden
	// first-frame exception below can still narrow back to LAST.
	gfTemporalRef := true
	if refSlotValid[vp9dec.LastFrame] && refSlotValid[vp9dec.GoldenFrame] {
		lastRef := &e.refFrames[refSlots[vp9dec.LastFrame]]
		goldenRef := &e.refFrames[refSlots[vp9dec.GoldenFrame]]
		if lastRef != nil && goldenRef != nil {
			gfTemporalRef =
				lastRef.img.Width == goldenRef.img.Width &&
					lastRef.img.Height == goldenRef.img.Height
		}
	}
	maxUsableRef := int8(vp9dec.GoldenFrame)
	if e.rc.framesSinceGolden == 0 && gfTemporalRef &&
		!e.rc.altRefGFGroup && !e.rc.lastFrameIsSrcAltRef {
		maxUsableRef = vp9dec.LastFrame
	}
	if e.rc.altRefGFGroup || e.rc.isSrcFrameAltRef {
		maxUsableRef = vp9dec.AltrefFrame
	}
	if e.opts.LookaheadFrames > 0 && e.opts.RateControlModeSet &&
		e.opts.RateControlMode == RateControlVBR {
		if !inter.showFrame && e.rc.framesSinceKey == 1 {
			maxUsableRef = vp9dec.LastFrame
		}
	}
	contentState := encoder.ContentStateInvalid
	sourceSADReady := false
	zeroTempSADSource := false
	if stats, ok := e.vp9SourceSADState(inter.img, miRows, miCols,
		miRow, miCol); ok {
		contentState = stats.ContentState
		sourceSADReady = true
		zeroTempSADSource = stats.ZeroTempSADSource
	}
	forceSkipLowTempVar, forceSkipKnown :=
		e.vp9VarPartForceSkipLowTempVarOK(miCols, miRow, miCol, bsize)
	if !forceSkipKnown && e.sf.ShortCircuitLowTempVar >= 1 &&
		e.sf.PartitionSearchType != FixedPartition {
		sbIdx := e.vp9ChoosePartitioningSBIndex(miCols, miRow&^7, miCol&^7)
		if sbIdx < 0 || sbIdx >= len(e.varPartSBComputed) ||
			!e.varPartSBComputed[sbIdx] {
			forceSkipLowTempVar = true
		}
	}
	if encoder.NonrdForceLastReference(e.sf.ShortCircuitLowTempVar,
		e.sf.UseNonrdPickMode != 0, forceSkipLowTempVar) {
		maxUsableRef = vp9dec.LastFrame
	}
	colorSensitivity, colorSensitivityOK := e.vp9VarPartSBColorSensitivity(
		miCols, miRow, miCol)
	// libvpx vp9_pickmode.c:1974-1976 — disable_golden_ref clamps
	// usable_ref_frame to LAST on low-motion / non-very-high-sad blocks.
	if e.sf.DisableGoldenRef != 0 &&
		(contentState != encoder.ContentStateVeryHighSad ||
			e.rc.avgFrameLowMotion < 60) {
		maxUsableRef = vp9dec.LastFrame
	}
	// libvpx vp9_pickmode.c:1982-1985 — speed>=8 one-pass realtime gate
	// that clamps usable_ref_frame to LAST based on the per-SB
	// last_sb_high_content counter.
	if speedFeatureCPUUsed >= 8 {
		lastSBHighContent := e.vp9LastSBHighContentForPick(miRows, miCols,
			miRow, miCol)
		if int(e.rc.framesSinceGolden)+1 < int(lastSBHighContent) ||
			lastSBHighContent > 40 || e.rc.framesSinceGolden > 120 {
			maxUsableRef = vp9dec.LastFrame
		}
	}
	useGoldenNonzeromv := (e.refFrameFlags&encoder.GoldFlag) != 0 &&
		refSlotValid[vp9dec.GoldenFrame] && !forceSkipLowTempVar
	sceneChangeDetected := e.rc.highSourceSAD
	highNumBlocksWithMotion := e.rc.highNumBlocksWithMotion
	sourceVariance := ^uint(0)
	if e.sf.ShortCircuitFlatBlocks != 0 || e.sf.LimitNewmvEarlyExit != 0 ||
		e.opts.AQMode == VP9AQCyclicRefresh ||
		e.vp9UseModelYrdLargeBlock(bsize, contentState) {
		if v, ok := e.vp9NonrdSourceVariance(inter, miRow, miCol, bsize); ok {
			sourceVariance = v
		}
	}

	// libvpx: vp9_pickmode.c:2002-2012 and :2204-2228 —
	// find_predictors plus sf->reference_masking.
	// libvpx's pred_mv_sad[ref] is the best SAD across the per-ref MV
	// candidate set {ref_mvs[0], ref_mvs[1], x->pred_mv[ref]} produced by
	// vp9_mv_pred (vp9_rd.c:588). It feeds both reference masking and the CBR
	// GOLDEN/ALTREF int-pro NEWMV gate. When reference masking is enabled and
	// a ref's pred_mv_sad is more than 2x the dominant ref's, the entire ref is
	// pruned.
	//
	// Full vp9_mv_pred candidate-set SAD via encoder.MvPredScanCandidates is
	// needed in two places: as the integer-search seed for NEWMV (libvpx
	// x->mv_best_ref_index) and as the pred_mv_sad input to reference
	// masking. The third candidate (x->pred_mv[ref]) is included only at
	// bsize < max_partition_size; libvpx sets
	// max_partition_size = BLOCK_64X64 for the ML_BASED_PARTITION case
	// (vp9_encodeframe.c:5315) and INT16_MAX for sizes >=
	// max_partition_size (vp9_encodeframe.c:4216-4217), so it is skipped at
	// root BLOCK_64X64. choose_partitioning seeds LAST via its int-pro
	// prepass; govpx caches that per SB and feeds it back here when
	// available.
	//
	// libvpx: vp9_rd.c:599-601 num_mv_refs formula.
	// libvpx: vp9_rd.c:602-606 candidate triple population.
	useMvPredCandidateSet := e.sf.ReferenceMasking != 0
	useMvPredSearchSeed := true
	maxPartitionSize := e.sf.DefaultMaxPartitionSize
	if maxPartitionSize == 0 {
		// libvpx: vp9_speed_features.c:876 — default at speed 0 / cpu_used 0.
		maxPartitionSize = common.Block64x64
	}
	numMvRefs := encoder.MvPredNumCandidates(bsize, maxPartitionSize)
	var predMvSad [vp9dec.MaxRefFrames]uint64
	var mvBestRefIndex [vp9dec.MaxRefFrames]int
	var maxMvContext [vp9dec.MaxRefFrames]int
	var mvPredSearchSeed [vp9dec.MaxRefFrames]vp9dec.MV
	var mvPredSearchSeedValid [vp9dec.MaxRefFrames]bool
	bestPredSad := vp9NonrdIntMaxSAD
	usePrevFrameMvs := e.useVP9EncoderPrevFrameMvs(miRows, miCols)
	var refMvList [vp9dec.MaxRefFrames][2]vp9dec.MV
	var refMvCount [vp9dec.MaxRefFrames]int
	for r := int8(vp9dec.LastFrame); r <= maxUsableRef; r++ {
		if !refSlotValid[r] {
			continue
		}
		refMvList[r], refMvCount[r] = vp9dec.FindInterMvRefsFields(e.miGrid,
			usePrevFrameMvs,
			e.prevFrameMvs, e.prevFrameMvRows, e.prevFrameMvCols,
			tile, miRows, miCols, miRow, miCol, bsize,
			common.NearMv, r, inter.refSignBias, -1)
	}
	for r := int8(vp9dec.LastFrame); r <= maxUsableRef; r++ {
		// libvpx: vp9_pickmode.c:1278 — x->pred_mv_sad[ref] = INT_MAX
		// (find_predictors precondition); govpx mirrors with the widened
		// uint64 sentinel.
		predMvSad[r] = 1<<63 - 1
	}
	src, srcStride, srcW, srcH := vp9EncoderSourcePlane(inter.img, 0)
	blockW := int(common.Num4x4BlocksWideLookup[bsize]) * 4
	blockH := int(common.Num4x4BlocksHighLookup[bsize]) * 4
	x0 := miCol * common.MiSize
	y0 := miRow * common.MiSize

	// libvpx vp9_pickmode.c:2230-2238 — the per-candidate "select prediction
	// reference frames" step only copies buf_2d pointers that
	// find_predictors/vp9_setup_pred_block prepared once per usable ref.
	// Prepare the same per-(block, ref) padded-plane state here; the mv-pred
	// prepass below and candidate prediction in the main loop read it
	// directly (clamp -> subpel split -> convolve/copy) with no
	// per-candidate reference setup. Unsupported shapes keep the legacy
	// route via the wrappers' fallback.
	predCtx := &e.nonrdPredCtx
	if e.vp9NonrdPredBlockCtxInit(predCtx, inter, miRow, miCol, bsize) {
		for r := int8(vp9dec.LastFrame); r <= maxUsableRef; r++ {
			if refSlotValid[r] {
				e.vp9NonrdPredBlockCtxAddRef(predCtx, r,
					&e.refFrames[refSlots[r]])
			}
		}
	}

	// When only LAST_FRAME is usable, predMvSad is never compared across
	// references and mvPredSearchSeed is only needed if the loop reaches NEWMV.
	// Defer MvPredScanCandidateArray to NEWMV so early-terminated ZERO/NEAREST
	// blocks skip the SAD scan completely (bit-exact).
	deferLastMvPred := maxUsableRef == vp9dec.LastFrame
	lastMvPredDone := false
	if !deferLastMvPred && len(src) > 0 && srcStride > 0 && x0+blockW <= srcW && y0+blockH <= srcH {
		for r := int8(vp9dec.LastFrame); r <= maxUsableRef; r++ {
			if !refSlotValid[r] {
				continue
			}
			refSlot := refSlots[r]
			inter.ref = &e.refFrames[refSlot]
			var refBuf []byte
			var refStride, refOriginX, refOriginY, refRows int
			if rp := &predCtx.ref[r]; rp.valid {
				refBuf = rp.pre
				refStride = rp.preStride
				refOriginX = rp.originX
				refOriginY = rp.originY
				refRows = rp.preRows
			} else {
				var refOK bool
				refBuf, refStride, refOriginX, refOriginY, _, _, refOK =
					e.vp9SubpelReferencePlane(r, inter.ref)
				if len(refBuf) == 0 || refStride <= 0 {
					continue
				}
				if !refOK {
					continue
				}
				refRows = len(refBuf) / refStride
			}

			if useMvPredSearchSeed || useMvPredCandidateSet {
				// libvpx: vp9_pickmode.c:1298-1302 — skip vp9_mv_pred for
				// GOLDEN when force_skip_low_temp_var is set, and for
				// scaled refs or sub-8x8 blocks.
				if forceSkipLowTempVar && r == vp9dec.GoldenFrame {
					continue
				}
				if bsize < common.Block8x8 {
					continue
				}
				// libvpx: vp9_rd.c:602-606 — populate pred_mv[0..2]
				// from ref_mvs[ref][0], ref_mvs[ref][1],
				// x->pred_mv[ref]. govpx derives ref_mvs[ref][0..1]
				// from vp9dec.FindInterMvRefsFields in its mode-independent
				// shape: mode=NearMv sets earlyBreak=false in the scanner.
				var candidates [encoder.MvPredMaxCandidates]encoder.MvPredInputCandidate
				if refMvCount[r] >= 1 {
					candidates[0] = encoder.MvPredInputCandidate{
						MV:    refMvList[r][0],
						Valid: true,
					}
				}
				if refMvCount[r] >= 2 {
					candidates[1] = encoder.MvPredInputCandidate{
						MV:    refMvList[r][1],
						Valid: true,
					}
				}
				// libvpx: vp9_rd.c:606 — pred_mv[2] =
				// x->pred_mv[ref_frame]. choose_partitioning seeds LAST via
				// its int-pro prepass; govpx caches that per SB and feeds it
				// back here when available.
				if predMv, ok := e.vp9VarPartSBPredMv(miCols, miRow, miCol, r); ok {
					candidates[2] = encoder.MvPredInputCandidate{
						MV:    predMv,
						Valid: true,
					}
				}

				result := encoder.MvPredScanCandidateArray(&candidates, numMvRefs,
					src, srcStride, x0, y0,
					refBuf, refStride, x0, y0, refOriginX, refOriginY, refRows,
					blockW, blockH)
				if result.BestSad != ^uint64(0) {
					mvBestRefIndex[r] = result.BestIndex
					maxMvContext[r] = result.MaxMvContext
					predMvSad[r] = result.BestSad
					if result.BestIndex >= 0 &&
						result.BestIndex < len(candidates) &&
						candidates[result.BestIndex].Valid {
						mvPredSearchSeed[r] = candidates[result.BestIndex].MV
						mvPredSearchSeedValid[r] = true
					}
				}
			}
		}
	}
	_ = mvBestRefIndex // libvpx writes to x->mv_best_ref_index; cached via mvPredSearchSeed.
	_ = maxMvContext   // Future NEWMV-diff bias/limit-newmv plumbing reads this.

	// Read the neighbour MIs once for per-candidate rate cost computation.
	var left *vp9dec.NeighborMi
	if miCol > tile.MiColStart {
		left = e.vp9MiAt(miRows, miCols, miRow, miCol-1)
	}
	above := e.vp9MiAt(miRows, miCols, miRow-1, miCol)

	// libvpx: vp9_pickmode.c:1710 int_mv frame_mv[MB_MODE_COUNT][MAX_REF_FRAMES].
	// Pre-compute the (mode, ref) MV table that find_predictors populates
	// outside the main candidate loop (vp9_pickmode.c:2002-2012). The table
	// holds:
	//
	//   frame_mv[ZEROMV][ref]    = 0      (libvpx vp9_pickmode.c:1280)
	//   frame_mv[NEARESTMV][ref] = vp9_find_best_ref_mvs's nearestmv result
	//   frame_mv[NEARMV][ref]    = vp9_find_best_ref_mvs's nearmv result
	//   frame_mv[NEWMV][ref]     = INVALID_MV (filled by search_new_mv)
	//
	// govpx walks vp9dec.FindInterMvRefsFields once per ref to populate
	// NEAREST/NEAR; ZERO is constant; NEW is computed lazily inside the
	// main loop via pickVP9InterMvWithOptions. This eliminates the prior per-iteration
	// vp9EncoderInterModeCandidateMv re-walk and surfaces the libvpx-exact
	// dedup at lines 2269-2278 (mode_checked) and 2296-2299 (NEARESTMV).
	var frameMv [common.MbModeCount][vp9dec.MaxRefFrames]vp9dec.MV
	var frameMvValid [common.MbModeCount][vp9dec.MaxRefFrames]bool
	for r := int8(vp9dec.LastFrame); r <= maxUsableRef; r++ {
		if !refSlotValid[r] {
			continue
		}
		// libvpx: vp9_pickmode.c:1280 frame_mv[ZEROMV][ref] = 0.
		frameMv[common.ZeroMv][r] = vp9dec.MV{}
		frameMvValid[common.ZeroMv][r] = true
		// libvpx: vp9_pickmode.c:1295-1297 vp9_find_best_ref_mvs ->
		//   nearestmv = candidates[0]; nearmv = candidates[1].
		// govpx vp9dec.FindInterMvRefsFields returns refList[0..1] with
		// NearMv-mode walk (no earlyBreak) — matches libvpx's
		// candidates[0..1] post-clamp.
		if refMvCount[r] >= 1 {
			mvN := refMvList[r][0]
			vp9dec.LowerMvPrecision(&mvN, inter.allowHP)
			frameMv[common.NearestMv][r] = mvN
			frameMvValid[common.NearestMv][r] = true
		}
		if refMvCount[r] >= 2 {
			mvNear := refMvList[r][1]
			vp9dec.LowerMvPrecision(&mvNear, inter.allowHP)
			frameMv[common.NearMv][r] = mvNear
			frameMvValid[common.NearMv][r] = true
		}
		// frame_mv[NEWMV][ref] is left invalid; search_new_mv fills it
		// lazily inside the main loop when NEWMV is visited.
	}
	// libvpx: vp9_pickmode.c:1711 uint8_t mode_checked[MB_MODE_COUNT][MAX_REF_FRAMES].
	// Tracks per-(mode, ref) which candidates have already been scored so
	// the dedup at vp9_pickmode.c:2269-2278 can skip duplicate-MV
	// candidates. memset to 0 at vp9_pickmode.c:1838.
	var modeChecked [common.MbModeCount][vp9dec.MaxRefFrames]bool
	sourceAltRefOverlay := e.vp9OnePassVBRSourceAltRefOverlay(inter)
	interModeCtx := vp9dec.InterModeContext(e.miGrid, miCols, tile,
		miRows, miRow, miCol, bsize)
	// libvpx vp9_rd.c:439-444 — cpi->inter_mode_cost and x->nmvcost are
	// per-frame COST TABLES built together under the non-intra gate; the
	// candidate loop reads them as table lookups (vp9_pickmode.c:2406-2407
	// and vp9_mv_bit_cost's x->mvcost reads). Hoist the four mode-tree sums
	// once per block and read NEWMV bits from the prepared NmvCostTable so
	// no candidate re-walks the probability trees.
	var interModeCostTbl [4]int
	var interModeCostOK bool
	if inter != nil && inter.interModeCostsValid && uint(interModeCtx) < uint(len(inter.interModeCosts)) {
		interModeCostTbl = inter.interModeCosts[interModeCtx]
		interModeCostOK = true
	} else {
		interModeCostTbl, interModeCostOK = vp9NonrdInterModeCostTable(inter, interModeCtx)
	}
	var nmvCostTbl *encoder.NmvCostTable
	if inter != nil && inter.nmvCostTable != nil {
		nmvCostTbl = inter.nmvCostTable
	} else if mvCostFcPick, mvCostBuiltPick := vp9InterMvCostFrameContext(inter); mvCostBuiltPick &&
		e.vp9NmvCostCache.prepare(&mvCostFcPick.Nmvc, inter.allowHP) {
		nmvCostTbl = e.vp9NmvCostCache.table
	}
	switchableCtx := vp9dec.GetPredContextSwitchableInterp(above, left)
	var interpFilterRateCost [int(vp9dec.InterpSwitchable)]int
	if inter != nil && inter.switchableInterpCostsValid && uint(switchableCtx) < uint(len(inter.switchableInterpCosts)) {
		interpFilterRateCost = inter.switchableInterpCosts[switchableCtx]
	} else {
		modeCostCtx := vp9InterModeCostFrameContext(inter)
		for filter := range vp9dec.InterpSwitchable {
			interpFilterRateCost[filter] = vp9InterInterpFilterRateCost(inter,
				modeCostCtx, switchableCtx, filter)
		}
	}
	qindex := e.vp9EncoderModeDecisionQIndex()
	frameTxMode := vp9InterFrameTxMode(inter)
	noiseEnabled, noiseAtLeastMedium := e.vp9NewmvDiffBiasNoiseInputs()
	lowvarHighsumdiff := false
	lowvarHighsumdiffSet := false
	// libvpx: vp9_encodeframe.c:4244-4248 — every SB's rd_pick_sb_modes call
	// seeds x->cb_rdmult from get_rdmult_delta so per-mode RDCOST consumes
	// a TPL-biased multiplier rather than the bare per-frame rd.RDMULT.
	// The nonrd-pickmode path in libvpx scores via vp9_pickmode.c::model_rd_*
	// which reads x->rdmult (set from x->cb_rdmult at line 1955); govpx
	// mirrors that by priming e.cbRdmult before the per-candidate score
	// loop and clearing it on every exit.  Inline save/restore (no defer)
	// preserves the alloc-parity gate.
	prevCbRdmult := e.cbRdmult
	pickSegRD := e.vp9PartitionSegmentID(miRow, miCol,
		e.vp9StaticSegmentIDForMap(), inter.img, inter)
	cyclicBoosted := e.opts.AQMode == VP9AQCyclicRefresh &&
		e.cyclicAQ.Enabled && e.cyclicAQ.Apply &&
		pickSegRD < vp9dec.MaxSegments &&
		encoder.CyclicRefreshSegmentIDBoosted(pickSegRD) &&
		e.cyclicAQ.RDMult > 0
	// libvpx vp9_encodeframe.c:4417-4419 — nonrd_pick_sb_modes overrides
	// x->rdmult with cr->rdmult on cyclic-refresh boosted segments.
	if cyclicBoosted {
		e.cbRdmult = e.cyclicAQ.RDMult
	} else if e.tpl.Enabled && bsize < common.BlockSizes {
		baseRdmult := e.rc.rdmult
		if baseRdmult <= 0 {
			baseRdmult = encoder.ComputeRDMultBasedOnQindex(qindex, encoder.RDFrameInter)
		}
		bwMi := int(common.Num8x8BlocksWideLookup[bsize])
		bhMi := int(common.Num8x8BlocksHighLookup[bsize])
		baseRdmult = e.getVP9TPLRDMultDelta(miRow, miCol, bhMi, bwMi, baseRdmult)
		if baseRdmult <= 0 {
			baseRdmult = 1
		}
		e.cbRdmult = baseRdmult
	}
	rdmult := e.activeRDMult(qindex)

	// libvpx: vp9_pickmode.c:1731 INTERP_FILTER filter_ref;
	//          vp9_pickmode.c:1874 filter_ref = cm->interp_filter;
	//          vp9_pickmode.c:1875-1880 — when default_interp_filter != BILINEAR,
	//   filter_ref is inherited from neighbour MIs.
	frameInterp := vp9InterFrameInterpFilter(inter)
	filterRef := vp9NonrdFilterRef(frameInterp, e.sf.DefaultInterpFilter,
		above, left)

	// libvpx: vp9_pickmode.c:1732 int pred_filter_search = cm->interp_filter
	//   == SWITCHABLE; further refined at 1862-1869 by cb_pred_filter_search,
	//   which keys a chessboard pattern off (mi_row + mi_col) >>
	//   mi_width_log2_lookup[bsize] + (current_video_frame & 1). govpx ports
	//   the chessboard verbatim so half the SBs run the per-mode filter sweep
	//   and the other half fall through to the filter_ref shortcut.
	predFilterSearch := vp9NonrdPredFilterSearch(frameInterp,
		e.sf.CbPredFilterSearch, miRow, miCol, bsize, e.frameIndex)

	// Same segment-map lookup pickSegRD already performed above; only the
	// MaxSegments clamp differs.
	pickSegID := pickSegRD
	if pickSegID >= vp9dec.MaxSegments {
		pickSegID = 0
	}
	pickSegQIndex := e.vp9SegmentQIndex(inter, pickSegID)

	// libvpx: vp9_pickmode.c:1759 unsigned int best_sse_sofar = UINT_MAX.
	bestSseSoFar := uint64(1<<63 - 1)
	bestSet := false
	var best vp9InterModeDecision

	reuseInterPred := e.vp9NonrdReuseInterPredReady(inter, miRows, miCols,
		miRow, miCol, bsize, commitLeaf)
	var reuseMLCtx *vp9MLPartitionContext
	if e.sf.PartitionSearchType == MlBasedPartition {
		reuseMLCtx = e.vp9MLPickPartitionEntry(inter, miRows, miCols,
			miRow, miCol)
	}
	var livePred []byte
	livePredStride, livePredX, livePredY := 0, 0, 0
	if reuseInterPred && e.sf.PartitionSearchType == MlBasedPartition {
		if !reuseMLCtx.hasPickPred() {
			reuseInterPred = false
		} else {
			livePred = reuseMLCtx.pickPred[:]
			livePredStride = 64
			livePredX = (miCol - reuseMLCtx.sbMiCol) * common.MiSize
			livePredY = (miRow - reuseMLCtx.sbMiRow) * common.MiSize
		}
	}
	predPlane, predStride, predX, predY, predW, predH, predOK :=
		e.vp9NonrdLumaPredRect(miRow, miCol, bsize)
	if !predOK {
		reuseInterPred = false
	}
	// livePredAliasesRect is false only for ML partitioning, where libvpx's
	// live pd->dst surface is the SB-local pickPred buffer rather than recon.
	livePredAliasesRect := false
	if reuseInterPred && reuseMLCtx == nil {
		livePred = predPlane
		livePredStride = predStride
		livePredX = predX
		livePredY = predY
		livePredAliasesRect = true
	}
	if reuseInterPred && (livePredX < 0 || livePredY < 0 ||
		livePredX+predW > livePredStride ||
		livePredY+predH > len(livePred)/livePredStride) {
		reuseInterPred = false
	}
	if !reuseInterPred {
		livePred = predPlane
		livePredStride = predStride
		livePredX = predX
		livePredY = predY
	}
	compactPredW := int(common.Num4x4BlocksWideLookup[bsize]) * 4
	compactPredH := int(common.Num4x4BlocksHighLookup[bsize]) * 4
	compactPredLen := compactPredW * compactPredH
	// libvpx vp9_pickmode.c:1738-1856: tmp[0..2] are compact predictor
	// buffers and tmp[3] is the real destination. The first candidate writes
	// dst directly; later candidates take a free compact buffer, and the best
	// predictor keeps ownership until commit. For ML partitioning tmp[3]
	// points at the SB-local pickPred rect, matching that lane's live pd->dst.
	usePredBufferPool := reuseInterPred && e.sf.Mv.SubpelForceStop != FullPel
	var predBuffers [4]vp9NonrdPredBuffer
	thisModePredIdx := -1
	bestModePredIdx := -1
	if usePredBufferPool {
		predBuffers[0] = vp9NonrdPredBuffer{data: e.nonrdOrigPredScratch[:compactPredLen], stride: compactPredW}
		predBuffers[1] = vp9NonrdPredBuffer{data: e.nonrdBestPredScratch[:compactPredLen], stride: compactPredW}
		predBuffers[2] = vp9NonrdPredBuffer{data: e.nonrdFilterPredScratch[:compactPredLen], stride: compactPredW}
		dstOff := livePredY*livePredStride + livePredX
		predBuffers[3] = vp9NonrdPredBuffer{data: livePred[dstOff:], stride: livePredStride}
	}
	// libvpx: vp9_pickmode.c:1758 unsigned int sse_zeromv_normalized = UINT_MAX.
	// Updated at vp9_pickmode.c:2350-2354 only when (ref_frame == LAST_FRAME &&
	// frame_mv[this_mode][LAST_FRAME].as_int == 0) — sseY normalised by
	// b_width_log2 + b_height_log2 (i.e. log2 of total pixel count). Read at
	// vp9_pickmode.c:2123-2126 for the CBR GOLDEN_FRAME skip gate. govpx
	// tracks it for libvpx-shape parity; the gate currently fires only for
	// CBR runs but the value is part of the picker's verbatim state.
	sseZeromvNormalized := uint64(1<<63 - 1)

	// libvpx: vp9_pickmode.c:1860 x->skip = 0; the candidate loop tracks
	// x->skip locally (per-iteration) — set to 1 by encode_breakout_test
	// (vp9_pickmode.c:1026) AND consumed at vp9_pickmode.c:2478-2480 to
	// break out of the candidate loop early when force_test_gf_zeromv is
	// not asserted or GOLDEN/ZEROMV has already been scored.
	xSkip := false

	// libvpx: vp9_pickmode.c:2033-2036 force_test_gf_zeromv. Set for SVC
	// spatial-layer > 0 with no_scaling and base_qindex > lower_layer + 10.
	// govpx single-layer encodes have spatial_layer_id == 0, so the gate is
	// always 0; folded as a constant to preserve the libvpx shape at
	// vp9_pickmode.c:2479 / 2485.
	forceTestGfZeromv := false

	// libvpx: vp9_pickmode.c:1751 int best_early_term = 0. Set at
	// vp9_pickmode.c:2462 only when the winning candidate flowed through
	// model_rd_for_sb_y_large or search_filter_ref AND those kernels set
	// *this_early_term = 1 after Y plus both chroma planes are transform-
	// skippable. Replaces the prior heuristic 1/64-ratio early-term which
	// was a govpx invention and caused libvpx-divergent breaks.
	bestEarlyTerm := false

	// libvpx: vp9_pickmode.c:1226-1241 init_ref_frame_cost (invoked once per
	// block at vp9_pickmode.c:2028) — the per-ref signaling cost depends only
	// on the block's above/left contexts and the frame context, so it is
	// hoisted out of the candidate loop.
	var refFrameCost [vp9dec.MaxRefFrames]int
	for r := int8(vp9dec.LastFrame); r <= int8(vp9dec.AltrefFrame); r++ {
		if refSlotValid[r] {
			refFrameCost[r] = encoder.SingleRefModeRateCost(&inter.selectFc,
				above, left, inter.referenceMode, inter.compoundRefs, r)
		}
	}

	// libvpx vp9_pickmode.c:1787 — x->encode_breakout is seeded from
	// cpi->oxcf.encode_breakout (or the per-segment override) once per block.
	// govpx's equivalent is the StaticThreshold option; zero by default.
	encodeBreakout := e.opts.StaticThreshold

	// libvpx vp9_pickmode.c:2425-2435 — encode_breakout_test fires when
	// cpi->allow_encode_breakout is set, !xd->lossless, and the current
	// frame is not a scene/high-motion change. All inputs are block-invariant.
	allowEncodeBreakout := encoder.NonrdAllowEncodeBreakout(inter.lossless,
		sceneChangeDetected, highNumBlocksWithMotion)

	// libvpx vp9_pickmode.c:2369-2374 — skip rate is the skip-bit cost from
	// the per-frame skip probability at the block's fixed above/left skip
	// context; the picker consumes both branches because encode_breakout /
	// block_yrd skip override the dist=sse branch with skip=1.
	var skipProb uint8
	if ctx := vp9dec.GetSkipContext(above, left); ctx >= 0 &&
		ctx < len(e.fc.SkipProbs) {
		skipProb = e.fc.SkipProbs[ctx]
	}
	skipBitOn := 0
	skipBitOff := 0
	if skipProb > 0 {
		skipBitOn = encoder.VP9CostBit(skipProb, 1)
		skipBitOff = encoder.VP9CostBit(skipProb, 0)
	}

	// libvpx vp9_speed_features.c:713 / 791 — sf->use_simple_block_yrd is set
	// at speed >= 8 (and at SVC temporal/spatial layer > 0 at speed >= 7).
	// The realtime nonrd path uses this to bypass block_yrd for sub-32x32
	// blocks (vp9_pickmode.c:747-759), returning sse=INT_MAX so the
	// RDCOST(0, this_sse) skip comparison never wins.
	useSimpleBlockYrd := e.sf.UseSimpleBlockYrd != 0 &&
		(bsize < common.Block32x32 || speedFeatureCPUUsed >= 8)

	// segId for dequant lookup — fixed for the block.
	segID := pickSegID
	segQIndex := pickSegQIndex
	var dequantY [2]int16
	var dequantU, dequantV [2]int16
	if inter.dq != nil {
		dequantY = inter.dq.Y[segID]
		dequantU = inter.dq.Uv[segID]
		dequantV = inter.dq.Uv[segID]
	}
	useModelYrdLarge := e.vp9UseModelYrdLargeBlock(bsize, contentState) &&
		!encoder.CyclicRefreshSegmentIDBoosted(segID) &&
		inter.baseQindex != 0

	// libvpx: vp9_pickmode.c:2050 for (idx = 0; idx < num_inter_modes +
	//   comp_modes; ++idx).
	// govpx defers compound modes (comp_modes loop tail at idx >=
	// num_inter_modes) because compound prediction is handled by the
	// separate pickVP9CompoundInterMode path. libvpx merges them into the
	// same loop; the schedule order does not affect the winner.
	for idx := range numInterModes {
		// libvpx: vp9_pickmode.c:2067-2074 — read (this_mode, ref_frame).
		thisMode := vp9RefModeSet[idx].predMode
		refFrame := vp9RefModeSet[idx].refFrame

		if speedFeatureCPUUsed >= 8 && bestSet &&
			(thisMode == common.NearMv || (thisMode == common.NewMv && best.skipTxfm == encoder.SkipTxfmAcDc)) {
			continue
		}
		// libvpx: vp9_pickmode.c:2084 if (ref_frame > usable_ref_frame) continue;
		if refFrame > maxUsableRef {
			continue
		}
		if !refSlotValid[refFrame] {
			continue
		}
		// libvpx: vp9_pickmode.c:2152-2156 — a source-alt-ref overlay
		// in one-pass VBR/lag mode is coded only against ALTREF with a
		// zero motion vector. The rule applies whether the hidden ARF was
		// raw or ARNR-filtered.
		if sourceAltRefOverlay {
			mvZero := frameMvValid[thisMode][refFrame] &&
				frameMv[thisMode][refFrame] == (vp9dec.MV{})
			if refFrame != vp9dec.AltrefFrame || !mvZero {
				continue
			}
		}

		// libvpx: vp9_pickmode.c:2123-2126 — CBR golden-frame skip gate.
		//   if (ref_frame == GOLDEN_FRAME && cpi->oxcf.rc_mode == VPX_CBR &&
		//       (... sse_zeromv_normalized < thresh_skip_golden))
		//     continue;
		// libvpx caches the LAST/ZEROMV normalised sse the first time it's
		// scored (vp9_pickmode.c:2350-2354). On the GOLDEN_FRAME iterations
		// the gate prunes the whole ref when the prior LAST/ZEROMV
		// prediction was good enough. govpx tracks sseZeromvNormalized
		// the same way; the gate only fires under CBR (thresh_skip_golden
		// = 500 default, vp9_pickmode.c:1779). It is a no-op for Q mode,
		// but the shape is part of the libvpx-faithful
		// candidate filter. SVC's thresh_svc_skip_golden branch is not
		// surfaced (govpx is single-layer); single-layer uses the
		// non-SVC 500 default.
		if refFrame == vp9dec.GoldenFrame &&
			e.opts.RateControlModeSet &&
			e.opts.RateControlMode == RateControlCBR {
			const threshSkipGolden = 500
			if sseZeromvNormalized < threshSkipGolden {
				continue
			}
		}

		// libvpx: vp9_pickmode.c:2128 if (!(cpi->ref_frame_flags &
		//   ref_frame_to_flag(ref_frame))) continue;
		// govpx: the refMask check inside vp9InterReferenceSlot covers this.

		// libvpx: vp9_pickmode.c:2130-2147 — screen-content candidate
		// pruning. When one-pass source SAD is live, stationary SBs skip
		// non-zero motion checks and moving flat SBs skip zero-LAST.
		// Without source SAD, flat blocks skip non-zero motion checks.
		if encoder.NonrdSkipScreenContentCandidate(
			e.opts.ScreenContentMode == int8(VP9ScreenContentScreen),
			sourceSADReady, refFrame, frameMv[thisMode][refFrame],
			frameMvValid[thisMode][refFrame], sourceVariance,
			zeroTempSADSource) {
			continue
		}

		// libvpx: vp9_pickmode.c:2150 inter_mode_mask gate.
		if interModeMask&(1<<uint(thisMode)) == 0 {
			continue
		}

		// libvpx: vp9_pickmode.c:2186-2193 — skip non-zero GOLDEN candidates
		// when force_skip_low_temp_var is set (zeromv may still be visited).
		if vp9NonrdForceSkipGoldenCandidate(forceSkipLowTempVar,
			refFrame, thisMode, frameMv[thisMode][refFrame],
			frameMvValid[thisMode][refFrame]) {
			continue
		}

		// libvpx: vp9_pickmode.c:2195-2201 — skip LAST NEWMV on low-variance
		// blocks unless content is very high SAD.
		if contentState != encoder.ContentStateVeryHighSad &&
			(e.sf.ShortCircuitLowTempVar >= 2 ||
				(e.sf.ShortCircuitLowTempVar == 1 &&
					bsize == common.Block64x64)) &&
			forceSkipLowTempVar && refFrame == vp9dec.LastFrame &&
			thisMode == common.NewMv {
			continue
		}

		// libvpx: vp9_pickmode.c:2204-2228 — sf->reference_masking.
		// libvpx's ref_frame_skip_mask is populated lazily as candidates
		// are visited. govpx pre-computes pred_mv_sad above and applies
		// the same 2x threshold here. The mask is sticky across
		// subsequent (ref, mode) iterations: once ref is skipped, all
		// modes for that ref are skipped.
		frameMvZero := thisMode == common.ZeroMv ||
			(frameMvValid[thisMode][refFrame] &&
				frameMv[thisMode][refFrame] == (vp9dec.MV{}))
		if e.sf.ReferenceMasking != 0 &&
			!(frameMvZero && refFrame == vp9dec.LastFrame) {
			if maxUsableRef < vp9dec.AltrefFrame {
				if !forceSkipLowTempVar && maxUsableRef > vp9dec.LastFrame {
					other := int8(vp9dec.LastFrame)
					if refFrame == vp9dec.LastFrame {
						other = vp9dec.GoldenFrame
					}
					if refSlotValid[other] &&
						predMvSad[refFrame] > predMvSad[other]<<1 {
						refFrameSkipMask |= 1 << uint(refFrame)
					}
				}
			} else if !e.rc.isSrcFrameAltRef &&
				!(frameMvZero && refFrame == vp9dec.AltrefFrame) {
				ref1 := int8(vp9dec.GoldenFrame)
				if refFrame == vp9dec.GoldenFrame {
					ref1 = vp9dec.LastFrame
				}
				ref2 := int8(vp9dec.AltrefFrame)
				if refFrame == vp9dec.AltrefFrame {
					ref2 = vp9dec.LastFrame
				}
				if (refSlotValid[ref1] &&
					predMvSad[refFrame] > predMvSad[ref1]<<1) ||
					(refSlotValid[ref2] &&
						predMvSad[refFrame] > predMvSad[ref2]<<1) {
					refFrameSkipMask |= 1 << uint(refFrame)
				}
			}
		}

		// libvpx: vp9_pickmode.c:2227 ref_frame_skip_mask gate.
		if refFrameSkipMask&(1<<uint(refFrame)) != 0 {
			continue
		}

		// libvpx: vp9_pickmode.c:2238 set_ref_ptrs(cm, xd, ref_frame, ...).
		// govpx: stash the active reference pointer for the predictor.
		inter.ref = &e.refFrames[refSlots[refFrame]]

		// libvpx: vp9_pickmode.c:2240-2257 mode_rd_thresh + rd_less_than_thresh
		// early-exit gate.
		//
		//   mode_index = mode_idx[ref_frame][INTER_OFFSET(this_mode)];
		//   mode_rd_thresh = best_pickmode.best_mode_skip_txfm
		//                      ? rd_threshes[mode_index] << 1
		//                      : rd_threshes[mode_index];
		//   if (cpi->sf.bias_golden && ref_frame == GOLDEN_FRAME &&
		//       cpi->rc.frames_since_golden > 4)
		//     mode_rd_thresh = mode_rd_thresh << 3;
		//   if ((cpi->sf.adaptive_rd_thresh_row_mt && rd_less_than_thresh_row_mt(...))
		//    || (!cpi->sf.adaptive_rd_thresh_row_mt && rd_less_than_thresh(...)))
		//     if (frame_mv[this_mode][ref_frame].as_int != 0) continue;
		//
		// The gate skips when best_rdc.rdcost is already below the
		// scheduled threshold AND the candidate's frame_mv is non-zero.
		// frame_mv semantics at this point:
		//   - ZEROMV  ⇒ (0,0) ⇒ never skipped
		//   - NEAREST ⇒ MV returned by find_best_ref_mvs; may be (0,0)
		//   - NEAR    ⇒ MV returned by find_best_ref_mvs; may be (0,0)
		//   - NEWMV   ⇒ INVALID_MV (libvpx vp9_pickmode.c:1279)
		//               ⇒ as_int != 0 in libvpx; treat as non-zero here.
		if bsize >= common.Block8x8 {
			modeIndex := encoder.ModeIdxTable[refFrame][encoder.ModeOffsetInter(thisMode)]
			modeRdThresh := encoder.NonrdModeRDThreshold(
				e.rdThresh.Threshold(bsize, modeIndex),
				bp.bestModeSkipTxfm != 0,
				e.sf.BiasGolden != 0,
				refFrame,
				e.rc.framesSinceGolden)
			bestRd := uint64(math.MaxUint64)
			if bestSet {
				bestRd = best.score
			}
			thresholdFires := encoder.RDLessThanThresh(bestRd, modeRdThresh,
				e.vp9RDThreshFreqFact(miRow, bsize, modeIndex))
			if thresholdFires {
				// frame_mv non-zero check. For NEWMV the MV has not yet
				// been searched (search_new_mv runs below at line 2259);
				// libvpx parks it at INVALID_MV which makes as_int != 0
				// always true. NEAREST/NEAR/ZERO read the precomputed
				// frame_mv table; ZEROMV is (0,0).
				mvAsZero := false
				switch thisMode {
				case common.ZeroMv:
					mvAsZero = true
				case common.NearestMv, common.NearMv:
					if frameMvValid[thisMode][refFrame] &&
						frameMv[thisMode][refFrame] == (vp9dec.MV{}) {
						mvAsZero = true
					}
				case common.NewMv:
					// frame_mv[NEWMV] is INVALID_MV equivalent at this
					// point; gate fires (mvAsZero=false ⇒ continue).
				}
				if !mvAsZero {
					continue
				}
			}
		}

		// libvpx: vp9_pickmode.c:2401 ref_frame_cost[ref_frame] is the
		// per-ref bitcost contribution, precomputed per block above
		// (init_ref_frame_cost).
		refRate := refFrameCost[refFrame]

		// libvpx: vp9_pickmode.c:2259-2264 — search_new_mv issues
		// vp9_single_motion_search for NEWMV and returns its rate cost.
		// govpx invokes the existing pickVP9InterMvWithOptions helper, which wraps the
		// motion-search and returns the winning MV. NEAREST/NEAR/ZERO read
		// from the pre-computed frame_mv table (find_predictors-equivalent
		// populated above).
		var mv vp9dec.MV
		var refMv vp9dec.MV
		if thisMode == common.NewMv {
			var gotMv vp9dec.MV
			var ok bool
			refMvOpt := vp9dec.MV{}
			refMvValid := frameMvValid[common.NearestMv][refFrame]
			if refMvValid {
				refMvOpt = frameMv[common.NearestMv][refFrame]
			}
			mvOpts := vp9InterMvSearchOptions{
				refMv:           refMvOpt,
				refMvValid:      refMvValid,
				nonrdSubpelTree: true,
			}
			// libvpx vp9_pickmode.c:1597-1626: CBR GOLDEN/ALTREF
			// NEWMV uses vp9_int_pro_motion_estimation as a cheap gate.
			// Surviving candidates skip combined_motion_search and go
			// straight to fractional refinement from the int-pro MV.
			if refFrame > vp9dec.LastFrame && gfTemporalRef &&
				e.opts.RateControlMode == RateControlCBR {
				if bsize < common.Block16x16 {
					continue
				}
				intProMV, ok := e.vp9NonrdCBRIntProNewMV(inter,
					miRows, miCols, miRow, miCol, bsize, refFrame,
					refMvOpt, predMvSad[vp9dec.LastFrame], bestPredSad)
				if !ok {
					continue
				}
				mvOpts.seed = intProMV
				mvOpts.seedValid = true
				mvOpts.skipFullpelSearch = true
			}
			if bestSet {
				newmvModeCost := interModeCostTbl[encoder.ModeOffsetInter(common.NewMv)]
				mvOpts.nonrdPrecheck = func(fullpelMv vp9dec.MV) bool {
					rateModeMv := 0
					if interModeCostOK {
						rateModeMv = newmvModeCost
						if c, ok := nmvCostTbl.MvBitCost(fullpelMv, refMvOpt); ok {
							rateModeMv += c
						} else if mvCostFc, built := vp9InterMvCostFrameContext(inter); built {
							rateModeMv += encoder.MvBitCost(fullpelMv, refMvOpt,
								&mvCostFc.Nmvc, inter.allowHP)
						}
					}
					precheckRD := encoder.RDCost(rdmult, encoder.RDDivBits,
						rateModeMv, 0)
					return precheckRD <= best.score
				}
			}
			if !mvOpts.skipFullpelSearch {
				// libvpx vp9_pickmode.c:2046-2047 clears sb_use_mv_part for
				// SVC, speed <= 7, or leaves smaller than BLOCK_32X32. govpx's
				// non-SVC realtime lane mirrors the speed/block-size legs here.
				if speedFeatureCPUUsed > 7 &&
					bsize >= common.Block32x32 {
					if mvPart, ok := e.vp9VarPartSBMvPart(miCols, miRow, miCol); ok {
						mvOpts.seed = mvPart
						mvOpts.seedValid = true
						mvOpts.useMvPart = true
					}
				}
				if !mvOpts.useMvPart && deferLastMvPred && !lastMvPredDone &&
					refFrame == vp9dec.LastFrame && bsize >= common.Block8x8 &&
					len(src) > 0 && srcStride > 0 && x0+blockW <= srcW && y0+blockH <= srcH {
					lastMvPredDone = true
					var refBuf []byte
					var refStride, refOriginX, refOriginY, refRows int
					if rp := &predCtx.ref[vp9dec.LastFrame]; rp.valid {
						refBuf = rp.pre
						refStride = rp.preStride
						refOriginX = rp.originX
						refOriginY = rp.originY
						refRows = rp.preRows
					} else {
						inter.ref = &e.refFrames[refSlots[vp9dec.LastFrame]]
						var refOK bool
						refBuf, refStride, refOriginX, refOriginY, _, _, refOK =
							e.vp9SubpelReferencePlane(vp9dec.LastFrame, inter.ref)
						if refOK && len(refBuf) > 0 && refStride > 0 {
							refRows = len(refBuf) / refStride
						} else {
							refBuf = nil
						}
					}
					if len(refBuf) > 0 && refStride > 0 {
						var candidates [encoder.MvPredMaxCandidates]encoder.MvPredInputCandidate
						if refMvCount[vp9dec.LastFrame] >= 1 {
							candidates[0] = encoder.MvPredInputCandidate{
								MV:    refMvList[vp9dec.LastFrame][0],
								Valid: true,
							}
						}
						if refMvCount[vp9dec.LastFrame] >= 2 {
							candidates[1] = encoder.MvPredInputCandidate{
								MV:    refMvList[vp9dec.LastFrame][1],
								Valid: true,
							}
						}
						if predMv, ok := e.vp9VarPartSBPredMv(miCols, miRow, miCol, vp9dec.LastFrame); ok {
							candidates[2] = encoder.MvPredInputCandidate{
								MV:    predMv,
								Valid: true,
							}
						}
						result := encoder.MvPredScanCandidateArray(&candidates, numMvRefs,
							src, srcStride, x0, y0,
							refBuf, refStride, x0, y0, refOriginX, refOriginY, refRows,
							blockW, blockH)
						if result.BestSad != ^uint64(0) {
							predMvSad[vp9dec.LastFrame] = result.BestSad
							if result.BestIndex >= 0 &&
								result.BestIndex < len(candidates) &&
								candidates[result.BestIndex].Valid {
								mvPredSearchSeed[vp9dec.LastFrame] = candidates[result.BestIndex].MV
								mvPredSearchSeedValid[vp9dec.LastFrame] = true
							}
						}
					}
				}
				if !mvOpts.useMvPart && mvPredSearchSeedValid[refFrame] {
					mvOpts.seed = mvPredSearchSeed[refFrame]
					mvOpts.seedValid = true
				}
			}
			gotMv, _, ok = e.pickVP9InterMvWithOptions(inter, miRows, miCols,
				miRow, miCol, bsize, refFrame, mvOpts)
			if !ok {
				continue
			}
			mv = gotMv
			// libvpx vp9_pickmode.c:2302 mi->mv[0] = frame_mv[NEWMV][ref];
			// frame_mv[NEWMV] is the NEW search winner. ref_mv (for
			// inter_mode_cost) is frame_mv[NEARESTMV][ref] (libvpx
			// uses MBMI_EXT->ref_mvs[ref][0] which equals nearestmv
			// post-find_best_ref_mvs).
			frameMv[common.NewMv][refFrame] = mv
			frameMvValid[common.NewMv][refFrame] = true
			if refMvValid {
				refMv = refMvOpt
			}
		} else if thisMode == common.NearestMv || thisMode == common.NearMv {
			// libvpx: vp9_pickmode.c:2302 — mi->mv[0] is set from
			// frame_mv[this_mode][ref_frame], which find_predictors
			// filled with the nearest/near MV from the reference MV
			// stack. NEAR mode requires refCount >= 2 (frameMvValid).
			if !frameMvValid[thisMode][refFrame] {
				continue
			}
			mv = frameMv[thisMode][refFrame]
			refMv = mv
		} else {
			// ZEROMV: libvpx: vp9_pickmode.c:1280 frame_mv[ZEROMV][ref] = 0.
			mv = vp9dec.MV{}
			refMv = vp9dec.MV{}
		}

		// libvpx: vp9_pickmode.c:2269-2278 — mode_checked dedup. Walk
		// inter_mv_mode in {NEARESTMV..NEWMV}: when a prior mode for
		// the same ref has already been scored AND it has the same MV
		// as this candidate AND that MV is zero, skip this candidate.
		// This is the more permissive verbatim libvpx check vs the
		// previous narrowed bp.winner-based dedup.
		{
			skipThisMv := false
			for prior := common.NearestMv; prior <= common.NewMv; prior++ {
				if prior == thisMode {
					continue
				}
				if !modeChecked[prior][refFrame] {
					continue
				}
				if frameMv[thisMode][refFrame] == frameMv[prior][refFrame] &&
					frameMv[prior][refFrame] == (vp9dec.MV{}) {
					skipThisMv = true
					break
				}
			}
			if skipThisMv {
				continue
			}
		}

		// libvpx: vp9_pickmode.c:2284-2293 — refresh pred_mv_sad[LAST]
		// after the NEWMV search. CRITICAL ORDERING: libvpx runs this BEFORE
		// the duplicate-NEARESTMV `continue` at vp9_pickmode.c:2296-2299. When
		// the LAST/NEWMV search resolves to the same MV as NEARESTMV that
		// candidate is later pruned as a duplicate, but libvpx has already
		// committed x->pred_mv_sad[LAST_FRAME] = best_pred_sad from the inline
		// SAD at the NEWMV winner. Performing this update only after the
		// duplicate-NEAREST continue (the prior govpx order) loses the
		// refresh, leaving pred_mv_sad[LAST] at the stale vp9_mv_pred value;
		// that flips the GOLDEN reference_masking 2x gate
		// (vp9_pickmode.c:2212, pred_mv_sad[GOLDEN] > pred_mv_sad[LAST] << 1)
		// for subsequent GOLDEN non-zero-MV candidates, spuriously keeping
		// GOLDEN NEAREST/NEAR/NEW in the candidate set.
		if useGoldenNonzeromv && thisMode == common.NewMv &&
			refFrame == vp9dec.LastFrame {
			if sad, ok := e.vp9NonrdCtxPredMVSAD(predCtx, inter, miRow, miCol,
				bsize, refFrame, mv); ok {
				predMvSad[vp9dec.LastFrame] = sad
				bestPredSad = sad
			}
		}

		// libvpx: vp9_pickmode.c:2296-2299 — duplicate-NEARESTMV dedup.
		//   if (this_mode != NEARESTMV && !comp_pred &&
		//       frame_mv[this_mode][ref_frame].as_int ==
		//           frame_mv[NEARESTMV][ref_frame].as_int)
		//     continue;
		// Verbatim port using the pre-computed frame_mv table. Runs AFTER the
		// pred_mv_sad[LAST] refresh above so the NEWMV SAD is committed first.
		if thisMode != common.NearestMv && frameMvValid[common.NearestMv][refFrame] {
			if mv == frameMv[common.NearestMv][refFrame] {
				continue
			}
		}

		if usePredBufferPool {
			if thisModePredIdx < 0 {
				thisModePredIdx = 3
			} else {
				thisModePredIdx = vp9NonrdGetPredBuffer(&predBuffers)
				if thisModePredIdx < 0 {
					continue
				}
			}
		}

		// libvpx: vp9_pickmode.c:2318-2330 — pred_filter_search. When the
		// MV has subpel bits and pred_filter_search is on, libvpx runs
		// search_filter_ref which sweeps {EIGHTTAP, EIGHTTAP_SMOOTH}
		// (filter_end = EIGHTTAP_SMOOTH; EIGHTTAP_SHARP is NOT evaluated in
		// the realtime path). The ref gate is LAST_FRAME, OR GOLDEN_FRAME
		// when !force_mv_inter_layer && (use_svc || rc_mode == VPX_VBR):
		//
		//   if ((this_mode == NEWMV || filter_ref == SWITCHABLE) &&
		//       pred_filter_search &&
		//       (ref_frame == LAST_FRAME ||
		//        (ref_frame == GOLDEN_FRAME && !force_mv_inter_layer &&
		//         (cpi->use_svc || cpi->oxcf.rc_mode == VPX_VBR))) &&
		//       (((mi->mv[0].as_mv.row | mi->mv[0].as_mv.col) & 0x07) != 0))
		//
		// govpx is single-layer (use_svc == 0, force_mv_inter_layer == 0),
		// so the GOLDEN leg reduces to rc_mode == VPX_VBR. Otherwise libvpx
		// locks to filter = (filter_ref == SWITCHABLE) ? EIGHTTAP : filter_ref.
		//
		// libvpx: vp9_pickmode.c:1523-1525 search_filter_ref filter loop.
		// libvpx: vp9_pickmode.c:2330 mi->interp_filter fallback.
		filterSweepRefOK := refFrame == vp9dec.LastFrame ||
			(refFrame == vp9dec.GoldenFrame &&
				e.opts.RateControlModeSet &&
				e.opts.RateControlMode == RateControlVBR)
		var filters []vp9dec.InterpFilter
		switch {
		case predFilterSearch && filterSweepRefOK &&
			(thisMode == common.NewMv || filterRef == vp9dec.InterpSwitchable) &&
			vp9MvHasSubpel(mv):
			filters = vp9NonrdSwitchableInterpFilterOrder[:]
		case filterRef == vp9dec.InterpSwitchable:
			filters = vp9EighttapInterpFilterOrder[:]
		default:
			switch filterRef {
			case vp9dec.InterpEighttap:
				filters = vp9EighttapInterpFilterOrder[:]
			case vp9dec.InterpEighttapSmooth:
				filters = vp9SmoothInterpFilterOrder[:]
			case vp9dec.InterpEighttapSharp:
				filters = vp9SharpInterpFilterOrder[:]
			case vp9dec.InterpBilinear:
				filters = vp9BilinearInterpFilterOrder[:]
			default:
				filters = vp9EighttapInterpFilterOrder[:]
			}
		}

		// libvpx vp9_pickmode.c:1499-1575 search_filter_ref — when multiple
		// switchable filters are evaluated, libvpx picks the winner from
		// RDCOST(model_rd rate + switchable filter cost, model_rd dist)
		// alone. block_yrd, the skip-vs-non-skip compare, encode_breakout,
		// and the outer rate finalize all run once afterward on the winner.
		var (
			searchFilterPick   bool
			searchVarY         uint64
			searchSSEY         uint64
			searchRateY        int
			searchDistY        int64
			searchSkipTxfm     encoder.SkipTxfmFlag
			searchMrdTxSize    common.TxSize
			searchEarlyTerm    bool
			searchUVOKU        bool
			searchUVOKV        bool
			searchVarU         uint64
			searchSSEU         uint64
			searchVarV         uint64
			searchSSEV         uint64
			searchNeedsRebuild bool
			searchPred         []byte
			searchPredStride   int
		)
		if len(filters) > 1 {
			bestFilterCost := uint64(math.MaxUint64)
			var searchFilter vp9dec.InterpFilter
			searchLastFilter := filters[len(filters)-1]
			searchOK := false
			searchEarlyTermSticky := false
			evalPred := e.blockScratch[:compactPredLen]
			evalPredStride := compactPredW
			evalPredIdx := -1
			sparePred := e.nonrdFilterPredScratch[:compactPredLen]
			if usePredBufferPool {
				evalPredIdx = thisModePredIdx
				evalPred = predBuffers[evalPredIdx].data
				evalPredStride = predBuffers[evalPredIdx].stride
			}
			for _, filter := range filters {
				filterEarlyTerm := searchEarlyTermSticky
				filterUVOKU := false
				filterUVOKV := false
				var filterVarU, filterSSEU, filterVarV, filterSSEV uint64
				varY, sseY, ok := e.vp9NonrdPredictVarianceSSETo(predCtx,
					inter, miRows,
					miCols, miRow, miCol, bsize, thisMode, refFrame, mv, filter,
					evalPred, evalPredStride)
				if !ok {
					continue
				}
				largeValid := false
				var rateY int
				var distY int64
				var skipTxfm encoder.SkipTxfmFlag
				var mrdTxSize common.TxSize
				if useModelYrdLarge {
					large := encoder.ModelRdForSbYLarge(encoder.ModelRdForSbYLargeArgs{
						BSize:             bsize,
						Dequant:           dequantY,
						Src:               src,
						SrcStride:         srcStride,
						SrcX:              x0,
						SrcY:              y0,
						Pred:              evalPred,
						PredStride:        evalPredStride,
						PredX:             0,
						PredY:             0,
						TxMode:            frameTxMode,
						SourceVariance:    uint64(sourceVariance),
						SegmentID:         segID,
						CyclicRefreshAQ:   e.opts.AQMode == VP9AQCyclicRefresh,
						ScreenContent:     e.opts.ScreenContentMode == int8(VP9ScreenContentScreen),
						ZeroTempSADSource: zeroTempSADSource,
						Speed:             speedFeatureCPUUsed,
						Width:             e.opts.Width,
						Height:            e.opts.Height,
					})
					if large.Valid {
						largeValid = true
						rateY = large.Rate
						distY = large.Dist
						varY = large.VarY
						sseY = large.SSEY
						skipTxfm = large.SkipTxfm
						mrdTxSize = large.TxSize
						if large.SkipTxfm == encoder.SkipTxfmAcDc {
							// libvpx vp9_pickmode.c:578-605 — the UV skip
							// test builds/evaluates U first and `break`s
							// before touching V when U is not skippable,
							// so the V predictor is built lazily.
							uvBsize := vp9dec.GetPlaneBlockSize(bsize, &e.planes[1])
							uvTxSize := vp9dec.GetUvTxSize(bsize, large.TxSize,
								&e.planes[1])
							filterVarU, filterSSEU, filterUVOKU =
								e.vp9NonrdCtxUVVariancePlaneSSE(predCtx,
									inter, miRows,
									miCols, miRow, miCol, bsize, thisMode,
									refFrame, mv, filter, 1)
							if filterUVOKU &&
								encoder.ModelRdForSbYLargeEarlyTermPlane(
									uvBsize, uvTxSize, dequantU,
									filterVarU, filterSSEU) {
								filterVarV, filterSSEV, filterUVOKV =
									e.vp9NonrdCtxUVVariancePlaneSSE(predCtx,
										inter, miRows,
										miCols, miRow, miCol, bsize, thisMode,
										refFrame, mv, filter, 2)
								if filterUVOKV {
									filterEarlyTerm = encoder.ModelRdForSbYLargeEarlyTermPlane(
										uvBsize, uvTxSize, dequantV,
										filterVarV, filterSSEV)
									if filterEarlyTerm {
										searchEarlyTermSticky = true
									}
								}
							}
						}
					}
				}
				if !largeValid {
					rateY, distY, skipTxfm, mrdTxSize = encoder.ModelRdForSbY(encoder.ModelRdForSbYArgs{
						BSize:           bsize,
						QIndex:          segQIndex,
						Dequant:         dequantY,
						VarY:            varY,
						SSEY:            sseY,
						TxMode:          frameTxMode,
						SourceVariance:  uint64(sourceVariance),
						SegmentID:       segID,
						CyclicRefreshAQ: e.opts.AQMode == VP9AQCyclicRefresh,
						ScreenContent:   e.opts.ScreenContentMode == int8(VP9ScreenContentScreen),
					})
				}
				filterEarlyTerm = searchEarlyTermSticky
				interpFilterCost := 0
				if vp9MvHasSubpel(mv) {
					interpFilterCost = interpFilterRateCost[filter]
				}
				filterCost := encoder.RDCost(rdmult, encoder.RDDivBits,
					rateY+interpFilterCost, uint64(distY))
				if !searchOK || filterCost < bestFilterCost {
					searchOK = true
					bestFilterCost = filterCost
					searchFilter = filter
					searchVarY = varY
					searchSSEY = sseY
					searchRateY = rateY
					searchDistY = distY
					searchSkipTxfm = skipTxfm
					searchMrdTxSize = mrdTxSize
					searchEarlyTerm = filterEarlyTerm
					searchUVOKU = filterUVOKU
					searchUVOKV = filterUVOKV
					searchVarU = filterVarU
					searchSSEU = filterSSEU
					searchVarV = filterVarV
					searchSSEV = filterSSEV
					// libvpx vp9_pickmode.c:1550-1565: the candidate adopts
					// current_pred when a filter wins, then a free tmp buffer
					// becomes the destination for the next filter.
					searchPred = evalPred
					searchPredStride = evalPredStride
					if usePredBufferPool && thisModePredIdx != evalPredIdx {
						vp9NonrdFreePredBuffer(&predBuffers, thisModePredIdx)
						thisModePredIdx = evalPredIdx
					}
					if filter != searchLastFilter {
						if usePredBufferPool {
							evalPredIdx = vp9NonrdGetPredBuffer(&predBuffers)
							if evalPredIdx < 0 {
								searchOK = false
								break
							}
							evalPred = predBuffers[evalPredIdx].data
							evalPredStride = predBuffers[evalPredIdx].stride
						} else {
							evalPred, sparePred = sparePred, evalPred
						}
					}
				}
			}
			if usePredBufferPool && evalPredIdx >= 0 &&
				thisModePredIdx != evalPredIdx {
				vp9NonrdFreePredBuffer(&predBuffers, evalPredIdx)
			}
			if !searchOK {
				if usePredBufferPool {
					vp9NonrdFreePredBuffer(&predBuffers, thisModePredIdx)
				}
				continue
			}
			filters = []vp9dec.InterpFilter{searchFilter}
			searchFilterPick = true
			searchNeedsRebuild = searchFilter != searchLastFilter
		}

		// libvpx: vp9_pickmode.c:2318-2410. Filter candidates are scored
		// through model_rd_for_sb_y and the block_yrd refinement below, so
		// interpolation-filter selection uses the same quantizer-aware RD
		// surface as the final mode decision.
		// Per-candidate inner: evaluate distortion and rate.
		scoredThisMode := false
		for _, filter := range filters {
			var cand vp9InterModeDecision
			var varY, sseY uint64
			var rateY int
			var distY int64
			var modelSkipTxfm encoder.SkipTxfmFlag
			var mrdTxSize common.TxSize
			var uvVarU, uvSSEU, uvVarV, uvSSEV uint64
			var currentPred []byte
			currentPredStride := compactPredW
			// Per-plane chroma predictor/variance state, mirroring libvpx's
			// flag_preduv_computed[2] (vp9_pickmode.c:2059): each chroma
			// plane is built at most once per candidate and only when a
			// consumer actually needs it.
			uvOKU := false
			uvOKV := false
			thisEarlyTerm := false
			var ok bool
			if searchFilterPick {
				varY = searchVarY
				sseY = searchSSEY
				rateY = searchRateY
				distY = searchDistY
				modelSkipTxfm = searchSkipTxfm
				mrdTxSize = searchMrdTxSize
				thisEarlyTerm = searchEarlyTerm
				if searchUVOKU {
					uvVarU = searchVarU
					uvSSEU = searchSSEU
					uvOKU = true
				}
				if searchUVOKV {
					uvVarV = searchVarV
					uvSSEV = searchSSEV
					uvOKV = true
				}
				if len(searchPred) != 0 {
					currentPred = searchPred
					currentPredStride = searchPredStride
					ok = true
				} else if searchNeedsRebuild {
					if reuseInterPred {
						// libvpx search_filter_ref with reuse_inter_pred
						// keeps the winning filter's PRED_BUFFER and points
						// pd->dst at it (vp9_pickmode.c:1577-1580) — no
						// re-prediction. The winner's rect was captured at
						// its new-best commit in the sweep above; restore
						// it instead of re-running the convolve.
						currentPred = e.nonrdFilterPredScratch[:compactPredLen]
						ok = true
					} else {
						_, _, ok = e.vp9NonrdPredictVarianceSSETo(predCtx,
							inter, miRows,
							miCols, miRow, miCol, bsize, thisMode, refFrame,
							mv, filter,
							e.blockScratch[:compactPredLen], compactPredW)
						if ok {
							currentPred = e.blockScratch[:compactPredLen]
						}
					}
				} else {
					// libvpx search_filter_ref only rebuilds when best_filter
					// is before filter_end; otherwise the winning predictor is
					// already the last predictor written into dst.
					currentPred = e.blockScratch[:compactPredLen]
					ok = true
				}
				searchFilterPick = false
			} else {
				// libvpx vp9_pickmode.c:2336 vp9_build_inter_predictors_sby +
				// vp9_pickmode.c:2346 model_rd_for_sb_y.
				if usePredBufferPool {
					buf := &predBuffers[thisModePredIdx]
					varY, sseY, ok = e.vp9NonrdPredictVarianceSSETo(predCtx,
						inter, miRows,
						miCols, miRow, miCol, bsize, thisMode, refFrame, mv, filter,
						buf.data, buf.stride)
					currentPred = buf.data
					currentPredStride = buf.stride
				} else {
					varY, sseY, currentPred, currentPredStride, ok = e.vp9NonrdPredictVarianceSSEDirect(predCtx,
						inter, miRows,
						miCols, miRow, miCol, bsize, thisMode, refFrame, mv, filter,
						e.blockScratch[:compactPredLen], compactPredW)
				}
				if !ok {
					continue
				}
				largeValid := false
				if useModelYrdLarge {
					large := encoder.ModelRdForSbYLarge(encoder.ModelRdForSbYLargeArgs{
						BSize:             bsize,
						Dequant:           dequantY,
						Src:               src,
						SrcStride:         srcStride,
						SrcX:              x0,
						SrcY:              y0,
						Pred:              currentPred,
						PredStride:        currentPredStride,
						PredX:             0,
						PredY:             0,
						TxMode:            frameTxMode,
						SourceVariance:    uint64(sourceVariance),
						SegmentID:         segID,
						CyclicRefreshAQ:   e.opts.AQMode == VP9AQCyclicRefresh,
						ScreenContent:     e.opts.ScreenContentMode == int8(VP9ScreenContentScreen),
						ZeroTempSADSource: zeroTempSADSource,
						Speed:             speedFeatureCPUUsed,
						Width:             e.opts.Width,
						Height:            e.opts.Height,
					})
					if large.Valid {
						largeValid = true
						rateY = large.Rate
						distY = large.Dist
						varY = large.VarY
						sseY = large.SSEY
						modelSkipTxfm = large.SkipTxfm
						mrdTxSize = large.TxSize
						if large.SkipTxfm == encoder.SkipTxfmAcDc {
							// libvpx vp9_pickmode.c:578-605 — the UV skip
							// test builds/evaluates U first and `break`s
							// before touching V when U is not skippable,
							// so the V predictor is built lazily.
							uvBsize := vp9dec.GetPlaneBlockSize(bsize,
								&e.planes[1])
							uvTxSize := vp9dec.GetUvTxSize(bsize,
								large.TxSize, &e.planes[1])
							uvVarU, uvSSEU, uvOKU =
								e.vp9NonrdCtxUVVariancePlaneSSE(predCtx,
									inter, miRows,
									miCols, miRow, miCol, bsize, thisMode,
									refFrame, mv, filter, 1)
							if uvOKU &&
								encoder.ModelRdForSbYLargeEarlyTermPlane(
									uvBsize, uvTxSize, dequantU,
									uvVarU, uvSSEU) {
								uvVarV, uvSSEV, uvOKV =
									e.vp9NonrdCtxUVVariancePlaneSSE(predCtx,
										inter, miRows,
										miCols, miRow, miCol, bsize, thisMode,
										refFrame, mv, filter, 2)
								if uvOKV {
									thisEarlyTerm = encoder.ModelRdForSbYLargeEarlyTermPlane(
										uvBsize, uvTxSize, dequantV,
										uvVarV, uvSSEV)
								}
							}
						}
					}
				}
				if !largeValid {
					rateY, distY, modelSkipTxfm, mrdTxSize = encoder.ModelRdForSbY(encoder.ModelRdForSbYArgs{
						BSize:           bsize,
						QIndex:          segQIndex,
						Dequant:         dequantY,
						VarY:            varY,
						SSEY:            sseY,
						TxMode:          frameTxMode,
						SourceVariance:  uint64(sourceVariance),
						SegmentID:       segID,
						CyclicRefreshAQ: e.opts.AQMode == VP9AQCyclicRefresh,
						ScreenContent:   e.opts.ScreenContentMode == int8(VP9ScreenContentScreen),
					})
				}
			}
			if !ok {
				continue
			}
			scoredThisMode = true

			// libvpx: vp9_pickmode.c:2349-2354 — save normalised sse
			// for (LAST, ZEROMV). The shift is log2 of the total
			// pixel count (b_width_log2 + b_height_log2), matching
			// the libvpx formula. Read by the CBR GOLDEN_FRAME skip
			// gate at vp9_pickmode.c:2123-2126 — currently a no-op
			// for non-CBR seeds, but the value is part of the
			// picker's verbatim state.
			if refFrame == vp9dec.LastFrame &&
				frameMv[thisMode][refFrame] == (vp9dec.MV{}) {
				sseZeromvNormalized = encoder.NonrdNormalizeSSE(sseY, bsize)
			}

			// libvpx: vp9_pickmode.c:2355 if (sse_y < best_sse_sofar)
			//   best_sse_sofar = sse_y;
			if sseY < bestSseSoFar {
				bestSseSoFar = sseY
			}

			// libvpx vp9_pickmode.c:2358-2374 — when block_yrd runs
			// (rd_computed=1 from the model_rd call above, and
			// !use_simple_block_yrd or bsize >= 32x32), it overwrites
			// (rate_y, dist_y) with the Hadamard + quantize_fp + SATD
			// refinement and sets this_sse from the model_rd sse_y
			// value. govpx mirrors:
			//
			//   - For (use_simple_block_yrd && bsize < BLOCK_32X32):
			//     libvpx skips block_yrd via the early-return at
			//     vp9_pickmode.c:747-759 (rd_computed=1 path); govpx
			//     keeps the model_rd (rate, dist) tuple unchanged and
			//     the skip-comparison runs against sse_y << 4.
			//
			//   - For (!use_simple_block_yrd || bsize >= BLOCK_32X32):
			//     encoder.BlockYrd is called with tx_size =
			//     min(mrdTxSize, TX_16X16) (vp9_pickmode.c:2361). The
			//     result.rate/result.dist replace (rateY, distY); the
			//     skip comparison runs against result.sse (which is
			//     sse_y << 4, same scaling).
			thisSse := sseY << 4
			finalRate := rateY
			finalDist := uint64(distY)
			blockYrdFired := false
			skipTxfm := modelSkipTxfm
			runBlockYrd := !useSimpleBlockYrd || (bsize >= common.Block32x32 && speedFeatureCPUUsed < 8)
			if runBlockYrd && !thisEarlyTerm {
				txClamp := min(mrdTxSize, common.Tx16x16)
				// libvpx block_yrd does the prediction-build via
				// vp9_build_inter_predictors_sby just above (line
				// 2336); govpx's vp9InterPredictionVarianceSSE call above
				// built the same luma predictor into blockScratch. The
				// kernel reads src and that compact predictor directly.
				if len(src) > 0 && len(currentPred) > 0 && srcStride > 0 {
					// libvpx uses bw/bh from num_4x4_w/h (the full
					// block extent, not the visible window) for the
					// src_diff stride. govpx mirrors; the visible-
					// clamp happens via maxBlocksWide / maxBlocksHigh
					// inside block_yrd at the tx-unit loop, but for
					// realtime BLOCK_32X32+ candidates the picker only
					// commits a candidate whose visible window equals
					// the full block (encoder.VisibleInterScoreBlock check
					// inside vp9InterPredictionVarianceSSE), so the
					// edge clamp is a no-op here.
					byrd := encoder.BlockYrd(src, srcStride, x0, y0,
						currentPred, currentPredStride, 0, 0,
						blockW, blockH, txClamp, dequantY, sseY,
						e.vp9BlockCoeffScratch().blockYrd[:])
					if byrd.Valid {
						thisSse = uint64(byrd.SSE)
						if byrd.Skippable {
							// libvpx vp9_pickmode.c:2363-2364 —
							// is_skippable forces rate = skip-bit
							// cost (added below) and dist = sse;
							// the post-compare is then skipped.
							finalRate = 0
							finalDist = uint64(byrd.SSE)
							blockYrdFired = true
							skipTxfm = encoder.SkipTxfmAcDc
						} else {
							// libvpx vp9_pickmode.c:2365-2374 — the
							// non-skippable branch runs the RDCOST
							// compare with block_yrd's refined (rate,
							// dist) and the model_rd-derived sseY.
							finalRate = byrd.Rate
							finalDist = uint64(byrd.Dist)
							skipTxfm = encoder.SkipTxfmNone
							// blockYrdFired stays false: the RDCOST
							// compare below still runs.
						}
					}
				}
			}
			// libvpx vp9_pickmode.c:2366-2374 — skip-vs-non-skip RDCOST
			// comparison. When use_simple_block_yrd is set and bsize
			// is small, block_yrd returns sse=INT_MAX which makes the
			// skip branch unreachable; govpx mirrors by skipping the
			// compare. When encoder.BlockYrd fired with skippable=true the
			// is_skippable branch already locked finalRate/finalDist
			// to the skip override (rate=0, dist=sse) — leave the
			// post-compare alone.
			// useSkipCheck mirrors libvpx vp9_pickmode.c:2365-2374. The
			// post-compare runs when block_yrd produced a non-skippable
			// refinement (or was bypassed by use_simple_block_yrd / no
			// kernel run). When block_yrd reported skippable=true the
			// is_skippable branch already set finalRate=0, finalDist=sse
			// — the post-compare is skipped (blockYrdFired guard).
			//
			// libvpx's compare is verbatim:
			//
			//   if (RDCOST(rdmult, rddiv, this_rdc.rate, this_rdc.dist) <
			//       RDCOST(rdmult, rddiv, 0, this_sse)) { ... } else { ... }
			//
			// NOTE the non-skip side is RDCOST(this_rdc.rate, dist) with NO
			// skip-bit-off added, and the skip side is RDCOST(0, this_sse)
			// with NO skip-bit-on added. The chosen skip-bit cost is
			// appended AFTER the compare (libvpx vp9_pickmode.c:2368 or
			// :2370). govpx previously biased the compare by adding
			// skipBitOff / skipBitOn into the two sides, which shifted the
			// skip-vs-non-skip break-even point by (skipBitOff -
			// skipBitOn) * rdmult — a context-dependent over/under-skip.
			useSkipCheck := !blockYrdFired && !useSimpleBlockYrd && !thisEarlyTerm
			isSkip := blockYrdFired || thisEarlyTerm
			if useSkipCheck {
				rdNonSkip := encoder.RDCost(rdmult, encoder.RDDivBits,
					finalRate, finalDist)
				rdSkip := encoder.RDCost(rdmult, encoder.RDDivBits,
					0, thisSse)
				if rdSkip < rdNonSkip {
					// libvpx: this_rdc.rate = vp9_cost_bit(skip_prob, 1);
					//         this_rdc.dist = this_sse;
					finalRate = 0
					finalDist = thisSse
					isSkip = true
					skipTxfm = encoder.SkipTxfmAcDc
				}
			}

			// libvpx vp9_pickmode.c:2388-2402 — color-sensitive SBs add
			// chroma model RD to inter candidates before the final mode/ref
			// rate terms. The color_sensitivity flags come from
			// choose_partitioning's chroma_check prepass. Only the
			// sensitive plane(s) not already predicted for this candidate
			// are built, mirroring the per-plane
			// vp9_build_inter_predictors_sbp + flag_preduv_computed gating
			// at vp9_pickmode.c:2392-2398.
			if !thisEarlyTerm && speedFeatureCPUUsed < 8 && colorSensitivityOK &&
				(colorSensitivity[0] || colorSensitivity[1]) {
				uvAddOK := true
				if colorSensitivity[0] && !uvOKU {
					uvVarU, uvSSEU, uvOKU = e.vp9NonrdCtxUVVariancePlaneSSE(
						predCtx, inter, miRows, miCols, miRow, miCol, bsize,
						thisMode, refFrame, mv, filter, 1)
					uvAddOK = uvOKU
				}
				if uvAddOK && colorSensitivity[1] && !uvOKV {
					uvVarV, uvSSEV, uvOKV = e.vp9NonrdCtxUVVariancePlaneSSE(
						predCtx, inter, miRows, miCols, miRow, miCol, bsize,
						thisMode, refFrame, mv, filter, 2)
					uvAddOK = uvOKV
				}
				uvBsize := vp9dec.GetPlaneBlockSize(bsize, &e.planes[1])
				if uvAddOK && uvBsize < common.BlockSizes {
					uvRate, uvDist, totalVar, totalSSE := encoder.ModelRdForSbUV(
						encoder.ModelRdForSbUVArgs{
							BSize:     uvBsize,
							Sensitive: colorSensitivity,
							Var:       [2]uint64{uvVarU, uvVarV},
							SSE:       [2]uint64{uvSSEU, uvSSEV},
							Dequant:   [2][2]int16{dequantU, dequantV},
							VarY:      varY,
							SSEY:      sseY,
						})
					finalRate += uvRate
					finalDist += uint64(uvDist)
					varY = totalVar
					sseY = totalSSE
				}
			}

			// libvpx vp9_pickmode.c:2405-2410 — finalize the
			// (rate, dist) tuple by adding rate_mv + inter_mode_cost
			// + ref_frame_cost + the chosen skip bit.
			// libvpx vp9_pickmode.c:2405-2407 — rate_mv plus
			// inter_mode_cost[ctx][INTER_OFFSET(mode)], both table reads
			// against the per-frame cost tables. The tree-walk fallback
			// only covers diffs outside the NmvCostTable range.
			interModeBitCost := 0
			if interModeCostOK {
				interModeBitCost = interModeCostTbl[encoder.ModeOffsetInter(thisMode)]
				if thisMode == common.NewMv {
					if c, ok := nmvCostTbl.MvBitCost(mv, refMv); ok {
						interModeBitCost += c
					} else if mvCostFc, built := vp9InterMvCostFrameContext(inter); built {
						interModeBitCost += encoder.MvBitCost(mv, refMv,
							&mvCostFc.Nmvc, inter.allowHP)
					}
				}
			}
			interpFilterCost := 0
			if vp9MvHasSubpel(mv) {
				interpFilterCost = interpFilterRateCost[filter]
			}
			rate := refRate + interModeBitCost + interpFilterCost + finalRate
			if isSkip {
				rate += skipBitOn
			} else {
				rate += skipBitOff
			}

			// libvpx vp9_pickmode.c:2425-2435 — encode_breakout_test
			// override. Fires only when allow_encode_breakout, not
			// lossless, encode_breakout > 0, and motion-low. When
			// encode_breakout is zero, the gate falls through unless
			// var==0 && sse==0 (a true near-perfect prediction).
			//
			// The chroma predictors/variance are built lazily, only after
			// the Y skip condition passes: libvpx encode_breakout_test only
			// reaches vp9_build_inter_predictors_sbuv + the UV vf calls
			// inside the `if (var <= thresh_ac && ...)` body
			// (vp9_pickmode.c:996-1012). Computing them eagerly here ran
			// the chroma inter predictor for every scored candidate.
			if allowEncodeBreakout && (encodeBreakout > 0 ||
				(varY == 0 && sseY == 0)) {
				passY, threshAcUv, threshDcUv := encoder.EncodeBreakoutTestY(
					bsize, dequantY, mv.Row, mv.Col, varY, sseY,
					encodeBreakout, false)
				if passY && !(uvOKU && uvOKV) {
					// libvpx encode_breakout_test rebuilds BOTH chroma
					// planes via vp9_build_inter_predictors_sbuv when
					// either flag_preduv_computed entry is unset
					// (vp9_pickmode.c:1008-1012).
					if vU, sU, vV, sV, okUV := e.vp9NonrdCtxUVVarianceSSE(predCtx, inter,
						miRows, miCols, miRow, miCol, bsize, thisMode,
						refFrame, mv, filter); okUV {
						uvVarU, uvSSEU, uvVarV, uvSSEV = vU, sU, vV, sV
						uvOKU, uvOKV = true, true
					}
				}
				if passY && uvOKU && uvOKV {
					fired, ebDist, _ := encoder.EncodeBreakoutTestUV(
						threshAcUv, threshDcUv, sseY,
						uvVarU, uvSSEU, uvVarV, uvSSEV, interModeBitCost)
					if fired {
						// libvpx vp9_pickmode.c:1029-1030 (inside
						// encode_breakout_test) +:2431 (callsite):
						//   *rate = inter_mode_cost[ctx][INTER_OFFSET(mode)];
						//   *dist = sse << 4;
						//   this_rdc.rate += rate_mv;
						//
						// rate_mv is already folded into govpx's
						// interModeBitCost for NEWMV (zero otherwise);
						// inter_mode_cost is the mode-context bit cost
						// inside that helper too. NO ref_frame_cost is
						// added: libvpx's encode_breakout-fired branch
						// emits the block with x->skip=1 and writes only
						// inter_mode + rate_mv. The "rate += skip_bit(1)"
						// add is intentionally commented out at libvpx
						// vp9_pickmode.c:1033.
						rate = interModeBitCost
						finalDist = uint64(ebDist)
						// libvpx: vp9_pickmode.c:1026 x->skip = 1;
						// Surface the firing through the outer-loop
						// state so the early-break at
						// vp9_pickmode.c:2478-2480 can fire.
						xSkip = true
					}
				}
			}

			// libvpx vp9_pickmode.c:2410 — this_rdc.rdcost = RDCOST(...).
			score := encoder.RDCost(rdmult, encoder.RDDivBits,
				rate, finalDist)
			if encoder.NonrdScreenZeroLastBias(
				e.opts.ScreenContentMode == int8(VP9ScreenContentScreen),
				sceneChangeDetected, highNumBlocksWithMotion, refFrame, mv,
				sourceVariance, sseY) {
				score <<= 2
			}
			// libvpx vp9_pickmode.c:2414-2422 — vp9_NEWMV_diff_bias.
			// Gated on (rc_mode == VPX_CBR && speed >= 5 && content
			// != VP9E_CONTENT_SCREEN). govpx mirrors the gate at the
			// call site; the bias adjusts this_rdc.rdcost in place.
			//
			// libvpx vp9_pickmode.c:2415:
			//   if (cpi->oxcf.rc_mode == VPX_CBR && cpi->oxcf.speed >= 5 &&
			//       cpi->oxcf.content != VP9E_CONTENT_SCREEN)
			//     vp9_NEWMV_diff_bias(...);
			if e.opts.RateControlModeSet &&
				e.opts.RateControlMode == RateControlCBR &&
				speedFeatureCPUUsed >= 5 &&
				e.opts.ScreenContentMode != int8(VP9ScreenContentScreen) {
				if !lowvarHighsumdiffSet {
					if sourceSADReady {
						lowvarHighsumdiff =
							encoder.NewmvDiffBiasLowvarInput(contentState)
					} else if stats, ok := e.vp9AvgSourceSADStats(inter.img,
						miCols, miRow, miCol); ok {
						lowvarHighsumdiff =
							encoder.NewmvDiffBiasLowvarInput(stats.ContentState)
					}
					lowvarHighsumdiffSet = true
				}
				biased := encoder.NewmvDiffBias(thisMode, score, bsize,
					int(mv.Row), int(mv.Col),
					above, left,
					refFrame == vp9dec.LastFrame,
					noiseEnabled, noiseAtLeastMedium, lowvarHighsumdiff, false)
				score = biased.RDCost
			}

			cand = vp9InterModeDecision{
				refFrame:       refFrame,
				secondRefFrame: vp9dec.NoRefFrame,
				refSlot:        refSlots[refFrame],
				mode:           thisMode,
				mv:             [2]vp9dec.MV{mv},
				interpFilter:   filter,
				txSize:         mrdTxSize,
				rate:           rate,
				distortion:     finalDist,
				score:          score,
				skip:           isSkip || xSkip,
				skipTxfm:       skipTxfm,
			}

			// libvpx: vp9_pickmode.c:2460 if (this_rdc.rdcost <
			//   best_rdc.rdcost || x->skip) {
			//     best_rdc = this_rdc;
			//     best_early_term = this_early_term;
			//     ...
			//   }
			// Strict `<` mirrors libvpx; the previous govpx tie-break on
			// (score == best.score && cand.rate < best.rate) was a govpx
			// invention and could swap a libvpx-equivalent loser in on
			// rate parity. Drop the tie-break so candidate ordering
			// matches libvpx's first-seen-wins semantics. The `|| xSkip`
			// disjunct lets an encode_breakout-fired candidate win
			// unconditionally — same as libvpx's `|| x->skip`.
			if !bestSet || cand.score < best.score || xSkip {
				best = cand
				bestSet = true
				bp.bestMode = cand.mode
				bp.bestRefFrame = cand.refFrame
				bp.bestSecondRefFrame = vp9dec.NoRefFrame
				bp.bestPredFilter = cand.interpFilter
				bp.bestTxSize = cand.txSize
				bp.bestModeSkipTxfm = uint8(cand.skipTxfm)
				// libvpx: vp9_pickmode.c:2462 best_early_term =
				// this_early_term.
				bestEarlyTerm = thisEarlyTerm
				if usePredBufferPool {
					// libvpx vp9_pickmode.c:2470-2472: release the old
					// winner and transfer this candidate's buffer to best_pred.
					vp9NonrdFreePredBuffer(&predBuffers, bestModePredIdx)
					bestModePredIdx = thisModePredIdx
				}
			} else if usePredBufferPool {
				vp9NonrdFreePredBuffer(&predBuffers, thisModePredIdx)
			}
		}
		if usePredBufferPool && !scoredThisMode {
			vp9NonrdFreePredBuffer(&predBuffers, thisModePredIdx)
		}

		// libvpx: vp9_pickmode.c:2458 mode_checked[this_mode][ref_frame] = 1.
		// Tracks per-(mode, ref) that a candidate has been scored so the
		// dedup at 2269-2278 can skip duplicate-MV candidates on subsequent
		// iterations. Only mark when at least one filter sweep completed;
		// libvpx never reaches mode_checked on early-continue paths.
		if scoredThisMode {
			modeChecked[thisMode][refFrame] = true
		}

		// libvpx: vp9_pickmode.c:2478-2480 — encode_breakout / x->skip
		// early-break. Once a candidate fired encode_breakout_test (x->skip
		// = 1), libvpx breaks out of the candidate loop UNLESS the SVC
		// force_test_gf_zeromv flag is asserted AND GOLDEN/ZEROMV hasn't
		// been scored yet. For non-SVC encodes (govpx single-layer),
		// force_test_gf_zeromv is always 0 so the break always fires on
		// xSkip.
		//
		//   if (x->skip &&
		//       (!force_test_gf_zeromv || mode_checked[ZEROMV][GOLDEN_FRAME]))
		//     break;
		if xSkip &&
			(!forceTestGfZeromv ||
				modeChecked[common.ZeroMv][vp9dec.GoldenFrame]) {
			break
		}

		// libvpx: vp9_pickmode.c:2484-2488 — best_early_term shortcut.
		//   if (best_early_term && idx > 0 && !scene_change_detected &&
		//       (!force_test_gf_zeromv ||
		//        mode_checked[ZEROMV][GOLDEN_FRAME])) {
		//     x->skip = 1;
		//     break;
		//   }
		// govpx carries the same flag from ModelRdForSbYLarge after the
		// Y/U/V transform-skip checks match libvpx's large-block model.
		if bestEarlyTerm && idx > 0 && !sceneChangeDetected &&
			(!forceTestGfZeromv ||
				modeChecked[common.ZeroMv][vp9dec.GoldenFrame]) {
			xSkip = true
			break
		}
	}

	// libvpx: vp9_pickmode.c:2525-2655 — intra-fallback section inside
	// vp9_pick_inter_mode. After the inter-mode RD scan completes, libvpx
	// walks intra_mode_list (DC_PRED, V_PRED, H_PRED, TM_PRED) and scores
	// each candidate via estimate_block_intra (per-tx-block predict +
	// block_yrd Y + model_rd_for_sb_uv UV). When intra beats inter,
	// libvpx replaces best_pickmode.best_mode / best_ref_frame with the
	// winning intra entry and the bitstream emits an intra block.
	//
	// govpx routing: carry the exact intra fallback winner through the same
	// leaf decision cache as inter choices. This mirrors libvpx storing
	// best_pickmode into mi[0]->mbmi at vp9_pickmode.c:2658-2666; it avoids
	// the older sentinel bridge, which could dispatch to govpx's generic
	// inter-frame intra picker and choose modes outside libvpx's
	// {DC_PRED,V_PRED,H_PRED,TM_PRED} nonrd fallback list.
	//
	bestInterScore := uint64(^uint64(0) >> 1)
	if bestSet {
		bestInterScore = best.score
	}
	var pickPred []byte
	pickPredStride, pickPredOriginMiRow, pickPredOriginMiCol := 0, 0, 0
	if reuseMLCtx.hasPickPred() {
		pickPred = reuseMLCtx.pickPred[:]
		pickPredStride = 64
		pickPredOriginMiRow = reuseMLCtx.sbMiRow
		pickPredOriginMiCol = reuseMLCtx.sbMiCol
	}
	const qidxSkipThresh = 115
	skipEncode := e.sf.SkipEncodeFrame != 0 && pickSegQIndex < qidxSkipThresh
	preIntraPredIdx := -1
	var preIntraCapture *vp9NonrdPredBuffer
	if usePredBufferPool && bestModePredIdx == 3 {
		for i := range 3 {
			if !predBuffers[i].inUse {
				preIntraPredIdx = i
				preIntraCapture = &predBuffers[i]
				break
			}
		}
	}
	if speedFeatureCPUUsed >= 8 && bestSet && best.skipTxfm == encoder.SkipTxfmAcDc {
		xSkip = true
	}
	intraParams := vp9NonrdIntraFallbackParams{
		tile:                    tile,
		miRows:                  miRows,
		miCols:                  miCols,
		miRow:                   miRow,
		miCol:                   miCol,
		bsize:                   bsize,
		qindex:                  qindex,
		rdmult:                  rdmult,
		sourceVariance:          sourceVariance,
		bestInterScore:          bestInterScore,
		forceSkipLowTempVar:     forceSkipLowTempVar,
		xSkip:                   xSkip,
		sceneChangeDetected:     sceneChangeDetected,
		highNumBlocksWithMotion: highNumBlocksWithMotion,
		contentState:            contentState,
		zeroTempSADSource:       zeroTempSADSource,
		pickPredStride:          pickPredStride,
		pickPredOriginMiRow:     pickPredOriginMiRow,
		pickPredOriginMiCol:     pickPredOriginMiCol,
		skipEncode:              skipEncode,
	}
	if intra, intraFires := e.vp9NonrdEstimateIntraFallback(inter, above, left, pickPred, preIntraCapture, intraParams); intraFires {
		// libvpx: vp9_pickmode.c:2637-2647 — if intra wins, replace
		// best_pickmode's mode/ref/tx/skip state with the intra entry.
		best = vp9InterModeDecision{
			intra:          true,
			refFrame:       vp9dec.IntraFrame,
			secondRefFrame: vp9dec.NoRefFrame,
			mode:           intra.mode,
			interpFilter:   vp9dec.InterpFilter(vp9dec.SwitchableFilters),
			txSize:         intra.txSize,
			uvMode:         intra.uvMode,
			rate:           intra.rate,
			score:          intra.score,
			skip:           intra.skip,
			skipTxfm:       intra.skipTxfm,
		}
		bestSet = true
		bp.bestMode = intra.mode
		bp.bestRefFrame = vp9dec.IntraFrame
		bp.bestSecondRefFrame = vp9dec.NoRefFrame
		bp.bestIntraTxSize = intra.txSize
		bp.bestModeSkipTxfm = uint8(intra.skipTxfm)
	}
	if preIntraCapture != nil && preIntraCapture.inUse {
		bestModePredIdx = preIntraPredIdx
	}
	if bestSet && !best.intra && usePredBufferPool && bestModePredIdx >= 0 {
		// libvpx vp9_pickmode.c:2668-2684: only copy when best_pred is not
		// already the real destination buffer.
		if bestModePredIdx != 3 {
			vp9CopyPredRectFromBuffer(livePred, livePredStride, livePredX, livePredY,
				predW, predH, predBuffers[bestModePredIdx].data,
				predBuffers[bestModePredIdx].stride)
		}
		if !livePredAliasesRect {
			vp9CopyPredRectFromBuffer(predPlane, predStride, predX, predY,
				predW, predH, predBuffers[bestModePredIdx].data,
				predBuffers[bestModePredIdx].stride)
		}
		best.lumaPredReady = true
	}
	if !bestSet {
		e.cbRdmult = prevCbRdmult
		return vp9InterModeDecision{}, false
	}

	if e.sf.AdaptiveRdThresh != 0 && bestSet && bsize >= common.Block8x8 {
		e.updateVP9NonrdAdaptiveThreshFreqFact(sourceVariance, miRow, bsize,
			bp.bestRefFrame, bp.bestMode)
	}

	e.cbRdmult = prevCbRdmult
	return best, true
}

// updateVP9NonrdAdaptiveThreshFreqFact ports vp9_pickmode.c:2714-2750: after
// pickVP9InterReferenceModeNonRD settles on a winning mode, update the
// per-mode adaptive RD threshold frequency factors for either the intra mode
// list or the inter mode list of the winning reference frame.
func (e *VP9Encoder) updateVP9NonrdAdaptiveThreshFreqFact(sourceVariance uint,
	miRow int, bsize common.BlockSize, bestRefFrame int8, bestMode common.PredictionMode,
) {
	if bestRefFrame < vp9dec.IntraFrame || bestRefFrame >= vp9dec.MaxRefFrames ||
		encoder.ModeOffsetInterOrIntra(bestMode) < 0 {
		return
	}
	bestModeIdx := encoder.ModeIdxTable[bestRefFrame][encoder.ModeOffsetInterOrIntra(bestMode)]
	if bestRefFrame == vp9dec.IntraFrame {
		// libvpx walks intra_mode_list = {DC, V, H, TM}.
		intraModeList := [...]common.PredictionMode{
			common.DcPred, common.VPred, common.HPred, common.TmPred,
		}
		for _, im := range intraModeList {
			e.updateVP9NonrdThreshFreqFact(sourceVariance, miRow,
				bsize, vp9dec.IntraFrame, bestModeIdx, im)
		}
		return
	}
	for rf := int8(vp9dec.LastFrame); rf <= vp9dec.GoldenFrame; rf++ {
		if rf != bestRefFrame {
			continue
		}
		for tm := common.NearestMv; tm <= common.NewMv; tm++ {
			e.updateVP9NonrdThreshFreqFact(sourceVariance, miRow,
				bsize, rf, bestModeIdx, tm)
		}
	}
}
