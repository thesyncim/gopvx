// VP8 codec implementation aligned with libvpx v1.16.0.
package codec

import (
	vp8common "github.com/thesyncim/govpx/internal/vp8/common"
	vp8enc "github.com/thesyncim/govpx/internal/vp8/encoder"
	"github.com/thesyncim/govpx/internal/vpx/arith"
	"github.com/thesyncim/govpx/internal/vpx/geometry"
	vpxrc "github.com/thesyncim/govpx/internal/vpx/ratecontrol"
)

// EncodeInto encodes one input frame into dst and returns one encoded
// packet. The returned EncodeResult.Data aliases dst; copy it if it must
// outlive the next call that reuses dst.
//
// pts and duration are passed through unchanged and echoed in
// EncodeResult.PTS / EncodeResult.Duration. flags selects per-frame
// reference and packet behavior; pass 0 for the default policy.
//
// When lookahead, auto-alt-ref, or two-pass planning is buffering frames
// EncodeInto returns [ErrFrameNotReady]; drain the buffer with FlushInto
// at end of stream. If rate control drops the frame the call succeeds
// with EncodeResult.Dropped set and no encoded payload.
//
// Returns [ErrClosed] on a nil or closed encoder, [ErrInvalidConfig] if
// src does not match the encoder's configured dimensions or strides,
// [ErrBufferTooSmall] if dst is empty, and [ErrInvalidConfig] if flags
// combine mutually exclusive bits (for example EncodeForceGoldenFrame
// with EncodeNoUpdateGolden).
func (e *VP8Encoder) EncodeInto(dst []byte, src Image, pts uint64, duration uint64, flags EncodeFlags) (EncodeResult, error) {
	if e == nil || e.closed {
		return EncodeResult{}, ErrClosed
	}
	if !src.ValidForEncode(e.opts.Width, e.opts.Height) {
		return EncodeResult{}, ErrInvalidConfig
	}
	if len(dst) == 0 {
		return EncodeResult{}, ErrBufferTooSmall
	}
	flags = e.consumeControlFrameFlags(flags)
	if e.lookaheadEnabled() {
		if result, ok, err := e.autoAltRefMaybeEncode(dst, src, pts, duration, flags); ok {
			return result, err
		}
		result, err := e.encodeLookaheadInto(dst, src, pts, duration, flags)
		if err == nil {
			e.autoAltRefMaybeSchedule()
		}
		return result, err
	}
	return e.encodeSourceInto(dst, e.padSourceIfNeeded(sourceImageFromImage(src)), pts, duration, flags, encodeSourceMetadata{
		forceLFDeltaUpdate: e.consumePendingLFDeltaUpdate(),
	})
}

func (e *VP8Encoder) consumeControlFrameFlags(flags EncodeFlags) EncodeFlags {
	if flags == 0 {
		flags = e.controlFrameFlags
	}
	e.controlFrameFlags = 0
	return flags
}

// FlushInto drains queued frames at end of stream and emits the next
// pending packet into dst. Call repeatedly until it returns
// [ErrFrameNotReady] to flush all lookahead, auto-alt-ref, and two-pass
// state. Returns [ErrClosed] on a nil or closed encoder and
// [ErrBufferTooSmall] if dst is empty.
func (e *VP8Encoder) FlushInto(dst []byte) (EncodeResult, error) {
	if e == nil || e.closed {
		return EncodeResult{}, ErrClosed
	}
	if len(dst) == 0 {
		return EncodeResult{}, ErrBufferTooSmall
	}
	if !e.lookaheadEnabled() {
		return EncodeResult{}, ErrFrameNotReady
	}
	if result, ok, err := e.autoAltRefMaybeEmitHiddenOnFlush(dst); ok {
		return result, err
	}
	if e.lookaheadSize() == 0 {
		return EncodeResult{}, ErrFrameNotReady
	}
	entry, ok := e.popLookahead(true)
	if !ok {
		return EncodeResult{}, ErrFrameNotReady
	}
	meta := encodeSourceMetadata{
		lookaheadDepth:     e.lookaheadSize(),
		forceLFDeltaUpdate: entry.forceLFDeltaUpdate || e.consumePendingLFDeltaUpdate(),
	}
	e.applyQueuedReferenceSets(entry.setReferences)
	result, err := e.encodeSourceInto(dst, vp8enc.SourceImageFromImage(&entry.frame.Img), entry.pts, entry.duration, entry.flags, meta)
	e.clearPoppedLookahead(entry)
	if err == nil {
		e.autoAltRefMaybeSchedule()
	}
	return result, err
}

func (e *VP8Encoder) encodeSourceInto(dst []byte, source vp8enc.SourceImage, pts uint64, duration uint64, flags EncodeFlags, meta encodeSourceMetadata) (EncodeResult, error) {
	e.currentSourcePTS = pts
	e.currentLFDeltaUpdate = meta.forceLFDeltaUpdate
	defer func() {
		e.currentLFDeltaUpdate = false
	}()
	packetInvisible := flags&EncodeInvisibleFrame != 0
	internalInvisible := packetInvisible && meta.internalInvisible
	internalShowFrame := !internalInvisible
	e.updateSourceFrameRateFromTimestamp(pts, duration, internalShowFrame)
	temporalFrame := e.temporal.nextFrame(e.timing)
	flags |= temporalFrame.Flags
	flags = e.applyFixedKeyFrameIntervalFlag(flags)
	if err := validateEncodeFlags(flags); err != nil {
		return EncodeResult{}, err
	}
	if flags&EncodeNoUpdateEntropy != 0 {
		e.carriedNoUpdateEntropy = true
	}
	e.armExternalRefreshMask(flags)
	e.armExternalReferenceMask(flags)
	e.currentTemporalLayer = 0
	if temporalFrame.Enabled {
		e.currentTemporalLayer = temporalFrame.LayerID
	}
	// libvpx vp8/encoder/onyx_if.c vp8_restore_layer_context pulls
	// LAYER_CONTEXT.filter_level back into cpi->common.filter_level for the
	// upcoming frame so the per-layer LF picker bracket starts at the same
	// midpoint as the previous frame at this temporal layer. Without this
	// hook govpx's single shared `e.loopFilterLevel` carries the most
	// recently committed level from a DIFFERENT layer, which feeds a
	// different `filtMid` into the pickFull bracket; for low-motion CBR
	// content where the picker bottoms out at zero on most frames but a
	// non-zero level surfaces every few periods, the trailing-layer seed
	// re-emerges several frames later and emits a different LF level
	// literal in the uncompressed header (byte 3 of the bool coder).
	e.restoreTemporalLayerCodingState(temporalFrame)
	e.mbsZeroLastDotSuppress = 0
	forcedKeyFrame := e.forceKeyFrameRequested(flags)
	rows := geometry.MacroblockRows(e.opts.Height)
	cols := geometry.MacroblockCols(e.opts.Width)
	required := rows * cols
	preprocessed, preprocessMeta := e.preprocessSource(source, flags, meta)
	source = preprocessed
	keyFrame := e.shouldEncodeKeyFrame(flags)
	sceneCutKeyFrame := false
	twoPassSceneCut := false
	if !keyFrame && e.twoPass.shouldKeyFrame(e.frameCount, e.rc.framesSinceKeyframe, e.opts.KeyFrameInterval) {
		keyFrame = true
		sceneCutKeyFrame = true
		twoPassSceneCut = true
	}
	temporalReferenceControl := temporalFrame.Enabled && temporalFrame.LayerCount > 1
	goldenCBROpportunity := e.goldenFrameCBROpportunity(keyFrame, temporalReferenceControl, flags)
	goldenCBRRefresh := goldenCBROpportunity && e.shouldRefreshGoldenFrameCBR(keyFrame, temporalReferenceControl, flags, rows, cols)
	// libvpx auto_gold one-pass refresh decision: streams that were
	// created with the non-CBR one-pass auto-golden path trigger GF
	// refresh when frames_till_gf_update_due==0 and pct_intra<15 ||
	// gf_frame_usage>=5. govpx funnels it through the same
	// goldenCBRRefresh local so the existing CBR-shaped code path (rc
	// bookkeeping, header copy, and post-encode GF accounting) applies
	// uniformly.
	if !goldenCBRRefresh && e.shouldRefreshGoldenFrameOnePassNonCBR(keyFrame, temporalReferenceControl, flags, rows, cols) {
		goldenCBRRefresh = true
	}
	if !goldenCBRRefresh &&
		!keyFrame &&
		!temporalReferenceControl &&
		e.twoPass.enabled() &&
		!e.vp8ErrorResilientMode() &&
		e.twoPass.framesTillGFUpdate == 0 &&
		flags&(EncodeInvisibleFrame|EncodeNoUpdateGolden) == 0 {
		goldenCBRRefresh = true
	}
	packetInvisible = flags&EncodeInvisibleFrame != 0
	internalInvisible = packetInvisible && meta.internalInvisible
	internalShowFrame = !internalInvisible
	hiddenAltRefFrame := internalInvisible &&
		flags&(EncodeInvisibleFrame|EncodeForceAltRefFrame) == EncodeInvisibleFrame|EncodeForceAltRefFrame
	sourceIsAltRef := !temporalFrame.Enabled && internalShowFrame && e.isSrcFrameAltRef(pts)
	finishSourceAltRef := func() {
		if sourceIsAltRef {
			e.altRefSourceValid = false
			e.altRefSourcePTS = 0
		}
	}
	boostedReferenceFrame := boostedReferenceRateControlFrame(goldenCBRRefresh, flags)
	externalRefreshLast, externalRefreshGolden, externalRefreshAltRef, externalRefreshActive := e.currentExternalRefreshMask()
	snapshotDroppedFrameEntropy := func() {
		if externalRefreshActive {
			e.snapshotDroppedFrameCoefProbs(externalRefreshLast, externalRefreshGolden, externalRefreshAltRef)
			return
		}
		e.snapshotDroppedFrameCoefProbs(true, false, false)
	}
	if externalRefreshActive && (externalRefreshGolden || externalRefreshAltRef) {
		boostedReferenceFrame = true
	}
	onePassAltRefRefresh := false
	if !keyFrame && !temporalReferenceControl && !e.twoPass.enabled() {
		if externalRefreshActive {
			onePassAltRefRefresh = externalRefreshAltRef
		} else if externalRefreshFlagsPending(flags) {
			_, _, onePassAltRefRefresh = libvpxExternalRefreshMask(flags)
		}
	}
	// libvpx vp8/encoder/ratectrl.c calc_pframe_target_size runs the
	// "small +/- boost for non-GF frames" adjustment (lines 640-668) BEFORE
	// the GF-cliff block (lines 901-1040) refreshes
	// frames_till_gf_update_due / current_gf_interval. The small +/- check
	// gates on `frames_till_gf_update_due > 0`, so on the cliff frame (where
	// the countdown has just hit 0) libvpx skips the small +/- adjustment.
	// Capture the cyclic-refresh-derived gf_interval_onepass_cbr now (libvpx
	// onyx_if.c:1880-1885), but DEFER the mutation of
	// rc.framesTillGFUpdateDue / rc.currentGFInterval until after
	// beginFrameWithTargetAndContext has run the small +/- branch. Otherwise
	// the small +/- branch would see the freshly-reset (>0) countdown and
	// erroneously fire on the cliff frame, biasing this_frame_target on
	// every kf=interval CBR GF boundary.
	gfBaselineInterval := e.rc.framesTillGFUpdateDue
	gfMaxInterval := e.rc.framesTillGFUpdateDue
	cbrOnePassGFCliffInterval := 0
	if goldenCBROpportunity && e.rc.mode == RateControlCBR {
		cbrOnePassGFCliffInterval = e.goldenFrameCBRInterval(rows, cols)
		if goldenCBRRefresh {
			gfBaselineInterval = cbrOnePassGFCliffInterval
			gfMaxInterval = cbrOnePassGFCliffInterval
		}
	} else if goldenCBRRefresh {
		if e.rc.mode == RateControlCBR && !e.rc.onePassAutoGold {
			gfBaselineInterval = e.rc.framesTillGFUpdateDue
			gfMaxInterval = e.rc.framesTillGFUpdateDue
		} else {
			gfBaselineInterval = libvpxDefaultGFInterval
			gfMaxInterval = e.libvpxMaxGFInterval()
		}
	}
	// libvpx vp8/encoder/onyx_if.c vp8_check_drop_buffer adjusts
	// cpi->decimation_factor from the post-encode buffer level of the
	// previous frame BEFORE vp8_pick_frame_size / vp8_regulate_q runs, then
	// boosts cpi->per_frame_bandwidth (1->3/2, 2->5/4, 3->5/4) so the
	// boosted target flows through calc_pframe_target_size into
	// vp8_regulate_q. Mirror that ordering here: refresh the decimation
	// factor first, then feed the boosted bits-per-frame into
	// beginFrameWithTargetAndContext so the rate-control regulator sees the
	// same target-size baseline as libvpx on frames that follow a
	// decimation drop.
	e.rc.prepareDecimationForFrame()
	// Decimation drop check runs BEFORE beginFrameWithTargetAndContext to
	// mirror libvpx's encode_frame_to_data_rate ordering exactly: libvpx
	// calls vp8_check_drop_buffer at the top of the function (line 3561 in
	// vp8/encoder/onyx_if.c) and returns BEFORE vp8_pick_frame_size /
	// calc_pframe_target_size run. calc_pframe_target_size is what drains
	// kf_overspend_bits / gf_overspend_bits via the
	// kf_bitrate_adjustment / non_gf_bitrate_adjustment per-frame
	// drains; if we drained those before deciding to drop, libvpx does
	// not, and the post-drop frames see a depleted overspend pool, which
	// pulls this_frame_target up (because applyOnePassPFrameOverspendRecovery
	// has less left to subtract) and pulls the regulated Q down. Closing
	// this gap is what fixes post_drop_q_max_drift on the 30f tight-buffer
	// CBR fixture (govpx Q ran 8-10 indices below libvpx because
	// kf_overspend was draining on every dropped frame too).
	if e.rc.checkDropBuffer(keyFrame) {
		e.updateRDRefFrameProbsForDroppedFrame(externalRefreshAltRef)
		e.rc.postDecimationDropFrame()
		e.propagateTemporalLayerDroppedCodingState(temporalFrame)
		e.saveTemporalLayerCodingState(temporalFrame)
		e.twoPass.finishFrame(0)
		e.forceKeyFrame = false
		// libvpx's decimation drop does NOT set force_maxqp: only the
		// post-encode overshoot drop does that. Mirror that exactly so
		// the next inter frame's Q regulation runs through the normal
		// path instead of being clamped at max-Q. cyclicRefresh
		// suppression also belongs to overshoot drops only.
		droppedResult := EncodeResult{
			Dropped:                            true,
			BufferLevelBits:                    e.rc.bufferLevelBits,
			FrameTargetBits:                    e.rc.frameTargetBits,
			TargetBitrateKbps:                  e.rc.targetBitrateKbps,
			PTS:                                pts,
			Duration:                           duration,
			TemporalLayerID:                    temporalFrame.LayerID,
			TemporalLayerCount:                 temporalFrame.LayerCount,
			TemporalLayerSync:                  temporalFrame.LayerSync,
			TL0PICIDX:                          temporalFrame.TL0PICIDX,
			TemporalLayerTargetBitrateKbps:     temporalFrame.LayerTargetBitrateKbps,
			TemporalLayerCumulativeBitrateKbps: temporalFrame.LayerCumulativeBitrateKbps,
		}
		e.temporal.finishDroppedFrame(temporalFrame, e.temporalBufferConfig())
		e.populateTemporalLayerBufferResult(&droppedResult, temporalFrame)
		if oracleTraceBuild {
			e.emitOracleDroppedFrameTrace("decimation")
		}
		e.rollbackNoUpdateEntropyForDroppedFrame()
		snapshotDroppedFrameEntropy()
		e.restorePendingLFDeltaUpdateAfterDrop(meta.forceLFDeltaUpdate)
		e.frameCount++
		finishSourceAltRef()
		return droppedResult, nil
	}
	if temporalFrame.Enabled && !keyFrame {
		layerFrameTargetBits := temporalFrame.LayerFrameTargetBits
		if temporalFrame.LayerID == 0 {
			layerFrameTargetBits = e.rc.decimationBoostedBitsPerFrame()
		}
		e.rc.beginFrameWithTargetAndContext(false, layerFrameTargetBits, rateControlFrameContext{
			temporalLayerCount:     temporalFrame.LayerCount,
			temporalLayerID:        temporalFrame.LayerID,
			layerPerFrameBandwidth: layerFrameTargetBits,
			layerOutputFrameRate:   e.temporal.temporalLayerOutputFrameRateInt(temporalFrame.LayerID, e.timing),
			timing:                 e.timing,
		})
	} else {
		layerPerFrameBandwidth := 0
		layerOutputFrameRate := 0
		if temporalFrame.Enabled {
			// libvpx vp8_restore_layer_context + vp8_new_framerate run
			// before calc_iframe_target_size on keyframes too; the
			// per-frame bandwidth seen by vp8_adjust_key_frame_context
			// is the current layer's `target_bandwidth / framerate`
			// rather than the encoder-wide rc.bitsPerFrame. Without
			// this, govpx KFs in TS mode accumulate kf_overspend_bits
			// against the encoder-wide 23 kbps/frame, leaving a
			// 6147-bit phantom overspend that the post-KF p-frame
			// drain (now active in TS) tries to recover.
			layerPerFrameBandwidth = e.temporal.temporalLayerFrameTargetBits(temporalFrame.LayerID, e.timing)
			layerOutputFrameRate = e.temporal.temporalLayerOutputFrameRateInt(temporalFrame.LayerID, e.timing)
		}
		frameCtx := rateControlFrameContext{
			firstFrame:             e.frameCount == 0,
			forcedKeyFrame:         forcedKeyFrame,
			temporalLayerCount:     temporalFrame.LayerCount,
			temporalLayerID:        temporalFrame.LayerID,
			layerPerFrameBandwidth: layerPerFrameBandwidth,
			layerOutputFrameRate:   layerOutputFrameRate,
			timing:                 e.timing,
		}
		if onePassAltRefRefresh {
			e.rc.beginOnePassAltRefRefreshFrameWithTargetAndContext(e.rc.decimationBoostedBitsPerFrame(), frameCtx)
		} else {
			e.rc.beginFrameWithTargetAndContext(keyFrame, e.rc.decimationBoostedBitsPerFrame(), frameCtx)
		}
	}
	if e.twoPass.enabled() {
		e.twoPass.configureGFIntervals(e.libvpxStaticSceneMaxGFInterval(), e.libvpxMaxGFInterval())
		// libvpx vp8/encoder/firstpass.c estimate_max_q lines 920-941
		// reads `cpi->rolling_actual_bits` / `cpi->rolling_target_bits`
		// at the top of every pass-2 frame's estimate_max_q call.
		// libvpx maintains those in onyx_if.c's
		// encode_frame_to_data_rate tail (onyx_if.c lines 4541-4544),
		// so the next pass-2 frame sees the rolling averages updated
		// with the previous frame's projected size and target. govpx
		// keeps the canonical copy in `rateControlState`; mirror the
		// libvpx flow by pushing the current averages into the
		// twopass state before frameTargetBitsWithAltRef invokes
		// seedPass2ActiveWorstQ / dampedUpdatePass2ActiveWorstQ.
		e.twoPass.setRollingBits(e.rc.rollingActualBits, e.rc.rollingTargetBits)
		// libvpx vp8/encoder/firstpass.c frame_max_bits CBR branch
		// (lines 326-351) reads `cpi->av_per_frame_bandwidth`,
		// `cpi->buffer_level`, and `cpi->oxcf.optimal_buffer_level`
		// at every pass-2 allocator call site (firstpass.c lines
		// 1602, 2162, 2657). Push the current values from the rate
		// controller so the CBR dispatch inside twoPassState.frameMaxBits
		// sees the live buffer state for this frame.
		e.twoPass.setCBRBufferState(e.rc.bitsPerFrame, e.rc.bufferLevelBits, e.rc.bufferOptimalBits)
	}
	pass2AltRefInterval, pass2AltRefPending := e.pass2AltRefPendingPlan(e.frameCount)
	twoPassTargetBits := 0
	if hiddenAltRefFrame {
		twoPassTargetBits = e.twoPass.altRefFrameTargetBits(e.rc.frameTargetBits)
	} else {
		twoPassTargetBits = e.twoPass.frameTargetBitsWithAltRef(e.frameCount, keyFrame, e.rc.frameTargetBits, pass2AltRefInterval, pass2AltRefPending)
	}
	if twoPassTargetBits > 0 {
		e.rc.frameTargetBits = twoPassTargetBits
		// libvpx vp8/encoder/firstpass.c Pass2Encode re-clamps the per-frame
		// target through the buffer-state adjustment for CBR
		// (USAGE_STREAM_FROM_SERVER); apply that here so the two-pass
		// override does not erase the buffer-aware shaping.
		e.rc.frameTargetBits = e.rc.applyPass2CBRBufferAdjustment(e.rc.frameTargetBits, keyFrame)
	}
	// libvpx vp8/encoder/firstpass.c vp8_second_pass first-frame branch:
	// estimate_max_q sets cpi->active_worst_quality. Push the seeded
	// override into the rate controller so the regulator's worst-Q
	// ceiling matches libvpx for the upcoming Q regulation. Without
	// this, the regulator picks Q values much lower than libvpx for
	// the same per-frame target on real-content pass-2 fixtures
	// (q_match=8% on desktopqvga while target_match=100%).
	if q, ok := e.twoPass.pass2ActiveWorstQOverride(); ok {
		e.rc.pass2ActiveWorstQOverride = q
		e.rc.pass2ActiveWorstQValid = true
	}
	// libvpx vp8/encoder/firstpass.c vp8_second_pass at lines 2310-2317
	// updates `cpi->twopass.next_iiratio` from the lookup_next_frame_stats
	// peek. vp8_initialize_rd_consts (rdopt.c:189-196) then lifts
	// cpi->RDMULT by (RDMULT * rd_iifactor[next_iiratio]) >> 4 on
	// `pass==2 && frame_type != KEY_FRAME`. The lift fires BEFORE the
	// >1000 /100 split, so a raw RDMULT near the 1000 cutoff (e.g. 907)
	// can cross into the /100 branch — a divergence that biases govpx's
	// pass-2 inter-frame mode-cost lower than libvpx's. Mirror libvpx
	// here: arm the rate controller's iiratio field for non-KF frames
	// in pass 2 only. Forced KFs in pass 2 still keep the previous
	// frame's value in libvpx (the load is unconditional) but
	// vp8_initialize_rd_consts gates the lift on `frame_type !=
	// KEY_FRAME`, so we mirror the same gate by suppressing
	// passNextIIRatioValid on keyFrame.
	e.rc.passNextIIRatioValid = false
	if e.twoPass.enabled() && !keyFrame {
		if iiRatio, ok := e.twoPass.nextIIRatioForFrame(e.frameCount); ok {
			e.rc.passNextIIRatio = iiRatio
			e.rc.passNextIIRatioValid = true
		}
	}
	// libvpx vp8/encoder/onyx_if.c:3624-3674 reads `cpi->gfu_boost` in
	// the pass-2 active-best-quality branch to choose between
	// kf_low_motion_minq / kf_high_motion_minq (>600 cutoff) and between
	// gf_low_motion_minq / gf_mid_motion_minq / gf_high_motion_minq
	// (>1000 / <400 cutoffs). govpx's twoPassState finalizes
	// `gfu_boost` inside defineGFGroup (after the alt_boost
	// reassignment at firstpass.c:1785); push the value into
	// rateControlState here so the regulator's
	// libvpxActiveQuantizerBoundsForFrame picks the same low/mid/high
	// table libvpx does. Without this, govpx's pass-2 KF/GF active-best
	// floors always lock to the high-motion table even on calm clips
	// where gfu_boost > 600 / > 1000, biasing the regulator's lower
	// Q-bound a few qindices high relative to libvpx.
	if b, ok := e.twoPass.gfuBoostValue(); ok {
		e.rc.gfuBoost = b
		e.rc.gfuBoostValid = true
	}
	// libvpx vp8/encoder/firstpass.c define_gf_group ARF-pending decision:
	// when second-pass stats indicate the upcoming GF section is high
	// motion / high-quality predicted, arm a hidden alt-ref so the
	// auto-ARF driver can emit it at the predicted offset.
	e.pass2ArmAltRefPending(pts, pass2AltRefInterval, pass2AltRefPending)
	if goldenCBRRefresh {
		if e.rc.mode == RateControlCBR && !e.rc.onePassAutoGold {
			// One-pass fixed-GF CBR takes libvpx's gf_update_onepass_cbr
			// branch: it refreshes the configured interval and multiplies
			// this_frame_target by (100 + gf_cbr_boost_pct) / 100, but it
			// does not run calc_gf_params or update last_boost.
			gfInterval := e.goldenFrameCBRInterval(rows, cols)
			e.rc.framesTillGFUpdateDue = gfInterval
			e.rc.currentGFInterval = gfInterval
			// libvpx ratectrl.c:1030 reseeds `baseline_gf_interval =
			// gf_interval_onepass_cbr` on the auto-refresh path too. Keep
			// the field in sync so the next vp8_setup_key_frame reads
			// the live cliff interval rather than the stale init seed.
			e.rc.baselineGFInterval = gfInterval
			e.rc.frameTargetBits = boostedFrameTargetBits(e.rc.frameTargetBits, e.rc.gfCBRBoostPct)
		} else {
			// libvpx vp8/encoder/ratectrl.c calc_pframe_target_size: when
			// the auto-GF refresh fires, calc_gf_params runs FIRST
			// (auto_adjust_gold_quantizer=1 is the default) and updates
			// cpi->last_boost AND cpi->frames_till_gf_update_due. Then the
			// GF target formula consumes those just-computed values. Mirror
			// that order here so the non-CBR boost path below sees the new
			// boost / interval.
			gfOut := calcGFParams(gfParamsInput{
				Q:                     e.rc.lastInterQuantizer,
				RecentRefIntra:        e.rc.recentRefFrameUsageIntra,
				RecentRefLast:         e.rc.recentRefFrameUsageLast,
				RecentRefGolden:       e.rc.recentRefFrameUsageGolden,
				RecentRefAltRef:       e.rc.recentRefFrameUsageAltRef,
				GFActiveCount:         e.rc.gfActiveCount,
				Macroblocks:           required,
				ThisFramePercentIntra: e.rc.thisFramePercentIntra,
				BaselineGFInterval:    gfBaselineInterval,
				MaxGFInterval:         gfMaxInterval,
				RealtimeNoRecode:      e.opts.Deadline == DeadlineRealtime,
			})
			e.rc.lastBoost = gfOut.Boost
			// One-pass VBR/CQ: libvpx splits the upcoming GF section
			// across (frames_till_gf_update_due+1) frames, weighting the
			// GF by `last_boost`. See libvpxGoldenFrameTargetBits for the
			// exact formula. Falls back to the previous boostPct path if
			// inter_frame_target was not yet recorded (i.e. the first
			// inter frame after a key) - in that case the small +/- branch
			// has not yet seeded interFrameTarget so use bitsPerFrame.
			interFrameTarget := e.rc.interFrameTarget
			if interFrameTarget <= 0 {
				interFrameTarget = e.rc.bitsPerFrame
			}
			boosted := libvpxGoldenFrameTargetBits(gfOut.Boost, gfOut.FramesTillUpdate, interFrameTarget)
			if boosted > 0 {
				e.rc.frameTargetBits = boosted
			}
			// Propagate the just-computed GF interval into rc state so the
			// next non-GF frame's small +/- branch sees the right value.
			// Mirrors libvpx's calc_gf_params tail.
			e.rc.framesTillGFUpdateDue = gfOut.FramesTillUpdate
			e.rc.currentGFInterval = gfOut.FramesTillUpdate
		}
	} else if cbrOnePassGFCliffInterval > 0 {
		// libvpx vp8/encoder/ratectrl.c:1029-1038 (gf_update_onepass_cbr
		// branch of calc_pframe_target_size): even when the zeromv_count
		// gate fails and refresh_golden_frame stays at 0, libvpx still
		// resets `baseline_gf_interval = gf_interval_onepass_cbr`,
		// `frames_till_gf_update_due = baseline_gf_interval`, and
		// `current_gf_interval = frames_till_gf_update_due` so the cliff
		// is consumed and the next opportunity arrives a full interval
		// later. govpx must mirror that reset here (post-begin-frame so
		// the small +/- branch saw the pre-reset 0); otherwise
		// `framesTillGFUpdateDue` stays at 0 across consecutive frames
		// and `goldenFrameCBROpportunity` fires every frame.
		e.rc.framesTillGFUpdateDue = cbrOnePassGFCliffInterval
		e.rc.currentGFInterval = cbrOnePassGFCliffInterval
		// libvpx ratectrl.c:1030 sets `cpi->baseline_gf_interval =
		// cpi->gf_interval_onepass_cbr` at every CBR cliff. This is the
		// value vp8_setup_key_frame (ratectrl.c:269-273) reads for the
		// next forced keyframe; without this propagation, a mid-stream
		// 2nd keyframe re-runs with the stale init-time value (e.g.,
		// libvpxDefaultGFInterval=7 for the non-realtime good/best CBR
		// cohort) and the gf_overspend_bits / frames_till_gf_update_due
		// drain (calc_pframe_target_size) uses the wrong denominator,
		// inflating non_gf_bitrate_adjustment and shifting the regulated
		// Q by 1 step at the next inter-recode.
		e.rc.baselineGFInterval = cbrOnePassGFCliffInterval
	}
	// In pass 2, the GF-boundary decision is made inside vp8_second_pass
	// while computing this frame's target. That happens after the earlier
	// one-pass refresh checks, so mirror the post-target decision here for
	// the packet refresh bits and boosted-reference gates without rerunning
	// the one-pass GF target calculation above.
	if !goldenCBRRefresh &&
		!keyFrame &&
		!temporalReferenceControl &&
		!externalRefreshActive &&
		!externalRefreshFlagsPending(flags) &&
		e.twoPass.enabled() &&
		e.twoPass.currentFrameIsGFRefresh &&
		flags&(EncodeInvisibleFrame|EncodeNoUpdateGolden) == 0 {
		goldenCBRRefresh = true
		boostedReferenceFrame = boostedReferenceRateControlFrame(goldenCBRRefresh, flags)
	}
	// libvpx vp8/encoder/onyx_if.c:3636-3642 pass-2 KF active-best clamp
	// reads `cpi->this_key_frame_forced`. Push the encoder-tracked flag
	// into the rate-control state before the bounds function so the clamp
	// fires when a key-frame is emitted because we hit the maximum
	// interval (not because the codec chose it).
	e.rc.thisKeyFrameForced = e.thisKeyFrameForced
	e.rc.selectQuantizerForFrameKindWithScreenContent(keyFrame, boostedReferenceFrame, required, e.opts.ScreenContentMode)
	// libvpx vp8/encoder/ratectrl.c vp8_regulate_q forces Q to
	// `cpi->worst_quality` (the configured maxQuantizer) on the next frame
	// after vp8_drop_encodedframe_overshoot fires - the post-encode
	// overshoot drop signals the next frame to ramp Q to the floor of
	// quality so the buffer can recover. govpx must mirror that override
	// after the regulator has settled, otherwise the overshoot-drop signal
	// is observed (cyclic refresh suppression) but the next frame's Q is
	// still picked from the rate model and undoes the buffer recovery.
	if e.forceMaxQuantizer {
		e.rc.currentQuantizer = e.pendingForceMaxQuantizer()
		e.rc.currentZbinOverQuant = 0
	}
	// libvpx vp8/encoder/onyx_if.c lines 3727-3739: for one-pass CQ
	// (USAGE_CONSTRAINED_QUALITY) the cq_target_quality floor is only
	// applied to inter non-refresh frames. KF/GF/ARF stay at
	// best_quality (==minQuantizer) so reference frames retain quality
	// independent of the cq_level target.
	if !keyFrame && !boostedReferenceFrame {
		e.rc.applyCQFloor()
	}

	result := EncodeResult{
		KeyFrame:                           keyFrame,
		SceneCut:                           sceneCutKeyFrame,
		LookaheadDepth:                     preprocessMeta.lookaheadDepth,
		ARNRFiltered:                       preprocessMeta.arnrFiltered,
		Denoised:                           preprocessMeta.denoised,
		FirstPassStats:                     e.twoPass.statsForFrame(e.frameCount),
		TwoPassFrameTargetBits:             twoPassTargetBits,
		PTS:                                pts,
		Duration:                           duration,
		Quantizer:                          vp8common.QIndexToPublicQuantizer(e.rc.currentQuantizer),
		TargetBitrateKbps:                  e.rc.targetBitrateKbps,
		FrameTargetBits:                    e.rc.frameTargetBits,
		BufferLevelBits:                    e.rc.bufferLevelBits,
		TemporalLayerID:                    temporalFrame.LayerID,
		TemporalLayerCount:                 temporalFrame.LayerCount,
		TemporalLayerSync:                  temporalFrame.LayerSync,
		TL0PICIDX:                          temporalFrame.TL0PICIDX,
		TemporalLayerTargetBitrateKbps:     temporalFrame.LayerTargetBitrateKbps,
		TemporalLayerCumulativeBitrateKbps: temporalFrame.LayerCumulativeBitrateKbps,
	}
	// Decimation drop check moved earlier (before beginFrameWithTargetAndContext)
	// to mirror libvpx's vp8_check_drop_buffer ordering. The buffer-underrun
	// drop below stays here because libvpx checks it INSIDE
	// calc_pframe_target_size (i.e. after the kf_overspend drain).
	if !keyFrame && e.rc.shouldDropInterFrame() {
		e.updateRDRefFrameProbsForDroppedFrame(externalRefreshAltRef)
		e.rc.postDropFrame()
		e.propagateTemporalLayerDroppedCodingState(temporalFrame)
		e.saveTemporalLayerCodingState(temporalFrame)
		e.twoPass.finishFrame(0)
		result.Dropped = true
		result.BufferLevelBits = e.rc.bufferLevelBits
		e.forceKeyFrame = false
		// libvpx's buffer-underrun drop in vp8/encoder/ratectrl.c
		// calc_pframe_target_size only sets cpi->drop_frame=1 and updates
		// the buffer level - it does NOT touch cpi->force_maxqp. force_maxqp
		// is the post-encode-overshoot signal from vp8_drop_encodedframe_overshoot
		// (a different drop path with screen_content_mode==2 / drop_frames_allowed
		// gating). Setting forceMaxQuantizer here on the buffer-underrun
		// branch therefore spuriously disables cyclic refresh on the frame
		// after a buffer-underrun drop (cyclicRefreshModeEnabled gates on
		// !forceMaxQuantizer, mirroring libvpx's force_maxqp==0 check).
		e.temporal.finishDroppedFrame(temporalFrame, e.temporalBufferConfig())
		e.populateTemporalLayerBufferResult(&result, temporalFrame)
		e.clearPreviewFrame()
		// Oracle trace: emit a dropped-frame row before frameCount advances.
		// libvpx's parity oracle emits the same row from
		// build_vpxenc_oracle.sh at the buffer-underrun return path inside
		// encode_frame_to_data_rate. govpx's drop trigger
		// (rc.shouldDropInterFrame) gates on bufferLevelBits<0 which is the
		// libvpx-equivalent calc_pframe_target_size buffer-underrun branch,
		// so the reason is "buffer_underrun".
		if oracleTraceBuild {
			e.emitOracleDroppedFrameTrace("buffer_underrun")
		}
		e.rollbackNoUpdateEntropyForDroppedFrame()
		snapshotDroppedFrameEntropy()
		e.restorePendingLFDeltaUpdateAfterDrop(meta.forceLFDeltaUpdate)
		e.frameCount++
		finishSourceAltRef()
		return result, nil
	}

	if e.opts.Tuning == TuneSSIM {
		if err := e.prepareTuningActivityMap(source, rows, cols); err != nil {
			return EncodeResult{}, err
		}
	} else if e.activityMapValid {
		e.activityMapValid = false
	}
	staticSegmentationAllowed := !temporalFrame.Enabled || temporalFrame.LayerID == 0
	// libvpx runs vp8_auto_select_speed inside vp8_encode_frame, after the
	// decimation and buffer-underrun drop gates have returned. Dropped frames
	// therefore do not advance cpi->Speed or clear the timing averages.
	e.libvpxAutoSelectSpeed()
	e.beginAutoSpeedTiming()
	if !keyFrame {
		attempt, err := e.encodeInterFrameWithQuantizerFeedback(dst, source, rows, cols, required, flags, temporalReferenceControl, goldenCBRRefresh, boostedReferenceFrame, staticSegmentationAllowed, sourceIsAltRef)
		if err != nil {
			e.cancelAutoSpeedTiming()
			return EncodeResult{}, err
		}
		// libvpx runs vp8_drop_encodedframe_overshoot inside the inter
		// encode/recode loop. encodeInterFrameWithQuantizerFeedback mirrors
		// that timing and marks the accepted attempt when the branch fired.
		if attempt.OvershootDropped {
			// The overshoot decision runs after vp8_encode_frame has walked
			// MBs and converted their reference counts. Libvpx discards the
			// packet and reference refresh, but the converted ref-frame
			// probabilities remain live for the next frame's picker rates.
			e.updateRefFrameProbsFromAttempt(attempt)
			e.finishAutoSpeedTiming(false)
			e.twoPass.finishFrame(0)
			result.Dropped = true
			result.SizeBytes = 0
			result.BufferLevelBits = e.rc.bufferLevelBits
			result.FrameTargetBits = e.rc.frameTargetBits
			e.forceKeyFrame = false
			if attempt.CyclicRefresh {
				if attempt.CyclicRefreshMapLive {
					e.commitLiveCyclicRefreshMap(rows, cols, attempt.CyclicRefreshNextIndex)
				} else {
					e.commitCyclicRefresh(rows, cols, attempt.CyclicRefreshNextIndex, e.interFrameModes[:required])
				}
			}
			e.updateActivityProbeRDState(int(attempt.Config.BaseQIndex), e.rc.currentZbinOverQuant, rows, cols)
			e.lastInterZeroMVCount = countLastZeroMVInterFrameModes(e.interFrameModes[:required])
			e.lastInterSkipCount = countSkippedInterFrameModes(e.interFrameModes[:required])
			e.updateConsecutiveZeroLast(e.interFrameModes[:required])
			// libvpx: cpi->frames_since_key++ on overshoot drop; mirror
			// it so the next-keyframe distance heuristic stays aligned.
			e.rc.framesSinceKeyframe++
			// libvpx vp8/encoder/ratectrl.c:1575-1584 inside
			// vp8_drop_encodedframe_overshoot writes force_maxqp /
			// frames_since_last_drop_overshoot / rate_correction_factor to
			// ALL layer_context entries when number_of_layers > 1; mirror
			// that before saveTemporalLayerCodingState so the current
			// layer's slot stays consistent with the cross-layer broadcast
			// (saveTemporalLayerCodingState re-writes the meta.LayerID slot
			// from the same cpi-level scalars, which agree).
			e.propagateTemporalLayerOvershootDropState(temporalFrame)
			e.saveTemporalLayerCodingState(temporalFrame)
			e.temporal.finishDroppedFrame(temporalFrame, e.temporalBufferConfig())
			e.populateTemporalLayerBufferResult(&result, temporalFrame)
			e.clearPreviewFrame()
			if oracleTraceBuild {
				e.emitOracleDroppedFrameTrace("overshoot")
			}
			e.rollbackNoUpdateEntropyForDroppedFrame()
			snapshotDroppedFrameEntropy()
			e.restorePendingLFDeltaUpdateAfterDrop(meta.forceLFDeltaUpdate)
			e.frameCount++
			finishSourceAltRef()
			return result, nil
		}
		if thisFramePercentIntra, recodeKeyFrame := e.shouldRecodeInterAttemptAsKeyFrame(required, attempt.Config.RefreshGolden, temporalFrame.Enabled, internalInvisible); recodeKeyFrame {
			keyFrame = true
			sceneCutKeyFrame = true
			e.rc.thisFramePercentIntra = thisFramePercentIntra
			// libvpx clears source_alt_ref_active before restarting the
			// encode as a key frame; the normal key-frame commit below will
			// reset the rest of the golden-frame/alt-ref lifecycle.
			e.sourceAltRefActive = false
			e.resetOracleMBTraceBuffer()
			layerPerFrameBandwidthRecode := 0
			if temporalFrame.Enabled {
				layerPerFrameBandwidthRecode = e.temporal.temporalLayerFrameTargetBits(temporalFrame.LayerID, e.timing)
			}
			e.rc.beginFrameWithTargetAndContext(true, e.rc.decimationBoostedBitsPerFrame(), rateControlFrameContext{
				temporalLayerCount:     temporalFrame.LayerCount,
				temporalLayerID:        temporalFrame.LayerID,
				layerPerFrameBandwidth: layerPerFrameBandwidthRecode,
				timing:                 e.timing,
			})
			twoPassTargetBits = e.twoPass.frameTargetBits(e.frameCount, true, e.rc.frameTargetBits)
			if twoPassTargetBits > 0 {
				e.rc.frameTargetBits = twoPassTargetBits
				e.rc.frameTargetBits = e.rc.applyPass2CBRBufferAdjustment(e.rc.frameTargetBits, true)
			}
			e.rc.thisKeyFrameForced = e.thisKeyFrameForced
			e.rc.selectQuantizerForFrameKindWithScreenContent(true, false, required, e.opts.ScreenContentMode)
			// Same force_maxqp regulator gate as the primary path
			// above: if the prior frame's overshoot drop set the flag,
			// libvpx vp8_regulate_q honors it on the next frame
			// regardless of frame type, including a scene-cut KF
			// promoted from this auto-key recode path.
			if e.forceMaxQuantizer {
				e.rc.currentQuantizer = e.pendingForceMaxQuantizer()
				e.rc.currentZbinOverQuant = 0
			}
			// Scene-cut promotion path: forced KF, so do not apply the
			// CQ floor here either (matches the keyFrame branch in the
			// primary path above).
			result.KeyFrame = true
			result.SceneCut = true
			result.TwoPassFrameTargetBits = twoPassTargetBits
			result.FrameTargetBits = e.rc.frameTargetBits
			result.BufferLevelBits = e.rc.bufferLevelBits
			result.Quantizer = vp8common.QIndexToPublicQuantizer(e.rc.currentQuantizer)
			result.InternalQuantizer = e.rc.currentQuantizer
		} else {
			e.commitVP8InterFrameState(dst, source, rows, cols, required, attempt,
				internalShowFrame, hiddenAltRefFrame, temporalFrame, &result)
			finishSourceAltRef()
			return result, nil
		}
	}

	// libvpx API-forced keyframes, including wrapper fixed-kf frames, set
	// FRAMEFLAGS_KEY but do not set cpi->this_key_frame_forced. That field is
	// only driven by the two-pass next_key_frame_forced scheduler.
	e.thisKeyFrameForced = false
	// libvpx vp8/encoder/ratectrl.c vp8_setup_key_frame seeds the next GF
	// section countdown to baseline_gf_interval and asserts
	// refresh_golden_frame=1 / refresh_alt_ref_frame=1 on every key frame
	// before encoding. update_golden_frame_stats reads this on the
	// post-encode path to compute non_gf_bitrate_adjustment =
	// gf_overspend_bits / frames_till_gf_update_due, which the next inter
	// frame's calc_pframe_target_size drains. Without seeding it here,
	// govpx's CBR / multi-keyframe paths leave frames_till_gf_update_due at
	// 0 across the keyframe boundary, so non_gf_bitrate_adjustment stays at
	// 0 and the gf_overspend_bits drain never fires - causing per-frame
	// target bits to drift higher than libvpx's, which lowers Q on the
	// inter-recode path at good-quality cpu5 128x128.
	//
	// libvpx onyx_if.c sets baseline_gf_interval to gf_interval_onepass_cbr
	// (==goldenFrameCBRInterval below) for realtime CBR but resets it back
	// to DEFAULT_GF_INTERVAL on subsequent vp8_change_config invocations
	// that don't take the realtime branch (line 1547). vpxenc invokes
	// vp8_change_config after vp8_create_compressor, so good-quality CBR
	// observes baseline_gf_interval=DEFAULT_GF_INTERVAL=7 at first-keyframe
	// time while realtime CBR observes the cyclic-refresh gf_interval.
	e.rc.framesTillGFUpdateDue = e.libvpxKeyFrameSetupGFInterval(rows, cols)
	keyAttempt, err := e.encodeKeyFrameWithQuantizerFeedback(dst, source, rows, cols, required, flags, packetInvisible, staticSegmentationAllowed)
	if err != nil {
		e.cancelAutoSpeedTiming()
		return EncodeResult{}, err
	}
	e.commitVP8KeyFrameState(dst, source, rows, cols, required, keyAttempt,
		internalShowFrame, twoPassSceneCut, temporalFrame, &result)
	finishSourceAltRef()
	return result, nil
}

// commitVP8InterFrameState commits entropy, reference buffers, rate control,
// cyclic refresh, ref-usage stats, temporal layering, and oracle trace state
// for a finished VP8 inter-frame attempt.
func (e *VP8Encoder) commitVP8InterFrameState(dst []byte, source vp8enc.SourceImage,
	rows, cols, required int, attempt interFrameEncodeAttempt,
	internalShowFrame, hiddenAltRefFrame bool, temporalFrame temporalFrame,
	result *EncodeResult,
) {
	finalQuantizer := e.rc.currentQuantizer
	e.commitInterFrameAttempt(attempt, internalShowFrame)
	if attempt.Config.Segmentation.Enabled {
		e.roi.clearUpdateFlags()
	}
	e.rememberSegmentationConfig(attempt.Config.Segmentation)
	e.loopFilterLevel = attempt.Config.LoopFilterLevel
	result.Data = dst[:attempt.Size]
	result.SizeBytes = attempt.Size
	e.setEncodeResultQuantizer(result, finalQuantizer)
	result.Droppable = interFrameDroppable(attempt.Config)
	if oracleTraceBuild {
		e.emitOracleRateAndRecodeTrace(vp8common.InterFrame, finalQuantizer, attempt.Size, attempt.ProjectedSizeBits, attempt.CoefSavingsBits, attempt.RefFrameSavingsBits)
	}
	e.rc.postEncodeFrameWithPacketContext(attempt.Size, rateControlPostEncodeContext{
		goldenFrame:           attempt.Config.RefreshGolden,
		altRefFrame:           attempt.Config.RefreshAltRef,
		macroblocks:           required,
		showFrame:             internalShowFrame,
		skipPostPackOverspend: e.twoPass.enabled(),
		alwaysUpdateFactor:    e.opts.RTCExternalRateControl,
		errorResilient:        e.opts.ErrorResilient || e.opts.ErrorResilientPartitions,
		autoAltRef:            e.opts.AutoAltRef,
	})
	if hiddenAltRefFrame {
		e.twoPass.chargeAltRefFrameBitsWithProjection(vpxrc.EncodedSizeBits(attempt.Size), attempt.ProjectedSizeBits)
	} else {
		e.twoPass.finishFrame(vpxrc.EncodedSizeBits(attempt.Size))
	}
	e.twoPass.recordInterFrameQuantizer(finalQuantizer, false, attempt.Config.RefreshGolden, attempt.Config.RefreshAltRef, int(temporalFrame.LayerCount), e.twoPass.enabled())
	e.rc.clampScreenContentBufferDebt(e.opts.ScreenContentMode)
	result.BufferLevelBits = e.rc.bufferLevelBits
	e.forceKeyFrame = false
	if attempt.CyclicRefresh {
		if attempt.CyclicRefreshMapLive {
			e.commitLiveCyclicRefreshMap(rows, cols, attempt.CyclicRefreshNextIndex)
		} else {
			e.commitCyclicRefresh(rows, cols, attempt.CyclicRefreshNextIndex, e.interFrameModes[:required])
		}
	}
	e.updateActivityProbeRDState(finalQuantizer, e.rc.currentZbinOverQuant, rows, cols)
	e.lastInterZeroMVCount = countLastZeroMVInterFrameModes(e.interFrameModes[:required])
	e.lastInterSkipCount = countSkippedInterFrameModes(e.interFrameModes[:required])
	e.updateConsecutiveZeroLast(e.interFrameModes[:required])
	e.updateGFActiveMap(attempt.Config.RefreshGolden, e.interFrameModes[:required])
	intra, last, golden, alt := countInterFrameRefUsage(e.interFrameModes[:required])
	e.temporalLayerRefUsage = [vp8common.MaxRefFrames]int{intra, last, golden, alt}
	if attempt.Config.RefreshGolden {
		e.rc.resetRecentRefFrameUsage(required)
	} else {
		e.rc.updateRecentRefFrameUsage(intra, last, golden, alt)
	}
	if required > 0 {
		e.rc.thisFramePercentIntra = (100 * intra) / required
	}
	e.lastFramePercentIntra = e.rc.thisFramePercentIntra
	e.saveTemporalLayerCodingState(temporalFrame)
	e.propagateTemporalLayerCodingState(temporalFrame, vpxrc.EncodedSizeBits(attempt.Size))
	e.temporal.finishFrame(temporalFrame, false, internalShowFrame, temporalReferenceRefresh{
		Last:   attempt.Config.RefreshLast,
		Golden: attempt.Config.RefreshGolden,
		AltRef: attempt.Config.RefreshAltRef,
	}, vpxrc.EncodedSizeBits(attempt.Size), e.temporalBufferConfig())
	e.populateTemporalLayerBufferResult(result, temporalFrame)
	if oracleTraceBuild {
		e.emitOracleFrameTrace(oracleTraceFrameSummary{
			FrameType:            vp8common.InterFrame,
			BaseQIndex:           int(attempt.Config.BaseQIndex),
			LoopFilter:           int(attempt.Config.LoopFilterLevel),
			SharpnessLevel:       int(attempt.Config.SharpnessLevel),
			RefLFDeltas:          attempt.Config.RefLFDeltas,
			ModeLFDeltas:         attempt.Config.ModeLFDeltas,
			ModeRefLFDeltaEnable: attempt.Config.LFDeltaEnabled,
			ModeRefLFDeltaUpdate: attempt.Config.LFDeltaUpdate,
			RefreshLast:          attempt.Config.RefreshLast,
			RefreshGolden:        attempt.Config.RefreshGolden,
			RefreshAltRef:        attempt.Config.RefreshAltRef,
			GoldenSignBias:       attempt.Config.GoldenSignBias,
			AltRefSignBias:       attempt.Config.AltRefSignBias,
			SegEnabled:           attempt.Config.Segmentation.Enabled,
			SizeBytes:            attempt.Size,
		})
		e.flushOracleMBTraceBuffer()
	}
	e.clearExternalRefreshMaskAfterPacket()
	e.clearExternalReferenceMaskAfterPacket()
	e.clearCarriedNoUpdateEntropyAfterPacket()
	e.updateNextKeyFrameForcedAfterCommit(source, rows, cols)
	if !hiddenAltRefFrame {
		e.finishAutoSpeedTiming(false)
		e.frameCount++
	}
}

// commitVP8KeyFrameState commits entropy, reference buffers, rate control,
// cyclic refresh, temporal layering, and oracle trace state for a finished
// VP8 keyframe attempt.
func (e *VP8Encoder) commitVP8KeyFrameState(dst []byte, source vp8enc.SourceImage,
	rows, cols, required int, keyAttempt keyFrameEncodeAttempt,
	internalShowFrame, twoPassSceneCut bool, temporalFrame temporalFrame,
	result *EncodeResult,
) {
	finalQuantizer := e.rc.currentQuantizer
	e.commitKeyFrameEntropy(keyAttempt)
	if keyAttempt.SegmentationEnabled {
		e.roi.clearUpdateFlags()
	}
	e.rememberSegmentationConfig(keyAttempt.SegmentationConfig)
	// Mirror libvpx onyx_if.c key-frame branch: zero frames_since_golden,
	// drop source_alt_ref_active when no ARF schedule is pending, and
	// decrement frames_till_alt_ref_frame.
	e.refreshKeyFrameReferencesFromAnalysis()
	e.setPreviewFrame(vp8common.KeyFrame, finalQuantizer, keyAttempt.LoopFilterLevel, false)
	e.initDenoiserAvgFromKeyFrame(source)
	e.clearForceMaxQuantizer()
	e.loopFilterLevel = keyAttempt.LoopFilterLevel
	result.Data = dst[:keyAttempt.Size]
	result.SizeBytes = keyAttempt.Size
	e.setEncodeResultQuantizer(result, finalQuantizer)
	if oracleTraceBuild {
		e.emitOracleRateAndRecodeTrace(vp8common.KeyFrame, finalQuantizer, keyAttempt.Size, keyAttempt.ProjectedSizeBits, keyAttempt.CoefSavingsBits, keyAttempt.RefFrameSavingsBits)
	}
	e.rc.postEncodeFrameWithPacketContext(keyAttempt.Size, rateControlPostEncodeContext{
		keyFrame:              true,
		macroblocks:           required,
		showFrame:             internalShowFrame,
		skipPostPackOverspend: e.twoPass.enabled(),
		alwaysUpdateFactor:    e.opts.RTCExternalRateControl,
		errorResilient:        e.opts.ErrorResilient || e.opts.ErrorResilientPartitions,
	})
	if twoPassSceneCut {
		e.twoPass.markKeyFrame(e.frameCount)
	}
	e.twoPass.finishFrame(vpxrc.EncodedSizeBits(keyAttempt.Size))
	e.rc.clampScreenContentBufferDebt(e.opts.ScreenContentMode)
	result.BufferLevelBits = e.rc.bufferLevelBits
	e.forceKeyFrame = false
	e.commitKeyFrameCyclicRefreshMap(rows, cols, e.keyFrameModes[:required], keyAttempt.SegmentationEnabled)
	e.updateActivityProbeRDState(finalQuantizer, e.rc.currentZbinOverQuant, rows, cols)
	clearUint8Map(e.consecZeroLast)
	clearUint8Map(e.consecZeroLastMVBias)
	clearBoolMap(e.dotArtifactChecked)
	e.lastInterZeroMVCount = 0
	e.lastInterSkipCount = 0
	e.rc.resetRecentRefFrameUsage(required)
	e.resetGFActiveMap(required)
	if e.rc.framesTillGFUpdateDue > 0 {
		e.rc.currentGFInterval = e.rc.framesTillGFUpdateDue
		e.rc.framesTillGFUpdateDue--
	}
	e.rc.thisFramePercentIntra = 100
	e.lastFramePercentIntra = 100
	e.resetInterRDThresholdMultipliers()
	e.interRDFrameActive = false
	e.temporalLayerRefUsage = [vp8common.MaxRefFrames]int{}
	e.saveTemporalLayerCodingState(temporalFrame)
	e.propagateTemporalLayerCodingState(temporalFrame, vpxrc.EncodedSizeBits(keyAttempt.Size))
	e.temporal.finishFrame(temporalFrame, true, internalShowFrame, temporalReferenceRefresh{Last: true, Golden: true, AltRef: true}, vpxrc.EncodedSizeBits(keyAttempt.Size), e.temporalBufferConfig())
	e.populateTemporalLayerBufferResult(result, temporalFrame)
	if oracleTraceBuild {
		e.emitOracleFrameTrace(oracleTraceFrameSummary{
			FrameType:            vp8common.KeyFrame,
			BaseQIndex:           finalQuantizer,
			LoopFilter:           int(keyAttempt.LoopFilterLevel),
			SharpnessLevel:       int(keyAttempt.SharpnessLevel),
			RefLFDeltas:          keyAttempt.RefLFDeltas,
			ModeLFDeltas:         keyAttempt.ModeLFDeltas,
			ModeRefLFDeltaEnable: keyAttempt.LFDeltaEnabled,
			ModeRefLFDeltaUpdate: keyAttempt.LFDeltaUpdate,
			RefreshLast:          true,
			RefreshGolden:        true,
			RefreshAltRef:        true,
			SegEnabled:           keyAttempt.SegmentationEnabled,
			SizeBytes:            keyAttempt.Size,
		})
		e.flushOracleMBTraceBuffer()
	}
	e.clearExternalRefreshMaskAfterPacket()
	e.clearExternalReferenceMaskAfterPacket()
	e.clearCarriedNoUpdateEntropyAfterPacket()
	e.thisKeyFrameForced = false
	e.updateNextKeyFrameForcedAfterCommit(source, rows, cols)
	e.finishAutoSpeedTiming(true)
	e.frameCount++
}

// updateNextKeyFrameForcedAfterCommit ports the libvpx
// vp8/encoder/onyx_if.c `if (cpi->next_key_frame_forced && frames_to_key == 0)`
// branch at the end of encode_frame_to_data_rate (around line 4282). When the
// just-encoded frame is the one *immediately before* a forced KF, the encoder
// stores the SS error of its reconstruction so the upcoming forced-KF recode
// loop can compare against it via forcedKeyFrameRecodeQuantizer.
func (e *VP8Encoder) updateNextKeyFrameForcedAfterCommit(source vp8enc.SourceImage, rows int, cols int) {
	interval := e.opts.KeyFrameInterval
	if interval <= 0 {
		return
	}
	// For govpx one-pass, the "next frame is a forced KF" predicate matches
	// libvpx's twopass.frames_to_key == 0 hand-off: with a fixed
	// KeyFrameInterval, frames at indices that are multiples of the interval
	// (after the bootstrap) are forced key frames. So the *current* frame's
	// frameCount being one less than such an index means we should capture
	// ambient_err now.
	nextIndex := e.frameCount + 1
	if nextIndex == 0 || nextIndex%uint64(interval) != 0 {
		return
	}
	e.ambientErr = vp8enc.CalcKeyFrameSSError(source, &e.current.Img, rows, cols)
}

func (e *VP8Encoder) populateTemporalLayerBufferResult(result *EncodeResult, meta temporalFrame) {
	if result == nil || !meta.Enabled || meta.LayerID < 0 || meta.LayerID >= meta.LayerCount || meta.LayerID >= MaxTemporalLayers {
		return
	}
	accounting := e.temporal.accounting[meta.LayerID]
	result.TemporalLayerFrameBandwidthBits = accounting.FrameBandwidthBits
	result.TemporalLayerBufferLevelBits = accounting.BufferLevelBits
	result.TemporalLayerMaximumBufferBits = accounting.MaximumBufferBits
	result.TemporalLayerInputFrames = accounting.InputFrames
	result.TemporalLayerEncodedFrames = accounting.EncodedFrames
	result.TemporalLayerTotalEncodedFrames = accounting.TotalEncodedFrames
	result.TemporalLayerEncodedBits = accounting.EncodedBits
}

func (e *VP8Encoder) temporalBufferConfig() temporalBufferConfig {
	return temporalBufferConfig{
		timing:              e.timing,
		bufferInitialSizeMs: e.rc.bufferInitialSizeMs,
		bufferSizeMs:        e.rc.bufferSizeMs,
	}
}

// restoreTemporalLayerCodingState pulls per-layer state captured by the
// previous encode of `meta.LayerID` back into the encoder's frame-shared
// state. Mirrors libvpx vp8_restore_layer_context for the subset that
// influences subsequent-frame byte output. No-op for non-TS encodes and
// for layers that have not yet emitted a frame (the initial encoder
// state already represents the libvpx layer-context init values).
func (e *VP8Encoder) restoreTemporalLayerCodingState(meta temporalFrame) {
	if !meta.Enabled {
		return
	}
	if uint(meta.LayerID) >= uint(MaxTemporalLayers) {
		return
	}
	if !e.temporal.codingValid[meta.LayerID] {
		return
	}
	e.applyTemporalLayerCodingState(e.temporal.codingState[meta.LayerID])
}

func (e *VP8Encoder) applyTemporalLayerCodingState(state temporalLayerCodingState) {
	e.loopFilterLevel = state.FilterLevel
	e.rc.bufferLevelBits = state.BufferLevelBits
	if state.BufferInitialBits > 0 {
		e.rc.bufferInitialBits = state.BufferInitialBits
	}
	if state.BufferOptimalBits > 0 {
		e.rc.bufferOptimalBits = state.BufferOptimalBits
	}
	if state.MaximumBufferBits > 0 {
		e.rc.maximumBufferBits = state.MaximumBufferBits
		e.rc.bufferSizeBits = state.MaximumBufferBits
	}
	if state.BitsPerFrame > 0 {
		e.rc.bitsPerFrame = state.BitsPerFrame
	}
	e.rc.totalActualBits = state.TotalActualBits
	e.rc.rateCorrectionFactor = state.RateCorrectionFactor
	e.rc.keyFrameCorrectionFactor = state.KeyFrameCorrectionFactor
	e.rc.goldenCorrectionFactor = state.GoldenCorrectionFactor
	e.rc.activeBestQuantizer = state.ActiveBestQuantizer
	e.rc.avgFrameQuantizer = state.AvgFrameQuantizer
	e.rc.normalInterAvgQuantizer = state.NormalInterAvgQuantizer
	e.rc.normalInterFrames = state.NormalInterFrames
	e.rc.normalInterQuantizerTotal = state.NormalInterQuantizerTotal
	e.rc.lastQuantizer = state.LastQuantizer
	e.rc.lastInterQuantizer = state.LastInterQuantizer
	e.rc.currentZbinOverQuant = state.CurrentZbinOverQuant
	e.rc.framesSinceLastDropOvershoot = state.FramesSinceLastDropOvershoot
	e.forceMaxQuantizer = state.ForceMaxQuantizer
	e.lastFramePercentIntra = state.LastFramePercentIntra
	e.rc.interFrameTarget = state.InterFrameTarget
	e.rc.recentRefFrameUsageIntra = state.RecentRefFrameUsageIntra
	e.rc.recentRefFrameUsageLast = state.RecentRefFrameUsageLast
	e.rc.recentRefFrameUsageGolden = state.RecentRefFrameUsageGolden
	e.rc.recentRefFrameUsageAltRef = state.RecentRefFrameUsageAltRef
	e.temporalLayerRefUsage[0] = state.MBRefFrameUsageIntra
	e.temporalLayerRefUsage[1] = state.MBRefFrameUsageLast
	e.temporalLayerRefUsage[2] = state.MBRefFrameUsageGolden
	e.temporalLayerRefUsage[3] = state.MBRefFrameUsageAltRef
}

func (e *VP8Encoder) restoreBaseLayerCodingStateAfterTemporalDisable(prev temporalState) {
	if !prev.codingValid[0] {
		return
	}
	bitsPerFrame := e.rc.bitsPerFrame
	bufferSizeBits := e.rc.bufferSizeBits
	bufferInitialBits := e.rc.bufferInitialBits
	bufferOptimalBits := e.rc.bufferOptimalBits
	maximumBufferBits := e.rc.maximumBufferBits
	e.applyTemporalLayerCodingState(prev.codingState[0])
	e.rc.bitsPerFrame = bitsPerFrame
	e.rc.bufferSizeBits = bufferSizeBits
	e.rc.bufferInitialBits = bufferInitialBits
	e.rc.bufferOptimalBits = bufferOptimalBits
	e.rc.maximumBufferBits = maximumBufferBits
	e.rc.bufferLevelBits = bufferInitialBits
	e.rc.currentTemporalLayers = 1
	e.rc.currentTemporalLayerID = 0
	e.rc.currentLayerPerFrameBandwidth = 0
	e.rc.currentLayerOutputFrameRate = 0
	e.currentTemporalLayer = 0
}

// saveTemporalLayerCodingState captures the per-layer state that needs to
// survive to this layer's next encode. Mirrors libvpx
// vp8_save_layer_context for the subset that drives byte parity. Called
// after both the inter-frame commit and the key-frame commit so the next
// frame at the same layer restores the right seed (a key frame at layer 0
// also seeds layer 0's filter-level for the next L0).
func (e *VP8Encoder) saveTemporalLayerCodingState(meta temporalFrame) {
	if !meta.Enabled {
		return
	}
	if uint(meta.LayerID) >= uint(MaxTemporalLayers) {
		return
	}
	e.temporal.codingState[meta.LayerID] = temporalLayerCodingState{
		FilterLevel:                  e.loopFilterLevel,
		BufferLevelBits:              e.rc.bufferLevelBits,
		BufferInitialBits:            e.rc.bufferInitialBits,
		BufferOptimalBits:            e.rc.bufferOptimalBits,
		MaximumBufferBits:            e.rc.maximumBufferBits,
		BitsPerFrame:                 e.rc.bitsPerFrame,
		TotalActualBits:              e.rc.totalActualBits,
		RateCorrectionFactor:         e.rc.rateCorrectionFactor,
		KeyFrameCorrectionFactor:     e.rc.keyFrameCorrectionFactor,
		GoldenCorrectionFactor:       e.rc.goldenCorrectionFactor,
		ActiveBestQuantizer:          e.rc.activeBestQuantizer,
		AvgFrameQuantizer:            e.rc.avgFrameQuantizer,
		NormalInterAvgQuantizer:      e.rc.normalInterAvgQuantizer,
		NormalInterFrames:            e.rc.normalInterFrames,
		NormalInterQuantizerTotal:    e.rc.normalInterQuantizerTotal,
		LastQuantizer:                e.rc.lastQuantizer,
		LastInterQuantizer:           e.rc.lastInterQuantizer,
		CurrentZbinOverQuant:         e.rc.currentZbinOverQuant,
		FramesSinceLastDropOvershoot: e.rc.framesSinceLastDropOvershoot,
		ForceMaxQuantizer:            e.forceMaxQuantizer,
		LastFramePercentIntra:        e.lastFramePercentIntra,
		InterFrameTarget:             e.rc.interFrameTarget,
		RecentRefFrameUsageIntra:     e.rc.recentRefFrameUsageIntra,
		RecentRefFrameUsageLast:      e.rc.recentRefFrameUsageLast,
		RecentRefFrameUsageGolden:    e.rc.recentRefFrameUsageGolden,
		RecentRefFrameUsageAltRef:    e.rc.recentRefFrameUsageAltRef,
		MBRefFrameUsageIntra:         e.temporalLayerRefUsage[0],
		MBRefFrameUsageLast:          e.temporalLayerRefUsage[1],
		MBRefFrameUsageGolden:        e.temporalLayerRefUsage[2],
		MBRefFrameUsageAltRef:        e.temporalLayerRefUsage[3],
	}
	e.temporal.codingValid[meta.LayerID] = true
}

func (e *VP8Encoder) initializeTemporalLayerCodingStates() {
	if e == nil || !e.temporal.enabled {
		return
	}
	for layer := 0; layer < e.temporal.pattern.Layers && layer < MaxTemporalLayers; layer++ {
		e.temporal.codingState[layer] = e.initialTemporalLayerCodingState(layer)
		e.temporal.codingValid[layer] = true
	}
}

func (e *VP8Encoder) refreshTemporalLayerCodingGeometry() {
	if e == nil || !e.temporal.enabled {
		return
	}
	for layer := 0; layer < e.temporal.pattern.Layers && layer < MaxTemporalLayers; layer++ {
		targetKbps := e.temporal.config.LayerTargetBitrateKbps[layer]
		state := &e.temporal.codingState[layer]
		state.BufferInitialBits = temporalLayerBufferBits(targetKbps, e.rc.bufferInitialSizeMs)
		state.BufferOptimalBits = temporalLayerBufferBits(targetKbps, e.rc.bufferOptimalSizeMs)
		state.MaximumBufferBits = temporalLayerBufferBits(targetKbps, e.rc.bufferSizeMs)
		targetBits, ok := arith.CheckedMul(targetKbps, 1000)
		if !ok {
			targetBits = maxInt()
		}
		state.BitsPerFrame = computeLayerBitsPerFrame(targetBits, e.timing, e.temporal.pattern.RateDecimator[layer], 1)
	}
}

func (e *VP8Encoder) initialTemporalLayerCodingState(layer int) temporalLayerCodingState {
	targetKbps := e.temporal.config.LayerTargetBitrateKbps[layer]
	initialBits := temporalLayerBufferBits(targetKbps, e.rc.bufferInitialSizeMs)
	optimalBits := temporalLayerBufferBits(targetKbps, e.rc.bufferOptimalSizeMs)
	maximumBits := temporalLayerBufferBits(targetKbps, e.rc.bufferSizeMs)
	targetBits, ok := arith.CheckedMul(targetKbps, 1000)
	if !ok {
		targetBits = maxInt()
	}
	bitsPerFrame := computeLayerBitsPerFrame(targetBits, e.timing, e.temporal.pattern.RateDecimator[layer], 1)
	return temporalLayerCodingState{
		FilterLevel:                  0,
		BufferLevelBits:              initialBits,
		BufferInitialBits:            initialBits,
		BufferOptimalBits:            optimalBits,
		MaximumBufferBits:            maximumBits,
		BitsPerFrame:                 bitsPerFrame,
		RateCorrectionFactor:         1.0,
		KeyFrameCorrectionFactor:     1.0,
		GoldenCorrectionFactor:       1.0,
		ActiveBestQuantizer:          e.rc.minQuantizer,
		AvgFrameQuantizer:            e.rc.maxQuantizer,
		NormalInterAvgQuantizer:      0,
		LastQuantizer:                e.rc.lastQuantizer,
		LastInterQuantizer:           e.rc.lastInterQuantizer,
		FramesSinceLastDropOvershoot: e.rc.framesSinceLastDropOvershoot,
		LastFramePercentIntra:        e.lastFramePercentIntra,
		RecentRefFrameUsageIntra:     e.rc.recentRefFrameUsageIntra,
		RecentRefFrameUsageLast:      e.rc.recentRefFrameUsageLast,
		RecentRefFrameUsageGolden:    e.rc.recentRefFrameUsageGolden,
		RecentRefFrameUsageAltRef:    e.rc.recentRefFrameUsageAltRef,
	}
}

func (e *VP8Encoder) propagateTemporalLayerCodingState(meta temporalFrame, encodedBits int) {
	if !meta.Enabled || encodedBits < 0 {
		return
	}
	for layer := meta.LayerID + 1; layer < meta.LayerCount && layer < MaxTemporalLayers; layer++ {
		if !e.temporal.codingValid[layer] {
			continue
		}
		state := &e.temporal.codingState[layer]
		state.BufferLevelBits = arith.SaturatingAdd(state.BufferLevelBits, state.BitsPerFrame)
		state.BufferLevelBits = min(arith.SaturatingSub(state.BufferLevelBits, encodedBits), state.MaximumBufferBits)
		if encodedBits > 0 {
			const maxInt64 = int64(^uint64(0) >> 1)
			if state.TotalActualBits > maxInt64-int64(encodedBits) {
				state.TotalActualBits = maxInt64
			} else {
				state.TotalActualBits += int64(encodedBits)
			}
		}
	}
}

func (e *VP8Encoder) propagateTemporalLayerDroppedCodingState(meta temporalFrame) {
	if !meta.Enabled {
		return
	}
	for layer := meta.LayerID + 1; layer < meta.LayerCount && layer < MaxTemporalLayers; layer++ {
		if !e.temporal.codingValid[layer] {
			continue
		}
		state := &e.temporal.codingState[layer]
		state.BufferLevelBits = min(arith.SaturatingAdd(state.BufferLevelBits, state.BitsPerFrame), state.MaximumBufferBits)
	}
}

// propagateTemporalLayerOvershootDropState mirrors libvpx
// vp8/encoder/ratectrl.c lines 1575-1584 inside
// vp8_drop_encodedframe_overshoot. When the post-encode overshoot drop
// fires with number_of_layers > 1, libvpx broadcasts the freshly-set
// force_maxqp / frames_since_last_drop_overshoot / rate_correction_factor
// to EVERY layer's LAYER_CONTEXT (not just the current one), so each
// layer's next encode sees max-Q and the cap'd rcf even if the dropped
// frame ran at a different layer. govpx's `saveTemporalLayerCodingState`
// only writes the meta.LayerID slot, so without this helper the other
// layers' codingState retains stale ForceMaxQuantizer=false /
// rate_correction_factor values; the next-same-layer frame restores those
// stale values from the codingState and skips the libvpx max-Q gate.
//
// Loop covers 0..LayerCount-1 (including the current layer): libvpx
// writes the current layer twice — first via the cpi-level `force_maxqp
// = 1` write at line 1537 (already mirrored via setForceMaxQuantizer +
// rc.framesSinceLastDropOvershoot=0 in vp8DropEncodedframeOvershoot), and
// then again via the layer loop. The double-write is harmless because the
// per-layer value matches the cpi-level value. govpx's
// saveTemporalLayerCodingState (called after this helper) reads the same
// cpi-level scalars for meta.LayerID, so for that slot the writes also
// agree; the helper effectively only matters for the meta.LayerID != i
// indices.
func (e *VP8Encoder) propagateTemporalLayerOvershootDropState(meta temporalFrame) {
	if !meta.Enabled {
		return
	}
	rcf := e.rc.rateCorrectionFactorForFrame(false, false)
	for layer := 0; layer < meta.LayerCount && layer < MaxTemporalLayers; layer++ {
		if !e.temporal.codingValid[layer] {
			continue
		}
		state := &e.temporal.codingState[layer]
		state.ForceMaxQuantizer = true
		state.FramesSinceLastDropOvershoot = 0
		state.RateCorrectionFactor = rcf
	}
}
