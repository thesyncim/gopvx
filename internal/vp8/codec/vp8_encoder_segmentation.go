package codec

import (
	vp8common "github.com/thesyncim/govpx/internal/vp8/common"
	vp8dec "github.com/thesyncim/govpx/internal/vp8/decoder"
	vp8enc "github.com/thesyncim/govpx/internal/vp8/encoder"
)

// Ported from libvpx v1.16.0 vp8/encoder/onyx_if.c cyclic background
// refresh setup. StaticThreshold itself feeds encode_breakout; cyclic refresh
// segmentation is enabled independently for CBR and error-resilient encodes.

func (e *VP8Encoder) cyclicRefreshSegmentationConfig(refreshGolden bool) vp8enc.SegmentationConfig {
	return e.cyclicRefreshSegmentationConfigForQuantizer(refreshGolden, e.rc.currentQuantizer)
}

func (e *VP8Encoder) cyclicRefreshSegmentationConfigForQuantizer(refreshGolden bool, q int) vp8enc.SegmentationConfig {
	if !e.cyclicRefreshModeEnabled(refreshGolden) {
		return vp8enc.SegmentationConfig{}
	}
	return e.cyclicRefreshSegmentationConfigForQuantizerUnchecked(q)
}

func (e *VP8Encoder) cyclicRefreshSegmentationConfigForQuantizerUnchecked(q int) vp8enc.SegmentationConfig {
	cfg := vp8enc.SegmentationConfig{
		Enabled:    true,
		UpdateMap:  true,
		UpdateData: true,
	}
	if e.aggressiveDenoiseSegmentationActiveForQuantizer(q) {
		// libvpx onyx_if.c cyclic_background_refresh: under aggressive
		// denoising, drop the cyclic Q delta and instead ship an alt-LF
		// delta of -40 so segment 1 macroblocks (steady ZEROMV-LAST) get
		// loop-filter-suppressed to avoid dot artifacts.
		cfg.FeatureEnabled[vp8common.MBLvlAltLF][vp8enc.StaticSegmentID] = true
		cfg.FeatureData[vp8common.MBLvlAltLF][vp8enc.StaticSegmentID] = aggressiveDenoiseAltLFDelta
		return cfg
	}
	if delta := cyclicRefreshQuantizerDeltaForQuantizer(q); delta != 0 {
		cfg.FeatureEnabled[vp8common.MBLvlAltQ][vp8enc.StaticSegmentID] = true
		cfg.FeatureData[vp8common.MBLvlAltQ][vp8enc.StaticSegmentID] = delta
	}
	return cfg
}

func (e *VP8Encoder) rememberSegmentationConfig(cfg vp8enc.SegmentationConfig) {
	e.runtimeSegmentationUpdatePending = false
	e.segmentationHeaderEnabled = cfg.Enabled
	if cfg.Enabled {
		e.lastSegmentationConfig = cfg
		if e.runtimePreserveSegmentation && (cfg.UpdateMap || cfg.UpdateData) {
			// Cache the packed cfg so the next preserve trigger has the
			// right map/data, but clear the one-shot update arming.
			// libvpx pack_bitstream's tail (vp8/encoder/onyx_if.c
			// encode_frame_to_data_rate ~line 4790) clears
			// update_mb_segmentation_map / update_mb_segmentation_data
			// after every packed frame; only setup_features (at the next
			// keyframe / vp8_change_config) sets them back to 1.
			e.runtimePreservedSegmentation = cfg
		}
		e.runtimePreserveSegmentationUpdate = false
		return
	}
	e.runtimePreserveSegmentationUpdate = false
	e.lastSegmentationConfig = vp8enc.SegmentationConfig{}
}

func (e *VP8Encoder) preserveCurrentSegmentationHeader(update bool) {
	e.runtimePreserveSegmentation = e.segmentationHeaderEnabled
	if e.segmentationHeaderEnabled {
		e.runtimePreservedSegmentation = e.lastSegmentationConfig
		e.runtimePreserveSegmentationUpdate = update && e.runtimePreservedSegmentation.Enabled
		e.runtimeSegmentationUpdatePending = false
		return
	}
	e.runtimePreservedSegmentation = vp8enc.SegmentationConfig{}
	e.runtimePreserveSegmentationUpdate = false
	e.runtimeSegmentationUpdatePending = false
}

func (e *VP8Encoder) preserveRuntimeCyclicSegmentationForQuantizer(q int, update bool) {
	e.runtimePreserveSegmentation = e.segmentationHeaderEnabled
	if e.segmentationHeaderEnabled {
		e.runtimePreservedSegmentation = e.cyclicRefreshSegmentationConfigForQuantizerUnchecked(q)
		e.runtimePreserveSegmentationUpdate = update && e.runtimePreservedSegmentation.Enabled
		e.runtimeSegmentationUpdatePending = false
		return
	}
	e.runtimePreservedSegmentation = vp8enc.SegmentationConfig{}
	e.runtimePreserveSegmentationUpdate = false
	e.runtimeSegmentationUpdatePending = false
}

func (e *VP8Encoder) clearRuntimePreservedSegmentationHeader() {
	e.runtimePreserveSegmentation = false
	e.runtimePreservedSegmentation = vp8enc.SegmentationConfig{}
	e.runtimePreserveSegmentationUpdate = false
	e.runtimeSegmentationUpdatePending = false
}

// aggressiveDenoiseAltLFDelta mirrors libvpx's lf_adjustment = -40 in the
// aggressive-denoise cyclic-refresh branch (vp8/encoder/onyx_if.c).
const aggressiveDenoiseAltLFDelta int8 = -40

// loopFilterSegmentationHeader translates the encoder-side
// SegmentationConfig (writer shape) into the decoder-side
// SegmentationHeader (reader shape) so the in-encoder reconstruction
// loop-filter honors the same per-segment ALT_LF deltas the bitstream
// signals. Mirrors libvpx vp8/common/vp8_loopfilter.c
// vp8_loop_filter_frame_init: when segmentation is enabled the
// loop-filter level for a macroblock is `clamp(base_level +
// FeatureData[MB_LVL_ALT_LF][seg], 0, 63)` (delta) or `clamp(value,
// 0, 63)` (abs). Disabled feature slots are emitted as zero so the
// decoder's matching translation in
// vp8/decoder/loopfilter.go:loopFilterFrameConfig sees a no-op delta.
func loopFilterSegmentationHeader(cfg vp8enc.SegmentationConfig) vp8dec.SegmentationHeader {
	header := vp8dec.SegmentationHeader{
		Enabled:    cfg.Enabled,
		UpdateMap:  cfg.UpdateMap,
		UpdateData: cfg.UpdateData,
		AbsDelta:   cfg.AbsDelta,
		TreeProbs:  cfg.TreeProbs,
	}
	if !cfg.Enabled {
		return header
	}
	for feature := range int(vp8common.MBLvlMax) {
		for segment := range vp8common.MaxMBSegments {
			if cfg.FeatureEnabled[feature][segment] {
				header.FeatureData[feature][segment] = cfg.FeatureData[feature][segment]
			}
		}
	}
	return header
}

// libvpx's packet writer reads ALT_LF values from mb.e_mbd.segment_feature_data,
// not directly from cpi->segment_feature_data. vp8cx_set_alt_lf_level is the
// copy point from configured segment data to mb.e_mbd; full LF search calls it
// during trials, while the fast path only calls it after picking a positive
// frame filter level. loopFilterSegmentLF tracks that installed mb.e_mbd state.
func (e *VP8Encoder) segmentationConfigForLoopFilterLevel(cfg vp8enc.SegmentationConfig, level uint8) vp8enc.SegmentationConfig {
	_ = level
	if e == nil || !cfg.Enabled {
		return cfg
	}
	for segment := range vp8common.MaxMBSegments {
		data := e.loopFilterSegmentLF[segment]
		cfg.FeatureData[vp8common.MBLvlAltLF][segment] = data
		cfg.FeatureEnabled[vp8common.MBLvlAltLF][segment] = data != 0
	}
	return cfg
}

func (e *VP8Encoder) cyclicRefreshModeEnabled(refreshGolden bool) bool {
	if e.rtcExternalDisableCyclicRefresh {
		return false
	}
	if e.opts.ScreenContentMode == 2 && refreshGolden {
		return false
	}
	if e.forceMaxQuantizer {
		// libvpx onyx_if.c gates cyclic refresh on force_maxqp == 0; when an
		// overshoot drop forces the next frame to max Q, segmentation is
		// disabled so the segment map and feature data don't fight the
		// max-Q clamp.
		return false
	}
	if e.roi.suppressCyclicRefresh {
		return false
	}
	// libvpx vp8/encoder/onyx_if.c gates the static
	// `cpi->cyclic_refresh_mode_enabled` config at compressor creation on:
	//
	//   error_resilient_mode || (end_usage == USAGE_STREAM_FROM_SERVER &&
	//                            cpi->oxcf.Mode <= MODE_BESTQUALITY)
	//
	// Runtime vpx_codec_enc_config_set does not recompute that flag, so a
	// CBR-born encoder keeps cyclic refresh after switching to VBR/CQ/Q,
	// while a VBR-born encoder does not gain it after switching to CBR.
	return e.cyclicRefreshConfigured
}

// aggressiveDenoiseSegmentationActive matches libvpx's branch in
// cyclic_background_refresh that switches the cyclic-refresh segment from a
// Q delta to an alt-LF delta when noise sensitivity is aggressive, the
// current Q is below qp_thresh, and the frame is far enough past the last
// key frame (frames_since_key > 2 * consec_zerolast).
func (e *VP8Encoder) aggressiveDenoiseSegmentationActive() bool {
	return e.aggressiveDenoiseSegmentationActiveForQuantizer(e.rc.currentQuantizer)
}

func (e *VP8Encoder) aggressiveDenoiseSegmentationActiveForQuantizer(q int) bool {
	if e.opts.NoiseSensitivity <= 0 || !e.denoiser.allocated {
		return false
	}
	if e.denoiser.mode != vp8enc.DenoiserOnYUVAggressive {
		return false
	}
	params := e.denoiser.params
	if q >= params.QPThresh {
		return false
	}
	if e.rc.framesSinceKeyframe <= 2*params.ConsecZeroLast {
		return false
	}
	return true
}

func cyclicRefreshQuantizerDeltaForQuantizer(q int) int8 {
	return int8(q/2 - q)
}

func (e *VP8Encoder) assignInterFrameStaticSegments(src vp8enc.SourceImage, rows int, cols int, modes []vp8enc.InterFrameMacroblockMode) int {
	return e.assignInterFrameStaticSegmentsForQuantizer(src, rows, cols, modes, e.rc.currentQuantizer)
}

type vp8CyclicRefreshRecodePhase uint8

const (
	vp8CyclicRefreshRecodeUninitialized vp8CyclicRefreshRecodePhase = iota
	vp8CyclicRefreshRecodeDisabled
	vp8CyclicRefreshRecodeEnabledUnseeded
	vp8CyclicRefreshRecodeSeeded
	vp8CyclicRefreshRecodeMapLive
)

type interFrameCyclicRefreshRecodeState struct {
	segmentation vp8enc.SegmentationConfig
	phase        vp8CyclicRefreshRecodePhase
	nextIndex    int
	q            int
}

func newInterFrameCyclicRefreshRecodeState(q int) interFrameCyclicRefreshRecodeState {
	return interFrameCyclicRefreshRecodeState{q: q}
}

func (s *interFrameCyclicRefreshRecodeState) isEnabled() bool {
	return s != nil && s.phase >= vp8CyclicRefreshRecodeEnabledUnseeded
}

func (s *interFrameCyclicRefreshRecodeState) isMapLive() bool {
	return s != nil && s.phase == vp8CyclicRefreshRecodeMapLive
}

func (e *VP8Encoder) interFrameCyclicRefreshSegmentationForRecode(state *interFrameCyclicRefreshRecodeState, refreshGolden bool) (vp8enc.SegmentationConfig, bool) {
	if state == nil {
		segmentation := e.cyclicRefreshSegmentationConfig(refreshGolden)
		return segmentation, segmentation.Enabled
	}
	if state.phase == vp8CyclicRefreshRecodeUninitialized {
		state.nextIndex = e.cyclicRefreshIndex
		state.segmentation = e.cyclicRefreshSegmentationConfigForQuantizer(refreshGolden, state.q)
		if state.segmentation.Enabled {
			state.phase = vp8CyclicRefreshRecodeEnabledUnseeded
		} else {
			state.phase = vp8CyclicRefreshRecodeDisabled
		}
	}
	return state.segmentation, state.isEnabled()
}

func (e *VP8Encoder) prepareInterFrameCyclicRefreshSegmentsForRecode(state *interFrameCyclicRefreshRecodeState, src vp8enc.SourceImage, rows int, cols int, modes []vp8enc.InterFrameMacroblockMode) int {
	if state == nil {
		return e.assignInterFrameStaticSegments(src, rows, cols, modes)
	}
	if state.phase == vp8CyclicRefreshRecodeEnabledUnseeded {
		state.nextIndex = e.assignInterFrameStaticSegmentsForQuantizer(src, rows, cols, modes, state.q)
		state.phase = vp8CyclicRefreshRecodeSeeded
	}
	return state.nextIndex
}

func (e *VP8Encoder) updateInterFrameCyclicRefreshAttemptMapForRecode(state *interFrameCyclicRefreshRecodeState, rows int, cols int, modes []vp8enc.InterFrameMacroblockMode) {
	if !state.isEnabled() {
		return
	}
	count := rows * cols
	if count <= 0 || len(e.cyclicRefreshAttemptMap) < count || len(modes) < count {
		return
	}
	updateCyclicRefreshMapFromInterFrame(modes[:count], e.cyclicRefreshAttemptMap[:count])
	state.phase = vp8CyclicRefreshRecodeMapLive
}

func (e *VP8Encoder) assignInterFrameStaticSegmentsForQuantizer(src vp8enc.SourceImage, rows int, cols int, modes []vp8enc.InterFrameMacroblockMode, q int) int {
	count := rows * cols
	if count <= 0 {
		return 0
	}
	refreshCount := e.cyclicRefreshMaxMBsPerFrameForQuantizer(rows, cols, q)
	var nextIndex int
	if len(e.cyclicRefreshMap) < count || len(e.cyclicRefreshAttemptMap) < count {
		nextIndex = vp8enc.AssignInterFrameStaticSegmentsWithMap(rows, cols, e.cyclicRefreshIndex, refreshCount, nil, modes)
	} else {
		copy(e.cyclicRefreshAttemptMap[:count], e.cyclicRefreshMap[:count])
		nextIndex = vp8enc.AssignInterFrameStaticSegmentsWithMap(rows, cols, e.cyclicRefreshIndex, refreshCount, e.cyclicRefreshAttemptMap[:count], modes)
	}
	// libvpx vp8/encoder/onyx_if.c cyclic_background_refresh lines 560-583:
	// under aggressive denoising (and only when block_count > 0 selected at
	// least one MB to walk, i.e. refreshCount > 0), the per-MB seg map is
	// re-derived from consec_zero_last vs the per-mode threshold, overriding
	// the cyclic-refresh-map walker's segment selection. The walker still
	// ran above to decrement map entries and advance cyclic_refresh_mode_index.
	if refreshCount > 0 && e.aggressiveDenoiseSegmentationActiveForQuantizer(q) {
		threshold := e.denoiser.params.ConsecZeroLast
		for index := range count {
			zeroLast := 0
			if index < len(e.consecZeroLast) {
				zeroLast = int(e.consecZeroLast[index])
			}
			if zeroLast > threshold {
				modes[index].SegmentID = vp8enc.StaticSegmentID
			} else {
				modes[index].SegmentID = 0
			}
		}
	}
	return nextIndex
}

// prepareInterFrameSkinMap mirrors libvpx vp8/encoder/pickinter.c:699-703
// (vp8_pick_inter_mode):
//
//	x->is_skin = 0;
//	if (!cpi->oxcf.screen_content_mode) {
//	  int block_index = mb_row * cpi->common.mb_cols + mb_col;
//	  x->is_skin = cpi->skin_map[block_index];
//	}
//
// libvpx applies no Speed/cpu_used gate at this read site, and the two
// downstream consumers — pickinter.c:507 (evaluate_inter_mode ZEROMV-LAST
// rd_adj=100 reset, mirrored at vp8_encoder_inter_rd.go:251,291) and
// pickinter.c:1230 (denoiser increase_denoising guard) — are also Speed-
// agnostic. The only gate on libvpx VP8 skin consumption is
// !cpi->oxcf.screen_content_mode, which the ScreenContentMode branch below
// already mirrors verbatim.
//
// Confirmation pin: no Speed-gated branch exists in libvpx
// v1.16.0 vp8/encoder/pickinter.c for the skin-detect short-circuit; do
// not add one. Any future Speed gate here would be a heuristic divergence
// from the libvpx reference.
func (e *VP8Encoder) prepareInterFrameSkinMap(src vp8enc.SourceImage, rows int, cols int) {
	count := rows * cols
	if count <= 0 || len(e.skinMap) < count {
		return
	}
	if e.opts.ScreenContentMode != 0 || e.opts.Deadline == DeadlineGoodQuality {
		clearUint8Map(e.skinMap[:count])
		return
	}
	computeSkinMap(src, rows, cols, e.consecZeroLast, e.skinMap[:count])
}

func (e *VP8Encoder) commitCyclicRefresh(rows int, cols int, nextIndex int, modes []vp8enc.InterFrameMacroblockMode) {
	count := rows * cols
	if count <= 0 {
		e.cyclicRefreshIndex = 0
		return
	}
	if len(e.cyclicRefreshMap) >= count && len(e.cyclicRefreshAttemptMap) >= count && len(modes) >= count {
		copy(e.cyclicRefreshMap[:count], e.cyclicRefreshAttemptMap[:count])
		updateCyclicRefreshMapFromInterFrame(modes[:count], e.cyclicRefreshMap[:count])
	}
	nextIndex %= count
	if nextIndex < 0 {
		nextIndex += count
	}
	e.cyclicRefreshIndex = nextIndex
}

func (e *VP8Encoder) commitLiveCyclicRefreshMap(rows int, cols int, nextIndex int) {
	count := rows * cols
	if count <= 0 {
		e.cyclicRefreshIndex = 0
		return
	}
	if len(e.cyclicRefreshMap) >= count && len(e.cyclicRefreshAttemptMap) >= count {
		copy(e.cyclicRefreshMap[:count], e.cyclicRefreshAttemptMap[:count])
	}
	nextIndex %= count
	if nextIndex < 0 {
		nextIndex += count
	}
	e.cyclicRefreshIndex = nextIndex
}

func (e *VP8Encoder) commitKeyFrameCyclicRefreshMap(rows int, cols int, modes []vp8enc.KeyFrameMacroblockMode, segmentationEnabled bool) {
	// Key frames do not feed back into libvpx's cyclic_refresh_map. The
	// keyframe cyclic_background_refresh call clears the packet segment map,
	// but encodeframe.c updates cyclic_refresh_map only after inter MBs.
	// Leave both the committed map and scratch attempt map untouched.
}

func updateCyclicRefreshMapFromInterFrame(modes []vp8enc.InterFrameMacroblockMode, refreshMap []int8) {
	count := min(len(modes), len(refreshMap))
	for index := range count {
		mode := modes[index]
		if mode.SegmentID != 0 {
			refreshMap[index] = -1
		} else if mode.Mode == vp8common.ZeroMV && mode.RefFrame == vp8common.LastFrame {
			if refreshMap[index] == 1 {
				refreshMap[index] = 0
			}
		} else {
			refreshMap[index] = 1
		}
	}
}

func (e *VP8Encoder) updateConsecutiveZeroLast(modes []vp8enc.InterFrameMacroblockMode) {
	if len(e.consecZeroLast) == 0 {
		return
	}
	updateConsecutiveZeroLast(modes, e.consecZeroLast)
	updateConsecutiveZeroLastWithDotSuppress(modes, e.consecZeroLastMVBias, e.dotArtifactChecked)
	clearBoolMap(e.dotArtifactChecked)
}

func updateConsecutiveZeroLast(modes []vp8enc.InterFrameMacroblockMode, counters []uint8) {
	count := min(len(modes), len(counters))
	for index := range count {
		mode := modes[index]
		if mode.RefFrame == vp8common.LastFrame && mode.Mode == vp8common.ZeroMV {
			if counters[index] < 255 {
				counters[index]++
			}
			continue
		}
		counters[index] = 0
	}
}

// updateConsecutiveZeroLastWithDotSuppress mirrors libvpx's
// consec_zero_last_mvbias counter: like consec_zero_last, but any MB that
// was checked for dot-artifact suppression this frame has the counter zeroed
// so the threshold gate gives the same MB a fresh chance after the next
// num_frames have passed.
func updateConsecutiveZeroLastWithDotSuppress(modes []vp8enc.InterFrameMacroblockMode, counters []uint8, dotChecked []bool) {
	count := min(len(modes), len(counters))
	for index := range count {
		mode := modes[index]
		if mode.RefFrame == vp8common.LastFrame && mode.Mode == vp8common.ZeroMV {
			if counters[index] < 255 {
				counters[index]++
			}
		} else {
			counters[index] = 0
		}
		if index < len(dotChecked) && dotChecked[index] {
			counters[index] = 0
		}
	}
}

func clearCyclicRefreshMap(refreshMap []int8) {
	for i := range refreshMap {
		refreshMap[i] = 0
	}
}

func clearBoolMap(values []bool) {
	for i := range values {
		values[i] = false
	}
}

func clearUint8Map(values []uint8) {
	for i := range values {
		values[i] = 0
	}
}

func (e *VP8Encoder) cyclicRefreshMaxMBsPerFrame(rows int, cols int) int {
	return e.cyclicRefreshMaxMBsPerFrameForQuantizer(rows, cols, e.rc.currentQuantizer)
}

func (e *VP8Encoder) cyclicRefreshMaxMBsPerFrameForQuantizer(rows int, cols int, q int) int {
	layers := 1
	if e.temporal.enabled {
		layers = e.temporal.pattern.Layers
	}
	return cyclicRefreshMaxMBsPerFrameForConfig(rows, cols, layers, e.opts.ScreenContentMode, q, e.rc.framesSinceKeyframe, e.lastInterSkipCount)
}

func cyclicRefreshMaxMBsPerFrameForConfig(rows int, cols int, layers int, screenContentMode int, q int, framesSinceKey int, lastSkipCount int) int {
	if min(rows, cols) <= 0 {
		return 0
	}
	count := rows * cols
	if screenContentMode > 0 {
		qpThreshold := 100
		if screenContentMode == 2 {
			qpThreshold = 80
		}
		if q >= qpThreshold {
			return count / 10
		}
		if framesSinceKey > 250 && q < 20 && lastSkipCount*100 > 95*count {
			return 0
		}
		return count / 20
	}
	return cyclicRefreshMaxMBsPerFrameForLayers(rows, cols, layers)
}

func cyclicRefreshMaxMBsPerFrameForLayers(rows int, cols int, layers int) int {
	if min(rows, cols) <= 0 {
		return 0
	}
	count := rows * cols
	switch layers {
	case 1:
		return count / 20
	case 2:
		return count / 10
	default:
		return count / 7
	}
}

// skinDetectionMaxSmallFrame matches libvpx's CIF threshold (352*288). Frames
// at or below this size use the SKIN_8X8 detector that subdivides each MB
// into four 8x8 sub-blocks; larger frames use the SKIN_16X16 single-sample.
const skinDetectionMaxSmallFrame = 352 * 288

func computeSkinMap(src vp8enc.SourceImage, rows int, cols int, consecZeroLast []uint8, skinMap []uint8) {
	count := rows * cols
	if count <= 0 || len(skinMap) < count || min(src.Width, src.Height) <= 0 {
		return
	}
	// A fully static frame cannot contain an eligible skin block. Avoid
	// rebuilding and smoothing a map whose complete result is known to be zero.
	if len(consecZeroLast) >= count {
		static := true
		for _, consecutive := range consecZeroLast[:count] {
			if consecutive <= 60 {
				static = false
				break
			}
		}
		if static {
			clear(skinMap[:count])
			return
		}
	}
	uvWidth := (src.Width + 1) >> 1
	uvHeight := (src.Height + 1) >> 1
	if src.Width*src.Height > skinDetectionMaxSmallFrame {
		computeSkinMap16x16(src, rows, cols, uvWidth, uvHeight, consecZeroLast, skinMap[:count])
		smoothSkinMap(rows, cols, skinMap[:count])
		return
	}
	for row := range rows {
		for col := range cols {
			index := row*cols + col
			consecutive := 0
			if len(consecZeroLast) > index {
				consecutive = int(consecZeroLast[index])
			}
			skin := computeSkin8x8Block(src, uvWidth, uvHeight, row, col, consecutive)
			if skin {
				skinMap[index] = 1
			} else {
				skinMap[index] = 0
			}
		}
	}
	smoothSkinMap(rows, cols, skinMap[:count])
}

func computeSkinMap16x16(src vp8enc.SourceImage, rows int, cols int, uvWidth int, uvHeight int, consecZeroLast []uint8, skinMap []uint8) {
	hasConsec := len(consecZeroLast) >= rows*cols
	fullCols := min(cols, (src.Width-8)/16)
	if uvFullCols := (uvWidth - 4) / 8; uvFullCols < fullCols {
		fullCols = uvFullCols
	}
	if fullCols < 0 {
		fullCols = 0
	}
	for row := range rows {
		yRow := row*16 + 7
		uvRow := row*8 + 3
		rowBase := row * cols
		inBoundsRow := uint(yRow) < uint(src.Height-1) && uint(uvRow) < uint(uvHeight-1) &&
			fullCols > 0 &&
			(yRow+1)*src.YStride+fullCols*16 <= len(src.Y) &&
			(uvRow+1)*src.UStride+fullCols*8 <= len(src.U) &&
			(uvRow+1)*src.VStride+fullCols*8 <= len(src.V)
		col := 0
		if inBoundsRow {
			y0 := src.Y[yRow*src.YStride:]
			y1 := src.Y[(yRow+1)*src.YStride:]
			u0 := src.U[uvRow*src.UStride:]
			u1 := src.U[(uvRow+1)*src.UStride:]
			v0 := src.V[uvRow*src.VStride:]
			v1 := src.V[(uvRow+1)*src.VStride:]
			skinRow := skinMap[rowBase : rowBase+fullCols]
			for ; col < fullCols; col++ {
				consecutive := 0
				if hasConsec {
					consecutive = int(consecZeroLast[rowBase+col])
				}
				if consecutive > 60 {
					skinRow[col] = 0
					continue
				}
				yc := col*16 + 7
				y := (int(y0[yc]) + int(y0[yc+1]) + int(y1[yc]) + int(y1[yc+1]) + 2) >> 2
				if y < skinYLow || y > skinYHigh {
					skinRow[col] = 0
					continue
				}
				uc := col*8 + 3
				u := (int(u0[uc]) + int(u0[uc+1]) + int(u1[uc]) + int(u1[uc+1]) + 2) >> 2
				v := (int(v0[uc]) + int(v0[uc+1]) + int(v1[uc]) + int(v1[uc+1]) + 2) >> 2
				shift := uint(0)
				if y < 60 {
					shift += 2
				}
				if consecutive > 25 {
					shift++
				}
				if skinChromaClasses[u*256+v]&(1<<shift) != 0 {
					skinRow[col] = 1
				} else {
					skinRow[col] = 0
				}
			}
		}
		for ; col < cols; col++ {
			index := rowBase + col
			consecutive := 0
			if len(consecZeroLast) > index {
				consecutive = int(consecZeroLast[index])
			}
			skin := false
			if consecutive <= 60 {
				yCol := col*16 + 7
				y, ok := average2x2InBounds(src.Y, src.YStride, src.Width, src.Height, yRow, yCol)
				if !ok {
					y = average2x2Clamped(src.Y, src.YStride, src.Width, src.Height, yRow, yCol)
				}
				if y >= skinYLow && y <= skinYHigh {
					uvCol := col*8 + 3
					u, ok := average2x2InBounds(src.U, src.UStride, uvWidth, uvHeight, uvRow, uvCol)
					if !ok {
						u = average2x2Clamped(src.U, src.UStride, uvWidth, uvHeight, uvRow, uvCol)
					}
					v, ok := average2x2InBounds(src.V, src.VStride, uvWidth, uvHeight, uvRow, uvCol)
					if !ok {
						v = average2x2Clamped(src.V, src.VStride, uvWidth, uvHeight, uvRow, uvCol)
					}
					motion := 1
					if consecutive > 25 {
						motion = 0
					}
					skin = skinPixel(y, u, v, motion)
				}
			}
			if skin {
				skinMap[index] = 1
			} else {
				skinMap[index] = 0
			}
		}
	}
}

// computeSkin8x8Block mirrors libvpx vp8_compute_skin_block in SKIN_8X8 mode:
// each MB is split into four 8x8 sub-blocks; for each sub-block we sample the
// center 2x2 average (Y at offset (3,3), UV at (1,1)) and run the skin-pixel
// test. The MB is classified skin if at least two of its sub-blocks are skin.
func computeSkin8x8Block(src vp8enc.SourceImage, uvWidth int, uvHeight int, mbRow int, mbCol int, consecZeroLast int) bool {
	if consecZeroLast > 60 {
		return false
	}
	motion := 1
	if consecZeroLast > 25 {
		motion = 0
	}
	numSkin := 0
	for sb := range 4 {
		yRow := mbRow*16 + (sb>>1)*8 + 3
		yCol := mbCol*16 + (sb&1)*8 + 3
		uvRow := mbRow*8 + (sb>>1)*4 + 1
		uvCol := mbCol*8 + (sb&1)*4 + 1
		ySample := average2x2Clamped(src.Y, src.YStride, src.Width, src.Height, yRow, yCol)
		if ySample < skinYLow || ySample > skinYHigh {
			if numSkin+3-sb < 2 {
				return false
			}
			continue
		}
		uSample := average2x2Clamped(src.U, src.UStride, uvWidth, uvHeight, uvRow, uvCol)
		vSample := average2x2Clamped(src.V, src.VStride, uvWidth, uvHeight, uvRow, uvCol)
		if skinPixel(ySample, uSample, vSample, motion) {
			numSkin++
			if numSkin >= 2 {
				return true
			}
		}
		if numSkin+3-sb < 2 {
			return false
		}
	}
	return false
}

func average2x2InBounds(plane []byte, stride int, width int, height int, y int, x int) (int, bool) {
	if uint(y) < uint(height-1) && uint(x) < uint(width-1) {
		off := y*stride + x
		if uint(off+stride+1) < uint(len(plane)) {
			sum := int(plane[off]) + int(plane[off+1]) + int(plane[off+stride]) + int(plane[off+stride+1])
			return (sum + 2) >> 2, true
		}
	}
	return 0, false
}

func average2x2Clamped(plane []byte, stride int, width int, height int, y int, x int) int {
	if min(min(stride, width), height) <= 0 || len(plane) == 0 {
		return 0
	}
	if uint(y) < uint(height-1) && uint(x) < uint(width-1) {
		off := y*stride + x
		if uint(off+stride+1) < uint(len(plane)) {
			sum := int(plane[off]) + int(plane[off+1]) + int(plane[off+stride]) + int(plane[off+stride+1])
			return (sum + 2) >> 2
		}
	}
	y = min(max(y, 0), height-1)
	x = min(max(x, 0), width-1)
	y1 := y
	y2 := min(y+1, height-1)
	x1 := x
	x2 := min(x+1, width-1)
	if y1*stride+x1 >= len(plane) || y1*stride+x2 >= len(plane) || y2*stride+x1 >= len(plane) || y2*stride+x2 >= len(plane) {
		return 0
	}
	sum := int(plane[y1*stride+x1]) + int(plane[y1*stride+x2]) + int(plane[y2*stride+x1]) + int(plane[y2*stride+x2])
	return (sum + 2) >> 2
}

func skinPixel(y int, cb int, cr int, motion int) bool {
	if y < skinYLow || y > skinYHigh {
		return false
	}
	if uint(cb) > 255 || uint(cr) > 255 {
		return classifySkinPixel(y, cb, cr, motion)
	}
	shift := uint(0)
	if y < 60 {
		shift += 2
	}
	if motion == 0 {
		shift++
	}
	return skinChromaClasses[cb*256+cr]&(1<<shift) != 0
}

var skinChromaClasses = func() [256 * 256]uint8 {
	var classes [256 * 256]uint8
	for cb := range 256 {
		for cr := range 256 {
			var flags uint8
			if classifySkinPixel(60, cb, cr, 1) {
				flags |= 1
			}
			if classifySkinPixel(60, cb, cr, 0) {
				flags |= 2
			}
			if classifySkinPixel(40, cb, cr, 1) {
				flags |= 4
			}
			if classifySkinPixel(40, cb, cr, 0) {
				flags |= 8
			}
			classes[cb*256+cr] = flags
		}
	}
	return classes
}()

func classifySkinPixel(y int, cb int, cr int, motion int) bool {
	if y < skinYLow || y > skinYHigh {
		return false
	}
	if cb == 128 && cr == 128 {
		return false
	}
	if cb > 150 && cr < 110 {
		return false
	}
	for i := range len(skinMean) {
		diff := evaluateSkinColorDifference(cb, cr, i)
		threshold := skinThreshold[i+1]
		if diff < threshold {
			if y < 60 && diff > 3*(threshold>>2) {
				return false
			}
			if motion == 0 && diff > threshold>>1 {
				return false
			}
			return true
		}
		if diff > threshold<<3 {
			return false
		}
	}
	return false
}

func evaluateSkinColorDifference(cb int, cr int, index int) int {
	cbQ6 := cb << 6
	crQ6 := cr << 6
	cbDelta := cbQ6 - skinMean[index][0]
	crDelta := crQ6 - skinMean[index][1]
	cbDiffQ12 := cbDelta * cbDelta
	cbcrDiffQ12 := cbDelta * crDelta
	crDiffQ12 := crDelta * crDelta
	cbDiffQ2 := (cbDiffQ12 + (1 << 9)) >> 10
	cbcrDiffQ2 := (cbcrDiffQ12 + (1 << 9)) >> 10
	crDiffQ2 := (crDiffQ12 + (1 << 9)) >> 10
	return skinInvCov[0]*cbDiffQ2 + skinInvCov[1]*cbcrDiffQ2 + skinInvCov[2]*cbcrDiffQ2 + skinInvCov[3]*crDiffQ2
}

func smoothSkinMap(rows int, cols int, skinMap []uint8) {
	if rows < 3 || cols < 3 || len(skinMap) < rows*cols {
		return
	}
	for row := 1; row < rows-1; row++ {
		for col := 1; col < cols-1; col++ {
			index := row*cols + col
			// The center is included in the original count. Existing skin survives
			// one nonzero neighbor; an empty center needs all eight neighbors.
			if skinMap[index] != 0 {
				if skinMap[index-cols-1] != 0 || skinMap[index-cols] != 0 || skinMap[index-cols+1] != 0 || skinMap[index-1] != 0 || skinMap[index+1] != 0 || skinMap[index+cols-1] != 0 || skinMap[index+cols] != 0 || skinMap[index+cols+1] != 0 {
					continue
				}
				skinMap[index] = 0
			} else if skinMap[index-cols-1] != 0 && skinMap[index-cols] != 0 && skinMap[index-cols+1] != 0 && skinMap[index-1] != 0 && skinMap[index+1] != 0 && skinMap[index+cols-1] != 0 && skinMap[index+cols] != 0 && skinMap[index+cols+1] != 0 {
				skinMap[index] = 1
			}
		}
	}
}

const (
	skinYLow  = 40
	skinYHigh = 220
)

var skinMean = [5][2]int{
	{7463, 9614},
	{6400, 10240},
	{7040, 10240},
	{8320, 9280},
	{6800, 9614},
}

var skinInvCov = [4]int{4107, 1663, 1663, 2157}
var skinThreshold = [6]int{1570636, 1400000, 800000, 800000, 800000, 800000}

// dotArtifactCandidate matches libvpx's check_dot_artifact_candidate
// (vp8/encoder/pickinter.c): a base-layer macroblock that has been ZEROMV-LAST
// for at least dotArtifactConsecZeroLastFrames consecutive frames and whose
// LAST reference shows a sharp corner gradient while the source remains flat
// is flagged as a candidate. Candidate count is capped per frame at MBs/10
// to avoid runaway suppression.
const (
	dotArtifactCornerGradLast      = 6
	dotArtifactCornerGradSource    = 3
	dotArtifactConsecZeroLastBase  = 30
	dotArtifactConsecZeroLastLayer = 20
	dotArtifactSuppressCapDivisor  = 10
)

// checkDotArtifactCandidate matches libvpx's check_dot_artifact_candidate
// (vp8/encoder/pickinter.c): tests Y, then U, then V channel corner gradients
// and triggers a 1.5x ZEROMV-LAST RD penalty when the LAST reference shows a
// sharp corner gradient while the source remains flat. Eligibility uses
// consec_zero_last_mvbias (the bias-only counter), which is reset for any
// MB this function checks so a triggered MB gets a fresh num_frames window.
func (e *VP8Encoder) checkDotArtifactCandidate(src vp8enc.SourceImage, lastRef *vp8common.Image, mbRow int, mbCol int, mbRows int, mbCols int) bool {
	if lastRef == nil {
		return false
	}
	if e.opts.ScreenContentMode != 0 {
		return false
	}
	if e.currentTemporalLayer != 0 {
		return false
	}
	totalMBs := mbRows * mbCols
	if totalMBs <= 0 {
		return false
	}
	cap := totalMBs / dotArtifactSuppressCapDivisor
	if e.mbsZeroLastDotSuppress >= cap {
		return false
	}
	index := mbRow*mbCols + mbCol
	if uint(index) >= uint(len(e.consecZeroLastMVBias)) {
		return false
	}
	threshold := dotArtifactConsecZeroLastBase
	if e.temporal.enabled && e.temporal.pattern.Layers > 1 {
		threshold = dotArtifactConsecZeroLastLayer
	}
	if int(e.consecZeroLastMVBias[index]) <= threshold {
		return false
	}
	// Mark this MB as checked so its mvbias counter resets at frame end,
	// regardless of whether the corner test below ultimately triggers.
	if index < len(e.dotArtifactChecked) {
		e.dotArtifactChecked[index] = true
	}
	if !dotArtifactCornerCandidateY(src, lastRef, mbRow, mbCol) &&
		!dotArtifactCornerCandidateUV(src.U, src.UStride, lastRef.U, lastRef.UStride, mbRow, mbCol) &&
		!dotArtifactCornerCandidateUV(src.V, src.VStride, lastRef.V, lastRef.VStride, mbRow, mbCol) {
		return false
	}
	// libvpx vp8/encoder/pickinter.c check_dot_artifact_candidate increments
	// the per-MACROBLOCK counter inside each corner-hit branch. We have a
	// single common increment because the corner test above returns true if
	// any of the four checks fired, matching libvpx's "first hit wins, then
	// bump counter and return 1" behaviour for one MB. The counter lives on
	// the encoder view (per-thread copy under threaded encode, since the row
	// worker takes a shallow copy of *e), which mirrors libvpx's per-thread
	// MACROBLOCK::mbs_zero_last_dot_suppress cap of MBs/10 reset frame-start
	// in vp8cx_init_mbrthread_data (ethreading.c:486) for helpers and in
	// vp8_set_speed_features for the main lane.
	e.mbsZeroLastDotSuppress++
	return true
}

func dotArtifactCornerCandidateY(src vp8enc.SourceImage, lastRef *vp8common.Image, mbRow int, mbCol int) bool {
	if lastRef == nil || src.Y == nil {
		return false
	}
	srcOff := mbRow*16*src.YStride + mbCol*16
	refOff := mbRow*16*lastRef.YStride + mbCol*16
	return dotArtifactCornerCheck(src.Y[srcOff:], src.YStride, lastRef.Y[refOff:], lastRef.YStride, 15)
}

func dotArtifactCornerCandidateUV(srcPlane []byte, srcStride int, lastPlane []byte, lastStride int, mbRow int, mbCol int) bool {
	if srcPlane == nil || lastPlane == nil {
		return false
	}
	srcOff := mbRow*8*srcStride + mbCol*8
	refOff := mbRow*8*lastStride + mbCol*8
	return dotArtifactCornerCheck(srcPlane[srcOff:], srcStride, lastPlane[refOff:], lastStride, 7)
}

func dotArtifactCornerCheck(srcMB []byte, srcStride int, refMB []byte, refStride int, shift int) bool {
	corners := [4][4]int{
		{0, 0, 1, 1},
		{0, shift, 1, -1},
		{shift, 0, -1, 1},
		{shift, shift, -1, -1},
	}
	for _, c := range corners {
		gradLast := macroblockCornerGradient(refMB, refStride, c[0], c[1], c[2], c[3])
		if gradLast < dotArtifactCornerGradLast {
			continue
		}
		gradSrc := macroblockCornerGradient(srcMB, srcStride, c[0], c[1], c[2], c[3])
		if gradSrc <= dotArtifactCornerGradSource {
			return true
		}
	}
	return false
}

// macroblockCornerGradient mirrors libvpx pickinter.c macroblock_corner_grad:
// max absolute delta from one corner pixel to its three immediate neighbours
// in the directions specified by sgnRow/sgnCol.
func macroblockCornerGradient(plane []byte, stride int, offRow int, offCol int, sgnRow int, sgnCol int) int {
	y1 := int(plane[offRow*stride+offCol])
	y2 := int(plane[offRow*stride+offCol+sgnCol])
	y3 := int(plane[(offRow+sgnRow)*stride+offCol])
	y4 := int(plane[(offRow+sgnRow)*stride+offCol+sgnCol])
	// Branchless |delta| via sign-mask XOR plus max() to fold the
	// per-neighbor d{1,2,3} max ladder into builtin calls.
	d1 := y1 - y2
	m1 := d1 >> mvKernelSignShift
	d1 = (d1 ^ m1) - m1
	d2 := y1 - y3
	m2 := d2 >> mvKernelSignShift
	d2 = (d2 ^ m2) - m2
	d3 := y1 - y4
	m3 := d3 >> mvKernelSignShift
	d3 = (d3 ^ m3) - m3
	return max(max(d1, d2), d3)
}
