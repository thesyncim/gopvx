package codec

import (
	"image"

	"github.com/thesyncim/govpx/internal/pixel"
	"github.com/thesyncim/govpx/internal/vp9/common"
	vp9dec "github.com/thesyncim/govpx/internal/vp9/decoder"
	"github.com/thesyncim/govpx/internal/vp9/encoder"
)

const (
	vp9DenoiserCopyBlock uint8 = iota
	vp9DenoiserFilterBlock
)

const (
	vp9DenoiserLowLow int8 = iota
	vp9DenoiserLow
	vp9DenoiserMedium
	vp9DenoiserHigh
)

const (
	vp9DenoiserAvgIntra = iota
	vp9DenoiserAvgLast
	vp9DenoiserAvgGolden
	vp9DenoiserAvgAltRef
)

type vp9DenoiserPhase uint8

const (
	vp9DenoiserUnallocated  vp9DenoiserPhase = iota // buffers not yet allocated
	vp9DenoiserPendingReset                         // buffers allocated; reset running averages on next frame
	vp9DenoiserRunning                              // buffers allocated and running averages active
)

type vp9DenoiserState struct {
	source       image.YCbCr
	runningAvg   [4]image.YCbCr
	mcRunningAvg image.YCbCr

	width       int
	height      int
	sensitivity int8
	level       int8
	phase       vp9DenoiserPhase
}

func (d *vp9DenoiserState) setSensitivity(level int8) {
	if level <= 0 {
		d.sensitivity = 0
		d.level = vp9DenoiserLowLow
		return
	}
	if d.sensitivity == 0 && d.phase == vp9DenoiserRunning {
		d.phase = vp9DenoiserPendingReset
	}
	d.sensitivity = level
	d.level = vp9DenoiserLevelForSensitivity(level)
}

func (d *vp9DenoiserState) disable() {
	d.sensitivity = 0
	d.level = vp9DenoiserLowLow
	if d.phase == vp9DenoiserRunning {
		d.phase = vp9DenoiserPendingReset
	}
}

func vp9DenoiserLevelForSensitivity(level int8) int8 {
	switch {
	case level <= 0:
		return vp9DenoiserLowLow
	case level == 1:
		return vp9DenoiserLow
	case level == 2:
		return vp9DenoiserMedium
	default:
		return vp9DenoiserHigh
	}
}

func (d *vp9DenoiserState) ensure(width, height int) {
	d.setSensitivity(d.sensitivity)
	if d.phase != vp9DenoiserUnallocated && d.width == width && d.height == height {
		return
	}
	rect := image.Rect(0, 0, width, height)
	d.source = *image.NewYCbCr(rect, image.YCbCrSubsampleRatio420)
	for i := range d.runningAvg {
		d.runningAvg[i] = *image.NewYCbCr(rect, image.YCbCrSubsampleRatio420)
	}
	d.mcRunningAvg = *image.NewYCbCr(rect, image.YCbCrSubsampleRatio420)
	d.width = width
	d.height = height
	d.phase = vp9DenoiserPendingReset
}

func (d *vp9DenoiserState) active() bool {
	return d != nil && d.phase != vp9DenoiserUnallocated && d.sensitivity > 0 &&
		d.level > vp9DenoiserLowLow
}

func (e *VP9Encoder) prepareVP9DenoiserSource(img *image.YCbCr) *image.YCbCr {
	if e == nil || e.opts.NoiseSensitivity <= 0 {
		return img
	}
	e.denoiser.setSensitivity(e.opts.NoiseSensitivity)
	e.denoiser.ensure(e.opts.Width, e.opts.Height)
	if e.noiseEstimate.Enabled {
		e.denoiser.level = vp9DenoiserLevelForNoiseEstimate(
			e.noiseEstimate.Level)
	}
	if e.denoiser.level <= vp9DenoiserLowLow {
		return img
	}
	copyVP9LookaheadImage(&e.denoiser.source, img, e.opts.Width, e.opts.Height)
	copyVP9LookaheadImage(&e.denoiser.runningAvg[vp9DenoiserAvgIntra],
		img, e.opts.Width, e.opts.Height)
	return &e.denoiser.source
}

func vp9DenoiserLevelForNoiseEstimate(level encoder.NoiseLevel) int8 {
	switch level {
	case encoder.NoiseLevelLow:
		return vp9DenoiserLow
	case encoder.NoiseLevelMedium:
		return vp9DenoiserMedium
	case encoder.NoiseLevelHigh:
		return vp9DenoiserHigh
	default:
		return vp9DenoiserLowLow
	}
}

func (e *VP9Encoder) saveVP9DenoiserForCounts(inter *vp9InterEncodeState) bool {
	return e != nil && inter != nil && e.denoiser.active()
}

func (e *VP9Encoder) restoreVP9DenoiserAfterCounts(saved bool, input *image.YCbCr) {
	if e == nil || !saved || input == nil {
		return
	}
	copyVP9LookaheadImage(&e.denoiser.source, input,
		e.opts.Width, e.opts.Height)
	copyVP9LookaheadImage(&e.denoiser.runningAvg[vp9DenoiserAvgIntra],
		input, e.opts.Width, e.opts.Height)
}

func (e *VP9Encoder) canCommitVP9DenoiserCountState(replayTokens bool,
	kind vp9ModeTreeKind, seg *vp9dec.SegmentationParams,
) bool {
	return e.canUseVP9DenoiserCountState(replayTokens,
		e != nil && e.vp9CountCodingPreserved, kind, seg)
}

func (e *VP9Encoder) canDispatchVP9DenoiserCountRows(
	inter *vp9InterEncodeState, kind vp9ModeTreeKind,
	seg *vp9dec.SegmentationParams,
) bool {
	return e.canUseVP9DenoiserCountState(true,
		inter != nil && inter.preserveCodingState, kind, seg)
}

func (e *VP9Encoder) canUseVP9DenoiserCountState(replayTokens, preserved bool,
	kind vp9ModeTreeKind, seg *vp9dec.SegmentationParams,
) bool {
	if e == nil || !replayTokens || !preserved ||
		kind != vp9ModeTreeInterSource || !e.denoiser.active() ||
		e.svc.UseSvc || e.vp9ActiveSegmentMapCodingChooser() ||
		e.sf.DefaultMinPartitionSize < common.Block8x8 {
		return false
	}
	for segID := range vp9dec.MaxSegments {
		if vp9dec.SegFeatureActive(seg, segID, vp9dec.SegLvlRefFrame) {
			return false
		}
	}
	return true
}

func (e *VP9Encoder) finishVP9DenoiserFrame(header *vp9dec.UncompressedHeader, src *image.YCbCr) {
	if e == nil || header == nil || src == nil || !e.denoiser.active() {
		return
	}
	if header.FrameType == common.KeyFrame || header.IntraOnly || e.denoiser.phase == vp9DenoiserPendingReset {
		for idx := vp9DenoiserAvgLast; idx <= vp9DenoiserAvgAltRef; idx++ {
			copyVP9LookaheadImage(&e.denoiser.runningAvg[idx], src,
				e.opts.Width, e.opts.Height)
		}
		e.denoiser.phase = vp9DenoiserRunning
		return
	}
	intra := &e.denoiser.runningAvg[vp9DenoiserAvgIntra]
	refresh := e.vp9LogicalRefreshForFrame(header.RefreshFrameFlags)
	if refresh.Last && !refresh.Golden && !refresh.AltRef {
		// Common realtime path: swap the denoised INTRA buffer directly into
		// LAST instead of copying the full frame; the next frame overwrites
		// runningAvg[vp9DenoiserAvgIntra].
		e.denoiser.runningAvg[vp9DenoiserAvgLast], e.denoiser.runningAvg[vp9DenoiserAvgIntra] =
			e.denoiser.runningAvg[vp9DenoiserAvgIntra], e.denoiser.runningAvg[vp9DenoiserAvgLast]
		return
	}
	if refresh.Last {
		copyVP9LookaheadImage(&e.denoiser.runningAvg[vp9DenoiserAvgLast],
			intra, e.opts.Width, e.opts.Height)
	}
	if refresh.Golden {
		copyVP9LookaheadImage(&e.denoiser.runningAvg[vp9DenoiserAvgGolden],
			intra, e.opts.Width, e.opts.Height)
	}
	if refresh.AltRef {
		copyVP9LookaheadImage(&e.denoiser.runningAvg[vp9DenoiserAvgAltRef],
			intra, e.opts.Width, e.opts.Height)
	}
}

func (e *VP9Encoder) applyVP9DenoiserToInterBlock(inter *vp9InterEncodeState,
	miRows, miCols, miRow, miCol int, bsize common.BlockSize,
	decision vp9InterModeDecision,
) {
	if e == nil || inter == nil || !e.denoiser.active() ||
		e.denoiser.level <= vp9DenoiserLowLow ||
		e.denoiser.phase == vp9DenoiserPendingReset ||
		decision.isCompound || decision.refFrame <= vp9dec.IntraFrame ||
		bsize >= common.BlockSizes {
		return
	}
	blockW := int(common.Num4x4BlocksWideLookup[bsize]) << 2
	blockH := int(common.Num4x4BlocksHighLookup[bsize]) << 2
	x0 := miCol * common.MiSize
	y0 := miRow * common.MiSize
	if blockW <= 0 || blockH <= 0 || x0 < 0 || y0 < 0 ||
		x0+blockW > e.opts.Width || y0+blockH > e.opts.Height {
		return
	}
	if bsize == common.Block8x8 || bsize == common.Block8x16 ||
		bsize == common.Block16x8 ||
		(bsize == common.Block16x16 && e.opts.Width > 480 &&
			e.denoiser.level <= vp9DenoiserLow) {
		return
	}

	mv := decision.mv[0]
	motionMagnitude := int(mv.Row)*int(mv.Row) + int(mv.Col)*int(mv.Col)
	increase := e.denoiser.level >= vp9DenoiserHigh
	bestSSE := decision.distortion >> 4
	refFrame := decision.refFrame
	refSlot := decision.refSlot
	mode := decision.mode
	filter := decision.interpFilter
	lastSlot, lastOK := e.vp9ReferenceSlotForFrame(vp9dec.LastFrame)
	if !lastOK {
		return
	}
	if decision.refFrame == vp9dec.LastFrame {
		zeroSSE, ok := e.vp9DenoiserZeroLastSSE(x0, y0, blockW, blockH)
		if ok {
			sseDiff := int64(zeroSSE) - int64(bestSSE)
			if sseDiff <= int64(vp9DenoiserSSEDiffThresh(bsize, increase, motionMagnitude)) {
				refFrame = vp9dec.LastFrame
				refSlot = lastSlot
				mode = common.ZeroMv
				filter = vp9dec.InterpEighttap
				mv = vp9dec.MV{}
				bestSSE = zeroSSE
				motionMagnitude = 0
			}
		}
	} else {
		refFrame = vp9dec.LastFrame
		refSlot = lastSlot
		mode = common.ZeroMv
		filter = vp9dec.InterpEighttap
		mv = vp9dec.MV{}
		motionMagnitude = 0
		if zeroSSE, ok := e.vp9DenoiserZeroLastSSE(x0, y0, blockW, blockH); ok {
			bestSSE = zeroSSE
		}
	}
	if bestSSE > uint64(vp9DenoiserSSEThresh(bsize, increase)) ||
		motionMagnitude > vp9DenoiserNoiseMotionThresh(bsize, increase)<<3 {
		return
	}
	var mc *image.YCbCr
	if mv.Row == 0 && mv.Col == 0 {
		if avgIdx, ok := vp9DenoiserAvgIndexForRef(refFrame); ok {
			mc = &e.denoiser.runningAvg[avgIdx]
		}
	}
	if mc == nil {
		if !e.vp9DenoiserMCPredict(inter, miRows, miCols, miRow, miCol, bsize,
			refFrame, refSlot, mode, mv, filter) {
			return
		}
		mc = &e.denoiser.mcRunningAvg
	}

	src := &e.denoiser.source
	avg := &e.denoiser.runningAvg[vp9DenoiserAvgIntra]
	srcOff := y0*src.YStride + x0
	avgOff := y0*avg.YStride + x0
	mcOff := y0*mc.YStride + x0
	if vp9DenoiserFilter(src.Y[srcOff:], src.YStride,
		mc.Y[mcOff:], mc.YStride,
		avg.Y[avgOff:], avg.YStride,
		increase, bsize, motionMagnitude) == vp9DenoiserFilterBlock {
		copyVP9LumaBlock(src.Y[srcOff:], src.YStride,
			avg.Y[avgOff:], avg.YStride, blockW, blockH)
		applyVP9DenoiserToInterChromaBlock(src, avg, mc,
			x0, y0, blockW, blockH, bsize, increase, motionMagnitude)
		return
	}
	copyVP9LumaBlock(avg.Y[avgOff:], avg.YStride,
		src.Y[srcOff:], src.YStride, blockW, blockH)
}

func applyVP9DenoiserToInterChromaBlock(
	src *image.YCbCr, avg *image.YCbCr, mc *image.YCbCr,
	x0, y0, blockW, blockH int, bsize common.BlockSize,
	increase bool, motionMagnitude int,
) {
	uvX := x0 >> 1
	uvY := y0 >> 1
	uvW := blockW >> 1
	uvH := blockH >> 1
	if uvW <= 0 || uvH <= 0 {
		return
	}
	uvNumPelsLog2 := vp9DenoiserNumPelsLog2(bsize) - 2
	srcOff := uvY*src.CStride + uvX
	avgOff := uvY*avg.CStride + uvX
	mcOff := uvY*mc.CStride + uvX
	uFilter := vp9DenoiserFilterPlane(src.Cb[srcOff:], src.CStride,
		mc.Cb[mcOff:], mc.CStride,
		avg.Cb[avgOff:], avg.CStride,
		uvW, uvH, uvNumPelsLog2, increase, motionMagnitude)
	vFilter := vp9DenoiserFilterPlane(src.Cr[srcOff:], src.CStride,
		mc.Cr[mcOff:], mc.CStride,
		avg.Cr[avgOff:], avg.CStride,
		uvW, uvH, uvNumPelsLog2, increase, motionMagnitude)
	if uFilter == vp9DenoiserFilterBlock &&
		vFilter == vp9DenoiserFilterBlock {
		copyVP9PlaneBlock(src.Cb[srcOff:], src.CStride,
			avg.Cb[avgOff:], avg.CStride, uvW, uvH)
		copyVP9PlaneBlock(src.Cr[srcOff:], src.CStride,
			avg.Cr[avgOff:], avg.CStride, uvW, uvH)
		return
	}
	copyVP9PlaneBlock(avg.Cb[avgOff:], avg.CStride,
		src.Cb[srcOff:], src.CStride, uvW, uvH)
	copyVP9PlaneBlock(avg.Cr[avgOff:], avg.CStride,
		src.Cr[srcOff:], src.CStride, uvW, uvH)
}

func (e *VP9Encoder) vp9DenoiserZeroLastSSE(x0, y0, blockW, blockH int) (uint64, bool) {
	if e == nil || !e.denoiser.active() {
		return 0, false
	}
	src := &e.denoiser.source
	last := &e.denoiser.runningAvg[vp9DenoiserAvgLast]
	if len(src.Y) == 0 || len(last.Y) == 0 {
		return 0, false
	}
	return encoder.BlockSSE(src.Y, src.YStride, last.Y, last.YStride,
		x0, y0, x0, y0, blockW, blockH), true
}

func (e *VP9Encoder) vp9DenoiserMCPredict(inter *vp9InterEncodeState,
	miRows, miCols, miRow, miCol int, bsize common.BlockSize,
	refFrame int8, refSlot int, mode common.PredictionMode, mv vp9dec.MV,
	filter vp9dec.InterpFilter,
) bool {
	avgIdx, ok := vp9DenoiserAvgIndexForRef(refFrame)
	if !ok || refSlot < 0 || refSlot >= len(e.refFrames) {
		return false
	}
	savedReconFrame := e.reconFrame
	savedReconY, savedReconU, savedReconV := e.reconY, e.reconU, e.reconV
	savedRef := e.refFrames[refSlot]
	savedInterRef := inter.ref

	e.reconFrame = vp9ImageFromYCbCr(&e.denoiser.mcRunningAvg)
	e.reconY = e.reconFrame.Y
	e.reconU = e.reconFrame.U
	e.reconV = e.reconFrame.V
	e.refFrames[refSlot] = vp9ReferenceFrameFromYCbCr(
		&e.denoiser.runningAvg[avgIdx])
	inter.ref = &e.refFrames[refSlot]

	mi := vp9dec.NeighborMi{
		SbType:       bsize,
		Mode:         mode,
		InterpFilter: uint8(filter),
		RefFrame:     [2]int8{refFrame, vp9dec.NoRefFrame},
		Mv:           [2]vp9dec.MV{mv},
	}
	ok = e.predictVP9InterBlock(inter, miRows, miCols, miRow, miCol, bsize, &mi)

	inter.ref = savedInterRef
	e.refFrames[refSlot] = savedRef
	e.reconFrame = savedReconFrame
	e.reconY, e.reconU, e.reconV = savedReconY, savedReconU, savedReconV
	return ok
}

func vp9DenoiserAvgIndexForRef(refFrame int8) (int, bool) {
	switch refFrame {
	case vp9dec.LastFrame:
		return vp9DenoiserAvgLast, true
	case vp9dec.GoldenFrame:
		return vp9DenoiserAvgGolden, true
	case vp9dec.AltrefFrame:
		return vp9DenoiserAvgAltRef, true
	default:
		return 0, false
	}
}

func vp9ReferenceFrameFromYCbCr(img *image.YCbCr) vp9ReferenceFrame {
	return vp9ReferenceFrame{
		img:   vp9ImageFromYCbCr(img),
		y:     img.Y,
		u:     img.Cb,
		v:     img.Cr,
		valid: true,
	}
}

func vp9ImageFromYCbCr(img *image.YCbCr) Image {
	return Image{
		Width:   img.Rect.Dx(),
		Height:  img.Rect.Dy(),
		Y:       img.Y,
		U:       img.Cb,
		V:       img.Cr,
		YStride: img.YStride,
		UStride: img.CStride,
		VStride: img.CStride,
	}
}

func vp9DenoiserFilter(sig []byte, sigStride int, mcAvg []byte, mcAvgStride int,
	avg []byte, avgStride int, increase bool, bsize common.BlockSize,
	motionMagnitude int,
) uint8 {
	blockW := int(common.Num4x4BlocksWideLookup[bsize]) << 2
	blockH := int(common.Num4x4BlocksHighLookup[bsize]) << 2
	return vp9DenoiserFilterPlane(sig, sigStride, mcAvg, mcAvgStride,
		avg, avgStride, blockW, blockH, vp9DenoiserNumPelsLog2(bsize),
		increase, motionMagnitude)
}

func vp9DenoiserFilterPlane(sig []byte, sigStride int, mcAvg []byte, mcAvgStride int,
	avg []byte, avgStride int, blockW, blockH, numPelsLog2 int,
	increase bool, motionMagnitude int,
) uint8 {
	adj := [3]int{3, 4, 6}
	shiftInc := 1
	if motionMagnitude <= vp9DenoiserMotionMagnitudeThreshold {
		if increase {
			shiftInc = 2
		}
		adj[0] += shiftInc
		adj[1] += shiftInc
		adj[2] += shiftInc
	}

	strongThresh := vp9DenoiserTotalAdjStrongThreshForPixels(numPelsLog2, increase)
	weakThresh := vp9DenoiserTotalAdjWeakThreshForPixels(numPelsLog2, increase)
	if filterBlock, ok := pixel.VP9DenoisePlane(
		sig, sigStride, mcAvg, mcAvgStride, avg, avgStride,
		blockW, blockH, numPelsLog2,
		adj[0], adj[1], adj[2], vp9DenoiserAbsdiffThresh(increase),
		strongThresh, weakThresh,
	); ok {
		if filterBlock {
			return vp9DenoiserFilterBlock
		}
		return vp9DenoiserCopyBlock
	}

	totalAdj := 0
	for y := range blockH {
		sigRow := sig[y*sigStride : y*sigStride+blockW : y*sigStride+blockW]
		mcRow := mcAvg[y*mcAvgStride : y*mcAvgStride+blockW : y*mcAvgStride+blockW]
		avgRow := avg[y*avgStride : y*avgStride+blockW : y*avgStride+blockW]
		for x := range blockW {
			diff := int(mcRow[x]) - int(sigRow[x])
			absdiff := vp9AbsInt(diff)
			if absdiff <= vp9DenoiserAbsdiffThresh(increase) {
				avgRow[x] = mcRow[x]
				totalAdj += diff
				continue
			}
			var adjustment int
			switch {
			case absdiff >= 4 && absdiff <= 7:
				adjustment = adj[0]
			case absdiff >= 8 && absdiff <= 15:
				adjustment = adj[1]
			default:
				adjustment = adj[2]
			}
			if diff > 0 {
				avgRow[x] = byte(min(255, int(sigRow[x])+adjustment))
				totalAdj += adjustment
			} else {
				avgRow[x] = byte(max(0, int(sigRow[x])-adjustment))
				totalAdj -= adjustment
			}
		}
	}
	if vp9AbsInt(totalAdj) <= strongThresh {
		return vp9DenoiserFilterBlock
	}

	delta := ((vp9AbsInt(totalAdj) - strongThresh) >>
		uint(numPelsLog2)) + 1
	if delta >= 4 {
		return vp9DenoiserCopyBlock
	}

	for y := range blockH {
		sigRow := sig[y*sigStride : y*sigStride+blockW : y*sigStride+blockW]
		mcRow := mcAvg[y*mcAvgStride : y*mcAvgStride+blockW : y*mcAvgStride+blockW]
		avgRow := avg[y*avgStride : y*avgStride+blockW : y*avgStride+blockW]
		for x := range blockW {
			diff := int(mcRow[x]) - int(sigRow[x])
			adjustment := min(vp9AbsInt(diff), delta)
			if diff > 0 {
				avgRow[x] = byte(max(0, int(avgRow[x])-adjustment))
				totalAdj -= adjustment
			} else {
				avgRow[x] = byte(min(255, int(avgRow[x])+adjustment))
				totalAdj += adjustment
			}
		}
	}
	if vp9AbsInt(totalAdj) <= weakThresh {
		return vp9DenoiserFilterBlock
	}
	return vp9DenoiserCopyBlock
}

const vp9DenoiserMotionMagnitudeThreshold = 8 * 3

func vp9DenoiserAbsdiffThresh(increase bool) int {
	if increase {
		return 4
	}
	return 3
}

func vp9DenoiserNoiseMotionThresh(_ common.BlockSize, _ bool) int {
	return 625
}

func vp9DenoiserSSEThresh(bsize common.BlockSize, increase bool) int {
	if increase {
		return (1 << uint(vp9DenoiserNumPelsLog2(bsize))) * 80
	}
	return (1 << uint(vp9DenoiserNumPelsLog2(bsize))) * 40
}

func vp9DenoiserSSEDiffThresh(bsize common.BlockSize, increase bool, motionMagnitude int) int {
	if motionMagnitude > vp9DenoiserNoiseMotionThresh(bsize, increase) {
		if increase {
			return (1 << uint(vp9DenoiserNumPelsLog2(bsize))) << 2
		}
		return 0
	}
	return (1 << uint(vp9DenoiserNumPelsLog2(bsize))) << 4
}

func vp9DenoiserTotalAdjStrongThreshForPixels(numPelsLog2 int, increase bool) int {
	if increase {
		return (1 << uint(numPelsLog2)) * 3
	}
	return (1 << uint(numPelsLog2)) * 2
}

func vp9DenoiserTotalAdjWeakThreshForPixels(numPelsLog2 int, increase bool) int {
	return vp9DenoiserTotalAdjStrongThreshForPixels(numPelsLog2, increase)
}

func vp9DenoiserNumPelsLog2(bsize common.BlockSize) int {
	return int(common.BWidthLog2Lookup[bsize]+common.BHeightLog2Lookup[bsize]) + 4
}

func copyVP9LumaBlock(dst []byte, dstStride int, src []byte, srcStride int, width int, height int) {
	copyVP9PlaneBlock(dst, dstStride, src, srcStride, width, height)
}

func copyVP9PlaneBlock(dst []byte, dstStride int, src []byte, srcStride int, width int, height int) {
	pixel.CopyBlock(src, srcStride, dst, dstStride, width, height)
}
