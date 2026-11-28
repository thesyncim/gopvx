package codec

import (
	vp8common "github.com/thesyncim/govpx/internal/vp8/common"
	vp8dec "github.com/thesyncim/govpx/internal/vp8/decoder"
	vp8enc "github.com/thesyncim/govpx/internal/vp8/encoder"
	vp8tables "github.com/thesyncim/govpx/internal/vp8/tables"
)

type encoderPhase uint8

const (
	encoderPhaseInterReconstruct encoderPhase = iota
	encoderPhaseKeyReconstruct
	encoderPhaseLoopFilterPick
	encoderPhaseLoopFilterApply
	encoderPhasePacketWrite
)

// EncoderOptions configures a VP8 encoder.
type EncoderOptions struct {
	// Width and Height are the fixed visible dimensions accepted by EncodeInto.
	Width  int
	Height int

	// FPS sets a 1/FPS timebase when TimebaseNum and TimebaseDen are zero.
	FPS int

	// TimebaseNum is the numerator of the caller timebase.
	TimebaseNum int
	// TimebaseDen is the denominator of the caller timebase.
	TimebaseDen int

	// Threads selects the worker-goroutine count for the inter-frame
	// row-threaded macroblock pipeline.
	//
	//   - 0 is treated as 1.
	//   - 1 uses the serial reference path: no row-worker pool, no
	//     atomics or channel work in the reconstruction hot path.
	//   - Values >1 allocate a persistent row-worker pool and enable
	//     the libvpx-style wave-front inter-frame encode when the
	//     frame is large enough and oracle tracing is disabled.
	//     Thread counts are deterministic but produce a bitstream
	//     that may differ from Threads=1, matching libvpx.
	//   - Negative values return [ErrInvalidConfig].
	//
	// Mirrors libvpx's --threads / cpi->oxcf.multi_threaded.
	Threads int

	// RateControlMode selects VBR, CBR, constrained-quality, or VPX_Q behavior.
	RateControlMode RateControlMode
	// TargetBitrateKbps is the total target bitrate in kbps. Required.
	TargetBitrateKbps int
	// MinBitrateKbps optionally bounds runtime bitrate updates from below.
	// Zero means no lower bound.
	MinBitrateKbps int
	// MaxBitrateKbps optionally bounds runtime bitrate updates from above.
	// Zero means no upper bound.
	MaxBitrateKbps int

	// MinQuantizer is the lowest public 0..63 quantizer the encoder may use.
	MinQuantizer int
	// MaxQuantizer is the highest public 0..63 quantizer the encoder may use.
	MaxQuantizer int
	// QuantizerRangeSet forces MinQuantizer/MaxQuantizer to be honored even
	// when both are zero. When false, the all-zero range uses libvpx's default
	// 4..56 vpxenc range so zero-valued EncoderOptions remain useful.
	QuantizerRangeSet bool
	// CQLevel mirrors libvpx's VP8E_SET_CQ_LEVEL. [RateControlCQ] applies
	// it as a floor; [RateControlQ] validates and stores it like libvpx
	// VPX_Q. Zero uses libvpx's default level after MinQuantizer
	// resolution (a zero MinQuantizer is itself promoted to 4 first).
	CQLevel int

	// UndershootPct caps libvpx-style downward rate adjustment as a percentage
	// of the target frame size; valid range is [0, 100]. Zero uses the libvpx
	// default.
	UndershootPct int
	// OvershootPct caps libvpx-style upward rate adjustment as a percentage of
	// the target frame size; valid range is [0, 100]. Zero uses the libvpx
	// default.
	OvershootPct int

	// BufferSizeMs is the virtual rate-control buffer size in milliseconds.
	// Zero selects libvpx's default sizing.
	BufferSizeMs int
	// BufferInitialSizeMs is the initial virtual buffer fill in milliseconds.
	// Zero selects libvpx's default.
	BufferInitialSizeMs int
	// BufferOptimalSizeMs is the target virtual buffer fill in milliseconds.
	// Zero selects libvpx's default.
	BufferOptimalSizeMs int
	// MaxIntraBitratePct caps key-frame bitrate as a percentage of the
	// per-frame target. Zero disables the cap; valid range is non-negative.
	MaxIntraBitratePct int
	// GFCBRBoostPct controls golden-frame boost in CBR mode as a percentage of
	// the per-frame target. Zero uses libvpx's default; valid range is
	// non-negative.
	GFCBRBoostPct int

	// DropFrameAllowed enables rate-control frame dropping when
	// DropFrameWaterMark is positive.
	DropFrameAllowed bool
	// DropFrameWaterMark is the percentage of optimal_buffer_level at
	// which rate control begins dropping frames. Zero disables dropping.
	// Mirrors libvpx's rc_dropframe_thresh / oxcf.drop_frames_water_mark.
	DropFrameWaterMark int

	// TemporalScalability configures automatic temporal-layer scheduling.
	TemporalScalability TemporalScalabilityConfig

	// Deadline selects the encoder speed/quality operating mode.
	Deadline Deadline
	// CpuUsed selects the libvpx-style speed preset in [-16, 16].
	CpuUsed int
	// Tuning selects the PSNR or SSIM visual quality model.
	Tuning Tuning

	// KeyFrameInterval is the maximum GOP distance in frames. In
	// EncoderOptions, zero defaults to libvpx's startup default of 120.
	// Runtime SetKeyFrameInterval(0) mirrors libvpx's fixed interval of zero
	// and interval-forces every accepted input frame unless keyframes are
	// disabled by runtime control.
	KeyFrameInterval int
	// LookaheadFrames enables buffered encoding. When positive, EncodeInto
	// queues input frames and returns ErrFrameNotReady until enough future
	// frames are available; FlushInto drains the queue at end of stream.
	LookaheadFrames int
	// AutoAltRef gates automatic alternate-reference scheduling. When true,
	// LookaheadFrames > 1, and ErrorResilient is false, the driver inserts
	// hidden alt-ref frames from the lookahead window and flips the
	// alt-ref sign bias on the matching deferred show frame. Mirrors
	// libvpx's oxcf.play_alternate.
	AutoAltRef bool
	// AdaptiveKeyFrames enables libvpx-compatible one-pass auto-key recode.
	// Eligible visible inter frames are first encoded as inter frames; when
	// the committed inter-mode map crosses libvpx's intra-percentage
	// thresholds, the encoder discards that packet and recodes the same
	// source as a scene-cut keyframe.
	AdaptiveKeyFrames bool

	// ErrorResilient writes frames that reset inter-frame entropy adaptation.
	ErrorResilient bool
	// ErrorResilientPartitions mirrors libvpx's
	// VPX_ERROR_RESILIENT_PARTITIONS bit (set via `--error-resilient=2` or
	// `--error-resilient=3`). It enables the independent-prev-coef-context
	// algorithm in vp8_update_coef_probs (bitstream.c:879-928) so a lost
	// partition cannot corrupt the per-context coefficient-probability
	// tables. Off by default; the plain ErrorResilient bool maps to
	// VPX_ERROR_RESILIENT_DEFAULT, which does NOT touch the per-context
	// algorithm.
	ErrorResilientPartitions bool
	// TokenPartitions is VP8's token partition selector: 0=one, 1=two, 2=four, 3=eight.
	TokenPartitions int

	// Sharpness is the VP8 loop-filter sharpness level in [0, 7].
	Sharpness int
	// NoiseSensitivity mirrors libvpx's VP8E_SET_NOISE_SENSITIVITY: 0=off,
	// 1=Y denoise, 2=YUV denoise, 3=aggressive YUV denoise, 4=adaptive YUV
	// denoise. Levels 5 and 6 follow libvpx's default YUV denoise path.
	NoiseSensitivity int
	// ARNRMaxFrames is the alt-ref noise reduction temporal window in frames.
	// Mirrors libvpx's VP8E_SET_ARNR_MAXFRAMES. Zero disables ARNR.
	ARNRMaxFrames int
	// ARNRStrength is the alt-ref noise reduction filter strength in [0, 6].
	// Mirrors libvpx's VP8E_SET_ARNR_STRENGTH.
	ARNRStrength int
	// ARNRType selects the alt-ref filter direction: 1=backward, 2=forward,
	// 3=centered. Mirrors libvpx's VP8E_SET_ARNR_TYPE. Zero defaults to 3
	// (centered), matching libvpx.
	ARNRType int
	// TwoPassStats enables second-pass VBR planning when non-empty.
	TwoPassStats []FirstPassFrameStats
	// TwoPassVBRBiasPct controls second-pass VBR bias when stats are present.
	TwoPassVBRBiasPct int
	// TwoPassMinPct sets the second-pass minimum section bitrate percentage.
	TwoPassMinPct int
	// TwoPassMaxPct sets the second-pass maximum section bitrate percentage.
	TwoPassMaxPct int
	// ScreenContentMode mirrors libvpx's VP8E_SET_SCREEN_CONTENT_MODE:
	// 0=off, 1=on, 2=on with more aggressive rate control.
	ScreenContentMode int
	// RTCExternalRateControl mirrors libvpx's VP8E_SET_RTC_EXTERNAL_RATECTRL.
	// For VP8 this disables cyclic refresh and post-encode overshoot recode
	// while keeping rate-correction-factor updates active.
	RTCExternalRateControl bool
	encoderPhaseStatsOptions
	// StaticThreshold mirrors libvpx's VP8E_SET_STATIC_THRESHOLD /
	// oxcf.encode_breakout for first-pass and inter-frame static skips.
	StaticThreshold int
}

// EncodeResult is the value returned by [VP8Encoder.EncodeInto] and
// [VP8Encoder.FlushInto] for one call. Data is empty when the call
// produced no output (frame dropped by rate control or buffered by
// lookahead). PTS and Duration echo the caller-supplied values; the
// rate-control and temporal-layer accounting fields are populated even
// when Data is empty so callers can drive feedback loops on dropped
// frames.
type EncodeResult struct {
	// Data aliases the caller-provided output buffer passed to EncodeInto or
	// FlushInto. Copy it if it must outlive that buffer.
	Data []byte

	// KeyFrame reports whether Data is a VP8 key frame.
	KeyFrame bool
	// Dropped reports that rate control intentionally emitted no packet.
	Dropped bool
	// Droppable reports libvpx's encoded-frame discardability signal: true
	// when the frame updates no reference, entropy, or segmentation state.
	Droppable bool
	// SceneCut reports that adaptive or two-pass scene-cut logic promoted this
	// frame to a keyframe.
	SceneCut bool
	// LookaheadDepth reports queued future frames remaining after this frame.
	LookaheadDepth int
	// ARNRFiltered reports that the frame used alt-ref noise reduction.
	ARNRFiltered bool
	// Denoised reports that denoiser preprocessing changed the source.
	Denoised bool
	// FirstPassStats is populated from TwoPassStats when second-pass planning
	// drives this frame.
	FirstPassStats FirstPassFrameStats
	// TwoPassFrameTargetBits reports the second-pass VBR target when
	// TwoPassStats drives the frame.
	TwoPassFrameTargetBits int

	// PTS and Duration echo the caller-provided frame timing values.
	PTS      uint64
	Duration uint64

	// Quantizer is the public 0..63 quantizer. InternalQuantizer is the VP8
	// base qindex reported by libvpx's VP8E_GET_LAST_QUANTIZER control.
	Quantizer         int
	InternalQuantizer int

	// SizeBytes is len(Data) for emitted frames.
	SizeBytes int

	// TargetBitrateKbps is the active total target bitrate.
	TargetBitrateKbps int
	// FrameTargetBits is the final rate-control target for this frame.
	FrameTargetBits int
	// BufferLevelBits is the post-frame rate-control buffer level.
	BufferLevelBits int

	// TemporalLayerID is the emitted frame's temporal-layer index.
	TemporalLayerID int
	// TemporalLayerCount is the active temporal layer count.
	TemporalLayerCount int
	// TemporalLayerSync reports a WebRTC-style temporal sync frame.
	TemporalLayerSync bool
	// TL0PICIDX is the temporal-layer-zero picture index.
	TL0PICIDX uint8
	// TemporalLayerTargetBitrateKbps is the instantaneous bitrate assigned to
	// TemporalLayerID.
	TemporalLayerTargetBitrateKbps int
	// TemporalLayerCumulativeBitrateKbps reports the cumulative libvpx
	// ts_target_bitrate[] entry for TemporalLayerID.
	TemporalLayerCumulativeBitrateKbps int
	// TemporalLayerFrameBandwidthBits is the per-frame budget for the layer.
	TemporalLayerFrameBandwidthBits int
	// TemporalLayerBufferLevelBits is the post-frame layer buffer level.
	TemporalLayerBufferLevelBits int
	// TemporalLayerMaximumBufferBits is the layer buffer cap.
	TemporalLayerMaximumBufferBits int
	// TemporalLayerInputFrames counts input frames assigned to the layer.
	TemporalLayerInputFrames int
	// TemporalLayerEncodedFrames counts non-dropped frames assigned to the layer.
	TemporalLayerEncodedFrames int
	// TemporalLayerTotalEncodedFrames counts all encoded frames up to this frame.
	TemporalLayerTotalEncodedFrames int
	// TemporalLayerEncodedBits accumulates layer output bits.
	TemporalLayerEncodedBits int

	// PSNRHint is reserved for a future per-frame quality hint. It is
	// not currently populated and always reads as zero.
	PSNRHint float64
}

// VP8Encoder encodes caller-provided I420 images into raw VP8 frame
// payloads. A VP8Encoder is not safe for concurrent use by multiple
// goroutines; the optional worker pool selected by EncoderOptions.Threads
// is internal to a single encode call.
type VP8Encoder struct {
	opts EncoderOptions
	oracleTraceHolder

	cyclicRefreshMap                  []int8
	cyclicRefreshAttemptMap           []int8
	segmentationHeaderEnabled         bool
	lastSegmentationConfig            vp8enc.SegmentationConfig
	runtimePreserveSegmentation       bool
	runtimePreservedSegmentation      vp8enc.SegmentationConfig
	runtimePreserveSegmentationUpdate bool
	runtimeSegmentationUpdatePending  bool
	rtcExternalDisableCyclicRefresh   bool
	skinMap                           []uint8
	consecZeroLast                    []uint8
	lastInterZeroMVCount              int
	lastInterSkipCount                int

	// libvpx active-map: when enabled, MBs flagged 0 skip mode decision in
	// inter frames and code as ZEROMV-LAST with skip=1 (see pickinter.c
	// evaluate_inter_mode and rdopt.c rd_pick_inter_mode active_ptr checks).
	// Key frames ignore the map.
	activeMap        []uint8
	activeMapEnabled bool
	roi              roiMapState
	// segmentEncodeBreakout mirrors cpi->segment_encode_breakout. When
	// segmentation is enabled libvpx encodeframe.c always reads
	// segment_encode_breakout[segment_id] for x->encode_breakout.
	segmentEncodeBreakout [vp8common.MaxMBSegments]int
	// useROIStaticThreshold mirrors cpi->use_roi_static_threshold. vp8_set_roimap
	// sets it to 1 when any threshold is non-zero and never clears it.
	useROIStaticThreshold bool
	activityMap           []uint32
	activityAvg           uint32
	activityMapValid      bool
	// libvpx's TuneSSIM build_activity_map reuses MACROBLOCK.rdmult/rddiv
	// left by the last encoded macroblock; vp8_initialize_rd_consts updates
	// cpi->RDMULT/RDDIV but not the MACROBLOCK copies before the activity
	// probe runs. Carry that stale pair across frames for the probe's
	// optimize_mby trellis.
	activityProbeRDMult  int
	activityProbeRDDiv   int
	activityProbeRDValid bool

	// activityProbeStaleActZbinAdj mirrors libvpx's stale-act_zbin_adj
	// carry across recode attempts and frames. vp8cx_frame_init_quantizer
	// (vp8_quantize.c:433) resets cpi->mb.zbin_mode_boost to 0 at the head
	// of every vp8_encode_frame call, but cpi->mb.act_zbin_adj is left at
	// the value adjust_act_zbin (encodeframe.c:1071-1090) computed for the
	// PREVIOUS attempt's last encoded MB (mb_rows-1, mb_cols-1). The next
	// vp8cx_mb_init_quantizer call folds that stale value into
	// b->zbin_extra via the ZBIN_EXTRA_Y macro, and the activity probe's
	// vp8_quantize_mby then uses that bias for every MB it quantizes.
	// govpx mirrors that pointer lifetime exactly: zero on cold start
	// (matching VP8_COMP's calloc-zero init at onyx_if.c:1774), updated at
	// the end of every encoded frame to the activity-mask adjustment of
	// the last MB row's last column (so the next attempt / frame reads the
	// same stale value). The reset to zero on Reset() keeps the cold-start
	// trajectory deterministic.
	activityProbeStaleActZbinAdj int

	// activityProbeAboveContextSeeded mirrors libvpx's `xd->above_context !=
	// NULL` semantics at the entry of mb_activity_measure's optimize hook:
	//
	//   vp8/encoder/encodemb.c:436-438 vp8_optimize_mby short-circuits when
	//   xd->above_context is NULL. The VP8_COMP struct is zero-init at
	//   allocation (onyx_if.c:1774 memset). The first encode_mb_row of the
	//   first encoded frame assigns xd->above_context = cm->above_context
	//   (encodeframe.c:357); subsequent encode_mb_rows (same-frame recodes
	//   and every later frame) carry the non-NULL pointer.
	//
	// build_activity_map walks ALL macroblocks BEFORE encode_mb_row runs
	// (encodeframe.c:731). The probe's mb_activity_measure→vp8_encode_intra
	// path calls vp8_encode_intra16x16mby (which would invoke
	// vp8_optimize_mby when x->optimize=1) only on DC16 edge MBs, so the
	// activity SSE returned for the first frame's first attempt is biased
	// by exactly the trellis-skipped reconstruction on those edge MBs.
	//
	// Mirror the gate here: the activity probe forces optimize=false when
	// activityProbeAboveContextSeeded is false. The flag flips to true at
	// the start of every frame's first encode_mb_row equivalent (the
	// reconstructing key-frame / inter-frame coefficient pass), which
	// matches the libvpx pointer's lifetime exactly.
	activityProbeAboveContextSeeded bool

	// libvpx dot-artifact suppression: count of MBs that have biased
	// against ZEROMV-LAST this frame (capped at MBs/10), and the current
	// frame's temporal layer ID. See vp8/encoder/pickinter.c
	// check_dot_artifact_candidate. consecZeroLastMVBias mirrors
	// cpi->consec_zero_last_mvbias and resets to 0 on any MB that was
	// dot-suppression-checked this frame, so the threshold gate gives the
	// same MB a fresh chance after num_frames have passed.
	mbsZeroLastDotSuppress int
	currentTemporalLayer   int
	consecZeroLastMVBias   []uint8
	dotArtifactChecked     []bool

	// forceMaxQuantizer mirrors libvpx's cpi->force_maxqp. It is set when an
	// overshoot drop forces the *next* inter frame to be encoded at max Q
	// (vp8/encoder/ratectrl.c vp8_drop_encodedframe_overshoot) and disables
	// cyclic background refresh while it is set (vp8/encoder/onyx_if.c). The
	// flag is cleared after the next non-dropped frame commits.
	forceMaxQuantizer bool

	// carriedExternalRefresh mirrors libvpx refresh-mask state across dropped
	// frames. VP8E_SET_FRAME_FLAGS updates common.refresh_* before drop checks;
	// dropped frames clear ext_refresh_frame_flags_pending but do not restore
	// the default LAST-only refresh mask, so the next source frame inherits it.
	carriedExternalRefresh       bool
	carriedExternalRefreshLast   bool
	carriedExternalRefreshGolden bool
	carriedExternalRefreshAltRef bool

	// carriedExternalReference mirrors ref_frame_flags across dropped frames.
	// VP8E_SET_FRAME_FLAGS updates cpi->ref_frame_flags before drop checks,
	// and dropped frames do not restore the previous reference mask.
	carriedExternalReference       bool
	carriedExternalReferenceLast   bool
	carriedExternalReferenceGolden bool
	carriedExternalReferenceAltRef bool

	// carriedNoUpdateEntropy mirrors common.refresh_entropy_probs across
	// dropped frames. VP8_EFLAG_NO_UPD_ENTROPY sets it before drop checks;
	// libvpx only restores the default refresh-on state after a packet is
	// actually emitted, so a dropped no-update frame suppresses entropy
	// refresh on the next encoded frame.
	carriedNoUpdateEntropy bool

	// framePredictionError mirrors libvpx's cpi->mb.prediction_error for
	// the current inter encode attempt. The overshoot-drop gate reads it
	// before the caller updates lastPredErrorMB, matching onyx_if.c.
	framePredictionError int64

	// lastPredErrorMB mirrors libvpx's cpi->last_pred_err_mb
	// (vp8/encoder/onyx_int.h). After every non-key frame, libvpx records
	// `cpi->mb.prediction_error / cpi->common.MBs` into this field at
	// vp8/encoder/onyx_if.c:3978-3980; the next frame's
	// vp8_drop_encodedframe_overshoot consults it via the
	// `pred_err_mb > 2 * last_pred_err_mb` gate. govpx does not yet
	// accumulate cpi->mb.prediction_error during inter mode picking, so
	// this field stays at 0; the overshoot drop's inner gate therefore
	// never fires until pred_err tracking lands. Outer state management
	// (frames_since_last_drop_overshoot, force_maxqp clears) runs
	// regardless, matching libvpx for the common no-drop case.
	lastPredErrorMB int

	// Cross-frame inter-mode reference-frame probabilities. libvpx
	// (onyx_if.c init) seeds these with 63/128/128 and updates them after each
	// inter frame from observed mb_ref_frame counts (see
	// vp8_estimate_entropy_savings); RD scoring needs the previous-frame
	// values, not the per-frame static 128 default.
	refProbIntra                   uint8
	refProbLast                    uint8
	refProbGolden                  uint8
	refProbUseDefaultOnNextInterRD bool
	temporalLayerRefUsage          [vp8common.MaxRefFrames]int
	// libvpx update_rd_ref_frame_probs (onyx_if.c) adjusts the reference-frame
	// probabilities used by the *current* frame's RD scoring based on the
	// upcoming refresh policy. It tracks frames_since_golden and
	// source_alt_ref_active to drive the bumps; see update_golden_frame_stats
	// for the lifecycle of those counters.
	framesSinceGolden  int
	sourceAltRefActive bool
	// libvpx vp8/encoder/onyx_if.c automatic ARF scheduling state:
	// source_alt_ref_pending is set when the encoder has decided to
	// insert a hidden ARF on a future frame; alt_ref_source identifies
	// the lookahead entry that will become the ARF source so the
	// later show-frame can detect is_src_frame_alt_ref.
	// framesTillAltRefFrame counts down from the current ARF section
	// length so the encoder knows when to emit the hidden frame.
	sourceAltRefPending   bool
	altRefSourcePTS       uint64
	altRefSourceValid     bool
	framesTillAltRefFrame int
	// autoAltRefStash holds a single input frame deferred by the auto
	// alternate-reference driver. Emitting a hidden ARF in EncodeInto does
	// not pop the lookahead, leaving it at capacity; the user's source frame
	// is stashed here and flushed into the lookahead on the next call. The
	// stash is populated/consumed exclusively by vp8_encoder_altref_driver.go.
	autoAltRefStashValid    bool
	autoAltRefStashFrame    vp8common.FrameBuffer
	autoAltRefStashPTS      uint64
	autoAltRefStashDuration uint64
	autoAltRefStashFlags    EncodeFlags
	autoAltRefStashForceLF  bool
	// currentSourcePTS mirrors libvpx onyx_if.c's per-frame
	// `cpi->source` PTS so isSrcFrameAltRef can detect the deferred
	// show frame after a hidden ARF.
	currentSourcePTS uint64
	// libvpx vp8/encoder/onyx_if.c decide_key_frame heuristic compares
	// this_frame_percent_intra against last_frame_percent_intra; track
	// the rolling lookback here so the helper sees the same state libvpx
	// would.
	lastFramePercentIntra int
	// libvpx also carries a skip-false probability for inter RD costing. The
	// packet writer adapts the final value from this frame's skip counts; mode
	// decision uses the previous refreshed reference's value, clamped away from
	// the extremes.
	probSkipFalse      uint8
	lastSkipFalseProbs [3]uint8
	baseSkipFalseProbs [vp8common.QIndexRange]uint8

	lookahead []lookaheadEntry

	preprocess vp8common.FrameBuffer
	// arnrScratch is govpx's analogue of libvpx's `cpi->alt_ref_buffer`
	// (vp8/encoder/onyx_int.h, allocated in vp8/encoder/onyx_if.c with
	// VP8BORDERINPIXELS=32). When the auto-ARF driver fires the hidden
	// alt-ref encode, applyARNRFilter writes the temporal-filter output
	// into this buffer and preprocessSource redirects the encode source
	// to it (the libvpx `cpi->Source = force_src_buffer ? force_src_buffer
	// : &cpi->source->img;` branch in vp8_get_compressed_data). Every
	// downstream reader that consumes the source pixels for the ARF encode
	// — motion search, RD picker, inter-frame reconstruction, loop-filter
	// trial SSE — therefore reads the filtered pixels rather than the raw
	// lookahead source.
	arnrScratch    vp8common.FrameBuffer
	arnrLastSource vp8common.FrameBuffer
	arnrLastReady  bool
	// libvpx-style temporal denoiser. Maintains a parallel running_avg
	// stream (per reference) that mc-filters the source toward the picked
	// motion-compensated prediction, plus a per-MB FILTER/COPY/NoFilter
	// state machine. See vp8/encoder/denoising.c.
	denoiser denoiserState

	firstPassLastRef    vp8common.FrameBuffer
	firstPassGoldenRef  vp8common.FrameBuffer
	firstPassLastSource vp8common.FrameBuffer
	firstPassNewRef     vp8common.FrameBuffer
	firstPassCount      uint64

	twoPass twoPassState

	lookaheadRead  int
	lookaheadWrite int
	lookaheadCount int

	keyFrameModes   []vp8enc.KeyFrameMacroblockMode
	interFrameModes []vp8enc.InterFrameMacroblockMode
	// Mirrors libvpx's gf_active_flags map used by calc_gf_params. Each
	// macroblock stays active while it either uses GOLDEN/ALTREF or keeps a
	// LAST/ZEROMV prediction; non-zero/intra choices clear the flag.
	gfActiveMap []bool
	// libvpx's improved MV predictor reads the previous inter frame's
	// MODE_INFO grid (lfmv/lf_ref_frame) when the last coded frame was inter.
	lastFrameInterModeRefs   []vp8enc.InterFrameMVRef
	lastFrameInterModesValid bool
	lastCodedFrameType       vp8common.FrameType
	keyFrameCoeffs           []vp8enc.MacroblockCoefficients
	tokenAbove               []vp8enc.TokenContextPlanes
	// reconstructAboveTok is a per-frame scratch buffer reused by the
	// reconstructing key-frame and inter-frame builders to track each row's
	// above-token context without allocating per call. Sized by
	// NewVP8Encoder to geometry.MacroblockCols(width) and zeroed at the start
	// of every reconstruction pass. Distinct from tokenAbove to avoid
	// aliasing with the bitstream-pack stage that consumes tokenAbove
	// downstream of the build.
	reconstructAboveTok []vp8enc.TokenContextPlanes

	// partScratch holds reusable per-token-partition byte buffers for the
	// multi-token-partition packet writer (TokenPartitions in {1,2,3} maps
	// to 2/4/8 partitions). Single-partition mode (TokenPartitions=0, the
	// default) does not consult this; the field stays zero-valued. The
	// buffers grow to len(dst) lazily on the first multi-partition frame
	// and are reused thereafter so steady-state encodes hit zero
	// allocations even with --token-parts=N>1.
	partScratch vp8enc.PartitionScratch

	current   vp8common.FrameBuffer
	analysis  vp8common.FrameBuffer
	lastRef   vp8common.FrameBuffer
	goldenRef vp8common.FrameBuffer
	altRef    vp8common.FrameBuffer
	// Mirrors libvpx cpi->current_ref_frames[] for closest-reference policy.
	// Values are frameCount values from the encoded frame that last refreshed
	// or was copied into each reference buffer.
	referenceFrameNumbers [vp8common.MaxRefFrames]uint64
	// Mirrors libvpx gold_is_last / alt_is_last / gold_is_alt. These flags
	// prune duplicate reference candidates after refreshes make buffers alias.
	goldenRefAliasesLast          bool
	altRefAliasesLast             bool
	goldenRefAliasesAlt           bool
	pendingLookaheadSetReferences []queuedReferenceSet
	latestLookaheadSetReferences  []queuedReferenceSet
	nextReferenceSetSeq           uint64

	loopFilterPick vp8common.FrameBuffer
	loopFilterBest vp8common.FrameBuffer
	// loopFilterPickAlt is the second LF-trial scratch buffer used by the
	// full picker when running filt_low/filt_high trials concurrently at
	// Threads >= 2. Resized only when the row-worker pool exists; remains
	// zero-sized on Threads=1 so the canonical serial path stays
	// byte-identical with zero added cost.
	loopFilterPickAlt                    vp8common.FrameBuffer
	loopFilterPickReady                  bool
	loopFilterPickLevel                  uint8
	loopFilterPickBest                   bool
	loopFilterSegmentLF                  [vp8common.MaxMBSegments]int8
	reconstructModes                     []vp8dec.MacroblockMode
	reconstructTokens                    []vp8dec.MacroblockTokens
	currentIsLastRef                     bool
	previewPostProcessFlags              PostProcessFlag
	previewPostProcessDeblockingLevel    int
	previewPostProcessDeblockingLevelSet bool
	previewPostProcessNoiseLevel         int
	preview                              vp8common.FrameBuffer
	previewPostprocScratch               []byte
	previewPostprocState                 vp8dec.PostProcessState
	// Pointer fields grouped above the pure-value tables below so Go's GC
	// stops scanning VP8Encoder at PtrBytes (~12 KiB instead of ~90 KiB).
	rowWorkers                     *rowWorkerPool
	rdPickerCoefProbsActive        *vp8tables.CoefficientProbs
	rdPickerCoefTokenCostsActive   *vp8enc.CoefficientTokenCostTable
	interRDCoeffCacheScratchTarget *interRDCoeffCacheState
	fastInterLoopCtx               fastInterModeLoopContext
	// interRDCoeffCacheSlots carries predictorRef *vp8common.Image, so keep it
	// above the pure-value tables below to minimize VP8Encoder PtrBytes.
	interRDCoeffCacheSlots  [2]interRDCoeffCacheState
	interRDCoeffCacheWinner uint8
	// interCoefTokenRecords has only 48B of PtrBytes inside a 4 KiB struct,
	// so placing it last before the pure-value tail skips scanning its 4 KiB tail.
	interCoefTokenRecords      vp8enc.InterCoefficientTokenRecords
	interCoefTokenRecordsValid bool
	// Pointer-free threshold / histogram tables grouped below PtrBytes.
	timing                          timingState
	sourceTS                        encoderSourceTimestampState
	closed                          bool
	forceKeyFrame                   bool
	controlFrameFlags               EncodeFlags
	frameCount                      uint64
	lastChangeConfigWidth           int
	lastChangeConfigHeight          int
	horizScale                      uint8
	vertScale                       uint8
	keyFrameFrequency               int
	keyFramesDisabled               bool
	fixedKeyFrameCounter            int
	lastQuantizerPublic             int
	lastQuantizerInternal           int
	lastQuantizerValid              bool
	autoSpeed                       int
	avgPickModeTime                 int
	avgEncodeTime                   int
	autoSpeedFrameStartNS           int64
	configuredCPUUsed               int
	configuredCPUUsedValid          bool
	runtimePinnedCPUUsed            bool
	thisKeyFrameForced              bool
	ambientErr                      int
	cyclicRefreshIndex              int
	cyclicRefreshConfigured         bool
	rc                              rateControlState
	temporal                        temporalState
	savedContext                    savedCodingContext
	interRDThreshMult               [libvpxInterModeCount]int
	interRDThreshTouched            [libvpxInterModeCount]bool
	interModeCheckFreq              [libvpxInterModeCount]int
	interModeTestHitCounts          [libvpxInterModeCount]int
	interMBsTestedSoFar             int
	interModeErrorBins              [1024]uint32
	interModeSpeedErrorBins         [1024]uint32
	interRDFrameActive              bool
	interRDThreshBaselineGen        uint32
	interRDThreshBaselineSlots      [interRDThreshBaselineSlotCount]interRDThreshBaselineSlot
	interRDFrameBaseQIndex          int
	interRDDerivedThresh            [libvpxInterModeCount]int
	interRDDerivedBaseline          [libvpxInterModeCount]int
	interRDDerivedStamp             uint64
	interRDDerivedValid             bool
	interRDThreshFillSeq            uint32
	interRDFrameRefSearchOrder      [4]int8
	interRDFrameRefSearchOrderValid bool
	dequantTables                   vp8common.FrameDequantTables
	dequants                        [vp8common.MaxMBSegments]vp8common.MacroblockDequant
	reconstructScratch              vp8dec.IntraReconstructionScratch
	fastCoeffScratch                vp8FastCoeffScratch
	previewState                    vp8PreviewState
	previewFrameType                vp8common.FrameType
	previewBaseQIndex               int
	previewLoopFilterLevel          uint8
	previewFrameNumber              int
	// keyFrameCoefTokenCounts is populated by the threaded key-frame
	// reconstruction pass with the same per-thread count accumulation libvpx
	// later sums for vp8_update_coef_probs. Packet write consumes it only
	// when valid; serial keyframes keep the established row-major count walk.
	keyFrameCoefTokenCounts      vp8enc.InterCoefficientTokenCounts
	keyFrameCoefTokenCountsValid bool
	// interCoefTokenCounts is the Lane D per-frame coefficient token count
	// cache. Populated during single-threaded inter-frame accepted-MB
	// reconstruction (buildReconstructingInterFrameCoefficientsWithSegmentation)
	// and consumed by InterFramePacket.Write via PrebuiltCoefCounts so the
	// packet writer skips its own count walk. Reset at the start of each
	// reconstruction pass. interCoefTokenCountsValid gates consumption so
	// threaded reconstruct paths (which do not populate the cache) fall back
	// to recomputing during Write.
	interCoefTokenCounts      vp8enc.InterCoefficientTokenCounts
	interCoefTokenCountsValid bool
	// mtHelperYModeCountAccum / mtHelperUVModeCountAccum mirror libvpx's
	// per-helper `mb_row_ei[i].mb.ymode_count` / `uv_mode_count` accumulated
	// across every MT inter frame. Per libvpx v1.16.0
	// vp8/encoder/ethreading.c vp8cx_init_mbrthread_data the helper-thread
	// counts are NOT zeroed per frame (only main's are), so they carry
	// historical state into update_mbintra_mode_probs's branch-cost compare
	// in vp8/encoder/bitstream.c. govpx tracks them at encoder scope and
	// feeds the value as `YModeCountBias` / `UVModeCountBias` to the inter
	// packet writer; after pack the accumulator absorbs this frame's
	// helper-row intra-mode counts so the next MT frame sees the libvpx
	// MT-biased distribution. mtHelperRowAccumWorkerCount records the
	// worker partition the accumulator was last updated under so a thread
	// reconfiguration drops the stale snapshot, matching the libvpx
	// vp8cx_create_encoder_threads memset reset on thread-count changes.
	mtHelperYModeCountAccum     [vp8tables.YModeProbCount][2]int
	mtHelperUVModeCountAccum    [vp8tables.UVModeProbCount][2]int
	mtHelperRowAccumWorkerCount int
	mtHelperRowAccumValid       bool
	// lastInterReconstructWorkerCount records the worker count used by the
	// most recent inter-frame reconstruction (>=2 = MT, 0/1 = serial). Set
	// inside buildReconstructingInterFrameCoefficients{Threaded,WithSegmentation}
	// and read by the inter-packet writer dispatch in encodeInterFrameAttempt
	// to gate the libvpx-MT ymode/uv_mode_count bias hand-off.
	lastInterReconstructWorkerCount int
	// lastKeyFrameReconstructWorkerCount mirrors lastInterReconstructWorkerCount
	// for the key-frame path. libvpx VP8 MT uses the same helper threads for
	// both frame types and accumulates ymode_count / uv_mode_count on every
	// MB they process (sum_intra_stats fires on every KF MB and on inter
	// intra MBs, vp8/encoder/encodeframe.c:1067), so the mtHelper*CountAccum
	// rolls forward across keyframes too.
	lastKeyFrameReconstructWorkerCount int
	loopInfo                           vp8common.LoopFilterInfo
	// loopInfoAlt is the worker-private LoopFilterInfo for the
	// parallel filt_low/filt_high trials run by pickFull at Threads >= 2.
	// vp8dec.ApplyLoopFilterFullLumaConfiguredUnchecked mutates the
	// passed *LoopFilterInfo (via InitLoopFilterFrame) so the parallel
	// trial cannot share loopInfo with the calling goroutine's trial.
	loopInfoAlt     vp8common.LoopFilterInfo
	loopFilterLevel uint8
	// Mirror libvpx vp8/encoder/onyx_if.c set_default_lf_deltas /
	// vp8/encoder/bitstream.c pack_lf_deltas: the encoder signals the
	// mode/ref loop-filter deltas with `update=1` on the very first packed
	// frame (when xd->mode_ref_lf_delta_update is 1 from set_default_lf_deltas)
	// and clears the flag after the bitstream is written, so subsequent
	// frames pack `update=0` until something changes the deltas. We mirror
	// that by tracking whether the deltas have been signaled at least once
	// and what values were last signaled; the bitstream writer compares the
	// frame's deltas against that snapshot to decide whether to emit
	// `mode_ref_lf_delta_update`. The snapshot is committed to the encoder
	// state only on the accepted attempt (see commitKeyFrameAttempt /
	// commitInterFrameAttempt) so recode iterations see consistent state.
	lfDeltasSignaledOnce     bool
	lastSignaledRefLFDeltas  [vp8common.MaxRefLFDeltas]int8
	lastSignaledModeLFDeltas [vp8common.MaxModeLFDeltas]int8
	pendingLFDeltaUpdate     bool
	currentLFDeltaUpdate     bool
	coefProbs                vp8tables.CoefficientProbs
	// coefProbsLast/Golden/AltRef mirror libvpx vp8/encoder/onyx.h cpi->lfc_n,
	// cpi->lfc_g, cpi->lfc_a: per-reference snapshots of cm->fc.coef_probs
	// captured at the END of the most recent frame that refreshed that slot.
	// They are seeded to default at every keyframe (vp8_setup_key_frame copies
	// cpi->common.fc into all three) and updated independently per
	// refresh_last/refresh_golden/refresh_alt_ref_frame flags after a frame's
	// bitstream is packed.
	//
	// vp8_initialize_rd_consts (rdopt.c) feeds the RD picker's per-frame
	// fill_token_costs from one of these snapshots, choosing
	//
	//	l = refresh_alt_ref_frame ? lfc_a
	//	  : refresh_golden_frame  ? lfc_g
	//	  : lfc_n
	//
	// govpx's RD picker (selectRDInterFrameModeDecision via
	// buildPredictedMacroblockCoefficientsRD) needs this same selection so
	// frames that boost golden/altref score against the colder lfc_g/lfc_a
	// snapshot — which is exactly the condition that lets SPLITMV's
	// rd_threshes gate fire. See parity-close-r3-h-rd-scale.
	coefProbsLast                vp8tables.CoefficientProbs
	coefProbsGolden              vp8tables.CoefficientProbs
	coefProbsAltRef              vp8tables.CoefficientProbs
	coefProbsSnapshotsValid      bool
	rdPickerCoefTokenCosts       vp8enc.CoefficientTokenCostTable
	modeProbs                    vp8dec.ModeProbs
	subMVRefProbs                [3]uint8
	noUpdateEntropyCoefProbs     vp8tables.CoefficientProbs
	noUpdateEntropyModeProbs     vp8dec.ModeProbs
	noUpdateEntropySubMVRefProbs [3]uint8
	noUpdateEntropyContextValid  bool
	mvCostTables                 vp8enc.MotionVectorCostTables
	mvCostProbs                  [2][vp8tables.MVPCount]uint8
	mvCostTablesValid            bool
	threadedRowsActive           bool
	threadedHelperRowsActive     bool
}

// savedCodingContext mirrors libvpx vp8/encoder/ratectrl.c CODING_CONTEXT.
// vp8_save_coding_context snapshots these fields before the recode do-loop in
// encode_frame_to_data_rate; vp8_restore_coding_context puts them back when a
// recode attempt is rejected (Loop==1) so the next attempt sees the same
// pre-encode state. govpx defers entropy/skip-prob commits past the loop, so
// most fields are also untouched mid-loop, but the snapshot/restore pair makes
// that contract explicit and verifiable.
type savedCodingContext struct {
	// libvpx CODING_CONTEXT scalars.
	framesSinceKey        int
	filterLevel           uint8
	framesTillGFUpdateDue int
	framesSinceGolden     int
	thisFramePercentIntra int
	// libvpx CODING_CONTEXT array fields (mvc/ymode_prob/uv_mode_prob).
	// govpx stores MV/Y/UV/B mode probabilities in e.modeProbs
	// (vp8dec.ModeProbs), SPLITMV RD label probabilities in e.subMVRefProbs,
	// and coefficient probabilities in e.coefProbs.
	modeProbs     vp8dec.ModeProbs
	subMVRefProbs [3]uint8
	coefProbs     vp8tables.CoefficientProbs
	// libvpx also tracks ref-frame and skip-false probabilities across the
	// recode loop via cpi->prob_intra/prob_last/prob_gf and
	// cpi->prob_skip_false; govpx's per-attempt deferred restore covers them
	// inside one attempt, but the recode-loop snapshot pins the values that
	// survive a rejected attempt.
	refProbIntra                   uint8
	refProbLast                    uint8
	refProbGolden                  uint8
	refProbUseDefaultOnNextInterRD bool
	probSkipFalse                  uint8
	lastSkipFalseProbs             [3]uint8
	valid                          bool
}

// saveCodingContext mirrors libvpx vp8_save_coding_context. Called once before
// the encode/recode do-loop; the snapshot is consumed by restoreCodingContext
// when a recode attempt is rejected.
func (e *VP8Encoder) saveCodingContext() {
	e.savedContext = savedCodingContext{
		framesSinceKey:                 e.rc.framesSinceKeyframe,
		filterLevel:                    e.loopFilterLevel,
		framesTillGFUpdateDue:          e.rc.framesTillGFUpdateDue,
		framesSinceGolden:              e.framesSinceGolden,
		thisFramePercentIntra:          e.rc.thisFramePercentIntra,
		modeProbs:                      e.modeProbs,
		subMVRefProbs:                  e.subMVRefProbs,
		coefProbs:                      e.coefProbs,
		refProbIntra:                   e.refProbIntra,
		refProbLast:                    e.refProbLast,
		refProbGolden:                  e.refProbGolden,
		refProbUseDefaultOnNextInterRD: e.refProbUseDefaultOnNextInterRD,
		probSkipFalse:                  e.probSkipFalse,
		lastSkipFalseProbs:             e.lastSkipFalseProbs,
		valid:                          true,
	}
}

// restoreCodingContext mirrors libvpx vp8_restore_coding_context. Called when
// the recode loop decides to re-encode at a different Q so the next attempt
// starts from the pre-encode state captured by saveCodingContext.
func (e *VP8Encoder) restoreCodingContext() {
	if !e.savedContext.valid {
		return
	}
	e.rc.framesSinceKeyframe = e.savedContext.framesSinceKey
	e.loopFilterLevel = e.savedContext.filterLevel
	e.rc.framesTillGFUpdateDue = e.savedContext.framesTillGFUpdateDue
	e.framesSinceGolden = e.savedContext.framesSinceGolden
	e.rc.thisFramePercentIntra = e.savedContext.thisFramePercentIntra
	e.modeProbs = e.savedContext.modeProbs
	e.subMVRefProbs = e.savedContext.subMVRefProbs
	e.coefProbs = e.savedContext.coefProbs
	e.refProbIntra = e.savedContext.refProbIntra
	e.refProbLast = e.savedContext.refProbLast
	e.refProbGolden = e.savedContext.refProbGolden
	e.refProbUseDefaultOnNextInterRD = e.savedContext.refProbUseDefaultOnNextInterRD
	e.probSkipFalse = e.savedContext.probSkipFalse
	e.lastSkipFalseProbs = e.savedContext.lastSkipFalseProbs
}

type keyFrameEncodeAttempt struct {
	FrameCoefProbs    vp8tables.CoefficientProbs
	Size              int
	ProjectedSizeBits int
	// CoefSavingsBits and RefFrameSavingsBits expose the entropy-savings
	// breakdown that fed projectedFrameSizeBitsFromRate for this attempt.
	// Used by the oracle trace to localize entropy-savings parity gaps.
	// On key frames RefFrameSavingsBits is always 0.
	CoefSavingsBits     int
	RefFrameSavingsBits int
	LoopFilterLevel     uint8
	SharpnessLevel      uint8
	LFDeltaEnabled      bool
	LFDeltaUpdate       bool
	RefLFDeltas         [vp8common.MaxRefLFDeltas]int8
	ModeLFDeltas        [vp8common.MaxModeLFDeltas]int8
	RefreshEntropyProbs bool
	SegmentationEnabled bool
	SegmentationConfig  vp8enc.SegmentationConfig
}

type interFrameEncodeAttempt struct {
	Config            vp8enc.InterFrameStateConfig
	FrameCoefProbs    vp8tables.CoefficientProbs
	FrameYModeProbs   [vp8tables.YModeProbCount]uint8
	FrameUVModeProbs  [vp8tables.UVModeProbCount]uint8
	FrameMVProbs      [2][vp8tables.MVPCount]uint8
	RefFrame          vp8common.MVReferenceFrame
	Ref               *vp8common.Image
	Size              int
	ProjectedSizeBits int
	// PickerProjectedSizeBytes mirrors libvpx's pre-pack
	// cpi->projected_frame_size (totalrate >> 8) before
	// vp8_estimate_entropy_savings subtracts the coef / ref-frame savings.
	// vp8_drop_encodedframe_overshoot consumes this value at
	// onyx_if.c:3977 (i.e. before line 3986's savings subtraction), so the
	// overshoot drop gate must see the raw picker rate rather than the
	// post-savings projection or the final packed size. Always populated
	// for non-zero-ref attempts so the overshoot drop can fire even when
	// the recode loop is disabled.
	PickerProjectedSizeBytes int
	// OvershootDropped is set when the libvpx post-encode overshoot gate
	// fired for this attempt inside the inter recode loop.
	OvershootDropped bool
	// Entropy-savings breakdown (see keyFrameEncodeAttempt).
	CoefSavingsBits        int
	RefFrameSavingsBits    int
	ZeroReference          bool
	CyclicRefresh          bool
	CyclicRefreshNextIndex int
	CyclicRefreshMapLive   bool
	// Snapshot the picker-side prob_intra/last/gf the
	// per-MB RD pass consumed for this attempt (i.e. the values active
	// before the recode-loop defer restored the pre-attempt snapshot).
	// Used by the recode_iter trace to localize the first iter where
	// libvpx's rfct[INTRA] > 0 while govpx stays at 0.
	PickerProbIntra  int
	PickerProbLast   int
	PickerProbGolden int
}

// NewVP8Encoder creates a VP8 encoder with validated options. Allocations
// happen here, not on the hot path: per-frame buffers, the row-worker
// pool when EncoderOptions.Threads > 1, and rate-control state are sized
// for EncoderOptions.Width and EncoderOptions.Height.
//
// opts is validated up front; invalid combinations return
// [ErrInvalidConfig], [ErrInvalidBitrate], or [ErrInvalidQuantizer]
// without allocating any encoder state. Width, Height, FPS (or
// TimebaseNum/Den), and TargetBitrateKbps are required.
func NewVP8Encoder(opts EncoderOptions) (*VP8Encoder, error) {
	configuredCPUUsed := opts.CpuUsed
	normalized, timing, err := normalizeEncoderOptions(opts)
	if err != nil {
		return nil, err
	}

	cfg := defaultRateControlConfig(normalized)
	e := &VP8Encoder{
		opts:                   normalized,
		timing:                 timing,
		sourceTS:               newEncoderSourceTimestampState(timing),
		coefProbs:              vp8tables.DefaultCoefProbs,
		refProbIntra:           63,
		refProbLast:            128,
		refProbGolden:          128,
		probSkipFalse:          128,
		baseSkipFalseProbs:     vp8enc.DefaultBaseSkipFalseProbs,
		configuredCPUUsed:      configuredCPUUsed,
		configuredCPUUsedValid: true,
		// Seed the libvpx vp8_change_config last_w / last_h snapshot to the
		// initial coded dimensions so the first runtime config side-effect
		// pass with unchanged Width/Height does not spuriously promote the
		// next frame to a key frame. See VP8Encoder.lastChangeConfigWidth.
		lastChangeConfigWidth:  normalized.Width,
		lastChangeConfigHeight: normalized.Height,
	}
	if err := e.reallocateForDimensions(normalized.Width, normalized.Height); err != nil {
		return nil, err
	}
	e.resetInterRDThresholdMultipliers()
	vp8dec.ResetModeProbs(&e.modeProbs)
	e.subMVRefProbs = vp8enc.DefaultSubMVRefProbs
	e.resetNoUpdateEntropyRollbackContext()
	if err := e.initLookahead(normalized.Width, normalized.Height, normalized.LookaheadFrames); err != nil {
		return nil, err
	}
	// Cache frame dimensions on the rate-control state before
	// applyConfig so setBitrateKbps can apply the libvpx
	// raw-target-rate cap to the internal effective bitrate (see
	// libvpxClampToRawTargetRate). The user-facing
	// `targetBitrateKbps` is unaffected.
	e.rc.setFrameDimensions(normalized.Width, normalized.Height)
	if err := e.rc.applyConfig(cfg, timing); err != nil {
		return nil, err
	}
	e.applyChangeConfigSegmentEncodeBreakout()
	// libvpx vp8/encoder/ratectrl.c estimate_keyframe_frequency uses
	// cpi->output_framerate plus cpi->oxcf.auto_key/key_freq for the
	// first-keyframe bootstrap; seed the options that are not part of the
	// public rate-control config so early kf_bitrate_adjustment matches
	// libvpx.
	e.rc.keyFrameFrequency = normalized.KeyFrameInterval
	// Mirror libvpx vp8_cx_iface.c:377-378 auto_key derivation. See the
	// equivalent comment in vp8_encoder_lifecycle.go resetEncoderState.
	e.rc.autoKeyFrames = !e.keyFramesDisabled && normalized.KeyFrameInterval > 0
	e.keyFrameFrequency = normalized.KeyFrameInterval
	// libvpx vp8/encoder/onyx_if.c sets cpi->min_frame_bandwidth =
	// av_per_frame_bandwidth * two_pass_vbrmin_section / 100; mirror
	// that so calc_pframe_target_size's min_frame_target floor and
	// calcGFParams allocation_chunks see the same value.
	e.rc.minFrameBandwidth = vbrMinFrameBandwidthBits(e.rc.bitsPerFrame, normalized.TwoPassMinPct)
	// libvpx's one-pass VBR/CQ setup seeds a provisional GF countdown from
	// DEFAULT_GF_INTERVAL before the first key frame. The key-frame GOLDEN
	// refresh then decrements it, preventing an immediate frame-1 auto_gold
	// refresh.
	if e.rc.mode != RateControlCBR && len(normalized.TwoPassStats) == 0 {
		e.rc.framesTillGFUpdateDue = libvpxDefaultGFInterval
		e.rc.onePassAutoGold = true
	}
	// libvpx onyx_if.c vp8_create_compressor (line 1818 then re-overridden
	// at line 1886) leaves cpi->baseline_gf_interval == gf_interval_onepass_cbr
	// for any (CBR && !error_resilient) one-pass compressor, regardless of
	// MODE_REALTIME / MODE_GOODQUALITY / MODE_BESTQUALITY. All other one-pass
	// cohorts retain DEFAULT_GF_INTERVAL. Mirror that initial seed here so
	// vp8_setup_key_frame (ratectrl.c:269-273) reads the correct value at
	// first-keyframe time. Sentinel 0 defers gf_interval_onepass_cbr
	// derivation to libvpxKeyFrameSetupGFInterval (rows/cols are not final
	// until temporal config is settled).
	// libvpx onyx_if.c:1876 gates the GF-interval seeding on
	// `!cpi->oxcf.error_resilient_mode`, which is a bitmask so any of
	// {VPX_ERROR_RESILIENT_DEFAULT=1, VPX_ERROR_RESILIENT_PARTITIONS=2}
	// makes the predicate false. Mirror both bits here so the
	// ErrorResilientPartitions-only path takes the same DEFAULT_GF_INTERVAL
	// branch libvpx does.
	if e.rc.mode == RateControlCBR && !normalized.ErrorResilient && !normalized.ErrorResilientPartitions && len(normalized.TwoPassStats) == 0 {
		e.rc.baselineGFInterval = 0
	} else {
		e.rc.baselineGFInterval = libvpxDefaultGFInterval
	}
	// libvpx onyx_if.c:1857-1860 enables cyclic_refresh_mode for
	// `error_resilient_mode || (end_usage == USAGE_STREAM_FROM_SERVER &&
	// Mode <= 2)`, where error_resilient_mode is the libvpx bitmask
	// VPX_ERROR_RESILIENT_DEFAULT|VPX_ERROR_RESILIENT_PARTITIONS. Any bit
	// makes the predicate true, so ErrorResilientPartitions=true alone
	// (mask=2) is sufficient to enable the cyclic background refresh path
	// and the segmentation header it emits (KF: seg_map=0,
	// FeatureData[MB_LVL_ALT_Q][1]=Q/2-Q, TreeProbs default 255s).
	e.cyclicRefreshConfigured = normalized.ErrorResilient || normalized.ErrorResilientPartitions ||
		(e.rc.mode == RateControlCBR && len(normalized.TwoPassStats) == 0)
	e.rtcExternalDisableCyclicRefresh = normalized.RTCExternalRateControl
	if e.rc.mode == RateControlCQ {
		e.rc.currentQuantizer = e.rc.cqLevel
	} else {
		e.rc.currentQuantizer = e.rc.minQuantizer
	}
	e.rc.lastQuantizer = e.rc.currentQuantizer
	e.rc.lastInterQuantizer = e.rc.currentQuantizer
	e.opts.MinQuantizer = cfg.MinQuantizer
	e.opts.MaxQuantizer = cfg.MaxQuantizer
	e.opts.CQLevel = normalizedCQLevel(cfg.CQLevel, cfg.MinQuantizer)
	if err := e.temporal.configure(normalized.TemporalScalability, e.rc.targetBitrateKbps); err != nil {
		return nil, err
	}
	e.opts.TemporalScalability = e.temporal.config
	e.initializeTemporalLayerCodingStates()
	e.twoPass.configure(normalized.TwoPassStats, e.rc.bitsPerFrame, normalized.TwoPassVBRBiasPct, normalized.TwoPassMinPct, normalized.TwoPassMaxPct)
	e.twoPass.configureQuantizerBounds(e.rc.minQuantizer, e.rc.maxQuantizer)
	e.twoPass.configureErrorResilient(normalized.ErrorResilient || normalized.ErrorResilientPartitions)
	e.twoPass.configureFrameDims(e.opts.Width, e.opts.Height)
	e.configureTwoPassEstimateMaxQSpeedCorrection()
	// libvpx vp8_cx_iface.c sets cpi->oxcf.auto_key = (g_kf_mode ==
	// VPX_KF_AUTO && key_max_dist != 0). govpx's AdaptiveKeyFrames
	// mirrors VPX_KF_AUTO; key_max_dist > 0 mirrors the
	// KeyFrameInterval > 0 gate. Pass both through so prepareKFGroup
	// and framesToKey run the libvpx natural-KF walk with parity
	// bounds.
	e.twoPass.configureKeyFrameInterval(normalized.KeyFrameInterval, normalized.AdaptiveKeyFrames && normalized.KeyFrameInterval > 0)
	// libvpx vp8/encoder/firstpass.c frame_max_bits (lines 316-368)
	// dispatches on cpi->oxcf.end_usage. Translate govpx's
	// RateControlMode into the libvpx END_USAGE enum so the pass-2
	// allocator routes through the correct CBR/VBR branch at every
	// libvpx call site (firstpass.c lines 1602, 2162, 2657).
	e.twoPass.configureEndUsage(libvpxVP8EndUsageFromRateControlMode(e.rc.mode))
	if err := e.ensureRowWorkerPool(normalized.Width, normalized.Height); err != nil {
		return nil, err
	}
	return e, nil
}
