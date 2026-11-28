// VP8 codec implementation aligned with libvpx v1.16.0.
package codec

import (
	vp8enc "github.com/thesyncim/govpx/internal/vp8/encoder"
)

type encodeSourceMetadata struct {
	lookaheadDepth     int
	arnrDistance       int
	forceLFDeltaUpdate bool
	internalInvisible  bool
	arnrFiltered       bool
	denoised           bool
}

func (e *VP8Encoder) initPreprocessFrames(width int, height int) error {
	if err := e.preprocess.Resize(width, height, 32, 32); err != nil {
		return ErrInvalidConfig
	}
	if e.opts.AutoAltRef || (e.opts.ARNRMaxFrames > 1 && e.lookaheadEnabled()) {
		if err := e.ensureARNRBuffers(width, height); err != nil {
			return err
		}
	}
	return nil
}

// padSourceIfNeeded copies non-macroblock-aligned caller planes into the
// encoder's pre-allocated padded frame buffer with visible-to-coded edge
// replication and border extension, matching libvpx's YV12_BUFFER_CONFIG
// source layout. Macroblock-aligned inputs (width and height multiples of 16)
// already cover every full 16x16 luma and 8x8 chroma block and stay zero-copy.
func (e *VP8Encoder) padSourceIfNeeded(source vp8enc.SourceImage) vp8enc.SourceImage {
	if source.Width%16 == 0 && source.Height%16 == 0 {
		return source
	}
	if e.preprocess.Img.Width != source.Width || e.preprocess.Img.Height != source.Height {
		if err := e.preprocess.Resize(source.Width, source.Height, 32, 32); err != nil {
			return source
		}
	}
	vp8enc.CopySourceToFrameBuffer(&e.preprocess, source)
	return vp8enc.SourceImageFromImage(&e.preprocess.Img)
}

func (e *VP8Encoder) ensureARNRBuffers(width int, height int) error {
	if e.arnrScratch.Img.Width != width || e.arnrScratch.Img.Height != height {
		if err := e.arnrScratch.Resize(width, height, 32, 32); err != nil {
			return ErrInvalidConfig
		}
	}
	if e.arnrLastSource.Img.Width != width || e.arnrLastSource.Img.Height != height {
		if err := e.arnrLastSource.Resize(width, height, 32, 32); err != nil {
			return ErrInvalidConfig
		}
	}
	return nil
}

func (e *VP8Encoder) ensureFirstPassBuffers(width int, height int) error {
	if e.firstPassLastRef.Img.Width != width || e.firstPassLastRef.Img.Height != height {
		if err := e.firstPassLastRef.Resize(width, height, 32, 32); err != nil {
			return ErrInvalidConfig
		}
	}
	if e.firstPassGoldenRef.Img.Width != width || e.firstPassGoldenRef.Img.Height != height {
		if err := e.firstPassGoldenRef.Resize(width, height, 32, 32); err != nil {
			return ErrInvalidConfig
		}
	}
	if e.firstPassLastSource.Img.Width != width || e.firstPassLastSource.Img.Height != height {
		if err := e.firstPassLastSource.Resize(width, height, 32, 32); err != nil {
			return ErrInvalidConfig
		}
	}
	if e.firstPassNewRef.Img.Width != width || e.firstPassNewRef.Img.Height != height {
		if err := e.firstPassNewRef.Resize(width, height, 32, 32); err != nil {
			return ErrInvalidConfig
		}
	}
	return nil
}
func (e *VP8Encoder) preprocessSource(source vp8enc.SourceImage, flags EncodeFlags, meta encodeSourceMetadata) (vp8enc.SourceImage, encodeSourceMetadata) {
	src := source
	// ARNR (libvpx vp8/encoder/temporal_filter.c vp8_temporal_filter_prepare_c)
	// only fires for the hidden alt-ref source. libvpx's onyx_if.c
	// vp8_get_compressed_data gates it on
	// `cpi->source_alt_ref_pending && oxcf.arnr_max_frames > 0` and, on the
	// firing branch, redirects `force_src_buffer = &cpi->alt_ref_buffer` so
	// every subsequent encode-pass read of `cpi->Source` consumes the filtered
	// output rather than the raw lookahead frame. govpx schedules the hidden
	// ARF emission with the EncodeInvisibleFrame|EncodeForceAltRefFrame flag
	// pair (see `autoAltRefHiddenFlags` in vp8_encoder_altref_driver.go), so the
	// same flag pair gates the filter here. Without the gate, ARNR runs on
	// every popped frame including the keyframe, which mutates the source
	// before the keyframe encode reads it and pushes Y reconstruction off
	// byte-identity (the gate was originally landed in commit 0af0a25 as
	// "Gate VP8 ARNR temporal filter on hidden alt-ref source" but was lost
	// in a subsequent merge of d2c00ed; this restores it).
	hiddenAltRefFrame := meta.internalInvisible &&
		flags&(EncodeInvisibleFrame|EncodeForceAltRefFrame) == EncodeInvisibleFrame|EncodeForceAltRefFrame
	if hiddenAltRefFrame && e.opts.ARNRMaxFrames > 1 && e.lookaheadEnabled() {
		if e.applyARNRFilter(src, meta.arnrDistance) {
			// The filtered output lives in `arnrScratch`, govpx's analogue
			// of libvpx's `cpi->alt_ref_buffer`. Returning it here is the
			// equivalent of libvpx's
			// `cpi->Source = force_src_buffer ? force_src_buffer : ...`
			// branch — every downstream read of the source for this hidden
			// ARF encode (motion search, RD picker, transform residual,
			// loop-filter trial SSE) consumes the filtered pixels.
			src = vp8enc.SourceImageFromImage(&e.arnrScratch.Img)
			meta.arnrFiltered = true
		}
	}
	if e.opts.ARNRMaxFrames > 1 && e.lookaheadEnabled() {
		if err := e.ensureARNRBuffers(e.opts.Width, e.opts.Height); err == nil {
			vp8enc.CopySourceToFrameBuffer(&e.arnrLastSource, source)
			e.arnrLastReady = true
		} else {
			e.arnrLastReady = false
		}
	} else {
		e.arnrLastReady = false
	}
	if e.opts.NoiseSensitivity > 0 {
		// Allocate the libvpx-style running average buffers and per-MB
		// state map on first inter frame. libvpx seeds the denoiser mode
		// only when these buffers are allocated; later nonzero runtime
		// noise-sensitivity controls update oxcf but leave the active
		// denoiser parameters sticky.
		configure := !e.denoiser.allocated || e.denoiser.width != e.opts.Width || e.denoiser.height != e.opts.Height
		if err := e.denoiser.ensureAllocated(e.opts.Width, e.opts.Height); err == nil && e.vp8HDRealtimeFastPath() {
			e.denoiser.setUseBilinear(true)
		}
		if configure {
			mode := vp8enc.DenoiserModeForSensitivity(e.opts.NoiseSensitivity)
			e.denoiser.mode, e.denoiser.params = vp8enc.DenoiserSetParameters(mode)
		}
		meta.denoised = true
	}
	return src, meta
}
