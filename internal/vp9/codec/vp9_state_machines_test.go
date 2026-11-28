package codec

import (
	"errors"
	"image"
	"testing"

	"github.com/thesyncim/govpx/internal/vp9/common"
	"github.com/thesyncim/govpx/internal/vp9/encoder"
)

func TestVP9SpatialSVCEncoderZeroValueClosed(t *testing.T) {
	var svc VP9SpatialSVCEncoder
	if err := svc.SetInterLayerPrediction(true); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value SetInterLayerPrediction err = %v, want ErrClosed", err)
	}
	if err := svc.SetTemporalScalability(TemporalScalabilityConfig{Enabled: true, Mode: TemporalLayeringTwoLayers}); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value SetTemporalScalability err = %v, want ErrClosed", err)
	}
	if _, err := svc.EncodeIntoWithResult(nil, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value EncodeIntoWithResult err = %v, want ErrClosed", err)
	}
	if _, err := svc.LayerEncoder(0); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value LayerEncoder err = %v, want ErrClosed", err)
	}
	if err := svc.Close(); err != nil {
		t.Fatalf("zero-value Close err = %v, want nil", err)
	}
}

func TestVP9MultiResolutionEncoderZeroValueClosed(t *testing.T) {
	var mre VP9MultiResolutionEncoder
	if _, err := mre.LayerEncoder(0); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value LayerEncoder err = %v, want ErrClosed", err)
	}
	if _, err := mre.EncodeIntoWithFlagsResult(nil, nil, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value EncodeIntoWithFlagsResult err = %v, want ErrClosed", err)
	}
	if _, err := mre.FlushIntoWithResult(nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("zero-value FlushIntoWithResult err = %v, want ErrClosed", err)
	}
	if err := mre.Close(); err != nil {
		t.Fatalf("zero-value Close err = %v, want nil", err)
	}
}

func TestVP9ProducerTokenStateTransitions(t *testing.T) {
	enc, err := NewVP9Encoder(VP9EncoderOptions{Width: 16, Height: 16, Quantizer: 32})
	if err != nil {
		t.Fatalf("NewVP9Encoder: %v", err)
	}
	defer enc.Close()

	enc.vp9TokenCollect.active = true
	enc.vp9TokenCollect.err = nil

	s := &enc.vp9BlockCoeffScratch().producerTok
	s.phase = vp9ProducerTokenReady
	s.miRow, s.miCol, s.bsize, s.txSize = 0, 0, common.Block8x8, common.Tx4x4

	// Consuming a Ready leaf returns to Idle; a subsequent abort must NOT
	// falsely poison vp9TokenCollect.err.
	if !enc.consumeVP9ProducerTokens(0, 0, common.Block8x8, common.Tx4x4) {
		t.Fatal("consumeVP9ProducerTokens = false, want true")
	}
	if s.phase != vp9ProducerTokenIdle {
		t.Fatalf("phase after consume = %v, want Idle", s.phase)
	}
	enc.abortVP9ProducerTokens()
	if enc.vp9TokenCollect.err != nil {
		t.Fatalf("abort after consume poisoned vp9TokenCollect.err = %v", enc.vp9TokenCollect.err)
	}

	// Calling finishVP9ProducerTokens(false) while Streaming must poison
	// collection so orphaned tokens are never silently packed.
	s.phase = vp9ProducerTokenStreaming
	enc.finishVP9ProducerTokens(false)
	if !errors.Is(enc.vp9TokenCollect.err, encoder.ErrTokenBufferFull) {
		t.Fatalf("finish(false) while Streaming err = %v, want ErrTokenBufferFull", enc.vp9TokenCollect.err)
	}
	if s.phase != vp9ProducerTokenIdle {
		t.Fatalf("phase after finish(false) = %v, want Idle", s.phase)
	}
}

func TestVP9AutoAltRefErrorRollback(t *testing.T) {
	enc, err := NewVP9Encoder(VP9EncoderOptions{
		Width:           16,
		Height:          16,
		Quantizer:       32,
		LookaheadFrames: 2,
		AutoAltRef:      true,
	})
	if err != nil {
		t.Fatalf("NewVP9Encoder: %v", err)
	}
	defer enc.Close()

	img := image.NewYCbCr(image.Rect(0, 0, 16, 16), image.YCbCrSubsampleRatio420)
	dst := make([]byte, 65536)
	// Encode keyframe + fill lookahead so next encode attempts auto-altref.
	_, _ = enc.EncodeIntoWithResult(img, dst)
	_, _ = enc.EncodeIntoWithResult(img, dst)
	_, _ = enc.EncodeIntoWithResult(img, dst)

	// Force error during auto-altref encode with tiny dst; state must remain Idle
	// and future.isAltRefSource must be rolled back.
	if enc.autoAltRefState == vp9AutoAltRefIdle {
		if _, _, err := enc.maybeEncodeVP9AutoAltRefInto(make([]byte, 4)); err != nil {
			if enc.autoAltRefState != vp9AutoAltRefIdle {
				t.Fatalf("autoAltRefState after failed encode = %v, want Idle", enc.autoAltRefState)
			}
			if future, ok := enc.newestVP9LookaheadEntry(); ok && future.isAltRefSource {
				t.Fatal("future.isAltRefSource remained true after failed auto-altref encode")
			}
		}
	}
}

func TestVP9DenoiserReenableTriggersPendingReset(t *testing.T) {
	enc, err := NewVP9Encoder(VP9EncoderOptions{
		Width:            16,
		Height:           16,
		Quantizer:        32,
		NoiseSensitivity: 2,
	})
	if err != nil {
		t.Fatalf("NewVP9Encoder: %v", err)
	}
	defer enc.Close()

	img := image.NewYCbCr(image.Rect(0, 0, 16, 16), image.YCbCrSubsampleRatio420)
	_ = enc.prepareVP9DenoiserSource(img)
	enc.denoiser.phase = vp9DenoiserRunning

	// Disable and re-enable via prepareVP9DenoiserSource: must transition to PendingReset.
	enc.denoiser.setSensitivity(0)
	enc.opts.NoiseSensitivity = 2
	_ = enc.prepareVP9DenoiserSource(img)
	if enc.denoiser.phase != vp9DenoiserPendingReset {
		t.Fatalf("denoiser.phase after disable->reenable = %v, want PendingReset", enc.denoiser.phase)
	}
}

func TestVP9DecoderTileWorkerPoolDoubleShutdownNoPanic(t *testing.T) {
	p := newVP9DecoderTileWorkerPool(2)
	if p == nil {
		t.Fatal("newVP9DecoderTileWorkerPool(2) = nil")
	}
	p.shutdown()
	p.shutdown() // must be idempotent, no close-of-closed-channel panic
}

func TestVP9DecoderLoopFilterPoolDoubleShutdownNoPanic(t *testing.T) {
	p := newVP9DecoderLoopFilterPool(2)
	if p == nil {
		t.Fatal("newVP9DecoderLoopFilterPool(2) = nil")
	}
	p.shutdown()
	p.shutdown() // must be idempotent, no close-of-closed-channel panic
}
