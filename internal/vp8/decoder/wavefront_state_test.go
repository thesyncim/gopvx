package decoder

import (
	"errors"
	"testing"

	"github.com/thesyncim/govpx/internal/vp8/boolcoder"
	"github.com/thesyncim/govpx/internal/vp8/common"
	"github.com/thesyncim/govpx/internal/vp8/tables"
)

func TestWavefrontPoolClosePreventsStartAndPanic(t *testing.T) {
	var fb common.FrameBuffer
	if err := fb.Resize(16, 16, 32, 32); err != nil {
		t.Fatalf("Resize: %v", err)
	}
	readers := make([]boolcoder.Decoder, 1)
	var probs tables.CoefficientProbs
	modes := make([]MacroblockMode, 1)
	var dequants [common.MaxMBSegments]common.MacroblockDequant

	// Close while Idle: subsequent call must return ErrWavefrontPoolClosed
	// without spawning goroutines.
	p1 := NewWavefrontPool(2)
	p1.Close()
	err := p1.DecodeReconstructLoopFilterWavefront(
		&fb.Img, &fb.Img, &fb.Img, &fb.Img, 1, 1,
		readers, &probs, modes, &dequants, InterPredictionConfig{},
		true, false, common.KeyFrame, LoopFilterHeader{}, SegmentationHeader{}, nil,
	)
	if !errors.Is(err, ErrWavefrontPoolClosed) {
		t.Fatalf("closed Idle pool err = %v, want ErrWavefrontPoolClosed", err)
	}
	if len(p1.bgWorkers) != 0 {
		t.Fatalf("closed Idle pool spawned %d leaked workers", len(p1.bgWorkers))
	}

	// Close while Running: subsequent call must return ErrWavefrontPoolClosed
	// without panicking on send to closed channel.
	p2 := NewWavefrontPool(2)
	if !p2.ensureStarted() {
		t.Fatal("ensureStarted = false on fresh pool")
	}
	p2.Close()
	err = p2.DecodeReconstructLoopFilterWavefront(
		&fb.Img, &fb.Img, &fb.Img, &fb.Img, 1, 1,
		readers, &probs, modes, &dequants, InterPredictionConfig{},
		true, false, common.KeyFrame, LoopFilterHeader{}, SegmentationHeader{}, nil,
	)
	if !errors.Is(err, ErrWavefrontPoolClosed) {
		t.Fatalf("closed Running pool err = %v, want ErrWavefrontPoolClosed", err)
	}
}
