package codec_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/thesyncim/govpx"
)

// TestVP9DecoderCrossSubsamplingRefNoPanic verifies that an inter frame whose
// chroma subsampling or bit depth differs from a referenced frame slot is
// cleanly rejected with ErrInvalidVP9Data instead of panicking on out-of-bounds
// chroma plane reads.
func TestVP9DecoderCrossSubsamplingRefNoPanic(t *testing.T) {
	// 1. Encode a 64x64 Profile 0 (8-bit 4:2:0) keyframe -> populates all 8 ref slots with 4:2:0.
	enc420, err := govpx.NewVP9Encoder(govpx.VP9EncoderOptions{
		Width:     64,
		Height:    64,
		Profile:   0,
		BitDepth:  8,
		Quantizer: 32,
	})
	if err != nil {
		t.Fatalf("NewVP9Encoder(420): %v", err)
	}
	defer enc420.Close()
	dst := make([]byte, 65536)
	img420 := buildFuzzVP9Image(64, 64, 0, 1, 8, govpx.Subsampling420, 0, 0, false)
	kf420Res, err := enc420.EncodeImageIntoWithFlagsResult(&img420, dst, 0)
	if err != nil {
		t.Fatalf("encode 420 kf: %v", err)
	}
	kf420 := bytes.Clone(kf420Res.Data)

	// 2. Encode a 64x64 Profile 1 (8-bit 4:4:4) keyframe + interframe.
	// We'll take the interframe (which references slot 0!) and feed it after a
	// Profile 1 intra_only frame (or flip the keyframe's refresh flags so slot 0
	// stays 4:2:0 while d.lastHeader becomes 4:4:4!).
	enc444, err := govpx.NewVP9Encoder(govpx.VP9EncoderOptions{
		Width:       64,
		Height:      64,
		Profile:     1,
		BitDepth:    8,
		Subsampling: govpx.Subsampling444,
		Quantizer:   32,
	})
	if err != nil {
		t.Fatalf("NewVP9Encoder(444): %v", err)
	}
	defer enc444.Close()
	img444a := buildFuzzVP9Image(64, 64, 0, 2, 8, govpx.Subsampling444, 0, 0, false)
	if _, err := enc444.EncodeImageIntoWithFlagsResult(&img444a, dst, 0); err != nil {
		t.Fatalf("encode 444 kf: %v", err)
	}
	img444b := buildFuzzVP9Image(64, 64, 1, 3, 8, govpx.Subsampling444, 0, 0, false)
	inter444Res, err := enc444.EncodeImageIntoWithFlagsResult(&img444b, dst, 0)
	if err != nil {
		t.Fatalf("encode 444 inter: %v", err)
	}
	inter444 := bytes.Clone(inter444Res.Data)

	// Also build a 4:4:4 intra-only frame that only refreshes slot 1 (0x02), leaving slot 0 as 4:2:0!
	// Easiest: use a separate 4:4:4 encoder, encode keyframe, then EncodeIntraOnlyFrameInto?
	// Even simpler: Feed kf420 (slot 0..7 = 4:2:0), then feed inter444!
	// Wait: inter444 inherits BitDepthColor from prev (4:2:0) unless a 4:4:4 intra_only updated prev!
	// Let's craft a minimal 4:4:4 intra_only frame or use EncodeIntraOnlyFrameInto on enc444?
	// No, EncodeIntraOnlyFrameInto is for YCbCr 4:2:0, so let's flip kf444's frame_type=1, show=0, intra_only=1, refresh=0x02?
	// Actually, we can just feed kf444 (sets prev=4:4:4 and slots 0..7=4:4:4), then a 4:2:0 intra_only refreshing slot 0 (0x01), then a 4:4:4 intra_only? No:
	// Feed kf444 -> sets prev=4:4:4, slots 0..7 = 4:4:4.
	// Feed 4:2:0 intra_only refreshing slot 0 -> sets prev=4:2:0, slot 0 = 4:2:0.
	// Better: Feed kf420 (slots 0..7 = 4:2:0), then feed kf444? kf444 refreshes all 8 slots.
	// Wait: Profile 0 intra_only (refresh=0x01) after kf444:
	// Actually, let's test BOTH:
	// Case A: 4:2:0 keyframe -> 4:4:4 interframe directly (Profile 1 interframe inherits 4:2:0 from prev, which is invalid for Profile 1!).
	// Case B: 4:4:4 keyframe -> 4:2:0 intra_only (refresh slot 0 only) -> 4:2:0 interframe referencing slot 1 (4:4:4!).
	enc420IO, _ := govpx.NewVP9Encoder(govpx.VP9EncoderOptions{Width: 64, Height: 64, Quantizer: 32})
	defer enc420IO.Close()
	ycbcr420 := buildFuzzVP9Frame(64, 64, 0, 1, 0, 0, 0)
	_, _ = enc420IO.EncodeInto(ycbcr420, dst)
	ioN, err := enc420IO.EncodeIntraOnlyFrameInto(ycbcr420, dst, govpx.EncodeNoUpdateLast|govpx.EncodeNoUpdateAltRef)
	if err != nil {
		t.Fatalf("EncodeIntraOnlyFrameInto: %v", err)
	}
	io420 := bytes.Clone(dst[:ioN])

	// Now craft: kf444 (all slots 4:4:4) -> io420 (slot 0 = 4:2:0, prev = 4:2:0) -> inter420 referencing slot 1 (4:4:4)!
	// And the reverse (even deadlier: 4:4:4 inter referencing 4:2:0 slot 0):
	// kf420 (all slots 4:2:0) -> inter444 (profile 1, prev=4:2:0 -> SupportedOutputFormat rejects profile 1 + 4:2:0? Let's check!).
	d, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
	if err != nil {
		t.Fatalf("NewVP9Decoder: %v", err)
	}
	defer d.Close()

	if err := d.Decode(kf420); err != nil {
		t.Fatalf("decode kf420: %v", err)
	}
	if err := d.Decode(inter444); err != nil && !errors.Is(err, govpx.ErrInvalidVP9Data) && !errors.Is(err, govpx.ErrVP9NotImplemented) {
		t.Fatalf("unexpected err on kf420->inter444: %v", err)
	}

	// Now test kf444 -> io420 (slot 0=4:2:0, slots 1..7=4:4:4) -> inter420 referencing GOLDEN (slot 1, which is 4:4:4)!
	d.Reset()
	kf444Res, err := enc444.EncodeImageIntoWithFlagsResult(&img444a, dst, govpx.EncodeForceKeyFrame)
	if err != nil {
		t.Fatalf("encode 444 kf2: %v", err)
	}
	kf444 := bytes.Clone(kf444Res.Data)
	if err := d.Decode(kf444); err != nil {
		t.Fatalf("decode kf444: %v", err)
	}
	info0, _ := d.LastFrameInfo()
	t.Logf("kf444 info: %+v", info0)
	if err := d.Decode(io420); err != nil {
		t.Fatalf("decode io420: %v", err)
	}
	info1, _ := d.LastFrameInfo()
	t.Logf("io420 info: %+v", info1)
	// Encode a 4:2:0 inter frame identical to ycbcr420 so blocks reference LAST (slot 0, which is 4:4:4)!
	inter420N, err := enc420IO.EncodeIntoWithFlags(ycbcr420, dst, govpx.EncodeNoReferenceGolden|govpx.EncodeNoReferenceAltRef)
	if err != nil {
		t.Fatalf("encode inter420 last: %v", err)
	}
	inter420Last := bytes.Clone(dst[:inter420N])
	if err := d.Decode(inter420Last); !errors.Is(err, govpx.ErrInvalidVP9Data) {
		t.Fatalf("expected ErrInvalidVP9Data for 4:2:0 inter referencing 4:4:4 slot, got: %v", err)
	}
}
