package codec_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/thesyncim/govpx"
)

// FuzzVP8TwoPassAndTemporalSVCEndToEnd mutates VP8 two-pass encoding
// (CollectFirstPassStats -> FinalizeFirstPassStats -> SetTwoPassStats ->
// EncodeInto + FlushInto) and 2/3-layer temporal SVC with arbitrary 1..64
// dimensions, tight/padded strides, lookahead, auto-alt-ref, and full
// VP8Decoder round-trip verification.
func FuzzVP8TwoPassAndTemporalSVCEndToEnd(f *testing.F) {
	f.Add([]byte{0x09, 0x07, 0x00, 0x01, 0x04, 0x02, 0x05, 0x11})
	f.Add([]byte{0x15, 0x13, 0x01, 0x02, 0x08, 0x00, 0x03, 0x42})
	f.Add([]byte{0x20, 0x18, 0x02, 0x03, 0x00, 0x03, 0x07, 0xaa})
	f.Add([]byte{0x03, 0x05, 0x03, 0x00, 0x05, 0x01, 0x01, 0xfe})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &e2eFuzzReader{data: data}
		w := 1 + int(r.next())%64
		h := 1 + int(r.next())%64
		mode := r.next() % 4
		flagsByte := r.next()
		cpuUsed := int(r.next()%16) - 8
		yPad := int(r.next() % 11)
		cPad := int(r.next() % 9)
		seed := r.next()

		frames := make([]govpx.Image, 6)
		for i := range frames {
			frames[i] = buildFuzzVP8Frame(w, h, i, seed, yPad, cPad, cPad, 0xa5)
		}

		if mode == 0 {
			// Two-pass path: first pass CollectFirstPassStats -> second pass EncodeInto + FlushInto.
			opts := govpx.EncoderOptions{
				Width:             w,
				Height:            h,
				FPS:               30,
				TargetBitrateKbps: 150 + int(r.u16()%800),
				CpuUsed:           cpuUsed,
				LookaheadFrames:   int(flagsByte & 3),
				AutoAltRef:        flagsByte&4 != 0 && flagsByte&3 != 0,
				NoiseSensitivity:  int((flagsByte >> 3) & 3),
				Sharpness:         int((flagsByte >> 5) & 7),
			}
			enc1, err := govpx.NewVP8Encoder(opts)
			if err != nil {
				return
			}
			stats := make([]govpx.FirstPassFrameStats, 0, len(frames))
			for i, img := range frames {
				st, err := enc1.CollectFirstPassStats(img, uint64(i*3000), 3000, 0)
				if err != nil {
					_ = enc1.Close()
					t.Fatalf("VP8 %dx%d frame %d CollectFirstPassStats: %v", w, h, i, err)
				}
				stats = append(stats, st)
			}
			_ = enc1.Close()
			finalStats := govpx.FinalizeFirstPassStats(stats)

			enc2, err := govpx.NewVP8Encoder(opts)
			if err != nil {
				return
			}
			defer enc2.Close()
			if err := enc2.SetTwoPassStats(finalStats); err != nil {
				if errors.Is(err, govpx.ErrInvalidConfig) {
					return
				}
				t.Fatalf("VP8 %dx%d SetTwoPassStats: %v", w, h, err)
			}

			dec, err := govpx.NewVP8Decoder(govpx.DecoderOptions{})
			if err != nil {
				t.Fatalf("NewVP8Decoder: %v", err)
			}
			defer dec.Close()

			dst := make([]byte, w*h*4+65536)
			for i, img := range frames {
				res, err := enc2.EncodeInto(dst, img, uint64(i*3000), 3000, 0)
				if errors.Is(err, govpx.ErrFrameNotReady) {
					continue
				}
				if err != nil {
					t.Fatalf("VP8 two-pass %dx%d frame %d EncodeInto: %v", w, h, i, err)
				}
				if !res.Dropped && len(res.Data) > 0 {
					if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
						t.Fatalf("VP8 two-pass %dx%d frame %d Decode: %v", w, h, i, err)
					}
				}
			}
			for range 8 {
				res, err := enc2.FlushInto(dst)
				if errors.Is(err, govpx.ErrFrameNotReady) {
					break
				}
				if err != nil {
					t.Fatalf("VP8 two-pass %dx%d FlushInto: %v", w, h, err)
				}
				if len(res.Data) == 0 && !res.Dropped {
					break
				}
				if !res.Dropped && len(res.Data) > 0 {
					if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
						t.Fatalf("VP8 two-pass %dx%d Flush Decode: %v", w, h, err)
					}
				}
			}
			return
		}

		// Temporal SVC path (2-layer, 3-layer, 3-layer-with-sync).
		tModes := []govpx.TemporalLayeringMode{
			govpx.TemporalLayeringTwoLayers,
			govpx.TemporalLayeringThreeLayers,
			govpx.TemporalLayeringThreeLayersWithSync,
		}
		tMode := tModes[int(mode-1)%len(tModes)]
		opts := govpx.EncoderOptions{
			Width:             w,
			Height:            h,
			FPS:               30,
			Deadline:          govpx.DeadlineRealtime,
			CpuUsed:           cpuUsed,
			TargetBitrateKbps: 300,
			TemporalScalability: govpx.TemporalScalabilityConfig{
				Enabled: true,
				Mode:    tMode,
			},
			ErrorResilient: flagsByte&1 != 0,
		}
		enc, err := govpx.NewVP8Encoder(opts)
		if err != nil {
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP8Decoder(govpx.DecoderOptions{})
		if err != nil {
			t.Fatalf("NewVP8Decoder: %v", err)
		}
		defer dec.Close()

		dst := make([]byte, w*h*4+65536)
		for i, img := range frames {
			res, err := enc.EncodeInto(dst, img, uint64(i*3000), 3000, 0)
			if err != nil {
				t.Fatalf("VP8 TSVC(%v) %dx%d frame %d Encode: %v", tMode, w, h, i, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
					t.Fatalf("VP8 TSVC(%v) %dx%d frame %d Decode: %v", tMode, w, h, i, err)
				}
			}
		}
	})
}
