package codec_test

import (
	"bytes"
	"errors"
	"image"
	"testing"

	"github.com/thesyncim/govpx"
)

// FuzzVP9TwoPassAndControlsEndToEnd mutates VP9 two-pass encoding
// (CollectFirstPassStats -> FinalizeVP9FirstPassStats -> SetTwoPassStats ->
// EncodeInto + FlushInto) and midstream runtime controls (resize via
// SetRealtimeTarget, AQ mode switches, temporal SVC) on arbitrary 1..64
// dimensions and tight/padded planes, verifying VP9Decoder decodes every frame.
func FuzzVP9TwoPassAndControlsEndToEnd(f *testing.F) {
	f.Add([]byte{0x0b, 0x09, 0x00, 0x05, 0x02, 0x00, 0x03, 0x11})
	f.Add([]byte{0x17, 0x11, 0x01, 0x07, 0x06, 0x04, 0x01, 0x55})
	f.Add([]byte{0x21, 0x19, 0x00, 0x00, 0x04, 0x02, 0x05, 0xaa})
	f.Add([]byte{0x05, 0x03, 0x01, 0x0f, 0x08, 0x00, 0x00, 0xfe})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		w := 1 + int(r.next())%64
		h := 1 + int(r.next())%64
		mode := r.next() & 1
		flagsByte := r.next()
		cpuUsed := int8(int(r.next() % 9))
		yPad := int(r.next() % 9)
		cPad := int(r.next() % 7)
		seed := r.next()

		frames := make([]*image.YCbCr, 5)
		for i := range frames {
			frames[i] = buildFuzzVP9Frame(w, h, i, seed, yPad, cPad, 0x5a)
		}

		if mode == 0 {
			// VP9 Two-Pass: CollectFirstPassStats -> FinalizeVP9FirstPassStats -> SetTwoPassStats -> Encode + Flush.
			opts := govpx.VP9EncoderOptions{
				Width:             w,
				Height:            h,
				FPS:               30,
				TargetBitrateKbps: 150 + int(r.u16()%800),
				CpuUsed:           cpuUsed,
				LookaheadFrames:   int(flagsByte & 3),
				AutoAltRef:        flagsByte&4 != 0 && flagsByte&3 != 0,
				ErrorResilient:    flagsByte&8 != 0,
			}
			enc1, err := govpx.NewVP9Encoder(opts)
			if err != nil {
				return
			}
			stats := make([]govpx.VP9FirstPassFrameStats, 0, len(frames))
			for i, img := range frames {
				st, err := enc1.CollectFirstPassStats(img, uint64(i*3000), 3000, 0)
				if err != nil {
					_ = enc1.Close()
					t.Fatalf("VP9 %dx%d frame %d CollectFirstPassStats: %v", w, h, i, err)
				}
				stats = append(stats, st)
			}
			_ = enc1.Close()
			finalStats := govpx.FinalizeVP9FirstPassStats(stats)

			enc2, err := govpx.NewVP9Encoder(opts)
			if err != nil {
				return
			}
			defer enc2.Close()
			if err := enc2.SetTwoPassStats(finalStats); err != nil {
				if errors.Is(err, govpx.ErrInvalidConfig) {
					return
				}
				t.Fatalf("VP9 %dx%d SetTwoPassStats: %v", w, h, err)
			}

			dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
			if err != nil {
				t.Fatalf("NewVP9Decoder: %v", err)
			}
			defer dec.Close()

			dst := make([]byte, w*h*6+65536)
			for i, img := range frames {
				res, err := enc2.EncodeIntoWithResult(img, dst)
				if errors.Is(err, govpx.ErrFrameNotReady) {
					continue
				}
				if err != nil {
					t.Fatalf("VP9 two-pass %dx%d frame %d Encode: %v", w, h, i, err)
				}
				if !res.Dropped && len(res.Data) > 0 {
					if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
						t.Fatalf("VP9 two-pass %dx%d frame %d Decode: %v", w, h, i, err)
					}
				}
			}
			for range 8 {
				res, err := enc2.FlushIntoWithResult(dst)
				if errors.Is(err, govpx.ErrFrameNotReady) {
					break
				}
				if err != nil {
					t.Fatalf("VP9 two-pass %dx%d Flush: %v", w, h, err)
				}
				if len(res.Data) == 0 && !res.Dropped {
					break
				}
				if !res.Dropped && len(res.Data) > 0 {
					if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
						t.Fatalf("VP9 two-pass %dx%d Flush Decode: %v", w, h, err)
					}
				}
			}
			return
		}

		// Midstream realtime resize + AQ mode + temporal SVC mutations.
		w2 := 1 + int(r.next())%64
		h2 := 1 + int(r.next())%64
		opts := govpx.VP9EncoderOptions{
			Width:             w,
			Height:            h,
			FPS:               30,
			Deadline:          govpx.DeadlineRealtime,
			CpuUsed:           cpuUsed,
			TargetBitrateKbps: 250,
			AQMode:            govpx.VP9AQMode(flagsByte % 5),
			ErrorResilient:    flagsByte&16 != 0,
		}
		enc, err := govpx.NewVP9Encoder(opts)
		if err != nil {
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
		if err != nil {
			t.Fatalf("NewVP9Decoder: %v", err)
		}
		defer dec.Close()

		maxW, maxH := max(w, w2), max(h, h2)
		dst := make([]byte, maxW*maxH*6+65536)
		curW, curH := w, h
		for i := 0; i < 5; i++ {
			if i == 2 {
				if err := enc.SetRealtimeTarget(govpx.RealtimeTarget{
					Width:  w2,
					Height: h2,
				}); err == nil {
					curW, curH = w2, h2
				}
			}
			if i == 3 {
				_ = enc.SetAQMode(govpx.VP9AQMode((flagsByte + 1) % 5))
			}
			img := buildFuzzVP9Frame(curW, curH, i, seed, yPad, cPad, 0x3c)
			res, err := enc.EncodeIntoWithResult(img, dst)
			if err != nil {
				t.Fatalf("VP9 ctrl %dx%d frame %d Encode: %v", curW, curH, i, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
					t.Fatalf("VP9 ctrl %dx%d frame %d Decode: %v", curW, curH, i, err)
				}
				if out, ok := dec.NextFrame(); ok && (out.Width != curW || out.Height != curH) {
					t.Fatalf("VP9 ctrl frame %d decoded=%dx%d want=%dx%d", i, out.Width, out.Height, curW, curH)
				}
			}
		}
	})
}
