package codec_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/thesyncim/govpx"
)

// FuzzVP9TPLAndMTEncodersEndToEnd mutates VP9 TPL (LookaheadFrames>=8 +
// AutoAltRef + EnableTPL), RowMT (Threads=2..4 + RowMT + multi-tile widths),
// and FrameParallelEncoderThreads (2..4) on odd, sub-16, and multi-tile
// dimensions with tight/padded planes, verifying VP9Decoder decodes every frame.
func FuzzVP9TPLAndMTEncodersEndToEnd(f *testing.F) {
	f.Add([]byte{0x00, 0x09, 0x07, 0x05, 0x00, 0x01, 0x00, 0x11})
	f.Add([]byte{0x01, 0x05, 0x0b, 0x04, 0x03, 0x02, 0x01, 0x42})
	f.Add([]byte{0x02, 0x13, 0x0f, 0x06, 0x01, 0x00, 0x02, 0xaa})
	f.Add([]byte{0x01, 0x3f, 0x11, 0x08, 0x07, 0x03, 0x00, 0xfe})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		mode := r.next() % 3
		wByte := r.next()
		hByte := r.next()
		cpuUsed := int8(int(r.next() % 9))
		flagsByte := r.next()
		yPad := int(r.next() % 9)
		cPad := int(r.next() % 7)
		seed := r.next()

		var w, h int
		var opts govpx.VP9EncoderOptions
		numFrames := 5

		switch mode {
		case 0:
			// TPL + Lookahead + AutoAltRef on arbitrary 1..64 dimensions.
			w = 1 + int(wByte)%64
			h = 1 + int(hByte)%64
			numFrames = 10
			opts = govpx.VP9EncoderOptions{
				Width:             w,
				Height:            h,
				FPS:               30,
				CpuUsed:           cpuUsed,
				TargetBitrateKbps: 250,
				LookaheadFrames:   8 + int(flagsByte&3),
				AutoAltRef:        true,
				EnableTPL:         true,
			}
		case 1:
			// RowMT + Threads=2..4 on multi-tile and odd widths (1..64 or 257..320).
			if flagsByte&1 != 0 {
				w = 257 + int(wByte)%64
				h = 1 + int(hByte)%64
			} else {
				w = 1 + int(wByte)%64
				h = 1 + int(hByte)%64
			}
			opts = govpx.VP9EncoderOptions{
				Width:             w,
				Height:            h,
				FPS:               30,
				Deadline:          govpx.DeadlineRealtime,
				CpuUsed:           cpuUsed,
				TargetBitrateKbps: 300,
				Threads:           2 + int((flagsByte>>1)%3),
				RowMT:             true,
				Log2TileRows:      int8((flagsByte >> 3) & 1),
				ErrorResilient:    flagsByte&16 != 0,
			}
		default:
			// FrameParallelEncoderThreads=2..4 on arbitrary 1..64 dimensions.
			w = 1 + int(wByte)%64
			h = 1 + int(hByte)%64
			numFrames = 6
			opts = govpx.VP9EncoderOptions{
				Width:                       w,
				Height:                      h,
				FPS:                         30,
				CpuUsed:                     cpuUsed,
				TargetBitrateKbps:           250,
				FrameParallelDecoding:       true,
				FrameParallelEncoderThreads: 2 + int(flagsByte%3),
			}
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

		dst := make([]byte, w*h*6+65536)
		for i := 0; i < numFrames; i++ {
			img := buildFuzzVP9Frame(w, h, i, seed, yPad, cPad, 0x77)
			res, err := enc.EncodeIntoWithResult(img, dst)
			if errors.Is(err, govpx.ErrFrameNotReady) {
				continue
			}
			if err != nil {
				t.Fatalf("mode=%d %dx%d frame %d Encode: %v", mode, w, h, i, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
					t.Fatalf("mode=%d %dx%d frame %d Decode: %v", mode, w, h, i, err)
				}
			}
		}
		for range 16 {
			res, err := enc.FlushIntoWithResult(dst)
			if errors.Is(err, govpx.ErrFrameNotReady) {
				break
			}
			if err != nil {
				t.Fatalf("mode=%d %dx%d Flush: %v", mode, w, h, err)
			}
			if len(res.Data) == 0 && !res.Dropped {
				break
			}
			if !res.Dropped && len(res.Data) > 0 {
				if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
					t.Fatalf("mode=%d %dx%d Flush Decode: %v", mode, w, h, err)
				}
			}
		}
	})
}
