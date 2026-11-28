package codec_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/thesyncim/govpx"
)

type e2eFuzzReader struct {
	data []byte
	pos  int
}

func (r *e2eFuzzReader) next() byte {
	if len(r.data) == 0 {
		return 0
	}
	b := r.data[r.pos%len(r.data)]
	r.pos++
	return b
}

func (r *e2eFuzzReader) u16() uint16 {
	return uint16(r.next()) | uint16(r.next())<<8
}

func fuzzDim(r *e2eFuzzReader) int {
	b := r.next()
	switch b & 3 {
	case 0:
		// Heavily exercise sub-macroblock dimensions 1..16.
		return 1 + int(b>>2)%16
	case 1:
		// Exercise 17..48 (odd, prime, non-16-aligned).
		return 17 + int(b>>2)%32
	default:
		// Exercise 1..96 across the full small-frame range.
		return 1 + int(r.next())%96
	}
}

func buildFuzzVP8Frame(w, h, frameIdx int, seed byte, yPad, uPad, vPad int, garbage byte) govpx.Image {
	uvW, uvH := (w+1)/2, (h+1)/2
	yStride := w + yPad
	uStride := uvW + uPad
	vStride := uvW + vPad
	// Exact PlaneLen: (height-1)*stride + width, zero trailing slack on tight planes.
	yLen := (h-1)*yStride + w
	uLen := (uvH-1)*uStride + uvW
	vLen := (uvH-1)*vStride + uvW
	yBuf := bytes.Repeat([]byte{garbage}, yLen)
	uBuf := bytes.Repeat([]byte{garbage}, uLen)
	vBuf := bytes.Repeat([]byte{garbage}, vLen)

	s := uint32(seed) + 1
	f := uint32(frameIdx)
	for y := 0; y < h; y++ {
		row := yBuf[y*yStride:]
		for x := 0; x < w; x++ {
			mix := (uint32(x)*73856093 ^ uint32(y)*19349663 ^ (f+1)*83492791 ^ s*2654435761) >> 24
			row[x] = byte((uint32(x+y+2*frameIdx) + mix) & 0xff)
		}
	}
	for y := 0; y < uvH; y++ {
		uRow := uBuf[y*uStride:]
		vRow := vBuf[y*vStride:]
		for x := 0; x < uvW; x++ {
			uRow[x] = byte(128 + frameIdx*3 + x + int(seed))
			vRow[x] = byte(128 - frameIdx*3 + y - int(seed))
		}
	}
	return govpx.Image{
		Width:   w,
		Height:  h,
		YStride: yStride,
		UStride: uStride,
		VStride: vStride,
		Y:       yBuf,
		U:       uBuf,
		V:       vBuf,
	}
}

// FuzzVP8EncoderEndToEnd mutates dimensions (including sub-16 and odd sizes),
// encoder options, multi-frame moving content, tight vs garbage-padded strides,
// first-pass stats, and full VP8Decoder round-trip verification.
func FuzzVP8EncoderEndToEnd(f *testing.F) {
	// Seeds covering sub-16, odd, 320x180-like unaligned, realtime/good/best,
	// denoiser, lookahead, threads, and first-pass.
	f.Add([]byte{0x00, 0x00, 0x01, 0x00, 0x05, 0x00, 0x04, 0x38, 0x10, 0x64, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00})
	f.Add([]byte{0x3c, 0x38, 0x00, 0x00, 0x00, 0x00, 0x04, 0x38, 0x20, 0x2c, 0x01, 0x00, 0x02, 0x01, 0x01, 0xaa})
	f.Add([]byte{0x05, 0x15, 0x02, 0x01, 0x10, 0x01, 0x04, 0x30, 0x18, 0xc8, 0x00, 0x02, 0x01, 0x02, 0x03, 0x55})
	f.Add([]byte{0x01, 0x1d, 0x01, 0x02, 0x20, 0x02, 0x00, 0x3f, 0x10, 0x90, 0x01, 0x00, 0x00, 0x01, 0x04, 0xff})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &e2eFuzzReader{data: data}
		w := fuzzDim(r)
		h := fuzzDim(r)

		rcMode := []govpx.RateControlMode{
			govpx.RateControlCBR,
			govpx.RateControlVBR,
			govpx.RateControlCQ,
			govpx.RateControlQ,
		}[r.next()%4]
		deadline := []govpx.Deadline{
			govpx.DeadlineRealtime,
			govpx.DeadlineGoodQuality,
			govpx.DeadlineBestQuality,
		}[r.next()%3]
		cpuUsed := int(int8(r.next()))%17 // -16..16
		minQ := int(r.next() % 64)
		maxQ := minQ + int(r.next())%(64-minQ)
		cq := minQ + int(r.next())%(maxQ-minQ+1)
		bitrate := 50 + int(r.u16()%2000)
		lookahead := int(r.next() % 4)
		if deadline == govpx.DeadlineRealtime {
			lookahead = 0
		}
		noise := int(r.next() % 5)
		threads := 1 + int(r.next()%3)
		tokenParts := []int{1, 2, 4, 8}[r.next()%4]
		flagsByte := r.next()
		pixelSeed := r.next()
		garbage := r.next() ^ 0xA5

		opts := govpx.EncoderOptions{
			Width:             w,
			Height:            h,
			FPS:               30,
			Threads:           threads,
			RateControlMode:   rcMode,
			TargetBitrateKbps: bitrate,
			MinQuantizer:      minQ,
			MaxQuantizer:      maxQ,
			QuantizerRangeSet: true,
			CQLevel:           cq,
			Deadline:          deadline,
			CpuUsed:           cpuUsed,
			LookaheadFrames:   lookahead,
			NoiseSensitivity:  noise,
			TokenPartitions:   tokenParts,
			ErrorResilient:    flagsByte&1 != 0,
			ScreenContentMode: int((flagsByte >> 1) & 1),
			KeyFrameInterval:  120,
		}
		if flagsByte&4 != 0 {
			opts.Tuning = govpx.TuneSSIM
		}

		enc, err := govpx.NewVP8Encoder(opts)
		if err != nil {
			// Invalid option combinations are allowed to return ErrInvalidConfig.
			if !errors.Is(err, govpx.ErrInvalidConfig) {
				t.Fatalf("unexpected NewVP8Encoder error for %+v: %v", opts, err)
			}
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP8Decoder(govpx.DecoderOptions{})
		if err != nil {
			t.Fatalf("NewVP8Decoder: %v", err)
		}
		defer dec.Close()

		dst := make([]byte, w*h*4+65536)
		const numFrames = 4
		tightPackets := make([][]byte, 0, numFrames)

		decodePacket := func(pkt []byte, label string) {
			if err := dec.Decode(pkt); err != nil {
				t.Fatalf("%dx%d %s VP8Decoder.Decode failed: %v", w, h, label, err)
			}
			if img, ok := dec.NextFrame(); ok && (img.Width != w || img.Height != h) {
				t.Fatalf("%dx%d %s decoded dims = %dx%d", w, h, label, img.Width, img.Height)
			}
		}

		for i := 0; i < numFrames; i++ {
			frame := buildFuzzVP8Frame(w, h, i, pixelSeed, 0, 0, 0, 0)
			res, err := enc.EncodeInto(dst, frame, uint64(i), 1, 0)
			if errors.Is(err, govpx.ErrFrameNotReady) {
				continue
			}
			if err != nil {
				t.Fatalf("%dx%d frame %d EncodeInto: %v", w, h, i, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				cp := bytes.Clone(res.Data)
				tightPackets = append(tightPackets, cp)
				decodePacket(cp, "encode")
			}
		}
		for range lookahead + 4 {
			res, err := enc.FlushInto(dst)
			if errors.Is(err, govpx.ErrFrameNotReady) {
				break
			}
			if err != nil {
				t.Fatalf("%dx%d FlushInto: %v", w, h, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				cp := bytes.Clone(res.Data)
				tightPackets = append(tightPackets, cp)
				decodePacket(cp, "flush")
			}
		}

		// Stride invariance check: re-encode with arbitrary extra stride padding
		// filled with garbage bytes and assert identical output. Skip when
		// realtime auto-speed (DeadlineRealtime with CpuUsed >= 0) is active
		// because auto-speed adapts to wall-clock encode duration.
		deterministic := !(deadline == govpx.DeadlineRealtime && cpuUsed >= 0)
		if flagsByte&8 != 0 && threads == 1 && lookahead == 0 && deterministic {
			yPad := 1 + int(r.next()%23)
			uPad := 1 + int(r.next()%17)
			vPad := 1 + int(r.next()%17)
			encPad, err := govpx.NewVP8Encoder(opts)
			if err != nil {
				t.Fatalf("second NewVP8Encoder: %v", err)
			}
			defer encPad.Close()
			padPackets := make([][]byte, 0, numFrames)
			for i := 0; i < numFrames; i++ {
				frame := buildFuzzVP8Frame(w, h, i, pixelSeed, yPad, uPad, vPad, garbage)
				res, err := encPad.EncodeInto(dst, frame, uint64(i), 1, 0)
				if err != nil {
					t.Fatalf("%dx%d padded frame %d EncodeInto: %v", w, h, i, err)
				}
				if !res.Dropped && len(res.Data) > 0 {
					padPackets = append(padPackets, bytes.Clone(res.Data))
				}
			}
			if len(padPackets) != len(tightPackets) {
				t.Fatalf("%dx%d stride invariance packet count mismatch: tight=%d padded=%d", w, h, len(tightPackets), len(padPackets))
			}
			for i := range tightPackets {
				if !bytes.Equal(tightPackets[i], padPackets[i]) {
					t.Fatalf("%dx%d frame %d: garbage in stride padding changed encoded bitstream (yPad=%d uPad=%d vPad=%d)", w, h, i, yPad, uPad, vPad)
				}
			}
		}

		// First-pass stats check on tight planes.
		if flagsByte&16 != 0 {
			fpEnc, err := govpx.NewVP8Encoder(govpx.EncoderOptions{
				Width:             w,
				Height:            h,
				FPS:               30,
				TargetBitrateKbps: bitrate,
			})
			if err == nil {
				for i := 0; i < 3; i++ {
					if _, err := fpEnc.CollectFirstPassStats(buildFuzzVP8Frame(w, h, i, pixelSeed, 0, 0, 0, 0), uint64(i), 1, 0); err != nil {
						fpEnc.Close()
						t.Fatalf("%dx%d frame %d CollectFirstPassStats: %v", w, h, i, err)
					}
				}
				fpEnc.Close()
			}
		}
	})
}
