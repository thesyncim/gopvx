package codec_test

import (
	"bytes"
	"errors"
	"image"
	"testing"

	"github.com/thesyncim/govpx"
)

type vp9E2EFuzzReader struct {
	data []byte
	pos  int
}

func (r *vp9E2EFuzzReader) next() byte {
	if len(r.data) == 0 {
		return 0
	}
	b := r.data[r.pos%len(r.data)]
	r.pos++
	return b
}

func (r *vp9E2EFuzzReader) u16() uint16 {
	return uint16(r.next()) | uint16(r.next())<<8
}

func vp9FuzzDim(r *vp9E2EFuzzReader) int {
	b := r.next()
	switch b & 3 {
	case 0:
		return 1 + int(b>>2)%16
	case 1:
		return 17 + int(b>>2)%32
	default:
		return 1 + int(r.next())%96
	}
}

func buildFuzzVP9Frame(w, h, frameIdx int, seed byte, yPad, cPad int, garbage byte) *image.YCbCr {
	cw, ch := (w+1)/2, (h+1)/2
	yStride := w + yPad
	cStride := cw + cPad
	yLen := (h-1)*yStride + w
	cLen := (ch-1)*cStride + cw
	yBuf := bytes.Repeat([]byte{garbage}, yLen)
	cbBuf := bytes.Repeat([]byte{garbage}, cLen)
	crBuf := bytes.Repeat([]byte{garbage}, cLen)

	s := uint32(seed) + 1
	f := uint32(frameIdx)
	for y := 0; y < h; y++ {
		row := yBuf[y*yStride:]
		for x := 0; x < w; x++ {
			mix := (uint32(x)*73856093 ^ uint32(y)*19349663 ^ (f+1)*83492791 ^ s*2654435761) >> 24
			row[x] = byte((uint32(x+y+2*frameIdx) + mix) & 0xff)
		}
	}
	for y := 0; y < ch; y++ {
		cbRow := cbBuf[y*cStride:]
		crRow := crBuf[y*cStride:]
		for x := 0; x < cw; x++ {
			cbRow[x] = byte(128 + frameIdx*3 + x + int(seed))
			crRow[x] = byte(128 - frameIdx*3 + y - int(seed))
		}
	}
	return &image.YCbCr{
		Y:              yBuf,
		Cb:             cbBuf,
		Cr:             crBuf,
		YStride:        yStride,
		CStride:        cStride,
		SubsampleRatio: image.YCbCrSubsampleRatio420,
		Rect:           image.Rect(0, 0, w, h),
	}
}

// FuzzVP9EncoderEndToEnd mutates arbitrary dimensions (including sub-16 and odd
// sizes), VP9 encoder options, multi-frame moving content, tight vs
// garbage-padded strides, and full VP9Decoder round-trip verification.
func FuzzVP9EncoderEndToEnd(f *testing.F) {
	f.Add([]byte{0x00, 0x00, 0x00, 0x00, 0x05, 0x04, 0x38, 0x10, 0x64, 0x00, 0x00, 0x01, 0x00, 0x00})
	f.Add([]byte{0x3c, 0x38, 0x01, 0x01, 0x08, 0x04, 0x38, 0x20, 0x2c, 0x01, 0x02, 0x01, 0x01, 0xaa})
	f.Add([]byte{0x05, 0x15, 0x02, 0x02, 0x06, 0x04, 0x30, 0x18, 0xc8, 0x00, 0x01, 0x02, 0x03, 0x55})
	f.Add([]byte{0x01, 0x1d, 0x03, 0x00, 0x09, 0x00, 0x3f, 0x10, 0x90, 0x01, 0x00, 0x01, 0x04, 0xff})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		w := vp9FuzzDim(r)
		h := vp9FuzzDim(r)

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
		cpuUsed := int8(int(r.next()%19) - 9) // -9..9
		minQ := int(r.next() % 64)
		maxQ := minQ + int(r.next())%(64-minQ)
		cq := minQ + int(r.next())%(maxQ-minQ+1)
		bitrate := 50 + int(r.u16()%2000)
		noise := int8(r.next() % 5)
		threads := 1 + int(r.next()%3)
		flagsByte := r.next()
		pixelSeed := r.next()
		garbage := r.next() ^ 0xA5

		opts := govpx.VP9EncoderOptions{
			Width:                 w,
			Height:                h,
			FPS:                   30,
			Threads:               threads,
			Deadline:              deadline,
			CpuUsed:               cpuUsed,
			NoiseSensitivity:      noise,
			ScreenContentMode:     int8(r.next() % 3),
			TargetBitrateKbps:     bitrate,
			RateControlModeSet:    true,
			RateControlMode:       rcMode,
			BufferSizeMs:          600,
			BufferInitialSizeMs:   400,
			BufferOptimalSizeMs:   500,
			MinQuantizer:          minQ,
			MaxQuantizer:          maxQ,
			CQLevel:               cq,
			MaxKeyframeInterval:   120,
			ErrorResilient:        flagsByte&1 != 0,
			Lossless:              flagsByte&2 != 0,
			DisableLoopfilter:     govpx.VP9DisableLoopfilter(r.next() % 3),
			AQMode:                govpx.VP9AQMode(r.next() % 4),
		}

		enc, err := govpx.NewVP9Encoder(opts)
		if err != nil {
			if !errors.Is(err, govpx.ErrInvalidConfig) && !errors.Is(err, govpx.ErrInvalidBitrate) && !errors.Is(err, govpx.ErrInvalidQuantizer) {
				t.Fatalf("unexpected NewVP9Encoder error for %+v: %v", opts, err)
			}
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
		if err != nil {
			t.Fatalf("NewVP9Decoder: %v", err)
		}
		defer dec.Close()

		dst := make([]byte, w*h*4+65536)
		const numFrames = 4
		tightPackets := make([][]byte, 0, numFrames)

		for i := 0; i < numFrames; i++ {
			frame := buildFuzzVP9Frame(w, h, i, pixelSeed, 0, 0, 0)
			res, err := enc.EncodeIntoWithResult(frame, dst)
			if errors.Is(err, govpx.ErrFrameNotReady) {
				continue
			}
			if err != nil {
				t.Fatalf("%dx%d frame %d VP9 EncodeIntoWithResult: %v", w, h, i, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				cp := bytes.Clone(res.Data)
				tightPackets = append(tightPackets, cp)
				if err := dec.Decode(cp); err != nil {
					t.Fatalf("%dx%d frame %d VP9Decoder.Decode failed: %v", w, h, i, err)
				}
				if img, ok := dec.NextFrame(); ok && (img.Width != w || img.Height != h) {
					t.Fatalf("%dx%d frame %d decoded dims = %dx%d", w, h, i, img.Width, img.Height)
				}
			}
		}

		// Stride invariance check: garbage in extra stride padding must not
		// affect encoded bytes.
		if flagsByte&8 != 0 && threads == 1 {
			yPad := 1 + int(r.next()%23)
			cPad := 1 + int(r.next()%17)
			encPad, err := govpx.NewVP9Encoder(opts)
			if err != nil {
				t.Fatalf("second NewVP9Encoder: %v", err)
			}
			defer encPad.Close()
			padPackets := make([][]byte, 0, numFrames)
			for i := 0; i < numFrames; i++ {
				frame := buildFuzzVP9Frame(w, h, i, pixelSeed, yPad, cPad, garbage)
				res, err := encPad.EncodeIntoWithResult(frame, dst)
				if errors.Is(err, govpx.ErrFrameNotReady) {
					continue
				}
				if err != nil {
					t.Fatalf("%dx%d padded frame %d VP9 EncodeIntoWithResult: %v", w, h, i, err)
				}
				if !res.Dropped && len(res.Data) > 0 {
					padPackets = append(padPackets, bytes.Clone(res.Data))
				}
			}
			if len(padPackets) != len(tightPackets) {
				t.Fatalf("%dx%d VP9 stride invariance packet count mismatch: tight=%d padded=%d", w, h, len(tightPackets), len(padPackets))
			}
			for i := range tightPackets {
				if !bytes.Equal(tightPackets[i], padPackets[i]) {
					t.Fatalf("%dx%d frame %d: garbage in stride padding changed VP9 bitstream (yPad=%d cPad=%d)", w, h, i, yPad, cPad)
				}
			}
		}
	})
}
