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

func fuzzVP9EncodeFlags(b byte) govpx.EncodeFlags {
	var flags govpx.EncodeFlags
	if b&1 != 0 {
		flags |= govpx.EncodeForceKeyFrame
	}
	if b&2 != 0 {
		flags |= govpx.EncodeNoReferenceLast
	}
	if b&4 != 0 {
		flags |= govpx.EncodeNoReferenceGolden
	}
	if b&8 != 0 {
		flags |= govpx.EncodeNoReferenceAltRef
	}
	if b&16 != 0 {
		flags |= govpx.EncodeNoUpdateLast
	}
	if b&32 != 0 {
		flags |= govpx.EncodeNoUpdateGolden
	}
	if b&64 != 0 {
		flags |= govpx.EncodeNoUpdateAltRef
	}
	if b&128 != 0 {
		flags |= govpx.EncodeNoUpdateEntropy
	}
	return flags
}

// FuzzVP9EncoderMutations exercises mid-stream runtime control mutations,
// lookahead + AutoAltRef + ARNR + FlushInto, tiling, multi-threading,
// per-frame EncodeFlags, CollectFirstPassStats on tight planes, multi-threaded
// VP9Decoder with RowMT/loopfilter options, and VP9 RTP packetize/reassemble
// round-trip on arbitrary 1..96 dimensions.
func FuzzVP9EncoderMutations(f *testing.F) {
	f.Add([]byte{0x00, 0x00, 0x00, 0x00, 0x05, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b})
	f.Add([]byte{0x11, 0x21, 0x01, 0x01, 0x00, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xff, 0x01, 0x03, 0x05})
	f.Add([]byte{0x3c, 0x38, 0x02, 0x00, 0x08, 0x03, 0x05, 0x07, 0x09, 0x0b, 0x0d, 0x0f, 0x11, 0x13, 0x15, 0x17})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		w := vp9FuzzDim(r)
		h := vp9FuzzDim(r)
		deadline := []govpx.Deadline{
			govpx.DeadlineRealtime,
			govpx.DeadlineGoodQuality,
			govpx.DeadlineBestQuality,
		}[r.next()%3]
		cpuUsed := int8(int(r.next()%19) - 9)
		rcMode := []govpx.RateControlMode{
			govpx.RateControlCBR,
			govpx.RateControlVBR,
			govpx.RateControlCQ,
			govpx.RateControlQ,
		}[r.next()%4]
		lookahead := int(r.next() % 4)
		autoAltRef := false
		arnrMax := 0
		if deadline != govpx.DeadlineRealtime && lookahead >= 2 && r.next()&1 != 0 {
			autoAltRef = true
			arnrMax = int(r.next() % 4)
		} else if deadline == govpx.DeadlineRealtime {
			lookahead = 0
		}
		threads := 1 + int(r.next()%3)
		flagsByte := r.next()
		pixelSeed := r.next()

		opts := govpx.VP9EncoderOptions{
			Width:                 w,
			Height:                h,
			FPS:                   30,
			Threads:               threads,
			Log2TileRows:          int8(r.next() % 3),
			Deadline:              deadline,
			CpuUsed:               cpuUsed,
			LookaheadFrames:       lookahead,
			AutoAltRef:            autoAltRef,
			ARNRMaxFrames:         arnrMax,
			NoiseSensitivity:      int8(r.next() % 5),
			ScreenContentMode:     int8(r.next() % 3),
			TargetBitrateKbps:     50 + int(r.u16()%1500),
			RateControlModeSet:    true,
			RateControlMode:       rcMode,
			BufferSizeMs:          600,
			BufferInitialSizeMs:   400,
			BufferOptimalSizeMs:   500,
			MaxKeyframeInterval:   120,
			ErrorResilient:        flagsByte&1 != 0,
			Lossless:              flagsByte&2 != 0,
			FrameParallelDecoding: flagsByte&4 != 0,
			FrameParallelDecodingSet: true,
			AQMode:                govpx.VP9AQMode(r.next() % 4),
		}
		enc, err := govpx.NewVP9Encoder(opts)
		if err != nil {
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{Threads: 1 + int(r.next()%3)})
		if err != nil {
			t.Fatalf("NewVP9Decoder: %v", err)
		}
		defer dec.Close()
		_ = dec.SetRowMT(flagsByte&8 != 0)
		_ = dec.SetLoopFilterOpt(flagsByte&16 != 0)

		dst := make([]byte, w*h*4+65536)
		mtu := 64 + int(r.u16()%1300)

		decodeAndCheckRTP := func(pkt []byte, label string) {
			if err := dec.Decode(pkt); err != nil {
				t.Fatalf("%dx%d %s VP9Decoder.Decode failed (decThreads=%d rowMT=%v pktLen=%d hex=%x): %v", w, h, label, 1+int(data[0]%3), flagsByte&8 != 0, len(pkt), pkt, err)
			}
			if img, ok := dec.NextFrame(); ok && (img.Width != w || img.Height != h) {
				t.Fatalf("%dx%d %s decoded dims = %dx%d", w, h, label, img.Width, img.Height)
			}
			frags, err := govpx.PacketizeVP9RTPFrame(govpx.VP9RTPPayloadDescriptor{}, pkt, mtu)
			if err != nil {
				t.Fatalf("%dx%d %s PacketizeVP9RTPFrame(mtu=%d): %v", w, h, label, mtu, err)
			}
			reassembled, err := govpx.AssembleVP9RTPFrame(frags)
			if err != nil {
				t.Fatalf("%dx%d %s AssembleVP9RTPFrame: %v", w, h, label, err)
			}
			if !bytes.Equal(reassembled, pkt) {
				t.Fatalf("%dx%d %s VP9 RTP reassembled frame differs from encoded packet", w, h, label)
			}
		}

		var trace []string
		for i := 0; i < 6; i++ {
			op := r.next() % 11
			switch op {
			case 0:
				v := 50 + int(r.u16()%2000)
				trace = append(trace, "SetBitrateKbps")
				_ = enc.SetBitrateKbps(v)
			case 1:
				v := int(r.next()%19) - 9
				trace = append(trace, "SetCPUUsed")
				_ = enc.SetCPUUsed(v)
			case 2:
				v := int(r.next() % 5)
				trace = append(trace, "SetNoiseSensitivity")
				_ = enc.SetNoiseSensitivity(v)
			case 3:
				v := govpx.VP9DisableLoopfilter(r.next() % 3)
				trace = append(trace, "SetDisableLoopfilter")
				_ = enc.SetDisableLoopfilter(v)
			case 4:
				v := int(int8(r.next())%16) - 8
				trace = append(trace, "SetDeltaQUV")
				_ = enc.SetDeltaQUV(v)
			case 5:
				v := r.next()&1 != 0
				trace = append(trace, "SetFrameDropAllowed")
				_ = enc.SetFrameDropAllowed(v)
			case 6:
				v := r.next()&1 != 0
				trace = append(trace, "SetAltRefAQ")
				_ = enc.SetAltRefAQ(v)
			case 7:
				v := r.next()&1 != 0
				trace = append(trace, "SetEnableTPL")
				_ = enc.SetEnableTPL(v)
			case 8:
				v := int(r.next())
				trace = append(trace, "SetNextFrameQIndex")
				_ = enc.SetNextFrameQIndex(v)
			case 9:
				trace = append(trace, "ForceKeyFrame")
				enc.ForceKeyFrame()
			case 10:
				v := r.next()&1 != 0
				trace = append(trace, "SetPostEncodeDrop")
				_ = enc.SetPostEncodeDrop(v)
			}

			frame := buildFuzzVP9Frame(w, h, i, pixelSeed, 0, 0, 0)
			var fflags govpx.EncodeFlags
			if i > 0 && lookahead == 0 && r.next()&3 == 0 {
				fflags = fuzzVP9EncodeFlags(r.next())
			}
			res, err := enc.EncodeIntoWithFlagsResult(frame, dst, fflags)
			if errors.Is(err, govpx.ErrFrameNotReady) || errors.Is(err, govpx.ErrInvalidConfig) {
				continue
			}
			if err != nil {
				t.Fatalf("%dx%d frame %d VP9 EncodeIntoWithFlagsResult(flags=%v): %v", w, h, i, fflags, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				decodeAndCheckRTP(bytes.Clone(res.Data), "encode")
			}
		}

		for range lookahead + 4 {
			res, err := enc.FlushIntoWithResult(dst)
			if errors.Is(err, govpx.ErrFrameNotReady) {
				break
			}
			if err != nil {
				t.Fatalf("%dx%d VP9 FlushIntoWithResult: %v", w, h, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				decodeAndCheckRTP(bytes.Clone(res.Data), "flush")
			}
		}

		// First-pass stats on tight unpadded planes.
		if flagsByte&32 != 0 {
			fpEnc, err := govpx.NewVP9Encoder(govpx.VP9EncoderOptions{
				Width:             w,
				Height:            h,
				FPS:               30,
				TargetBitrateKbps: 200,
			})
			if err == nil {
				for i := 0; i < 3; i++ {
					if _, err := fpEnc.CollectFirstPassStats(buildFuzzVP9Frame(w, h, i, pixelSeed, 0, 0, 0), uint64(i), 1, 0); err != nil {
						fpEnc.Close()
						t.Fatalf("%dx%d frame %d VP9 CollectFirstPassStats: %v", w, h, i, err)
					}
				}
				fpEnc.Close()
			}
		}
	})
}
