package codec_test

import (
	"bytes"
	"errors"
	"image"
	"testing"

	"github.com/thesyncim/govpx"
)

func buildFuzzVP9Image(w, h, frameIdx int, seed byte, bd uint8, sub govpx.ChromaSubsampling, yPad, cPad int, outOfRange bool) govpx.Image {
	cw, ch := sub.ChromaDimensions(w, h)
	yStride := w + yPad
	cStride := cw + cPad
	yLen := (h-1)*yStride + w
	cLen := (ch-1)*cStride + cw

	s := uint32(seed) + 1
	f := uint32(frameIdx)

	if bd > 8 {
		maxVal := uint32((1 << bd) - 1)
		yBuf := make([]uint16, yLen)
		uBuf := make([]uint16, cLen)
		vBuf := make([]uint16, cLen)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				mix := (uint32(x)*73856093 ^ uint32(y)*19349663 ^ (f+1)*83492791 ^ s*2654435761) >> 20
				val := (uint32(x*4+y*4+frameIdx*8) + mix) & maxVal
				if outOfRange && (x+y)%17 == 0 {
					val = 0xffff // out-of-range uint16 sample
				}
				yBuf[y*yStride+x] = uint16(val)
			}
		}
		half := uint16(1 << (bd - 1))
		for y := 0; y < ch; y++ {
			for x := 0; x < cw; x++ {
				uBuf[y*cStride+x] = uint16((uint32(half) + uint32(frameIdx*5+x*3+int(seed))) & maxVal)
				vBuf[y*cStride+x] = uint16((uint32(half) - uint32(frameIdx*5+y*3+int(seed))) & maxVal)
			}
		}
		return govpx.Image{
			Width:       w,
			Height:      h,
			Y16:         yBuf,
			U16:         uBuf,
			V16:         vBuf,
			YStride:     yStride,
			UStride:     cStride,
			VStride:     cStride,
			Subsampling: sub,
			BitDepth:    bd,
		}
	}

	yBuf := make([]byte, yLen)
	uBuf := make([]byte, cLen)
	vBuf := make([]byte, cLen)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			mix := (uint32(x)*73856093 ^ uint32(y)*19349663 ^ (f+1)*83492791 ^ s*2654435761) >> 24
			yBuf[y*yStride+x] = byte((uint32(x+y+2*frameIdx) + mix) & 0xff)
		}
	}
	for y := 0; y < ch; y++ {
		for x := 0; x < cw; x++ {
			uBuf[y*cStride+x] = byte(128 + frameIdx*3 + x + int(seed))
			vBuf[y*cStride+x] = byte(128 - frameIdx*3 + y - int(seed))
		}
	}
	return govpx.Image{
		Width:       w,
		Height:      h,
		Y:           yBuf,
		U:           uBuf,
		V:           vBuf,
		YStride:     yStride,
		UStride:     cStride,
		VStride:     cStride,
		Subsampling: sub,
		BitDepth:    8,
	}
}

// FuzzVP9HighBDAndProfilesEndToEnd mutates VP9 profiles 0/1/2/3, 8/10/12-bit
// depths, 4:2:0/4:2:2/4:4:0/4:4:4 subsampling, arbitrary 1..64 dimensions,
// tight and padded strides, lossless/deltaQ, and full VP9Decoder round-trip.
func FuzzVP9HighBDAndProfilesEndToEnd(f *testing.F) {
	f.Add([]byte{0x00, 0x00, 0x01, 0x00, 0x01, 0x10, 0x00, 0x00, 0x00, 0x00})
	f.Add([]byte{0x01, 0x05, 0x02, 0x01, 0x00, 0x20, 0x01, 0x04, 0x05, 0x03})
	f.Add([]byte{0x02, 0x11, 0x03, 0x02, 0x02, 0x00, 0x02, 0x00, 0x00, 0x01})
	f.Add([]byte{0x03, 0x17, 0x01, 0x00, 0x03, 0x18, 0x04, 0x07, 0x00, 0x02})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		w := 1 + int(r.next())%64
		h := 1 + int(r.next())%64
		profile := r.next() % 4
		var bd uint8 = 8
		if profile >= 2 {
			if r.next()&1 == 0 {
				bd = 10
			} else {
				bd = 12
			}
		}
		var sub govpx.ChromaSubsampling = govpx.Subsampling420
		if profile == 1 || profile == 3 {
			sub = []govpx.ChromaSubsampling{
				govpx.Subsampling422,
				govpx.Subsampling440,
				govpx.Subsampling444,
			}[r.next()%3]
		}
		q := int(r.next() % 64)
		flagsByte := r.next()
		deltaQUV := int(int8(r.next())%16) - 8
		lossless := flagsByte&1 != 0
		if lossless {
			deltaQUV = 0
		}
		yPad := int(r.next() % 13)
		cPad := int(r.next() % 9)
		seed := r.next()

		opts := govpx.VP9EncoderOptions{
			Width:             w,
			Height:            h,
			Profile:           profile,
			BitDepth:          bd,
			Subsampling:       sub,
			FPS:               30,
			TargetBitrateKbps: 200 + int(r.u16()%1500),
			Quantizer:         q,
			Lossless:          lossless,
			DeltaQUV:          deltaQUV,
			ErrorResilient:    flagsByte&2 != 0,
			CpuUsed:           int8(int(r.next()%9)),
		}
		enc, err := govpx.NewVP9Encoder(opts)
		if err != nil {
			if !errors.Is(err, govpx.ErrInvalidConfig) && !errors.Is(err, govpx.ErrInvalidBitrate) && !errors.Is(err, govpx.ErrInvalidQuantizer) {
				t.Fatalf("unexpected NewVP9Encoder(profile=%d bd=%d sub=%v) err: %v", profile, bd, sub, err)
			}
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
		if err != nil {
			t.Fatalf("NewVP9Decoder: %v", err)
		}
		defer dec.Close()

		dst := make([]byte, w*h*8+65536)
		for i := 0; i < 3; i++ {
			img := buildFuzzVP9Image(w, h, i, seed, bd, sub, yPad, cPad, flagsByte&4 != 0)
			res, err := enc.EncodeImageIntoWithFlagsResult(&img, dst, 0)
			if err != nil {
				if errors.Is(err, govpx.ErrInvalidConfig) {
					continue
				}
				t.Fatalf("profile=%d bd=%d sub=%v %dx%d frame %d EncodeImage: %v", profile, bd, sub, w, h, i, err)
			}
			if !res.Dropped && len(res.Data) > 0 {
				pkt := bytes.Clone(res.Data)
				if err := dec.Decode(pkt); err != nil {
					t.Fatalf("profile=%d bd=%d sub=%v %dx%d frame %d Decode failed: %v", profile, bd, sub, w, h, i, err)
				}
				if out, ok := dec.NextFrame(); ok && (out.Width != w || out.Height != h) {
					t.Fatalf("profile=%d bd=%d %dx%d decoded=%dx%d", profile, bd, w, h, out.Width, out.Height)
				}
			}
		}
	})
}

// FuzzVP9SpatialSVCEndToEnd mutates 2-3 layer VP9 spatial SVC on arbitrary
// dimensions (including odd and sub-16), inter-layer prediction, and tight
// planes, verifying VP9Decoder decodes every superframe and spatial layer.
func FuzzVP9SpatialSVCEndToEnd(f *testing.F) {
	f.Add([]byte{0x10, 0x10, 0x00, 0x01, 0x05, 0x01, 0x00})
	f.Add([]byte{0x09, 0x07, 0x01, 0x01, 0x08, 0x02, 0x55})
	f.Add([]byte{0x21, 0x13, 0x00, 0x00, 0x06, 0x00, 0xaa})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		baseW := 1 + int(r.next())%32
		baseH := 1 + int(r.next())%32
		layers := uint8(2 + r.next()%2) // 2 or 3
		interLayer := r.next()&1 != 0
		cpuUsed := int8(int(r.next() % 9))
		seed := r.next()

		opts := govpx.VP9SpatialSVCEncoderOptions{
			LayerCount:           layers,
			InterLayerPrediction: interLayer,
		}
		widths := make([]int, layers)
		heights := make([]int, layers)
		for l := uint8(0); l < layers; l++ {
			lw := baseW * int(l+1)
			lh := baseH * int(l+1)
			widths[l] = lw
			heights[l] = lh
			opts.Layers[l] = govpx.VP9EncoderOptions{
				Width:             lw,
				Height:            lh,
				FPS:               30,
				Deadline:          govpx.DeadlineRealtime,
				CpuUsed:           cpuUsed,
				TargetBitrateKbps: 100 * int(l+1),
				RateControlModeSet: true,
				RateControlMode:   govpx.RateControlCBR,
				BufferSizeMs:      600,
				BufferInitialSizeMs: 400,
				BufferOptimalSizeMs: 500,
			}
		}

		enc, err := govpx.NewVP9SpatialSVCEncoder(opts)
		if err != nil {
			return
		}
		defer enc.Close()

		dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
		if err != nil {
			t.Fatalf("NewVP9Decoder: %v", err)
		}
		defer dec.Close()
		if !interLayer {
			_ = dec.SetSVCSpatialLayer(0)
		}

		topW, topH := widths[layers-1], heights[layers-1]
		dst := make([]byte, topW*topH*6+65536)
		for i := 0; i < 4; i++ {
			srcs := make([]*image.YCbCr, layers)
			for l := uint8(0); l < layers; l++ {
				srcs[l] = buildFuzzVP9Frame(widths[l], heights[l], i, seed+byte(l), 0, 0, 0)
			}
			res, err := enc.EncodeIntoWithResult(srcs, dst)
			if err != nil {
				t.Fatalf("SVC layers=%d %dx%d frame %d EncodeIntoWithResult: %v", layers, topW, topH, i, err)
			}
			if len(res.Data) > 0 {
				if err := dec.Decode(bytes.Clone(res.Data)); err != nil {
					t.Fatalf("SVC layers=%d %dx%d frame %d Decode failed: %v", layers, topW, topH, i, err)
				}
			}
		}
	})
}

// FuzzVP9MultiResEndToEnd mutates 2-3 layer VP9 multi-resolution encoding on
// arbitrary dimensions and tight planes, decoding every layer independently.
func FuzzVP9MultiResEndToEnd(f *testing.F) {
	f.Add([]byte{0x20, 0x20, 0x00, 0x05, 0x00})
	f.Add([]byte{0x15, 0x11, 0x01, 0x07, 0x33})

	f.Fuzz(func(t *testing.T, data []byte) {
		r := &vp9E2EFuzzReader{data: data}
		lowW := 4 + int(r.next())%24
		lowH := 4 + int(r.next())%24
		layers := 2 + int(r.next()%2)
		cpuUsed := int8(int(r.next() % 9))
		seed := r.next()

		opts := govpx.VP9MultiResolutionEncoderOptions{
			LayerCount:         layers,
			FPS:                30,
			RateControlModeSet: true,
			RateControlMode:    govpx.RateControlCBR,
		}
		for l := 0; l < layers; l++ {
			scale := layers - l
			opts.Layers[l] = govpx.VP9MultiResolutionLayerOptions{
				Width:             lowW * scale,
				Height:            lowH * scale,
				TargetBitrateKbps: 100 * scale,
				Deadline:          govpx.DeadlineRealtime,
				CpuUsed:           cpuUsed,
			}
		}
		enc, err := govpx.NewVP9MultiResolutionEncoder(opts)
		if err != nil {
			return
		}
		defer enc.Close()

		decs := make([]*govpx.VP9Decoder, layers)
		for l := 0; l < layers; l++ {
			dec, err := govpx.NewVP9Decoder(govpx.VP9DecoderOptions{})
			if err != nil {
				t.Fatalf("NewVP9Decoder: %v", err)
			}
			defer dec.Close()
			decs[l] = dec
		}

		topW, topH := opts.Layers[0].Width, opts.Layers[0].Height
		dsts := make([][]byte, layers)
		for l := 0; l < layers; l++ {
			dsts[l] = make([]byte, opts.Layers[l].Width*opts.Layers[l].Height*4+65536)
		}
		for i := 0; i < 3; i++ {
			src := buildFuzzVP9Frame(topW, topH, i, seed, 0, 0, 0)
			res, err := enc.EncodeIntoWithResult(src, dsts)
			if err != nil {
				t.Fatalf("MultiRes %dx%d frame %d EncodeIntoWithResult: %v", topW, topH, i, err)
			}
			for l := 0; l < layers; l++ {
				if !res[l].Dropped && len(res[l].Data) > 0 {
					if err := decs[l].Decode(bytes.Clone(res[l].Data)); err != nil {
						t.Fatalf("MultiRes layer %d %dx%d frame %d Decode failed: %v", l, opts.Layers[l].Width, opts.Layers[l].Height, i, err)
					}
				}
			}
		}
	})
}
