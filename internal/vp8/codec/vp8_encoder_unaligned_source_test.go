package codec_test

import (
	"bytes"
	"testing"

	"github.com/thesyncim/govpx"
)

func tightTexturedFrame(w, h, i int) govpx.Image {
	uvw, uvh := (w+1)/2, (h+1)/2
	img := govpx.Image{
		Width:   w,
		Height:  h,
		YStride: w,
		UStride: uvw,
		VStride: uvw,
		Y:       make([]byte, w*h),
		U:       make([]byte, uvw*uvh),
		V:       make([]byte, uvw*uvh),
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			noise := int((uint32(x)*73856093^uint32(y)*19349663)>>27) - 16
			img.Y[y*w+x] = byte(min(max(int(byte(x+y+2*i))+noise, 0), 255))
		}
	}
	for j := range img.U {
		img.U[j], img.V[j] = byte(128+i), byte(128-i)
	}
	return img
}

func padAlignedImage(src govpx.Image) govpx.Image {
	alignedW := (src.Width + 15) &^ 15
	alignedH := (src.Height + 15) &^ 15
	uvW, uvH := (src.Width+1)/2, (src.Height+1)/2
	alignedUVW, alignedUVH := alignedW/2, alignedH/2
	padPlane := func(in []byte, inStride, w, h, aw, ah int) []byte {
		out := make([]byte, aw*ah)
		for y := 0; y < h; y++ {
			copy(out[y*aw:y*aw+w], in[y*inStride:y*inStride+w])
			last := out[y*aw+w-1]
			for x := w; x < aw; x++ {
				out[y*aw+x] = last
			}
		}
		for y := h; y < ah; y++ {
			copy(out[y*aw:y*aw+aw], out[(h-1)*aw:h*aw])
		}
		return out
	}
	return govpx.Image{
		Width:   src.Width,
		Height:  src.Height,
		YStride: alignedW,
		UStride: alignedUVW,
		VStride: alignedUVW,
		Y:       padPlane(src.Y, src.YStride, src.Width, src.Height, alignedW, alignedH),
		U:       padPlane(src.U, src.UStride, uvW, uvH, alignedUVW, alignedUVH),
		V:       padPlane(src.V, src.VStride, uvW, uvH, alignedUVW, alignedUVH),
	}
}

func TestVP8EncoderUnalignedTightPlanesDotArtifact(t *testing.T) {
	// Regression test for issue #143: dotArtifactCornerCheck panicked when
	// encoding P-frames from tight, non-macroblock-aligned caller planes.
	for _, size := range [][2]int{{320, 180}, {322, 182}} {
		w, h := size[0], size[1]
		opts := govpx.EncoderOptions{
			Width:             w,
			Height:            h,
			FPS:               30,
			RateControlMode:   govpx.RateControlCBR,
			TargetBitrateKbps: 300,
			Deadline:          govpx.DeadlineRealtime,
			CpuUsed:           -16,
			KeyFrameInterval:  1 << 30,
		}
		encTight, err := govpx.NewVP8Encoder(opts)
		if err != nil {
			t.Fatalf("%dx%d NewVP8Encoder(tight): %v", w, h, err)
		}
		defer encTight.Close()
		encPadded, err := govpx.NewVP8Encoder(opts)
		if err != nil {
			t.Fatalf("%dx%d NewVP8Encoder(padded): %v", w, h, err)
		}
		defer encPadded.Close()

		bufTight := make([]byte, w*h*2+65536)
		bufPadded := make([]byte, w*h*2+65536)
		for i := 0; i < 60; i++ {
			frame := tightTexturedFrame(w, h, i)
			resTight, err := encTight.EncodeInto(bufTight, frame, uint64(i), 1, 0)
			if err != nil {
				t.Fatalf("%dx%d frame %d tight EncodeInto: %v", w, h, i, err)
			}
			resPadded, err := encPadded.EncodeInto(bufPadded, padAlignedImage(frame), uint64(i), 1, 0)
			if err != nil {
				t.Fatalf("%dx%d frame %d padded EncodeInto: %v", w, h, i, err)
			}
			if !bytes.Equal(resTight.Data, resPadded.Data) {
				t.Fatalf("%dx%d frame %d: tight plane bitstream differs from aligned padded bitstream", w, h, i)
			}
		}
	}
}

func TestVP8EncoderSubMacroblockTightPlanes(t *testing.T) {
	// Regression test for issue #143 comment: frames with width or height < 16
	// panicked in SSE8/SAD/variance/Stats kernels on tight caller planes.
	sizes := [][2]int{
		{1, 1},
		{1, 29},
		{2, 2},
		{7, 13},
		{8, 24},
		{15, 16},
		{16, 15},
		{15, 15},
		{17, 33},
		{33, 17},
	}
	configs := []struct {
		deadline govpx.Deadline
		cpuUsed  int
	}{
		{govpx.DeadlineGoodQuality, 0},
		{govpx.DeadlineGoodQuality, 5},
		{govpx.DeadlineRealtime, 5},
		{govpx.DeadlineRealtime, 16},
	}
	dst := make([]byte, 128*1024)
	for _, sz := range sizes {
		w, h := sz[0], sz[1]
		for _, cfg := range configs {
			enc, err := govpx.NewVP8Encoder(govpx.EncoderOptions{
				Width:             w,
				Height:            h,
				TimebaseNum:       1,
				TimebaseDen:       30,
				FPS:               30,
				TargetBitrateKbps: 100,
				CpuUsed:           cfg.cpuUsed,
				Deadline:          cfg.deadline,
			})
			if err != nil {
				t.Fatalf("%dx%d cpu=%d deadline=%v NewVP8Encoder: %v", w, h, cfg.cpuUsed, cfg.deadline, err)
			}
			for f := 0; f < 3; f++ {
				img := tightTexturedFrame(w, h, f)
				if _, err := enc.EncodeInto(dst, img, uint64(f), 1, 0); err != nil {
					enc.Close()
					t.Fatalf("%dx%d cpu=%d deadline=%v frame=%d EncodeInto: %v", w, h, cfg.cpuUsed, cfg.deadline, f, err)
				}
			}
			enc.Close()
		}
	}
}

func TestVP8EncoderFirstPassUnalignedTightPlanes(t *testing.T) {
	for _, sz := range [][2]int{{1, 1}, {15, 16}, {16, 15}, {320, 180}} {
		w, h := sz[0], sz[1]
		enc, err := govpx.NewVP8Encoder(govpx.EncoderOptions{
			Width:             w,
			Height:            h,
			FPS:               30,
			TargetBitrateKbps: 200,
		})
		if err != nil {
			t.Fatalf("%dx%d NewVP8Encoder: %v", w, h, err)
		}
		for f := 0; f < 3; f++ {
			if _, err := enc.CollectFirstPassStats(tightTexturedFrame(w, h, f), uint64(f), 1, 0); err != nil {
				enc.Close()
				t.Fatalf("%dx%d frame=%d CollectFirstPassStats: %v", w, h, f, err)
			}
		}
		enc.Close()
	}
}
