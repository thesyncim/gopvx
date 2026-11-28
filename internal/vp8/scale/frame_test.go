package scale

import "testing"

// TestScaleFrame_OneTwo_DownsamplesEachPlane verifies the YV12 wrapper
// invokes Scale2D for Y/U/V at the 1:2 ratio and produces non-zero
// outputs across all three planes. Per-pixel correctness of the 1:2
// interpolated path lives in Scale2D's own tests (TestScale2D_*); this
// test covers the YV12 plane wiring only.
func TestScaleFrame_OneTwo_DownsamplesEachPlane(t *testing.T) {
	const srcYW, srcYH = 16, 16
	const dstYW, dstYH = 8, 8

	src := &Frame{
		Y:        ramp(srcYW * srcYH),
		U:        ramp(srcYW * srcYH / 4),
		V:        ramp(srcYW * srcYH / 4),
		YStride:  srcYW,
		UVStride: srcYW / 2,
		YWidth:   srcYW,
		YHeight:  srcYH,
	}
	dst := &Frame{
		Y:        make([]byte, dstYW*dstYH),
		U:        make([]byte, dstYW*dstYH/4),
		V:        make([]byte, dstYW*dstYH/4),
		YStride:  dstYW,
		UVStride: dstYW / 2,
		YWidth:   dstYW,
		YHeight:  dstYH,
	}
	temp := make([]byte, 6*dstYW)
	hr, hs := Scale2Ratio(ModeOneTwo)
	ScaleFrame(src, dst, temp, 6, hs, hr, hs, hr, false)

	for name, plane := range map[string][]byte{"Y": dst.Y, "U": dst.U, "V": dst.V} {
		allZero := true
		for _, b := range plane {
			if b != 0 {
				allZero = false
				break
			}
		}
		if allZero {
			t.Fatalf("dst.%s is all zero, scale never ran on this plane", name)
		}
	}
}

// TestScaleFrame_FourFive_ProducesScaledDims verifies the 4:5 mode
// produces dimensions matching ScaledDimension and writes through to
// chroma planes.
func TestScaleFrame_FourFive_ProducesScaledDims(t *testing.T) {
	const srcYW, srcYH = 20, 20
	dstW := ScaledDimension(srcYW, ModeFourFive)
	dstH := ScaledDimension(srcYH, ModeFourFive)
	if dstW != 16 || dstH != 16 {
		t.Fatalf("ScaledDimension(20, 4:5) = (%d, %d), want (16, 16)", dstW, dstH)
	}

	src := &Frame{
		Y:        ramp(srcYW * srcYH),
		U:        ramp(srcYW * srcYH / 4),
		V:        ramp(srcYW * srcYH / 4),
		YStride:  srcYW,
		UVStride: srcYW / 2,
		YWidth:   srcYW,
		YHeight:  srcYH,
	}
	dst := &Frame{
		Y:        make([]byte, dstW*dstH),
		U:        make([]byte, (dstW/2)*(dstH/2)),
		V:        make([]byte, (dstW/2)*(dstH/2)),
		YStride:  dstW,
		UVStride: dstW / 2,
		YWidth:   dstW,
		YHeight:  dstH,
	}
	temp := make([]byte, 6*dstW)
	hr, hs := Scale2Ratio(ModeFourFive)
	ScaleFrame(src, dst, temp, 6, hs, hr, hs, hr, false)

	for name, plane := range map[string][]byte{"Y": dst.Y, "U": dst.U, "V": dst.V} {
		allZero := true
		for _, b := range plane {
			if b != 0 {
				allZero = false
				break
			}
		}
		if allZero {
			t.Fatalf("dst.%s is all zero, scale never ran on this plane", name)
		}
	}
}

func ramp(n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(i & 0xff)
	}
	return out
}

func TestScaleFrame_NonBandAlignedTightBuffersAndUVBorderReplication(t *testing.T) {
	// 16x16 at 4:5 yields dw=13, dh=13 (not a multiple of 5 or 4); dst is
	// oversized (16x16) so both Y and UV right/bottom border replication must run.
	const srcYW, srcYH = 16, 16
	const dstYW, dstYH = 16, 16

	yPlane := make([]byte, srcYW*srcYH)
	uPlane := make([]byte, (srcYW/2)*(srcYH/2))
	vPlane := make([]byte, (srcYW/2)*(srcYH/2))
	for i := range yPlane {
		yPlane[i] = 100
	}
	for i := range uPlane {
		uPlane[i] = 150
		vPlane[i] = 200
	}
	src := &Frame{
		Y: yPlane, U: uPlane, V: vPlane,
		YStride: srcYW, UVStride: srcYW / 2,
		YWidth: srcYW, YHeight: srcYH,
	}
	dst := &Frame{
		Y:        make([]byte, dstYW*dstYH),
		U:        make([]byte, (dstYW/2)*(dstYH/2)),
		V:        make([]byte, (dstYW/2)*(dstYH/2)),
		YStride:  dstYW,
		UVStride: dstYW / 2,
		YWidth:   dstYW,
		YHeight:  dstYH,
	}
	temp := make([]byte, 6*dstYW)
	hr, hs := Scale2Ratio(ModeFourFive)
	ScaleFrame(src, dst, temp, 6, hs, hr, hs, hr, false)

	// Verify UV right and bottom borders were replicated instead of left zero.
	uvW, uvH := dstYW/2, dstYH/2
	if got := dst.U[(uvH-1)*uvW+(uvW-1)]; got == 0 {
		t.Fatalf("dst.U bottom-right corner = 0, want non-zero replicated border")
	}
	if got := dst.V[(uvH-1)*uvW+(uvW-1)]; got == 0 {
		t.Fatalf("dst.V bottom-right corner = 0, want non-zero replicated border")
	}

	// Tight dst sized exactly to dw x dh (13x13) must also not panic on partial last band.
	dw := ScaledDimension(srcYW, ModeFourFive)
	dh := ScaledDimension(srcYH, ModeFourFive)
	tightDst := &Frame{
		Y:        make([]byte, dw*dh),
		U:        make([]byte, (dw/2)*(dh/2)),
		V:        make([]byte, (dw/2)*(dh/2)),
		YStride:  dw,
		UVStride: dw / 2,
		YWidth:   dw,
		YHeight:  dh,
	}
	ScaleFrame(src, tightDst, temp, 6, hs, hr, hs, hr, false)

	// Tiny 2x2 source at 1:2 yields dw=1, dh=1 -> must not panic with negative dw-2/dh-2.
	tinySrc := &Frame{
		Y: []byte{10, 20, 30, 40}, U: []byte{50}, V: []byte{60},
		YStride: 2, UVStride: 1, YWidth: 2, YHeight: 2,
	}
	tinyDst := &Frame{
		Y: make([]byte, 4*4), U: make([]byte, 2*2), V: make([]byte, 2*2),
		YStride: 4, UVStride: 2, YWidth: 4, YHeight: 4,
	}
	hr2, hs2 := Scale2Ratio(ModeOneTwo)
	ScaleFrame(tinySrc, tinyDst, make([]byte, 6*4), 6, hs2, hr2, hs2, hr2, false)
}
