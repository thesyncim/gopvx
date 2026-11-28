package codec_test

import (
	"bytes"
	"sync"
	"testing"

	"github.com/thesyncim/govpx"
	"github.com/thesyncim/govpx/internal/vp9/bitstream"
)

var (
	vp9AdversarialSeedsOnce sync.Once
	vp9AdversarialKeyframes [4][]byte // profile 0..3 keyframes
	vp9AdversarialInter     []byte    // profile 0 inter frame
	vp9MultiTileKey         []byte    // 512x128 2-tile-column keyframe
	vp9MultiTileInter       []byte    // 512x128 2-tile-column interframe
)

func initVP9AdversarialSeeds() {
	vp9AdversarialSeedsOnce.Do(func() {
		profiles := []struct {
			profile uint8
			bd      uint8
			sub     govpx.ChromaSubsampling
		}{
			{0, 8, govpx.Subsampling420},
			{1, 8, govpx.Subsampling444},
			{2, 10, govpx.Subsampling420},
			{3, 12, govpx.Subsampling422},
		}
		for i, p := range profiles {
			enc, err := govpx.NewVP9Encoder(govpx.VP9EncoderOptions{
				Width:       32,
				Height:      24,
				Profile:     p.profile,
				BitDepth:    p.bd,
				Subsampling: p.sub,
				Quantizer:   32,
			})
			if err != nil {
				continue
			}
			dst := make([]byte, 65536)
			img0 := buildFuzzVP9Image(32, 24, 0, byte(i+1), p.bd, p.sub, 0, 0, false)
			if res, err := enc.EncodeImageIntoWithFlagsResult(&img0, dst, 0); err == nil && len(res.Data) > 0 {
				vp9AdversarialKeyframes[i] = bytes.Clone(res.Data)
			}
			if i == 0 {
				img1 := buildFuzzVP9Image(32, 24, 1, 2, p.bd, p.sub, 0, 0, false)
				if res, err := enc.EncodeImageIntoWithFlagsResult(&img1, dst, 0); err == nil && len(res.Data) > 0 {
					vp9AdversarialInter = bytes.Clone(res.Data)
				}
			}
			_ = enc.Close()
		}
		if encMT, err := govpx.NewVP9Encoder(govpx.VP9EncoderOptions{
			Width:        512,
			Height:       128,
			Quantizer:    40,
			Threads:      2,
			Log2TileRows: 1,
		}); err == nil {
			dst := make([]byte, 262144)
			f0 := buildFuzzVP9Frame(512, 128, 0, 1, 0, 0, 0)
			if n, err := encMT.EncodeInto(f0, dst); err == nil && n > 0 {
				vp9MultiTileKey = bytes.Clone(dst[:n])
			}
			f1 := buildFuzzVP9Frame(512, 128, 1, 2, 0, 0, 0)
			if n, err := encMT.EncodeInto(f1, dst); err == nil && n > 0 {
				vp9MultiTileInter = bytes.Clone(dst[:n])
			}
			_ = encMT.Close()
		}
	})
}

// FuzzVP9DecoderAdversarialMultiFrame tests VP9Decoder under adversarial
// multi-frame sequences (valid Profile 0-3 keyframes followed by mutated or
// arbitrary inter/show-existing/superframe packets) across threaded, RowMT,
// LoopFilterOpt, ErrorConcealment, PostProcess, ByteAlignment, and tile-filter
// configurations.
func FuzzVP9DecoderAdversarialMultiFrame(f *testing.F) {
	initVP9AdversarialSeeds()
	f.Add(byte(0x00), byte(0x00), vp9AdversarialInter, []byte{0x88, 0x00})
	f.Add(byte(0x01), byte(0x07), vp9AdversarialKeyframes[0], vp9AdversarialInter)
	f.Add(byte(0x02), byte(0x1f), vp9AdversarialKeyframes[2], vp9AdversarialInter)
	f.Add(byte(0x03), byte(0xff), vp9AdversarialKeyframes[3], []byte{0x87, 0x02, 0x00, 0x00})
	f.Add(byte(0x04), byte(0x55), []byte{0x82, 0x49, 0x83, 0x42, 0x00, 0x00}, []byte{})

	f.Fuzz(func(t *testing.T, modeByte, flagsByte byte, pkt1, pkt2 []byte) {
		initVP9AdversarialSeeds()

		threads := 1 + int(modeByte&3) // 1..4
		opts := govpx.VP9DecoderOptions{
			MaxWidth:              128,
			MaxHeight:             128,
			Threads:               threads,
			DecoderRowMT:          threads > 1 && flagsByte&1 != 0,
			DecoderLoopFilterOpt:  threads > 1 && flagsByte&2 != 0,
			ErrorConcealment:      flagsByte&4 != 0,
			SkipLoopFilter:        flagsByte&8 != 0,
			InvertTileDecodeOrder: flagsByte&16 != 0,
		}
		switch (flagsByte >> 5) & 3 {
		case 1:
			opts.PostProcessFlags = govpx.PostProcessDeblock
		case 2:
			opts.PostProcessFlags = govpx.PostProcessDemacroblock | govpx.PostProcessMFQE
		case 3:
			opts.PostProcessFlags = govpx.PostProcessDeblock | govpx.PostProcessAddNoise
			opts.PostProcessNoiseLevel = 4
		}
		if flagsByte&0x80 != 0 {
			opts.ByteAlignment = 32
		}
		if modeByte&0x40 != 0 {
			opts.DecodeTileRowSet = true
			opts.DecodeTileRow = int((modeByte >> 4) & 3)
		}
		if modeByte&0x80 != 0 {
			opts.DecodeTileColSet = true
			opts.DecodeTileCol = int((modeByte >> 2) & 3)
		}

		d, err := govpx.NewVP9Decoder(opts)
		if err != nil {
			t.Fatalf("NewVP9Decoder(%+v): %v", opts, err)
		}
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("VP9Decoder panicked (opts=%+v): %v", opts, r)
			}
			_ = d.Close()
		}()

		// Optionally prime decoder references with a valid Profile 0..3 keyframe.
		seedIdx := int((modeByte >> 2) & 3)
		if modeByte&0x10 != 0 && len(vp9AdversarialKeyframes[seedIdx]) > 0 {
			if err := d.Decode(vp9AdversarialKeyframes[seedIdx]); err != nil {
				assertVP9FuzzDecodeError(t, err)
			}
			_, _ = d.NextFrame()
		}

		// Feed first adversarial packet (or mutated interframe).
		if err := d.Decode(pkt1); err != nil {
			assertVP9FuzzDecodeError(t, err)
		}
		_, _ = d.NextFrame()

		// Feed second adversarial packet with references already populated.
		if err := d.Decode(pkt2); err != nil {
			assertVP9FuzzDecodeError(t, err)
		}
		_, _ = d.NextFrame()

		// Exercise Reset + re-decode.
		d.Reset()
		if err := d.Decode(pkt1); err != nil {
			assertVP9FuzzDecodeError(t, err)
		}
	})
}

// FuzzVP9SDPAndRTPAdversarial fuzzes VP9 SDP fmtp/offer/answer parsers,
// RTP payload descriptor parsing (including scalability structures), and
// superframe parsing against arbitrary untrusted input.
func FuzzVP9SDPAndRTPAdversarial(f *testing.F) {
	f.Add("profile-id=0; max-fr=60; max-fs=3600", []byte{0x8a, 0x80, 0x01, 0x18, 0x01, 0x40, 0x00, 0xf0, 0x01, 0x04, 0x01})
	f.Add("v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 98\r\na=rtpmap:98 VP9/90000\r\na=fmtp:98 profile-id=0;max-fr=30;max-fs=1200\r\n", []byte{0xff, 0xff, 0xff, 0xff})
	f.Add("", []byte{})

	f.Fuzz(func(t *testing.T, text string, rtpBytes []byte) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("VP9 SDP/RTP parser panicked: %v", r)
			}
		}()

		if caps, err := govpx.ParseVP9SDPFmtp(text); err == nil {
			_, _ = caps.AllowsFrame(1280, 720, 30)
			_, _ = caps.AllowsFrame(65535, 65535, 60)
		}
		_ = govpx.VP9SDPFmtpContainsProfile0(text)
		_ = govpx.VP9SDPNegotiatesProfile0(text)
		_ = govpx.VP9SDPOffersProfile0Receive(text)
		_ = govpx.VP9SDPOffersProfile0ReceiveFrame(text, 1280, 720, 30)
		_ = govpx.VP9SDPAnswersProfile0Send(text)

		if _, payload, err := govpx.ParseVP9RTPPayloadDescriptor(rtpBytes); err == nil {
			_, _ = bitstream.ParseSuperframe(payload)
		}
		_, _ = bitstream.ParseSuperframe(rtpBytes)
		frags := []govpx.RTPPayloadFragment{{Payload: rtpBytes, Marker: true}}
		if n, err := govpx.VP9RTPFrameAssemblySize(frags); err == nil && n >= 0 && n <= 1<<20 {
			dst := make([]byte, n)
			_, _ = govpx.AssembleVP9RTPFrameInto(dst, frags)
		}
	})
}

// FuzzVP9DecoderMultiTileBitFlip mutates real 512x128 2-tile-column VP9
// keyframes and interframes (via bit-flips and truncations) and decodes them
// with Threads=2..4, DecoderRowMT, DecoderLoopFilterOpt, and ErrorConcealment
// to catch worker-pool panics, deadlocks, and OOB reads.
func FuzzVP9DecoderMultiTileBitFlip(f *testing.F) {
	f.Add(byte(0x03), uint16(10), byte(0xff), uint16(20), byte(0x55), uint16(0))
	f.Add(byte(0x07), uint16(50), byte(0x80), uint16(100), byte(0x01), uint16(120))
	f.Add(byte(0x0f), uint16(0), byte(0x00), uint16(5), byte(0xff), uint16(40))

	f.Fuzz(func(t *testing.T, flags byte, off1 uint16, xor1 byte, off2 uint16, xor2 byte, trunc uint16) {
		initVP9AdversarialSeeds()
		if len(vp9MultiTileKey) == 0 || len(vp9MultiTileInter) == 0 {
			return
		}
		threads := 2 + int(flags&3) // 2..5 (clamped to 4)
		if threads > 4 {
			threads = 4
		}
		opts := govpx.VP9DecoderOptions{
			MaxWidth:              512,
			MaxHeight:             128,
			Threads:               threads,
			DecoderRowMT:          flags&4 != 0,
			DecoderLoopFilterOpt:  flags&8 != 0,
			ErrorConcealment:      flags&16 != 0,
			InvertTileDecodeOrder: flags&32 != 0,
		}
		d, err := govpx.NewVP9Decoder(opts)
		if err != nil {
			t.Fatalf("NewVP9Decoder(%+v): %v", opts, err)
		}
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("MultiTile VP9Decoder panicked (opts=%+v): %v", opts, r)
			}
			_ = d.Close()
		}()

		kf := bytes.Clone(vp9MultiTileKey)
		if flags&64 != 0 && len(kf) > 0 {
			kf[int(off1)%len(kf)] ^= xor1
		}
		if err := d.Decode(kf); err != nil {
			assertVP9FuzzDecodeError(t, err)
		}

		inter := bytes.Clone(vp9MultiTileInter)
		if len(inter) > 0 {
			inter[int(off2)%len(inter)] ^= xor2
			if flags&128 != 0 && int(trunc) < len(inter) {
				inter = inter[:int(trunc)]
			}
		}
		if err := d.Decode(inter); err != nil {
			assertVP9FuzzDecodeError(t, err)
		}
		_, _ = d.NextFrame()
	})
}
