package codec_test

import (
	"testing"

	"github.com/thesyncim/govpx"
)

// FuzzVP8SDPAndRTPAdversarial fuzzes VP8 SDP fmtp/offer/answer parsers and
// VP8 RTP payload descriptor/assembly parsers against arbitrary untrusted input.
func FuzzVP8SDPAndRTPAdversarial(f *testing.F) {
	f.Add("max-fr=60; max-fs=3600", []byte{0x90, 0x80, 0x80, 0x01, 0x00})
	f.Add("v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=rtpmap:96 VP8/90000\r\na=fmtp:96 max-fr=30;max-fs=1200\r\n", []byte{0xf0, 0xff, 0xff, 0xff, 0xff})
	f.Add("", []byte{})

	f.Fuzz(func(t *testing.T, text string, rtpBytes []byte) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("VP8 SDP/RTP parser panicked: %v", r)
			}
		}()

		if caps, err := govpx.ParseVP8SDPFmtp(text); err == nil {
			_, _ = caps.AllowsFrame(1280, 720, 30)
			_, _ = caps.AllowsFrame(16383, 16383, 60)
			_, _ = caps.Fmtp()
		}
		_ = govpx.VP8SDPNegotiates(text)
		_ = govpx.VP8SDPOffersReceive(text)
		_ = govpx.VP8SDPOffersReceiveFrame(text, 1280, 720, 30)
		_ = govpx.VP8SDPAnswersSend(text)

		_, _, _ = govpx.ParseVP8RTPPayloadDescriptor(rtpBytes)
		frags := []govpx.RTPPayloadFragment{{Payload: rtpBytes, Marker: true}}
		if n, err := govpx.VP8RTPFrameAssemblySize(frags); err == nil && n >= 0 && n <= 1<<20 {
			dst := make([]byte, n)
			_, _ = govpx.AssembleVP8RTPFrameInto(dst, frags)
		}
	})
}
