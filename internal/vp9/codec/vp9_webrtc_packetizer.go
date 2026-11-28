package codec

import "errors"

type vp9WebRTCPacketizerState uint8

const (
	vp9WebRTCPacketizerNormal vp9WebRTCPacketizerState = iota
	vp9WebRTCPacketizerRecoveryKeyRequired
)

type vp9WebRTCDropState uint8

const (
	vp9WebRTCDropNone vp9WebRTCDropState = iota
	vp9WebRTCDropConsumed
)

// VP9WebRTCPacketizer owns the 15-bit VP9 RTP PictureID sequence for a
// WebRTC sender. It advances the PictureID after a frame/access unit has been
// successfully packetized, and also advances across encoder-dropped frames.
// Dropped frames emit no RTP payloads, but they still consume a VP9 temporal
// slot; leaving a PictureID gap keeps the RTP timeline aligned with the
// encoder timeline. Flexible packetization emits explicit reference diffs;
// non-flexible packetization keeps browser-style TL0PICIDX and keyframe GOF
// metadata for plain realtime VP9 senders.
type VP9WebRTCPacketizer struct {
	pictureID             uint16
	tl0PicIdx             uint8
	dropState             vp9WebRTCDropState
	consumedDropSignature vp9WebRTCDroppedFrameSignature
	state                 vp9WebRTCPacketizerState
	references            vp9WebRTCReferenceTracker
	svcLayerCount         int
	haveSVCLayerCount     bool
}

// NewVP9WebRTCPacketizer returns a VP9 WebRTC packetizer whose first emitted
// frame/access unit will use initialPictureID.
func NewVP9WebRTCPacketizer(initialPictureID uint16) VP9WebRTCPacketizer {
	return VP9WebRTCPacketizer{
		pictureID: initialPictureID & VP9RTPPictureID15BitMask,
	}
}

// PictureID returns the PictureID that will be used for the next successfully
// packetized frame/access unit.
func (p *VP9WebRTCPacketizer) PictureID() uint16 {
	if p == nil {
		return 0
	}
	return p.pictureID
}

// NeedsKeyFrame reports whether a prior encoder-dropped VP9 temporal slot or
// unpacketizable inter-frame dependency requires the sender to force a keyframe
// before emitting more RTP payloads. Top temporal-layer drops can be
// represented as ordinary PictureID gaps, but dropped base/intermediate
// temporal layers, stale flexible-mode references, and withheld non-flexible
// TL0 pictures can strand receiver dependency tracking on references that will
// never arrive.
func (p *VP9WebRTCPacketizer) NeedsKeyFrame() bool {
	return p != nil && p.state == vp9WebRTCPacketizerRecoveryKeyRequired
}

// MarkAccessUnitUnsent tells the packetizer that a VP9 frame/access unit was
// intentionally withheld by the sender after successful packetization, or
// after a PictureID was otherwise assigned. This covers local pacing or
// backpressure drops where WebRTC will report no RTP packet loss but later
// inter frames may still reference the unsent PictureID. The next emitted VP9
// RTP payload must be a TL0 recovery keyframe.
func (p *VP9WebRTCPacketizer) MarkAccessUnitUnsent() {
	if p == nil {
		return
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerRecoveryKeyRequired
}

// MarkEncodedAccessUnitUnsent tells the packetizer that a coded VP9
// frame/access unit was intentionally withheld before packetization succeeded.
// It consumes the current PictureID for that encoded temporal slot and
// requires the next emitted VP9 RTP payload to be a TL0 recovery keyframe. Use
// MarkAccessUnitUnsent instead when packetization already succeeded, because a
// successful packetization already consumes the PictureID.
func (p *VP9WebRTCPacketizer) MarkEncodedAccessUnitUnsent() {
	if p == nil {
		return
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerRecoveryKeyRequired
	p.advancePictureID()
}

// PacketizationSize returns the RTP payload count and payload-body bytes
// needed to packetize r with the packetizer's current PictureID. Size queries
// are non-mutating for emittable frames; encoder-dropped frames are consumed
// immediately because they need no follow-up Packetize call. sent is false
// when r is an encoder-dropped frame.
func (p *VP9WebRTCPacketizer) PacketizationSize(
	r VP9EncodeResult,
	mtu int,
) (packets int, payloadBytes int, sent bool, err error) {
	if p == nil {
		return 0, 0, false, ErrInvalidConfig
	}
	if r.Dropped {
		p.consumeDroppedFrame(r)
		return 0, 0, false, nil
	}
	if err = p.requireVP9RecoveryKey(r); err != nil {
		return 0, 0, false, err
	}
	p.dropState = vp9WebRTCDropNone
	packets, payloadBytes, err = p.vp9WebRTCPacketizationSize(r, mtu)
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
	}
	return packets, payloadBytes, err == nil, err
}

// PacketizeInto packetizes r into caller-owned RTP payload storage using the
// packetizer's current PictureID. It advances the PictureID only after a
// successful packetization, or after consuming an encoder-dropped temporal
// slot. sent is false for encoder-dropped frames and for errors; callers can
// retry the same frame with larger buffers after ErrBufferTooSmall.
func (p *VP9WebRTCPacketizer) PacketizeInto(
	r VP9EncodeResult,
	dst []RTPPayloadFragment,
	payloadBuf []byte,
	mtu int,
) (packets int, payloadBytes int, sent bool, err error) {
	if p == nil {
		return 0, 0, false, ErrInvalidConfig
	}
	if r.Dropped {
		p.consumeDroppedFrame(r)
		return 0, 0, false, nil
	}
	if err = p.requireVP9RecoveryKey(r); err != nil {
		return 0, 0, false, err
	}
	pictureID := p.pictureID
	packets, payloadBytes, err = p.vp9PacketizeWebRTCInto(r, dst,
		payloadBuf, mtu)
	if err != nil {
		if !errors.Is(err, ErrBufferTooSmall) {
			p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
		}
		return packets, payloadBytes, false, err
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerNormal
	p.commitVP9WebRTCReferences(r, pictureID)
	p.advancePictureID()
	return packets, payloadBytes, true, nil
}

// Packetize packetizes r into allocated RTP payload bodies using the
// packetizer's current PictureID. sent is false when r is an encoder-dropped
// frame; the dropped temporal slot still advances PictureID.
func (p *VP9WebRTCPacketizer) Packetize(
	r VP9EncodeResult,
	mtu int,
) ([]RTPPayloadFragment, bool, error) {
	if p == nil {
		return nil, false, ErrInvalidConfig
	}
	if r.Dropped {
		p.consumeDroppedFrame(r)
		return nil, false, nil
	}
	if err := p.requireVP9RecoveryKey(r); err != nil {
		return nil, false, err
	}
	pictureID := p.pictureID
	payloads, err := p.vp9PacketizeWebRTC(r, mtu)
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
		return nil, false, err
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerNormal
	p.commitVP9WebRTCReferences(r, pictureID)
	p.advancePictureID()
	return payloads, true, nil
}

// WebRTCNonFlexiblePacketizationSize returns the RTP payload count and
// payload-body bytes needed to packetize a plain VP9 frame with non-flexible
// WebRTC descriptors and the packetizer's current PictureID. This keeps
// TL0PICIDX and keyframe GOF metadata, matching the traditional realtime VP9
// RTP shape used by browser receivers.
func (p *VP9WebRTCPacketizer) WebRTCNonFlexiblePacketizationSize(
	r VP9EncodeResult,
	mtu int,
) (packets int, payloadBytes int, sent bool, err error) {
	if p == nil {
		return 0, 0, false, ErrInvalidConfig
	}
	if r.Dropped {
		p.consumeDroppedFrame(r)
		return 0, 0, false, nil
	}
	if err = p.requireVP9RecoveryKey(r); err != nil {
		return 0, 0, false, err
	}
	p.dropState = vp9WebRTCDropNone
	desc, frame, err := p.vp9WebRTCNonFlexibleDescriptorAndFrame(r,
		p.pictureID)
	if err == nil {
		packets, payloadBytes, err = VP9RTPFramePacketizationSize(desc,
			frame, mtu)
	}
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
	}
	return packets, payloadBytes, err == nil, err
}

// PacketizeWebRTCNonFlexibleInto packetizes a plain VP9 frame into
// caller-owned RTP payload storage with non-flexible WebRTC descriptors. It
// advances the PictureID, and the packetizer-owned one-layer TL0PICIDX, only
// after successful packetization or consuming an encoder-dropped temporal slot.
func (p *VP9WebRTCPacketizer) PacketizeWebRTCNonFlexibleInto(
	r VP9EncodeResult,
	dst []RTPPayloadFragment,
	payloadBuf []byte,
	mtu int,
) (packets int, payloadBytes int, sent bool, err error) {
	if p == nil {
		return 0, 0, false, ErrInvalidConfig
	}
	if r.Dropped {
		p.consumeDroppedFrame(r)
		return 0, 0, false, nil
	}
	if err = p.requireVP9RecoveryKey(r); err != nil {
		return 0, 0, false, err
	}
	pictureID := p.pictureID
	desc, frame, err := p.vp9WebRTCNonFlexibleDescriptorAndFrame(r,
		pictureID)
	if err == nil {
		packets, payloadBytes, err = PacketizeVP9RTPFrameInto(dst,
			payloadBuf, desc, frame, mtu)
	}
	if err != nil {
		if !errors.Is(err, ErrBufferTooSmall) {
			p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
		}
		return packets, payloadBytes, false, err
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerNormal
	p.commitVP9WebRTCReferences(r, pictureID)
	p.advancePictureID()
	p.advanceVP9WebRTCNonFlexibleTL0(r)
	return packets, payloadBytes, true, nil
}

// PacketizeWebRTCNonFlexible packetizes a plain VP9 frame into allocated RTP
// payload bodies with non-flexible WebRTC descriptors.
func (p *VP9WebRTCPacketizer) PacketizeWebRTCNonFlexible(
	r VP9EncodeResult,
	mtu int,
) ([]RTPPayloadFragment, bool, error) {
	packets, payloadBytes, sent, err := p.WebRTCNonFlexiblePacketizationSize(
		r, mtu)
	if err != nil || !sent {
		return nil, sent, err
	}
	out := make([]RTPPayloadFragment, packets)
	payloadBuf := make([]byte, payloadBytes)
	n, _, sent, err := p.PacketizeWebRTCNonFlexibleInto(r, out, payloadBuf,
		mtu)
	if err != nil || !sent {
		return nil, sent, err
	}
	return out[:n], true, nil
}

func (p *VP9WebRTCPacketizer) vp9WebRTCNonFlexibleDescriptorAndFrame(
	r VP9EncodeResult,
	pictureID uint16,
) (VP9RTPPayloadDescriptor, []byte, error) {
	desc, frame, err := r.vp9WebRTCRTPDescriptorAndFrame(pictureID)
	if err != nil {
		return VP9RTPPayloadDescriptor{}, nil, err
	}
	if r.TemporalLayerCount == 1 {
		desc.LayerIndicesPresent = true
		desc.TemporalID = 0
		desc.SpatialID = 0
		desc.TL0PICIDX = p.tl0PicIdx
		desc.SwitchingUpPoint = false
		desc.InterLayerDependency = false
		if desc.ScalabilityStructurePresent {
			// A one-entry GOF adds no dependencies for a single temporal layer,
			// and Chrome can PLI/drop around repeated forced keys when it is
			// re-advertised. Keep the keyframe SS resolution only.
			desc.ScalabilityStructure.PictureGroupPresent = false
			desc.ScalabilityStructure.PictureGroups = nil
		}
	}
	return desc, frame, nil
}

func (p *VP9WebRTCPacketizer) advanceVP9WebRTCNonFlexibleTL0(r VP9EncodeResult) {
	if r.TemporalLayerCount == 1 {
		p.tl0PicIdx++
	}
}

// SpatialSVCWebRTCPacketizationSize returns the RTP payload count and
// payload-body bytes needed to packetize r with the packetizer's current
// PictureID.
func (p *VP9WebRTCPacketizer) SpatialSVCWebRTCPacketizationSize(
	r VP9SpatialSVCEncodeResult,
	mtu int,
) (int, int, error) {
	if p == nil {
		return 0, 0, ErrInvalidConfig
	}
	if err := p.requireVP9SpatialSVCRecoveryKey(r); err != nil {
		return 0, 0, err
	}
	p.dropState = vp9WebRTCDropNone
	packets, payloadBytes, err := p.vp9SpatialSVCWebRTCPacketizationSize(r,
		mtu)
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
	}
	return packets, payloadBytes, err
}

// PacketizeSpatialSVCWebRTCInto packetizes r into caller-owned RTP payload
// storage using the packetizer's current PictureID. It advances the PictureID
// only after successful packetization.
func (p *VP9WebRTCPacketizer) PacketizeSpatialSVCWebRTCInto(
	r VP9SpatialSVCEncodeResult,
	dst []RTPPayloadFragment,
	payloadBuf []byte,
	mtu int,
) (int, int, error) {
	if p == nil {
		return 0, 0, ErrInvalidConfig
	}
	if err := p.requireVP9SpatialSVCRecoveryKey(r); err != nil {
		return 0, 0, err
	}
	pictureID := p.pictureID
	packets, payloadBytes, err := p.vp9PacketizeSpatialSVCWebRTCInto(r,
		dst, payloadBuf, mtu)
	if err != nil {
		if !errors.Is(err, ErrBufferTooSmall) {
			p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
		}
		return packets, payloadBytes, err
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerNormal
	p.commitVP9SpatialSVCWebRTCReferences(r, pictureID)
	p.commitVP9SpatialSVCLayerCount(r)
	p.advancePictureID()
	return packets, payloadBytes, nil
}

// PacketizeSpatialSVCWebRTC packetizes r into allocated RTP payload bodies
// using the packetizer's current PictureID.
func (p *VP9WebRTCPacketizer) PacketizeSpatialSVCWebRTC(
	r VP9SpatialSVCEncodeResult,
	mtu int,
) ([]RTPPayloadFragment, error) {
	if p == nil {
		return nil, ErrInvalidConfig
	}
	if err := p.requireVP9SpatialSVCRecoveryKey(r); err != nil {
		return nil, err
	}
	pictureID := p.pictureID
	payloads, err := p.vp9PacketizeSpatialSVCWebRTC(r, mtu)
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
		return nil, err
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerNormal
	p.commitVP9SpatialSVCWebRTCReferences(r, pictureID)
	p.commitVP9SpatialSVCLayerCount(r)
	p.advancePictureID()
	return payloads, nil
}

// SpatialSVCWebRTCNonFlexiblePacketizationSize returns the RTP payload count
// and payload-body bytes needed to packetize r with non-flexible VP9 WebRTC
// descriptors and the packetizer's current PictureID. This keeps TL0PICIDX and
// keyframe GOF metadata, matching the traditional realtime VP9 SVC RTP shape.
func (p *VP9WebRTCPacketizer) SpatialSVCWebRTCNonFlexiblePacketizationSize(
	r VP9SpatialSVCEncodeResult,
	mtu int,
) (int, int, error) {
	if p == nil {
		return 0, 0, ErrInvalidConfig
	}
	if err := p.requireVP9SpatialSVCRecoveryKey(r); err != nil {
		return 0, 0, err
	}
	p.dropState = vp9WebRTCDropNone
	packets, payloadBytes, err := r.WebRTCRTPPacketizationSize(p.pictureID,
		mtu)
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
	}
	return packets, payloadBytes, err
}

// PacketizeSpatialSVCWebRTCNonFlexibleInto packetizes r into caller-owned RTP
// payload storage with non-flexible VP9 WebRTC descriptors. It advances the
// PictureID only after successful packetization.
func (p *VP9WebRTCPacketizer) PacketizeSpatialSVCWebRTCNonFlexibleInto(
	r VP9SpatialSVCEncodeResult,
	dst []RTPPayloadFragment,
	payloadBuf []byte,
	mtu int,
) (int, int, error) {
	if p == nil {
		return 0, 0, ErrInvalidConfig
	}
	if err := p.requireVP9SpatialSVCRecoveryKey(r); err != nil {
		return 0, 0, err
	}
	pictureID := p.pictureID
	packets, payloadBytes, err := r.PacketizeWebRTCRTPInto(dst, payloadBuf,
		pictureID, mtu)
	if err != nil {
		p.requireVP9RecoveryKeyAfterEncodedPacketizationError(err)
		return packets, payloadBytes, err
	}
	p.dropState = vp9WebRTCDropNone
	p.state = vp9WebRTCPacketizerNormal
	p.commitVP9SpatialSVCWebRTCReferences(r, pictureID)
	p.commitVP9SpatialSVCLayerCount(r)
	p.advancePictureID()
	return packets, payloadBytes, nil
}

// PacketizeSpatialSVCWebRTCNonFlexible packetizes r into allocated RTP payload
// bodies with non-flexible VP9 WebRTC descriptors.
func (p *VP9WebRTCPacketizer) PacketizeSpatialSVCWebRTCNonFlexible(
	r VP9SpatialSVCEncodeResult,
	mtu int,
) ([]RTPPayloadFragment, error) {
	packets, payloadBytes, err := p.SpatialSVCWebRTCNonFlexiblePacketizationSize(
		r, mtu)
	if err != nil {
		return nil, err
	}
	out := make([]RTPPayloadFragment, packets)
	payloadBuf := make([]byte, payloadBytes)
	n, _, err := p.PacketizeSpatialSVCWebRTCNonFlexibleInto(r, out,
		payloadBuf, mtu)
	if err != nil {
		return nil, err
	}
	return out[:n], nil
}

func (p *VP9WebRTCPacketizer) advancePictureID() {
	p.pictureID = NextVP9RTPPictureID(p.pictureID)
}

var errVP9WebRTCRecoveryKeyRequired = errors.New("govpx: VP9 WebRTC recovery key required")

func vp9WebRTCRecoveryKeyRequiredError() error {
	return errors.Join(ErrInvalidConfig, errVP9WebRTCRecoveryKeyRequired)
}

func (p *VP9WebRTCPacketizer) requireVP9RecoveryKeyAfterEncodedPacketizationError(
	err error,
) {
	if p == nil || err == nil || errors.Is(err, ErrBufferTooSmall) {
		return
	}
	p.state = vp9WebRTCPacketizerRecoveryKeyRequired
}

func (p *VP9WebRTCPacketizer) consumeDroppedFrame(r VP9EncodeResult) {
	signature := r.vp9WebRTCDroppedFrameSignature()
	if p.dropState == vp9WebRTCDropConsumed && p.consumedDropSignature == signature {
		return
	}
	p.dropState = vp9WebRTCDropConsumed
	p.consumedDropSignature = signature
	if vp9WebRTCDroppedFrameNeedsKeyFrame(r) {
		p.state = vp9WebRTCPacketizerRecoveryKeyRequired
	}
	p.advancePictureID()
}

func (p *VP9WebRTCPacketizer) requireVP9RecoveryKey(r VP9EncodeResult) error {
	if p == nil {
		return ErrInvalidConfig
	}
	if p.state == vp9WebRTCPacketizerNormal || vp9WebRTCResultIsRecoveryKey(r) {
		return nil
	}
	return ErrInvalidConfig
}

func (p *VP9WebRTCPacketizer) requireVP9SpatialSVCRecoveryKey(
	r VP9SpatialSVCEncodeResult,
) error {
	if p == nil {
		return ErrInvalidConfig
	}
	count, err := r.vp9SpatialSVCLayerCount()
	if err != nil {
		return err
	}
	if p.haveSVCLayerCount && count != p.svcLayerCount {
		p.state = vp9WebRTCPacketizerRecoveryKeyRequired
	}
	if p.state == vp9WebRTCPacketizerNormal || vp9WebRTCSpatialSVCResultIsRecoveryKey(r) {
		return nil
	}
	return ErrInvalidConfig
}

func (p *VP9WebRTCPacketizer) commitVP9SpatialSVCLayerCount(
	r VP9SpatialSVCEncodeResult,
) {
	if p == nil {
		return
	}
	count, err := r.vp9SpatialSVCLayerCount()
	if err != nil {
		return
	}
	p.svcLayerCount = count
	p.haveSVCLayerCount = true
}

func vp9WebRTCDroppedFrameNeedsKeyFrame(r VP9EncodeResult) bool {
	if r.TemporalLayerCount <= 1 {
		return true
	}
	return r.TemporalLayerID < r.TemporalLayerCount-1
}

func vp9WebRTCResultIsRecoveryKey(r VP9EncodeResult) bool {
	return r.KeyFrame && !r.vp9RTPInterPicturePredicted() &&
		r.TemporalLayerID == 0
}

func vp9WebRTCSpatialSVCResultIsRecoveryKey(
	r VP9SpatialSVCEncodeResult,
) bool {
	count, err := r.vp9SpatialSVCLayerCount()
	if err != nil || count == 0 {
		return false
	}
	base := r.Layers[0]
	if !vp9WebRTCResultIsRecoveryKey(base) ||
		!base.ScalabilityStructurePresent {
		return false
	}
	for i := 1; i < count; i++ {
		layer := r.Layers[i]
		if layer.Dropped || len(layer.Data) == 0 || !layer.ShowFrame ||
			layer.TemporalLayerID != 0 ||
			layer.vp9RTPInterPicturePredicted() {
			return false
		}
	}
	return true
}

type vp9WebRTCDroppedFrameSignature struct {
	frameIndex         int
	temporalLayerID    int
	temporalLayerCount int
	tl0PicIdx          uint8
}

func (r VP9EncodeResult) vp9WebRTCDroppedFrameSignature() vp9WebRTCDroppedFrameSignature {
	return vp9WebRTCDroppedFrameSignature{
		frameIndex:         r.vp9FrameIndex,
		temporalLayerID:    r.TemporalLayerID,
		temporalLayerCount: r.TemporalLayerCount,
		tl0PicIdx:          r.TL0PICIDX,
	}
}
