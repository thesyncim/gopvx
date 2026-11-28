package codec

import (
	"encoding/binary"
	"math/bits"

	"github.com/thesyncim/govpx/internal/pixel"
	"github.com/thesyncim/govpx/internal/vp9/bitstream"
	"github.com/thesyncim/govpx/internal/vp9/common"
	vp9dec "github.com/thesyncim/govpx/internal/vp9/decoder"
	"github.com/thesyncim/govpx/internal/vp9/tables"
	"github.com/thesyncim/govpx/internal/vpx/buffers"
	"github.com/thesyncim/govpx/internal/vpx/codecapi"
)

// parseVP9IntraModeTiles consumes the tile mode-info and residual-token
// stream for keyframes and intra-only inter frames. For the currently
// supported zero-residue path, it also reconstructs each transform
// block from its intra predictor while walking the tile.
func (d *VP9Decoder) parseVP9IntraModeTiles(tileData []byte,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
) error {
	miRows := int((hdr.Height + 7) >> 3)
	miCols := int((hdr.Width + 7) >> 3)
	vp9dec.SetupBlockPlanes(&d.planes, hdr.BitDepthColor.SubsamplingX,
		hdr.BitDepthColor.SubsamplingY)
	d.ensureVP9DecoderModeBuffers(miRows, miCols)
	for i := range d.aboveSegCtx {
		d.aboveSegCtx[i] = 0
	}
	d.resetVP9AboveEntropyContexts()
	if d.opts.DecodeTileRowSet || d.opts.DecodeTileColSet {
		for i := range d.miGrid {
			d.miGrid[i] = vp9dec.NeighborMi{}
			d.miIdx[i] = int32(i)
		}
	}
	if hdr.Seg.Enabled {
		for i := range d.segMap {
			d.segMap[i] = 0
		}
	}
	if vp9dec.HeaderResetsPastIndependence(hdr) {
		d.resetVP9SegmentationMapsForPastIndependence()
	}

	partitionProbs := &tables.KfPartitionProbs
	tileRows := 1 << uint(hdr.Tile.Log2TileRows)
	tileCols := 1 << uint(hdr.Tile.Log2TileCols)
	if d.vp9DecoderTileThreadingEnabled(hdr, tileRows, tileCols) {
		if err := d.parseVP9IntraModeTilesThreaded(tileData, *hdr, comp,
			miRows, miCols, partitionProbs); err != nil {
			return err
		}
		if hdr.Seg.Enabled {
			d.lastSegMap, d.segMap = d.segMap, d.lastSegMap
		}
		return nil
	}
	descs, err := prepareVP9DecoderTileDescs(d.vp9TileDescs, tileData, *hdr,
		miRows, miCols)
	if err != nil {
		return err
	}
	d.vp9TileDescs = descs
	maps := vp9dec.IntraSegmentMaps{
		CurrentFrameSegMap: d.segMap,
		LastFrameSegMap:    d.lastSegMap,
		MiCols:             miCols,
	}

	for tileRow := range tileRows {
		for tileColIter := range tileCols {
			tileCol := d.vp9DecodeTileCol(tileColIter, tileCols)
			if d.vp9TileFilterMasksTile(tileRow, tileCol, tileRows, tileCols) {
				continue
			}
			desc := descs[tileRow*tileCols+tileCol]
			if err := d.parseVP9IntraModeTile(desc.data, hdr, comp, &maps,
				desc.tile, miRows, miCols, partitionProbs); err != nil {
				return err
			}
		}
	}
	if hdr.Seg.Enabled {
		d.lastSegMap, d.segMap = d.segMap, d.lastSegMap
	}
	return nil
}

func (d *VP9Decoder) parseVP9IntraModeTile(data []byte,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
	maps *vp9dec.IntraSegmentMaps, tile vp9dec.TileBounds,
	miRows, miCols int,
	partitionProbs *[common.PartitionContexts][common.PartitionTypes - 1]uint8,
) error {
	var r bitstream.Reader
	if err := r.Init(data); err != nil {
		return ErrInvalidVP9Data
	}
	rowMT := d.rowMTSync
	if rowMT == nil {
		for miRow := tile.MiRowStart; miRow < tile.MiRowEnd; miRow += common.MiBlockSize {
			for i := range d.leftSegCtx {
				d.leftSegCtx[i] = 0
			}
			d.resetVP9LeftEntropyContexts()
			for miCol := tile.MiColStart; miCol < tile.MiColEnd; miCol += common.MiBlockSize {
				if !d.readVP9IntraModeSb(&r, hdr, maps, tile, miRows, miCols,
					miRow, miCol, common.Block64x64, comp.TxMode, partitionProbs) {
					return ErrInvalidVP9Data
				}
			}
		}
		if r.HasError() {
			return ErrInvalidVP9Data
		}
		return nil
	}
	if d.vp9DecoderRowMTOneTileStorage() != nil {
		return d.parseVP9IntraModeTileRowMTSplit(&r, hdr, comp, maps, tile,
			miRows, miCols, partitionProbs)
	}
	tileSbCols := (tile.MiColEnd - tile.MiColStart + common.MiBlockSize - 1) >>
		common.MiBlockSizeLog2
	for miRow := tile.MiRowStart; miRow < tile.MiRowEnd; miRow += common.MiBlockSize {
		for i := range d.leftSegCtx {
			d.leftSegCtx[i] = 0
		}
		d.resetVP9LeftEntropyContexts()
		sbRow := (miRow - tile.MiRowStart) >> common.MiBlockSizeLog2
		for miCol := tile.MiColStart; miCol < tile.MiColEnd; miCol += common.MiBlockSize {
			sbCol := (miCol - tile.MiColStart) >> common.MiBlockSizeLog2
			// Wavefront: wait for the row above to decode the above and
			// above-right SB before consuming their entropy / above-context
			// state when DecoderRowMT is armed.
			rowMT.read(sbRow, sbCol)
			if !d.readVP9IntraModeSb(&r, hdr, maps, tile, miRows, miCols,
				miRow, miCol, common.Block64x64, comp.TxMode, partitionProbs) {
				return ErrInvalidVP9Data
			}
			rowMT.write(sbRow, sbCol, tileSbCols)
		}
	}
	if r.HasError() {
		return ErrInvalidVP9Data
	}
	return nil
}

func (d *VP9Decoder) parseVP9InterModeTiles(tileData []byte,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
) error {
	miRows := int((hdr.Height + 7) >> 3)
	miCols := int((hdr.Width + 7) >> 3)
	vp9dec.SetupBlockPlanes(&d.planes, hdr.BitDepthColor.SubsamplingX,
		hdr.BitDepthColor.SubsamplingY)
	d.ensureVP9DecoderModeBuffers(miRows, miCols)
	for i := range d.aboveSegCtx {
		d.aboveSegCtx[i] = 0
	}
	d.resetVP9AboveEntropyContexts()
	if d.opts.DecodeTileRowSet || d.opts.DecodeTileColSet {
		for i := range d.miGrid {
			d.miGrid[i] = vp9dec.NeighborMi{}
			d.miIdx[i] = int32(i)
		}
	}
	if hdr.Seg.Enabled {
		for i := range d.segMap {
			d.segMap[i] = 0
		}
	}
	if vp9dec.HeaderResetsPastIndependence(hdr) {
		d.resetVP9SegmentationMapsForPastIndependence()
	}

	partitionProbs := &d.fc.PartitionProb
	tileRows := 1 << uint(hdr.Tile.Log2TileRows)
	tileCols := 1 << uint(hdr.Tile.Log2TileCols)
	if d.vp9DecoderTileThreadingEnabled(hdr, tileRows, tileCols) {
		if err := d.parseVP9InterModeTilesThreaded(tileData, *hdr, comp,
			miRows, miCols, partitionProbs); err != nil {
			return err
		}
		if hdr.Seg.Enabled {
			d.lastSegMap, d.segMap = d.segMap, d.lastSegMap
		}
		return nil
	}
	descs, err := prepareVP9DecoderTileDescs(d.vp9TileDescs, tileData, *hdr,
		miRows, miCols)
	if err != nil {
		return err
	}
	d.vp9TileDescs = descs
	maps := vp9dec.InterSegmentMaps{
		IntraSegmentMaps: vp9dec.IntraSegmentMaps{
			CurrentFrameSegMap: d.segMap,
			LastFrameSegMap:    d.lastSegMap,
			MiCols:             miCols,
		},
	}

	for tileRow := range tileRows {
		for tileColIter := range tileCols {
			tileCol := d.vp9DecodeTileCol(tileColIter, tileCols)
			if d.vp9TileFilterMasksTile(tileRow, tileCol, tileRows, tileCols) {
				continue
			}
			desc := descs[tileRow*tileCols+tileCol]
			if err := d.parseVP9InterModeTile(desc.data, hdr, comp, &maps,
				desc.tile, miRows, miCols, partitionProbs); err != nil {
				return err
			}
		}
	}
	if hdr.Seg.Enabled {
		d.lastSegMap, d.segMap = d.segMap, d.lastSegMap
	}
	return nil
}

func (d *VP9Decoder) parseVP9InterModeTile(data []byte,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
	maps *vp9dec.InterSegmentMaps, tile vp9dec.TileBounds,
	miRows, miCols int,
	partitionProbs *[common.PartitionContexts][common.PartitionTypes - 1]uint8,
) error {
	var r bitstream.Reader
	if err := r.Init(data); err != nil {
		return ErrInvalidVP9Data
	}
	rowMT := d.rowMTSync
	if rowMT == nil {
		for miRow := tile.MiRowStart; miRow < tile.MiRowEnd; miRow += common.MiBlockSize {
			for i := range d.leftSegCtx {
				d.leftSegCtx[i] = 0
			}
			d.resetVP9LeftEntropyContexts()
			for miCol := tile.MiColStart; miCol < tile.MiColEnd; miCol += common.MiBlockSize {
				if !d.readVP9InterModeSb(&r, hdr, comp, maps, tile, miRows, miCols,
					miRow, miCol, common.Block64x64, partitionProbs) {
					return ErrInvalidVP9Data
				}
			}
		}
		if r.HasError() {
			return ErrInvalidVP9Data
		}
		return nil
	}
	if d.vp9DecoderRowMTOneTileStorage() != nil {
		return d.parseVP9InterModeTileRowMTSplit(&r, hdr, comp, maps, tile,
			miRows, miCols, partitionProbs)
	}
	tileSbCols := (tile.MiColEnd - tile.MiColStart + common.MiBlockSize - 1) >>
		common.MiBlockSizeLog2
	for miRow := tile.MiRowStart; miRow < tile.MiRowEnd; miRow += common.MiBlockSize {
		for i := range d.leftSegCtx {
			d.leftSegCtx[i] = 0
		}
		d.resetVP9LeftEntropyContexts()
		sbRow := (miRow - tile.MiRowStart) >> common.MiBlockSizeLog2
		for miCol := tile.MiColStart; miCol < tile.MiColEnd; miCol += common.MiBlockSize {
			sbCol := (miCol - tile.MiColStart) >> common.MiBlockSizeLog2
			// Wavefront: wait for the row above to decode the above and
			// above-right SB before consuming their entropy / above-context
			// state when DecoderRowMT is armed.
			rowMT.read(sbRow, sbCol)
			if !d.readVP9InterModeSb(&r, hdr, comp, maps, tile, miRows, miCols,
				miRow, miCol, common.Block64x64, partitionProbs) {
				return ErrInvalidVP9Data
			}
			rowMT.write(sbRow, sbCol, tileSbCols)
		}
	}
	if r.HasError() {
		return ErrInvalidVP9Data
	}
	return nil
}

func (d *VP9Decoder) resetVP9SegmentationMapsForPastIndependence() {
	for i := range d.segMap {
		d.segMap[i] = 0
	}
	for i := range d.lastSegMap {
		d.lastSegMap[i] = 0
	}
}

func (d *VP9Decoder) readVP9IntraModeSb(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, maps *vp9dec.IntraSegmentMaps,
	tile vp9dec.TileBounds, miRows, miCols, miRow, miCol int,
	bsize common.BlockSize, txMode common.TxMode,
	partitionProbs *[common.PartitionContexts][common.PartitionTypes - 1]uint8,
) bool {
	if miRow >= miRows || miCol >= miCols {
		return true
	}
	bsl := int(common.BWidthLog2Lookup[bsize])
	bs := (1 << uint(bsl)) / 4
	ctx := vp9dec.PartitionPlaneContext(d.aboveSegCtx, d.leftSegCtx, miRow, miCol, bsize)
	probs := partitionProbs[ctx][:]
	hasRows := miRow+bs < miRows
	hasCols := miCol+bs < miCols
	partition := vp9dec.ReadPartition(r, probs, hasRows, hasCols)
	if !hdr.FrameParallelDecoding {
		d.counts.Partition[ctx][partition]++
	}
	subsize := common.SubsizeLookup[partition][bsize]
	if subsize >= common.BlockSizes {
		return false
	}

	if subsize < common.Block8x8 {
		if !d.readVP9IntraModeBlock(r, hdr, maps, tile, miRows, miCols, miRow, miCol, subsize, txMode) {
			return false
		}
	} else {
		switch partition {
		case common.PartitionNone:
			if !d.readVP9IntraModeBlock(r, hdr, maps, tile, miRows, miCols, miRow, miCol, subsize, txMode) {
				return false
			}
		case common.PartitionHorz:
			if !d.readVP9IntraModeBlock(r, hdr, maps, tile, miRows, miCols, miRow, miCol, subsize, txMode) {
				return false
			}
			if miRow+bs < miRows {
				if !d.readVP9IntraModeBlock(r, hdr, maps, tile, miRows, miCols, miRow+bs, miCol, subsize, txMode) {
					return false
				}
			}
		case common.PartitionVert:
			if !d.readVP9IntraModeBlock(r, hdr, maps, tile, miRows, miCols, miRow, miCol, subsize, txMode) {
				return false
			}
			if miCol+bs < miCols {
				if !d.readVP9IntraModeBlock(r, hdr, maps, tile, miRows, miCols, miRow, miCol+bs, subsize, txMode) {
					return false
				}
			}
		case common.PartitionSplit:
			if !d.readVP9IntraModeSb(r, hdr, maps, tile, miRows, miCols,
				miRow, miCol, subsize, txMode, partitionProbs) {
				return false
			}
			if !d.readVP9IntraModeSb(r, hdr, maps, tile, miRows, miCols,
				miRow, miCol+bs, subsize, txMode, partitionProbs) {
				return false
			}
			if !d.readVP9IntraModeSb(r, hdr, maps, tile, miRows, miCols,
				miRow+bs, miCol, subsize, txMode, partitionProbs) {
				return false
			}
			if !d.readVP9IntraModeSb(r, hdr, maps, tile, miRows, miCols,
				miRow+bs, miCol+bs, subsize, txMode, partitionProbs) {
				return false
			}
		default:
			return false
		}
	}

	if bsize >= common.Block8x8 &&
		(bsize == common.Block8x8 || partition != common.PartitionSplit) {
		vp9dec.UpdatePartitionContext(d.aboveSegCtx, d.leftSegCtx,
			miRow, miCol, subsize, vp9dec.PartitionContextUpdateWidth(bs))
	}
	return true
}

func (d *VP9Decoder) readVP9InterModeSb(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
	maps *vp9dec.InterSegmentMaps, tile vp9dec.TileBounds,
	miRows, miCols, miRow, miCol int,
	bsize common.BlockSize,
	partitionProbs *[common.PartitionContexts][common.PartitionTypes - 1]uint8,
) bool {
	if miRow >= miRows || miCol >= miCols {
		return true
	}
	bsl := int(common.BWidthLog2Lookup[bsize])
	bs := (1 << uint(bsl)) / 4
	ctx := vp9dec.PartitionPlaneContext(d.aboveSegCtx, d.leftSegCtx, miRow, miCol, bsize)
	probs := partitionProbs[ctx][:]
	hasRows := miRow+bs < miRows
	hasCols := miCol+bs < miCols
	partition := vp9dec.ReadPartition(r, probs, hasRows, hasCols)
	if !hdr.FrameParallelDecoding {
		d.counts.Partition[ctx][partition]++
	}
	subsize := common.SubsizeLookup[partition][bsize]
	if subsize >= common.BlockSizes {
		return false
	}

	if subsize < common.Block8x8 {
		if !d.readVP9InterModeBlock(r, hdr, comp, maps, tile, miRows, miCols, miRow, miCol, subsize) {
			return false
		}
	} else {
		switch partition {
		case common.PartitionNone:
			if !d.readVP9InterModeBlock(r, hdr, comp, maps, tile, miRows, miCols, miRow, miCol, subsize) {
				return false
			}
		case common.PartitionHorz:
			if !d.readVP9InterModeBlock(r, hdr, comp, maps, tile, miRows, miCols, miRow, miCol, subsize) {
				return false
			}
			if miRow+bs < miRows {
				if !d.readVP9InterModeBlock(r, hdr, comp, maps, tile, miRows, miCols, miRow+bs, miCol, subsize) {
					return false
				}
			}
		case common.PartitionVert:
			if !d.readVP9InterModeBlock(r, hdr, comp, maps, tile, miRows, miCols, miRow, miCol, subsize) {
				return false
			}
			if miCol+bs < miCols {
				if !d.readVP9InterModeBlock(r, hdr, comp, maps, tile, miRows, miCols, miRow, miCol+bs, subsize) {
					return false
				}
			}
		case common.PartitionSplit:
			if !d.readVP9InterModeSb(r, hdr, comp, maps, tile, miRows, miCols,
				miRow, miCol, subsize, partitionProbs) {
				return false
			}
			if !d.readVP9InterModeSb(r, hdr, comp, maps, tile, miRows, miCols,
				miRow, miCol+bs, subsize, partitionProbs) {
				return false
			}
			if !d.readVP9InterModeSb(r, hdr, comp, maps, tile, miRows, miCols,
				miRow+bs, miCol, subsize, partitionProbs) {
				return false
			}
			if !d.readVP9InterModeSb(r, hdr, comp, maps, tile, miRows, miCols,
				miRow+bs, miCol+bs, subsize, partitionProbs) {
				return false
			}
		default:
			return false
		}
	}

	if bsize >= common.Block8x8 &&
		(bsize == common.Block8x8 || partition != common.PartitionSplit) {
		vp9dec.UpdatePartitionContext(d.aboveSegCtx, d.leftSegCtx,
			miRow, miCol, subsize, vp9dec.PartitionContextUpdateWidth(bs))
	}
	return true
}

func (d *VP9Decoder) readVP9IntraModeBlock(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, maps *vp9dec.IntraSegmentMaps,
	tile vp9dec.TileBounds, miRows, miCols, miRow, miCol int,
	bsize common.BlockSize, txMode common.TxMode,
) bool {
	xMis := min(int(common.Num8x8BlocksWideLookup[bsize]), miCols-miCol)
	yMis := min(int(common.Num8x8BlocksHighLookup[bsize]), miRows-miRow)

	mi := &d.miGrid[miRow*miCols+miCol]
	if bsize < common.Block8x8 {
		*mi = vp9dec.NeighborMi{SbType: bsize}
	} else {
		mi.SbType = bsize
		mi.TxSize = 0
		mi.InterpFilter = 0
		mi.Skip = 0
		mi.SegmentID = 0
		mi.SegIDPredicted = 0
		mi.Mode = 0
		mi.RefFrame = [2]int8{}
		mi.Mv = [2]vp9dec.MV{}
	}
	above := d.vp9DecoderMiAt(miRows, miCols, miRow-1, miCol)
	var left *vp9dec.NeighborMi
	if miCol > tile.MiColStart {
		left = d.vp9DecoderMiAt(miRows, miCols, miRow, miCol-1)
	}
	out := vp9dec.ReadIntraFrameModeInfo(vp9dec.IntraFrameDriverArgs{
		Reader:   r,
		Fc:       &d.fc,
		Seg:      &hdr.Seg,
		Maps:     maps,
		TxMode:   txMode,
		MiOffset: miRow*miCols + miCol,
		XMis:     xMis,
		YMis:     yMis,
		Above:    above,
		Left:     left,
	}, mi)
	reconBsize := vp9dec.ModeInfoDecodeBSize(bsize)
	if mi.Skip != 0 {
		aboveOffsets, leftOffsets := d.vp9PlaneContextOffsets(miRow, miCol)
		vp9dec.ResetSkipContext(d.planes[:], reconBsize, aboveOffsets[:], leftOffsets[:])
		if !d.unsupportedReconstruct {
			d.reconstructVP9IntraPredictBlock(hdr, mi, out.UvMode, tile,
				miRow, miCol, reconBsize)
		}
		d.storeVP9CurrentFrameMvs(miRows, miCols, miRow, miCol, xMis, yMis, mi)
		d.fillVP9DecoderMiGrid(miRows, miCols, miRow, miCol, bsize, mi)
		return true
	}
	if !d.readVP9IntraResidueBlock(r, hdr, mi, out.UvMode, tile, miRow, miCol, reconBsize) {
		return false
	}
	d.fillVP9DecoderMiGrid(miRows, miCols, miRow, miCol, bsize, mi)
	return true
}

func (d *VP9Decoder) readVP9InterModeBlock(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
	maps *vp9dec.InterSegmentMaps, tile vp9dec.TileBounds,
	miRows, miCols, miRow, miCol int,
	bsize common.BlockSize,
) bool {
	xMis := min(int(common.Num8x8BlocksWideLookup[bsize]), miCols-miCol)
	yMis := min(int(common.Num8x8BlocksHighLookup[bsize]), miRows-miRow)

	mi := &d.miGrid[miRow*miCols+miCol]
	if bsize < common.Block8x8 {
		*mi = vp9dec.NeighborMi{SbType: bsize}
	} else {
		mi.SbType = bsize
		mi.TxSize = 0
		mi.InterpFilter = 0
		mi.Skip = 0
		mi.SegmentID = 0
		mi.SegIDPredicted = 0
		mi.Mode = 0
		mi.RefFrame = [2]int8{}
		mi.Mv = [2]vp9dec.MV{}
	}
	above := d.vp9DecoderMiAt(miRows, miCols, miRow-1, miCol)
	var left *vp9dec.NeighborMi
	if miCol > tile.MiColStart {
		left = d.vp9DecoderMiAt(miRows, miCols, miRow, miCol-1)
	}

	segID := 0
	var isInter int
	if !hdr.Seg.Enabled && hdr.FrameParallelDecoding {
		skipCtx := vp9dec.GetSkipContext(above, left)
		mi.Skip = uint8(r.Read(uint32(d.fc.SkipProbs[skipCtx])))
		interCtx := vp9dec.GetIntraInterContext(above, left)
		isInter = int(r.Read(uint32(d.fc.IntraInterProb[interCtx])))
	} else {
		d.segIDPredictedScratch = 0
		if hdr.Seg.Enabled {
			maps.SegIDPredictedOut = &d.segIDPredictedScratch
			segID = vp9dec.ReadInterSegmentId(r, &hdr.Seg, maps,
				miRow*miCols+miCol, xMis, yMis, above, left)
		}
		mi.SegmentID = uint8(segID)
		mi.SegIDPredicted = d.segIDPredictedScratch
		if !hdr.Seg.TemporalUpdate {
			mi.SegIDPredicted = uint8(segID)
		}
		mi.Skip = uint8(d.readVP9SkipWithCounts(r, hdr, segID, above, left))
		isInter = d.readVP9IsInterBlockWithCounts(r, hdr, segID, above, left)
	}

	if bsize >= common.Block8x8 && comp.TxMode == common.TxModeSelect &&
		!(isInter != 0 && mi.Skip != 0) {
		mi.TxSize = d.readVP9TxSizeWithCounts(r, hdr, comp.TxMode, bsize, above, left, true)
	} else {
		mi.TxSize = d.readVP9TxSizeWithCounts(r, hdr, comp.TxMode, bsize, above, left, false)
	}

	uvMode := common.DcPred
	if isInter == 0 {
		uvMode = d.readVP9IntraBlockModeInfoInterWithCounts(r, hdr, mi)
	} else if !d.readVP9InterBlockModeInfo(r, hdr, comp, mi, segID, above, left,
		tile, miRows, miCols, miRow, miCol) {
		return false
	}

	reconBsize := vp9dec.ModeInfoDecodeBSize(bsize)
	if mi.Skip != 0 {
		aboveOffsets, leftOffsets := d.vp9PlaneContextOffsets(miRow, miCol)
		vp9dec.ResetSkipContext(d.planes[:], reconBsize, aboveOffsets[:], leftOffsets[:])
		if !d.unsupportedReconstruct {
			if isInter != 0 {
				if !d.reconstructVP9InterPredictBlock(hdr, mi, miRow, miCol, reconBsize) {
					return false
				}
			} else {
				d.reconstructVP9IntraPredictBlock(hdr, mi, uvMode, tile,
					miRow, miCol, reconBsize)
			}
		}
		d.storeVP9CurrentFrameMvs(miRows, miCols, miRow, miCol, xMis, yMis, mi)
		d.fillVP9DecoderMiGrid(miRows, miCols, miRow, miCol, bsize, mi)
		return true
	}
	if isInter != 0 && !vp9dec.CanReconstructInterBlock(mi) {
		d.unsupportedReconstruct = true
	}
	if !d.readVP9ResidueBlock(r, hdr, mi, uvMode, tile, miRow, miCol, reconBsize, segID, isInter) {
		return false
	}
	d.storeVP9CurrentFrameMvs(miRows, miCols, miRow, miCol, xMis, yMis, mi)
	d.fillVP9DecoderMiGrid(miRows, miCols, miRow, miCol, bsize, mi)
	return true
}

func (d *VP9Decoder) readVP9InterBlockModeInfo(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, comp vp9dec.CompressedHeader,
	mi *vp9dec.NeighborMi, segID int,
	above, left *vp9dec.NeighborMi,
	tile vp9dec.TileBounds, miRows, miCols, miRow, miCol int,
) bool {
	signBias := vp9dec.FrameRefSignBias(hdr)
	var refs vp9dec.CompoundFrameRefs
	if comp.ReferenceMode != vp9dec.SingleReference {
		refs = vp9dec.SetupCompoundReferenceMode(signBias)
	}
	d.readVP9RefFramesWithCounts(r, hdr, comp.ReferenceMode, signBias, refs,
		segID, above, left, &mi.RefFrame)
	interModeCtx := vp9dec.InterModeContextIdx(d.miGrid, d.miIdx, miCols, tile,
		miRows, miRow, miCol, mi.SbType)

	if hdr.Seg.Enabled && vp9dec.SegFeatureActive(&hdr.Seg, segID, vp9dec.SegLvlSkip) {
		mi.Mode = common.ZeroMv
		if mi.SbType < common.Block8x8 {
			return false
		}
	} else {
		if mi.SbType >= common.Block8x8 {
			mi.Mode = d.readVP9InterModeWithCounts(r, hdr, interModeCtx)
		}
	}

	if hdr.InterpFilter == vp9dec.InterpSwitchable {
		mi.InterpFilter = uint8(d.readVP9SwitchableInterpFilterWithCounts(r, hdr, above, left))
	} else {
		mi.InterpFilter = uint8(hdr.InterpFilter)
	}

	isCompound := 0
	if mi.RefFrame[1] > vp9dec.IntraFrame {
		isCompound = 1
	}
	var mv, refMv, nearNearest [2]vp9dec.MV
	if mi.SbType < common.Block8x8 {
		num4x4W := int(common.Num4x4BlocksWideLookup[mi.SbType])
		num4x4H := int(common.Num4x4BlocksHighLookup[mi.SbType])
		gotMvRefsForNew := false
		for idy := 0; idy < 2; idy += num4x4H {
			for idx := 0; idx < 2; idx += num4x4W {
				j := idy*2 + idx
				bMode := d.readVP9InterModeWithCounts(r, hdr, interModeCtx)
				mi.Bmi[j].AsMode = bMode
				if bMode == common.NearestMv || bMode == common.NearMv {
					halves := 1 + isCompound
					for ref := range halves {
						nearNearest[ref] = d.vp9AppendSub8x8MvsForIdx(tile,
							miRows, miCols, miRow, miCol, mi.SbType,
							bMode, j, ref, mi.RefFrame[ref], signBias)
					}
				} else if bMode == common.NewMv && !gotMvRefsForNew {
					halves := 1 + isCompound
					for ref := range halves {
						refList, _ := d.vp9FindInterMvRefsForBlock(tile, miRows, miCols,
							miRow, miCol, mi.SbType, common.NewMv,
							mi.RefFrame[ref], signBias, -1)
						best := refList[0]
						vp9dec.LowerMvPrecision(&best, hdr.AllowHighPrecisionMv)
						refMv[ref] = best
					}
					gotMvRefsForNew = true
				}
				if vp9dec.AssignMv(bMode, &mi.Bmi[j].AsMv,
					&refMv, &nearNearest, isCompound, hdr.AllowHighPrecisionMv,
					r, &d.fc) == 0 {
					return false
				}
				if !hdr.FrameParallelDecoding && bMode == common.NewMv {
					halves := 1 + isCompound
					for ref := range halves {
						d.countVP9NewMv(mi.Bmi[j].AsMv[ref], refMv[ref])
					}
				}
				if num4x4H == 2 {
					mi.Bmi[j+2] = mi.Bmi[j]
				}
				if num4x4W == 2 {
					mi.Bmi[j+1] = mi.Bmi[j]
				}
			}
		}
		mi.Mode = mi.Bmi[3].AsMode
		mi.Mv = mi.Bmi[3].AsMv
		return true
	}
	if mi.Mode != common.ZeroMv {
		halves := 1 + isCompound
		for ref := range halves {
			refList, refCount := d.vp9FindInterMvRefs(tile, miRows, miCols,
				miRow, miCol, mi.SbType, mi.Mode, mi.RefFrame[ref], signBias)
			best := vp9dec.InterModeMvCandidate(refList, refCount, mi.Mode)
			vp9dec.LowerMvPrecision(&best, hdr.AllowHighPrecisionMv)
			refMv[ref] = best
			nearNearest[ref] = best
		}
	}
	if vp9dec.AssignMv(mi.Mode, &mv, &refMv, &nearNearest,
		isCompound, hdr.AllowHighPrecisionMv, r, &d.fc) == 0 {
		return false
	}
	if !hdr.FrameParallelDecoding && mi.Mode == common.NewMv {
		halves := 1 + isCompound
		for ref := range halves {
			d.countVP9NewMv(mv[ref], refMv[ref])
		}
	}
	mi.Mv = mv
	return true
}

func (d *VP9Decoder) vp9FindInterMvRefs(tile vp9dec.TileBounds,
	miRows, miCols, miRow, miCol int,
	bsize common.BlockSize,
	mode common.PredictionMode,
	refFrame int8,
	signBias [vp9dec.MaxRefFrames]uint8,
) ([2]vp9dec.MV, int) {
	return vp9dec.FindInterMvRefsFieldsIdx(d.miGrid, d.miIdx, d.usePrevFrameMvs,
		d.prevFrameMvs, d.prevFrameMvRows, d.prevFrameMvCols,
		tile, miRows, miCols, miRow, miCol, bsize, mode, refFrame,
		signBias, -1)
}

func (d *VP9Decoder) vp9FindInterMvRefsForBlock(tile vp9dec.TileBounds,
	miRows, miCols, miRow, miCol int,
	bsize common.BlockSize,
	mode common.PredictionMode,
	refFrame int8,
	signBias [vp9dec.MaxRefFrames]uint8,
	block int,
) ([2]vp9dec.MV, int) {
	return vp9dec.FindInterMvRefsFieldsIdx(d.miGrid, d.miIdx, d.usePrevFrameMvs,
		d.prevFrameMvs, d.prevFrameMvRows, d.prevFrameMvCols,
		tile, miRows, miCols, miRow, miCol, bsize, mode, refFrame,
		signBias, block)
}

func (d *VP9Decoder) vp9AppendSub8x8MvsForIdx(tile vp9dec.TileBounds,
	miRows, miCols, miRow, miCol int,
	bsize common.BlockSize,
	mode common.PredictionMode,
	block, ref int,
	refFrame int8,
	signBias [vp9dec.MaxRefFrames]uint8,
) vp9dec.MV {
	mi := &d.miGrid[miRow*miCols+miCol]
	refList, refCount := d.vp9FindInterMvRefsForBlock(tile, miRows, miCols,
		miRow, miCol, bsize, mode, refFrame, signBias, block)
	switch block {
	case 0:
		return refList[refCount-1]
	case 1, 2:
		if mode == common.NearestMv {
			return mi.Bmi[0].AsMv[ref]
		}
		for i := range refList {
			if refList[i] != mi.Bmi[0].AsMv[ref] {
				return refList[i]
			}
		}
	case 3:
		if mode == common.NearestMv {
			return mi.Bmi[2].AsMv[ref]
		}
		if mi.Bmi[2].AsMv[ref] != mi.Bmi[1].AsMv[ref] {
			return mi.Bmi[1].AsMv[ref]
		}
		if mi.Bmi[2].AsMv[ref] != mi.Bmi[0].AsMv[ref] {
			return mi.Bmi[0].AsMv[ref]
		}
		for i := range refList {
			if refList[i] != mi.Bmi[2].AsMv[ref] {
				return refList[i]
			}
		}
	}
	return vp9dec.MV{}
}

func (d *VP9Decoder) readVP9IntraResidueBlock(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, mi *vp9dec.NeighborMi,
	uvMode common.PredictionMode, tile vp9dec.TileBounds,
	miRow, miCol int, bsize common.BlockSize,
) bool {
	return d.readVP9ResidueBlock(r, hdr, mi, uvMode, tile, miRow, miCol, bsize,
		int(mi.SegmentID), 0)
}

func (d *VP9Decoder) reconstructVP9InterPredictBlock(
	hdr *vp9dec.UncompressedHeader,
	mi *vp9dec.NeighborMi,
	miRow, miCol int,
	bsize common.BlockSize,
) bool {
	if d.unsupportedReconstruct {
		return true
	}
	if hdr.BitDepthColor.BitDepth > vp9dec.Bits8 {
		return d.reconstructVP9InterPredictBlockHighBD(hdr, mi, miRow, miCol, bsize)
	}
	if !vp9dec.CanReconstructInterBlock(mi) {
		d.markVP9Unsupported()
		return true
	}
	nrefs := 1
	if mi.RefFrame[1] > vp9dec.IntraFrame {
		nrefs = 2
	}
	// Fast path for single-reference, unscaled, >=8x8 inter blocks (the 99% decode
	// case): resolve the reference frame once instead of 3x per block and avoid
	// 6 per-block integer divisions for dstRows/srcRows.
	if nrefs == 1 && mi.SbType >= common.Block8x8 &&
		!d.predictLumaOnly && !d.predictChromaOnly && d.predictChromaPlane == 0 {
		refSlot, ok := vp9dec.InterReferenceSlot(hdr, mi.RefFrame[0])
		if !ok {
			return false
		}
		ref := d.vp9PredictRefFrame(refSlot)
		if !vp9RefMatchesHeaderFormat(ref, hdr) {
			return false
		}
		if ref.img.Width == int(hdr.Width) && ref.img.Height == int(hdr.Height) {
			mv := mi.Mv[0]
			mvRow := int(mv.Row)
			mvCol := int(mv.Col)
			// Fast 4:2:0 integer-luma-MV 3-plane path: handles both even-integer
			// (3x CopyBlock) and odd-integer bilinear half-pel chroma directly,
			// bypassing vp9InterPredictPlaneParams and InterPredictorWithScratch.
			if (mvRow&7) == 0 && (mvCol&7) == 0 &&
				d.planes[0].SubsamplingX == 0 && d.planes[0].SubsamplingY == 0 &&
				d.planes[1].SubsamplingX == 1 && d.planes[1].SubsamplingY == 1 &&
				d.planes[2].SubsamplingX == 1 && d.planes[2].SubsamplingY == 1 {
				subY := (mvRow & 15) != 0
				subX := (mvCol & 15) != 0
				if (!subX && !subY) || mi.InterpFilter == uint8(vp9dec.InterpBilinear) {
					x0 := miCol * common.MiSize
					y0 := miRow * common.MiSize
					bw := int(common.Num4x4BlocksWideLookup[bsize]) * 4
					bh := int(common.Num4x4BlocksHighLookup[bsize]) * 4
					sx := x0 + (mvCol >> 3)
					sy := y0 + (mvRow >> 3)
					yDstStride := d.lastFrame.YStride
					uDstStride := d.lastFrame.UStride
					vDstStride := d.lastFrame.VStride
					ySrcStride := ref.img.YStride
					uSrcStride := ref.img.UStride
					vSrcStride := ref.img.VStride
					uvW := (ref.img.Width + 1) >> 1
					uvH := (ref.img.Height + 1) >> 1
					ux0, uy0 := x0>>1, y0>>1
					ubw, ubh := bw>>1, bh>>1
					usx := ux0 + (mvCol >> 4)
					usy := uy0 + (mvRow >> 4)
					extraX, extraY := 0, 0
					if subX {
						extraX = 1
					}
					if subY {
						extraY = 1
					}
					if sx >= 0 && sy >= 0 && sx+bw <= ref.img.Width && sy+bh <= ref.img.Height &&
						usx >= 0 && usy >= 0 && usx+ubw+extraX <= uvW && usy+ubh+extraY <= uvH &&
						yDstStride > 0 && uDstStride > 0 && vDstStride > 0 &&
						ySrcStride > 0 && uSrcStride > 0 && vSrcStride > 0 &&
						x0+bw <= yDstStride && (y0+bh)*yDstStride <= len(d.frameY) &&
						ux0+ubw <= uDstStride && (uy0+ubh)*uDstStride <= len(d.frameU) &&
						ux0+ubw <= vDstStride && (uy0+ubh)*vDstStride <= len(d.frameV) &&
						(sy+bh)*ySrcStride <= len(ref.img.Y) &&
						(usy+ubh+extraY)*uSrcStride <= len(ref.img.U) &&
						(usy+ubh+extraY)*vSrcStride <= len(ref.img.V) {
						pixel.CopyBlock(ref.img.Y[sy*ySrcStride+sx:], ySrcStride,
							d.frameY[y0*yDstStride+x0:], yDstStride, bw, bh)
						uSrc := ref.img.U[usy*uSrcStride+usx:]
						vSrc := ref.img.V[usy*vSrcStride+usx:]
						uDst := d.frameU[uy0*uDstStride+ux0:]
						vDst := d.frameV[uy0*vDstStride+ux0:]
						if !subX && !subY {
							pixel.CopyBlock(uSrc, uSrcStride, uDst, uDstStride, ubw, ubh)
							pixel.CopyBlock(vSrc, vSrcStride, vDst, vDstStride, ubw, ubh)
							return true
						}
						if !subX && subY {
							if ubw == 8 && ubh == 8 &&
								pixel.FilterBilinear2DPair8x8(uSrc, uSrcStride, vSrc, vSrcStride, uDst, uDstStride, vDst, vDstStride, 128, 0, 64, 64) {
								return true
							}
							pixel.FilterHalfPelDisjoint(uSrc, uSrcStride, uDst, uDstStride, ubw, ubh, uSrcStride)
							pixel.FilterHalfPelDisjoint(vSrc, vSrcStride, vDst, vDstStride, ubw, ubh, vSrcStride)
							return true
						} else if subX && !subY {
							if ubw == 8 && ubh == 8 &&
								pixel.FilterBilinear2DPair8x8(uSrc, uSrcStride, vSrc, vSrcStride, uDst, uDstStride, vDst, vDstStride, 64, 64, 128, 0) {
								return true
							}
							pixel.FilterHalfPelDisjoint(uSrc, uSrcStride, uDst, uDstStride, ubw, ubh, 1)
							pixel.FilterHalfPelDisjoint(vSrc, vSrcStride, vDst, vDstStride, ubw, ubh, 1)
							return true
						} else {
							if ubw == 8 && ubh == 8 &&
								pixel.FilterBilinear2DPair8x8(uSrc, uSrcStride, vSrc, vSrcStride, uDst, uDstStride, vDst, vDstStride, 64, 64, 64, 64) {
								return true
							}
							if pixel.FilterBilinear2D(uSrc, uSrcStride, uDst, uDstStride, ubw, ubh, 64, 64, 64, 64) &&
								pixel.FilterBilinear2D(vSrc, vSrcStride, vDst, vDstStride, ubw, ubh, 64, 64, 64, 64) {
								return true
							}
						}
					}
				}
			}
			for plane := range vp9dec.MaxMbPlane {
				pd := &d.planes[plane]
				planeBsize := vp9dec.GetPlaneBlockSize(bsize, pd)
				if planeBsize >= common.BlockSizes {
					d.markVP9Unsupported()
					return true
				}
				dst, dstStride := d.vp9OutputPlane(plane)
				if dstStride <= 0 || len(dst) == 0 {
					return false
				}
				subX := pd.SubsamplingX
				subY := pd.SubsamplingY
				x0 := (miCol * common.MiSize) >> subX
				y0 := (miRow * common.MiSize) >> subY
				if x0 >= dstStride || (y0+1)*dstStride > len(dst) {
					continue
				}
				bw := int(common.Num4x4BlocksWideLookup[planeBsize]) * 4
				bh := int(common.Num4x4BlocksHighLookup[planeBsize]) * 4
				if x0+bw > dstStride || (y0+bh)*dstStride > len(dst) {
					d.markVP9Unsupported()
					return true
				}
				src, srcStride := vp9ReferencePlane(ref, plane)
				if srcStride <= 0 || len(src) == 0 {
					return false
				}
				if x0 >= srcStride || (y0+1)*srcStride > len(src) {
					continue
				}
				srcWidth := (ref.img.Width + (1 << subX) - 1) >> subX
				srcHeight := (ref.img.Height + (1 << subY) - 1) >> subY
				if srcWidth <= 0 || srcHeight <= 0 {
					return false
				}
				if (mvRow&((8<<subY)-1)) == 0 && (mvCol&((8<<subX)-1)) == 0 {
					sx := x0 + (mvCol >> (3 + subX))
					sy := y0 + (mvRow >> (3 + subY))
					if sx >= 0 && sy >= 0 && sx+bw <= srcWidth && sy+bh <= srcHeight {
						pixel.CopyBlock(src[sy*srcStride+sx:], srcStride,
							dst[y0*dstStride+x0:], dstStride, bw, bh)
						continue
					}
					srcFull, srcOrigin, srcBorderX, srcBorderY := vp9ReferencePlaneBorder(ref, plane)
					if len(srcFull) > 0 &&
						sx >= -srcBorderX && sy >= -srcBorderY &&
						sx+bw <= srcWidth+srcBorderX && sy+bh <= srcHeight+srcBorderY {
						srcOff := srcOrigin + sy*srcStride + sx
						if srcOff >= 0 && srcOff+(bh-1)*srcStride+bw <= len(srcFull) {
							pixel.CopyBlock(srcFull[srcOff:], srcStride,
								dst[y0*dstStride+x0:], dstStride, bw, bh)
							continue
						}
					}
				}
				srcFull, srcOrigin, srcBorderX, srcBorderY := vp9ReferencePlaneBorder(ref, plane)
				params := vp9InterPredictPlaneParams{
					hdr:        hdr,
					pd:         pd,
					mi:         mi,
					dst:        dst,
					src:        src,
					srcFull:    srcFull,
					bsize:      bsize,
					miRow:      miRow,
					miCol:      miCol,
					srcBaseX:   x0,
					srcBaseY:   y0,
					dstBaseX:   x0,
					dstBaseY:   y0,
					bw:         bw,
					bh:         bh,
					dstStride:  dstStride,
					dstRows:    len(dst) / dstStride,
					srcStride:  srcStride,
					srcRows:    len(src) / srcStride,
					srcWidth:   srcWidth,
					srcHeight:  srcHeight,
					srcOrigin:  srcOrigin,
					srcBorderX: srcBorderX,
					srcBorderY: srcBorderY,
				}
				if !d.reconstructVP9InterPredictPlaneAt(&params, 0, 0, bw, bh, mv) {
					return false
				}
			}
			return true
		}
	}
	for plane := range vp9dec.MaxMbPlane {
		// Encoder motion-search/distortion measurements only consult the
		// luma plane; skip U/V to avoid two extra convolutions per
		// candidate. libvpx mirrors this with
		// vp9_build_inter_predictors_sby (luma) called from
		// nonrd_pickmode for mode scoring; chroma reconstruction
		// (vp9_build_inter_predictors_sbuv) is deferred until the
		// committed mode is encoded.
		// libvpx: vp9/encoder/vp9_pickmode.c:2336.
		if d.predictLumaOnly && plane > 0 {
			continue
		}
		if d.predictChromaOnly && plane == 0 {
			continue
		}
		if d.predictChromaPlane != 0 && plane != int(d.predictChromaPlane) {
			continue
		}
		pd := &d.planes[plane]
		planeBsize := vp9dec.GetPlaneBlockSize(bsize, pd)
		if planeBsize >= common.BlockSizes {
			d.markVP9Unsupported()
			return true
		}
		dst, dstStride := d.vp9OutputPlane(plane)
		if dstStride <= 0 || len(dst) == 0 {
			return false
		}
		dstRows := len(dst) / dstStride
		x0 := (miCol * common.MiSize) >> pd.SubsamplingX
		y0 := (miRow * common.MiSize) >> pd.SubsamplingY
		if x0 >= dstStride || y0 >= dstRows {
			continue
		}
		bw := int(common.Num4x4BlocksWideLookup[planeBsize]) * 4
		bh := int(common.Num4x4BlocksHighLookup[planeBsize]) * 4
		if x0+bw > dstStride || y0+bh > dstRows {
			d.markVP9Unsupported()
			return true
		}
		for refIdx := range nrefs {
			refSlot, ok := vp9dec.InterReferenceSlot(hdr, mi.RefFrame[refIdx])
			if !ok {
				return false
			}
			ref := d.vp9PredictRefFrame(refSlot)
			if !vp9RefMatchesHeaderFormat(ref, hdr) {
				return false
			}
			var sf *vp9dec.ScaleFactors
			scaled := false
			if ref.img.Width != int(hdr.Width) || ref.img.Height != int(hdr.Height) {
				sf = d.vp9ScaleFactorsFor(ref.img.Width, ref.img.Height,
					int(hdr.Width), int(hdr.Height))
				if !sf.IsValidScale() {
					d.markVP9Unsupported()
					return true
				}
				scaled = sf.IsScaled()
			}
			src, srcStride := vp9ReferencePlane(ref, plane)
			if srcStride <= 0 || len(src) == 0 {
				return false
			}
			srcRows := len(src) / srcStride
			if !scaled && (x0 >= srcStride || y0 >= srcRows) {
				continue
			}
			srcWidth := (ref.img.Width + (1 << pd.SubsamplingX) - 1) >> pd.SubsamplingX
			srcHeight := (ref.img.Height + (1 << pd.SubsamplingY) - 1) >> pd.SubsamplingY
			if srcWidth <= 0 || srcHeight <= 0 {
				return false
			}
			srcFull, srcOrigin, srcBorderX, srcBorderY := vp9ReferencePlaneBorder(ref, plane)
			avg := refIdx == 1
			if mi.SbType < common.Block8x8 {
				params := vp9InterPredictPlaneParams{
					hdr:        hdr,
					pd:         pd,
					mi:         mi,
					sf:         sf,
					dst:        dst,
					src:        src,
					srcFull:    srcFull,
					bsize:      bsize,
					miRow:      miRow,
					miCol:      miCol,
					srcBaseX:   x0,
					srcBaseY:   y0,
					dstBaseX:   x0,
					dstBaseY:   y0,
					bw:         bw,
					bh:         bh,
					dstStride:  dstStride,
					dstRows:    dstRows,
					srcStride:  srcStride,
					srcRows:    srcRows,
					srcWidth:   srcWidth,
					srcHeight:  srcHeight,
					srcOrigin:  srcOrigin,
					srcBorderX: srcBorderX,
					srcBorderY: srcBorderY,
					avg:        vp9dec.BoolInt(avg),
				}
				block := 0
				num4x4W := int(common.Num4x4BlocksWideLookup[planeBsize])
				num4x4H := int(common.Num4x4BlocksHighLookup[planeBsize])
				for y := range num4x4H {
					for x := range num4x4W {
						mv := vp9dec.AverageSplitMvs(&mi.Bmi, refIdx, block,
							int(pd.SubsamplingX), int(pd.SubsamplingY))
						if !d.reconstructVP9InterPredictPlaneAt(&params, 4*x, 4*y, 4, 4, mv) {
							return false
						}
						block++
					}
				}
				continue
			}
			if !scaled && !avg {
				mv := mi.Mv[refIdx]
				if mv == (vp9dec.MV{}) && (srcWidth&0x7) == 0 && (srcHeight&0x7) == 0 {
					w := min(bw, min(dstStride-x0, srcStride-x0))
					h := min(bh, min(dstRows-y0, srcRows-y0))
					if w > 0 && h > 0 {
						pixel.CopyBlock(src[y0*srcStride+x0:], srcStride,
							dst[y0*dstStride+x0:], dstStride, w, h)
					}
					continue
				}
				if (int(mv.Row)&((8<<pd.SubsamplingY)-1)) == 0 &&
					(int(mv.Col)&((8<<pd.SubsamplingX)-1)) == 0 {
					sx := x0 + (int(mv.Col) >> (3 + pd.SubsamplingX))
					sy := y0 + (int(mv.Row) >> (3 + pd.SubsamplingY))
					if x0+bw <= dstStride && y0+bh <= dstRows {
						if sx >= 0 && sy >= 0 && sx+bw <= srcWidth && sy+bh <= srcHeight {
							pixel.CopyBlock(src[sy*srcStride+sx:], srcStride,
								dst[y0*dstStride+x0:], dstStride, bw, bh)
							continue
						}
						if len(srcFull) > 0 &&
							sx >= -srcBorderX && sy >= -srcBorderY &&
							sx+bw <= srcWidth+srcBorderX && sy+bh <= srcHeight+srcBorderY {
							srcOff := srcOrigin + sy*srcStride + sx
							if srcOff >= 0 && srcOff+(bh-1)*srcStride+bw <= len(srcFull) {
								pixel.CopyBlock(srcFull[srcOff:], srcStride,
									dst[y0*dstStride+x0:], dstStride, bw, bh)
								continue
							}
						}
					}
				}
			} else if !scaled && mi.Mv[refIdx] == (vp9dec.MV{}) &&
				(srcWidth&0x7) == 0 && (srcHeight&0x7) == 0 {
				w := min(bw, min(dstStride-x0, srcStride-x0))
				h := min(bh, min(dstRows-y0, srcRows-y0))
				if w > 0 && h > 0 {
					buffers.AveragePlaneInto(dst[y0*dstStride+x0:], dstStride,
						src[y0*srcStride+x0:], srcStride, w, h)
				}
				continue
			}
			params := vp9InterPredictPlaneParams{
				hdr:        hdr,
				pd:         pd,
				mi:         mi,
				sf:         sf,
				dst:        dst,
				src:        src,
				srcFull:    srcFull,
				bsize:      bsize,
				miRow:      miRow,
				miCol:      miCol,
				srcBaseX:   x0,
				srcBaseY:   y0,
				dstBaseX:   x0,
				dstBaseY:   y0,
				bw:         bw,
				bh:         bh,
				dstStride:  dstStride,
				dstRows:    dstRows,
				srcStride:  srcStride,
				srcRows:    srcRows,
				srcWidth:   srcWidth,
				srcHeight:  srcHeight,
				srcOrigin:  srcOrigin,
				srcBorderX: srcBorderX,
				srcBorderY: srcBorderY,
				avg:        vp9dec.BoolInt(avg),
			}
			if !d.reconstructVP9InterPredictPlaneAt(&params, 0, 0, bw, bh, mi.Mv[refIdx]) {
				return false
			}
		}
	}
	return true
}

func (d *VP9Decoder) reconstructVP9InterPredictLumaTo(
	hdr *vp9dec.UncompressedHeader,
	mi *vp9dec.NeighborMi,
	miRow, miCol int,
	bsize common.BlockSize,
	dst []byte,
	dstStride int,
) bool {
	if d.unsupportedReconstruct {
		return true
	}
	if !vp9dec.CanReconstructInterBlock(mi) {
		d.markVP9Unsupported()
		return true
	}
	pd := &d.planes[0]
	planeBsize := vp9dec.GetPlaneBlockSize(bsize, pd)
	if planeBsize >= common.BlockSizes {
		d.markVP9Unsupported()
		return true
	}
	if dstStride <= 0 || len(dst) == 0 {
		return false
	}
	dstRows := len(dst) / dstStride
	x0 := miCol * common.MiSize
	y0 := miRow * common.MiSize
	bw := int(common.Num4x4BlocksWideLookup[planeBsize]) * 4
	bh := int(common.Num4x4BlocksHighLookup[planeBsize]) * 4
	if bw > dstStride || bh > dstRows {
		d.markVP9Unsupported()
		return true
	}
	nrefs := 1
	if mi.RefFrame[1] > vp9dec.IntraFrame {
		nrefs = 2
	}
	for refIdx := range nrefs {
		refSlot, ok := vp9dec.InterReferenceSlot(hdr, mi.RefFrame[refIdx])
		if !ok {
			return false
		}
		ref := d.vp9PredictRefFrame(refSlot)
		if !vp9RefMatchesHeaderFormat(ref, hdr) {
			return false
		}
		sf := d.vp9ScaleFactorsFor(ref.img.Width, ref.img.Height,
			int(hdr.Width), int(hdr.Height))
		if !sf.IsValidScale() {
			d.markVP9Unsupported()
			return true
		}
		src, srcStride := vp9ReferencePlane(ref, 0)
		if srcStride <= 0 || len(src) == 0 {
			return false
		}
		srcRows := len(src) / srcStride
		if !sf.IsScaled() && (x0 >= srcStride || y0 >= srcRows) {
			continue
		}
		srcWidth := ref.img.Width
		srcHeight := ref.img.Height
		if srcWidth <= 0 || srcHeight <= 0 {
			return false
		}
		srcFull, srcOrigin, srcBorderX, srcBorderY := vp9ReferencePlaneBorder(ref, 0)
		avg := refIdx == 1
		if mi.SbType < common.Block8x8 {
			params := vp9InterPredictPlaneParams{
				hdr:        hdr,
				pd:         pd,
				mi:         mi,
				sf:         sf,
				dst:        dst,
				src:        src,
				srcFull:    srcFull,
				bsize:      bsize,
				miRow:      miRow,
				miCol:      miCol,
				srcBaseX:   x0,
				srcBaseY:   y0,
				bw:         bw,
				bh:         bh,
				dstStride:  dstStride,
				dstRows:    dstRows,
				srcStride:  srcStride,
				srcRows:    srcRows,
				srcWidth:   srcWidth,
				srcHeight:  srcHeight,
				srcOrigin:  srcOrigin,
				srcBorderX: srcBorderX,
				srcBorderY: srcBorderY,
				avg:        vp9dec.BoolInt(avg),
			}
			block := 0
			num4x4W := int(common.Num4x4BlocksWideLookup[planeBsize])
			num4x4H := int(common.Num4x4BlocksHighLookup[planeBsize])
			for y := range num4x4H {
				for x := range num4x4W {
					mv := vp9dec.AverageSplitMvs(&mi.Bmi, refIdx, block,
						int(pd.SubsamplingX), int(pd.SubsamplingY))
					if !d.reconstructVP9InterPredictPlaneAt(&params, 4*x, 4*y, 4, 4, mv) {
						return false
					}
					block++
				}
			}
			continue
		}
		if !sf.IsScaled() && mi.Mv[refIdx] == (vp9dec.MV{}) &&
			(srcWidth&0x7) == 0 && (srcHeight&0x7) == 0 {
			w := min(bw, min(dstStride, srcStride-x0))
			h := min(bh, min(dstRows, srcRows-y0))
			if w <= 0 || h <= 0 {
				continue
			}
			if avg {
				buffers.AveragePlaneInto(dst, dstStride,
					src[y0*srcStride+x0:], srcStride, w, h)
			} else {
				pixel.CopyBlock(src[y0*srcStride+x0:], srcStride,
					dst, dstStride, w, h)
			}
			continue
		}
		params := vp9InterPredictPlaneParams{
			hdr:        hdr,
			pd:         pd,
			mi:         mi,
			sf:         sf,
			dst:        dst,
			src:        src,
			srcFull:    srcFull,
			bsize:      bsize,
			miRow:      miRow,
			miCol:      miCol,
			srcBaseX:   x0,
			srcBaseY:   y0,
			bw:         bw,
			bh:         bh,
			dstStride:  dstStride,
			dstRows:    dstRows,
			srcStride:  srcStride,
			srcRows:    srcRows,
			srcWidth:   srcWidth,
			srcHeight:  srcHeight,
			srcOrigin:  srcOrigin,
			srcBorderX: srcBorderX,
			srcBorderY: srcBorderY,
			avg:        vp9dec.BoolInt(avg),
		}
		if !d.reconstructVP9InterPredictPlaneAt(&params, 0, 0, bw, bh, mi.Mv[refIdx]) {
			return false
		}
	}
	return true
}

// vp9ScaleFactorsEntry caches one SetupScaleFactorsForFrame result keyed
// by the (reference, frame) dimension tuple.
type vp9ScaleFactorsEntry struct {
	valid                        bool
	otherW, otherH, thisW, thisH int
	sf                           vp9dec.ScaleFactors
}

// vp9ScaleFactorsFor returns cached scale factors for a (reference,
// frame) dimension pair. libvpx derives these once per frame per
// reference buffer (vp9_setup_scale_factors_for_frame during ref
// setup); the fixed-point scale involves divisions, so recomputing per
// plane and reference block-by-block is measurable. Caching on the
// dimension key gives the same amortization without tracking reference
// lifetimes.
func (d *VP9Decoder) vp9ScaleFactorsFor(otherW, otherH, thisW, thisH int) *vp9dec.ScaleFactors {
	for i := range d.sfCache {
		e := &d.sfCache[i]
		if e.valid && e.otherW == otherW && e.otherH == otherH &&
			e.thisW == thisW && e.thisH == thisH {
			return &e.sf
		}
	}
	e := &d.sfCache[d.sfCacheNext]
	d.sfCacheNext = (d.sfCacheNext + 1) % len(d.sfCache)
	e.valid = true
	e.otherW, e.otherH, e.thisW, e.thisH = otherW, otherH, thisW, thisH
	vp9dec.SetupScaleFactorsForFrame(&e.sf, otherW, otherH, thisW, thisH)
	return &e.sf
}

func vp9RefMatchesHeaderFormat(ref *vp9ReferenceFrame, hdr *vp9dec.UncompressedHeader) bool {
	if ref == nil || !ref.valid {
		return false
	}
	if hdr == nil || hdr.BitDepthColor.BitDepth == 0 {
		return true
	}
	wantSub := codecapi.ChromaSubsamplingFromShifts(
		hdr.BitDepthColor.SubsamplingX, hdr.BitDepthColor.SubsamplingY)
	if ref.img.Subsampling != wantSub {
		return false
	}
	return ref.bitDepthValue() == int(hdr.BitDepthColor.BitDepth)
}

func (d *VP9Decoder) vp9PredictRefFrame(slot int) *vp9ReferenceFrame {
	if slot < 0 || slot >= common.RefFrames {
		return nil
	}
	if d.refFramesView != nil {
		return &(*d.refFramesView)[slot]
	}
	return &d.refFrames[slot]
}

type vp9InterPredictPlaneParams struct {
	hdr        *vp9dec.UncompressedHeader
	pd         *vp9dec.MacroblockdPlane
	mi         *vp9dec.NeighborMi
	sf         *vp9dec.ScaleFactors
	dst        []byte
	src        []byte
	srcFull    []byte
	bsize      common.BlockSize
	miRow      int
	miCol      int
	srcBaseX   int
	srcBaseY   int
	dstBaseX   int
	dstBaseY   int
	bw         int
	bh         int
	dstStride  int
	dstRows    int
	srcStride  int
	srcRows    int
	srcWidth   int
	srcHeight  int
	srcOrigin  int
	srcBorderX int
	srcBorderY int
	avg        int
}

func (d *VP9Decoder) reconstructVP9InterPredictPlaneAt(
	p *vp9InterPredictPlaneParams,
	blockX, blockY, predW, predH int,
	mv vp9dec.MV,
) bool {
	if vp9PhaseStatsEnabled {
		d.vp9PhaseIncInterPredictPlane()
	}
	filterIdx := int(p.mi.InterpFilter)
	if filterIdx < 0 || filterIdx >= int(vp9dec.InterpSwitchable) {
		d.markVP9Unsupported()
		return true
	}
	miRows := int((p.hdr.Height + 7) >> 3)
	miCols := int((p.hdr.Width + 7) >> 3)
	edges := vp9dec.BlockBoundsEdges{
		MbToLeftEdge:   -((p.miCol * common.MiSize) * 8),
		MbToRightEdge:  ((miCols - int(common.Num8x8BlocksWideLookup[p.bsize]) - p.miCol) * common.MiSize) * 8,
		MbToTopEdge:    -((p.miRow * common.MiSize) * 8),
		MbToBottomEdge: ((miRows - int(common.Num8x8BlocksHighLookup[p.bsize]) - p.miRow) * common.MiSize) * 8,
	}
	mvQ4 := vp9dec.ClampMvToUmvBorderSb(edges, mv, p.bw, p.bh,
		int(p.pd.SubsamplingX), int(p.pd.SubsamplingY))
	dstX := p.dstBaseX + blockX
	dstY := p.dstBaseY + blockY
	srcX := p.srcBaseX + blockX
	srcY := p.srcBaseY + blockY
	srcX16 := srcX << vp9dec.SubpelBitsConst
	srcY16 := srcY << vp9dec.SubpelBitsConst
	scaledMV := vp9dec.MV32{Row: int32(mvQ4.Row), Col: int32(mvQ4.Col)}
	xStepQ4 := vp9dec.SubpelShifts
	yStepQ4 := vp9dec.SubpelShifts
	sf := p.sf
	scaled := sf != nil && sf.IsScaled()
	if scaled {
		srcX16 = sf.ScaleValueX(srcX16)
		srcY16 = sf.ScaleValueY(srcY16)
		srcX = sf.ScaleValueX(srcX)
		srcY = sf.ScaleValueY(srcY)
		scaledMV = vp9dec.ScaleMv(mvQ4,
			p.miCol*common.MiSize+blockX, p.miRow*common.MiSize+blockY, sf)
		xStepQ4 = sf.XStepQ4
		yStepQ4 = sf.YStepQ4
	}
	subpelX := int(scaledMV.Col) & (vp9dec.SubpelShifts - 1)
	subpelY := int(scaledMV.Row) & (vp9dec.SubpelShifts - 1)
	srcX += int(scaledMV.Col) >> vp9dec.SubpelBitsConst
	srcY += int(scaledMV.Row) >> vp9dec.SubpelBitsConst
	srcX16 += int(scaledMV.Col)
	srcY16 += int(scaledMV.Row)

	src := p.src
	srcStride := p.srcStride
	srcRows := p.srcRows
	srcWidth := p.srcWidth
	srcHeight := p.srcHeight
	srcOffset := srcY*srcStride + srcX
	if scaled || scaledMV.Col != 0 || scaledMV.Row != 0 ||
		(srcWidth&0x7) != 0 || (srcHeight&0x7) != 0 {
		x1 := ((srcX16 + (predW-1)*xStepQ4) >> vp9dec.SubpelBitsConst) + 1
		y1 := ((srcY16 + (predH-1)*yStepQ4) >> vp9dec.SubpelBitsConst) + 1
		extX0, extY0 := srcX, srcY
		xPad, yPad := 0, 0
		if subpelX != 0 || xStepQ4 != vp9dec.SubpelShifts {
			extX0 -= vp9dec.VP9InterpExtend - 1
			x1 += vp9dec.VP9InterpExtend
			xPad = 1
		}
		if subpelY != 0 || yStepQ4 != vp9dec.SubpelShifts {
			extY0 -= vp9dec.VP9InterpExtend - 1
			y1 += vp9dec.VP9InterpExtend
			yPad = 1
		}
		if extX0 < 0 || extX0 > srcWidth-1 || x1 < 0 || x1 > srcWidth-1 ||
			extY0 < 0 || extY0 > srcHeight-1 || y1 < 0 || y1 > srcHeight-1 {
			if len(p.srcFull) > 0 &&
				extX0 >= -p.srcBorderX && x1 < srcWidth+p.srcBorderX &&
				extY0 >= -p.srcBorderY && y1 < srcHeight+p.srcBorderY &&
				p.srcOrigin+extY0*srcStride+extX0 >= 0 &&
				p.srcOrigin+y1*srcStride+x1 < len(p.srcFull) {
				src = p.srcFull
				srcOffset = p.srcOrigin + srcY*srcStride + srcX
				srcRows = srcHeight + p.srcBorderY
			} else {
				extW := x1 - extX0 + 1
				extH := y1 - extY0 + 1
				if extW <= 0 || extH <= 0 {
					return false
				}
				borderOffset := yPad*(vp9dec.VP9InterpExtend-1)*extW +
					xPad*(vp9dec.VP9InterpExtend-1)
				src, srcStride, srcOffset = d.vp9ExtendInterPredictSource(
					src, srcStride, srcWidth, srcHeight, extX0, extY0, extW, extH,
					borderOffset)
				srcRows = extH
			}
		}
	}
	dst := p.dst
	dstStride := p.dstStride
	avg := p.avg
	if srcOffset < 0 || srcOffset >= len(src) ||
		dstX+predW > dstStride || dstY+predH > p.dstRows || srcRows <= 0 {
		return false
	}
	if vp9PhaseStatsEnabled {
		key := avg
		if subpelX != 0 || xStepQ4 != vp9dec.SubpelShifts {
			key |= 4
		}
		if subpelY != 0 || yStepQ4 != vp9dec.SubpelShifts {
			key |= 2
		}
		d.vp9PhaseCountInterPredictor(key)
	}
	if !scaled && subpelX == 0 && subpelY == 0 {
		if avg != 0 {
			buffers.AveragePlaneInto(dst[dstY*dstStride+dstX:], dstStride,
				src[srcOffset:], srcStride, predW, predH)
		} else {
			pixel.CopyBlock(src[srcOffset:], srcStride,
				dst[dstY*dstStride+dstX:], dstStride, predW, predH)
		}
		return true
	}
	vp9dec.InterPredictorWithScratch(src, srcStride,
		dst[dstY*dstStride+dstX:], dstStride,
		subpelX, subpelY, tables.FilterKernels[filterIdx],
		xStepQ4, yStepQ4, predW, predH, avg, srcOffset, &d.convolveScratch)
	return true
}

func (d *VP9Decoder) vp9ExtendInterPredictSource(src []byte, srcStride int,
	srcWidth, srcHeight int,
	startX, startY, extStride, extRows int,
	srcOffset int,
) ([]byte, int, int) {
	need := extStride * extRows
	d.interPredictScratch = buffers.EnsureLen(d.interPredictScratch, need)
	// libvpx: vp9/decoder/vp9_decodeframe.c:458 build_mc_border splits
	// each row into a left memset (clamped to src[0]), a center memcpy
	// of in-bounds pixels, and a right memset (clamped to src[w-1]).
	// Replaces the per-pixel clamp loop, which was the inner hot loop
	// when motion vectors push the kernel window outside the frame
	// boundary.
	w := srcWidth
	h := srcHeight
	for y := range extRows {
		sy := startY + y
		if sy < 0 {
			sy = 0
		} else if sy > h-1 {
			sy = h - 1
		}
		srcRow := src[sy*srcStride:]
		dstRow := d.interPredictScratch[y*extStride : y*extStride+extStride]
		x := startX
		left := 0
		if x < 0 {
			left = -x
		}
		if left > extStride {
			left = extStride
		}
		right := 0
		if x+extStride > w {
			right = x + extStride - w
		}
		if right > extStride {
			right = extStride
		}
		copyN := extStride - left - right
		if left > 0 {
			leftFill := srcRow[0]
			for i := 0; i < left; i++ {
				dstRow[i] = leftFill
			}
		}
		if copyN > 0 {
			copy(dstRow[left:left+copyN], srcRow[x+left:x+left+copyN])
		}
		if right > 0 {
			rightFill := srcRow[w-1]
			for i := 0; i < right; i++ {
				dstRow[left+copyN+i] = rightFill
			}
		}
	}
	return d.interPredictScratch, extStride, srcOffset
}

func vp9ReferencePlaneBorder(ref *vp9ReferenceFrame, plane int) ([]byte, int, int, int) {
	if ref == nil || ref.internal == nil || ref.yBorder == 0 {
		return nil, 0, 0, 0
	}
	switch plane {
	case 0:
		return ref.internal.yFull, int(ref.yOrigin), int(ref.yBorder), int(ref.yBorder)
	case 1:
		return ref.internal.uFull, int(ref.uOrigin), int(ref.uvBorderX), int(ref.uvBorderY)
	case 2:
		return ref.internal.vFull, int(ref.vOrigin), int(ref.uvBorderX), int(ref.uvBorderY)
	default:
		return nil, 0, 0, 0
	}
}

func vp9ReferencePlane(ref *vp9ReferenceFrame, plane int) ([]byte, int) {
	switch plane {
	case 0:
		return ref.img.Y, ref.img.YStride
	case 1:
		return ref.img.U, ref.img.UStride
	case 2:
		return ref.img.V, ref.img.VStride
	default:
		return nil, 0
	}
}

func (d *VP9Decoder) storeVP9CurrentFrameMvs(miRows, miCols, miRow, miCol,
	xMis, yMis int, mi *vp9dec.NeighborMi,
) {
	if len(d.curFrameMvs) < miRows*miCols || mi == nil {
		return
	}
	yEnd := min(miRow+yMis, miRows)
	xEnd := min(miCol+xMis, miCols)
	if miRow >= yEnd || miCol >= xEnd {
		return
	}
	v := vp9dec.MvRef{RefFrame: mi.RefFrame, Mv: mi.Mv}
	firstRow := d.curFrameMvs[miRow*miCols+miCol : miRow*miCols+xEnd]
	for x := range firstRow {
		firstRow[x] = v
	}
	for r := miRow + 1; r < yEnd; r++ {
		copy(d.curFrameMvs[r*miCols+miCol:r*miCols+xEnd], firstRow)
	}
}

func clearVP9DecodedDQCoeffs(coeffs []int16, txSize common.TxSize,
	txType common.TxType, eob int,
) {
	if eob <= 0 {
		return
	}
	clearN := vp9dec.MaxEobForTxSize(txSize)
	switch {
	case eob == 1:
		clearN = 1
	case txType == common.DctDct && txSize <= common.Tx16x16 && eob <= 10:
		clearN = 4 * (4 << uint(txSize))
	case txSize == common.Tx32x32 && eob <= 34:
		clearN = 256
	}
	clear(coeffs[:clearN])
}

func (d *VP9Decoder) readVP9ResidueBlock(r *bitstream.Reader,
	hdr *vp9dec.UncompressedHeader, mi *vp9dec.NeighborMi,
	uvMode common.PredictionMode, tile vp9dec.TileBounds,
	miRow, miCol int, bsize common.BlockSize, segID int, isInter int,
) bool {
	if hdr.BitDepthColor.BitDepth > vp9dec.Bits8 {
		return d.readVP9ResidueBlockHighBD(r, hdr, mi, uvMode, tile, miRow, miCol, bsize, segID, isInter)
	}
	aboveOffsets, leftOffsets := d.vp9PlaneContextOffsets(miRow, miCol)
	miRows := int((hdr.Height + 7) >> 3)
	miCols := int((hdr.Width + 7) >> 3)
	if isInter != 0 && !d.unsupportedReconstruct {
		if !d.reconstructVP9InterPredictBlock(hdr, mi, miRow, miCol, bsize) {
			return false
		}
	}
	// One reader-state snapshot per mode-info block: the transform-block
	// loop below is the only bitstream consumer until this function
	// returns, so value/range/count round-trip through locals here
	// instead of being copied in and out of the Reader per tx block.
	rs := r.LocalState()
	var coefCounts *vp9dec.CoefCounts
	if !hdr.FrameParallelDecoding {
		coefCounts = &d.counts.Coef
	}
	eobTotal := 0
	for plane := range vp9dec.MaxMbPlane {
		pd := &d.planes[plane]
		planeType := 0
		dequant := d.dq.Y[segID]
		if plane > 0 {
			planeType = 1
			dequant = d.dq.Uv[segID]
		}

		txSize := mi.TxSize
		if plane > 0 {
			txSize = vp9dec.GetUvTxSize(bsize, mi.TxSize, pd)
		}
		planeBsize := vp9dec.GetPlaneBlockSize(bsize, pd)
		if planeBsize >= common.BlockSizes {
			rs.Commit()
			return false
		}
		full4x4W := int(common.Num4x4BlocksWideLookup[planeBsize])
		num4x4W, num4x4H := vp9dec.PlaneMaxBlocks4x4(miRows, miCols, miRow, miCol,
			bsize, pd, planeBsize)
		step := 1 << uint(txSize)
		blockStep := 1 << uint(txSize<<1)
		extraStep := ((full4x4W - num4x4W) >> txSize) * blockStep
		aboveBase := aboveOffsets[plane]
		leftBase := leftOffsets[plane]
		blockIdx := 0

		// Per-plane invariants for the tx-block loop below.
		maxEob := vp9dec.MaxEobForTxSize(txSize)
		coeffs := d.dqcoeff[:maxEob]
		// The scan order only varies per tx block for intra Y (the tx
		// type follows the sub-block prediction mode); everything else
		// resolves to one table for the whole plane.
		var planeScan *common.ScanOrder
		if isInter != 0 || planeType != 0 || hdr.Quant.Lossless {
			planeScan = common.GetScanPtr(txSize, planeType, isInter,
				hdr.Quant.Lossless, uvMode)
		}

		// Hoisted per-plane geometry for the inter residue destination
		// (vp9InterTxDst inlined: only x0/y0 vary per tx block).
		if isInter != 0 && !d.unsupportedReconstruct {
			interPlane, interStride := d.vp9OutputPlane(plane)
			if interStride > 0 && len(interPlane) > 0 {
				interBaseX := (miCol * common.MiSize) >> pd.SubsamplingX
				interBaseY := (miRow * common.MiSize) >> pd.SubsamplingY
				if interBaseX+((num4x4W+step-1)&^(step-1))*4 <= interStride &&
					(interBaseY+((num4x4H+step-1)&^(step-1))*4)*interStride <= len(interPlane) {
					eobTotal += d.readVP9InterResiduePlane(&rs, pd, planeType, txSize,
						dequant, planeScan, coefCounts, num4x4W, num4x4H, step,
						aboveBase, leftBase, interPlane, interStride,
						interBaseX, interBaseY, hdr.Quant.Lossless, coeffs)
					continue
				}
			}
		}
		interPlaneOK := false
		var interPlane []byte
		var interStride, interRows, interBaseX, interBaseY, interBS int
		if isInter != 0 && !d.unsupportedReconstruct {
			interPlane, interStride = d.vp9OutputPlane(plane)
			if interStride > 0 && len(interPlane) > 0 {
				interPlaneOK = true
				interRows = len(interPlane) / interStride
				interBaseX = (miCol * common.MiSize) >> pd.SubsamplingX
				interBaseY = (miRow * common.MiSize) >> pd.SubsamplingY
				interBS = 4 << uint(txSize)
			}
		}

		for rr := 0; rr < num4x4H; rr += step {
			for cc := 0; cc < num4x4W; cc += step {
				mode := uvMode
				if plane == 0 {
					mode = vp9dec.GetYMode(mi, blockIdx)
				}
				txType := common.DctDct
				if isInter == 0 && planeType == 0 && !hdr.Quant.Lossless {
					txType = common.IntraModeToTxType[mode]
				}
				aboveCtx := pd.AboveContext[aboveBase+cc : aboveBase+cc+step]
				leftCtx := pd.LeftContext[leftBase+rr : leftBase+rr+step]
				initCtx := 0
				switch txSize {
				case common.Tx4x4:
					if aboveCtx[0] != 0 {
						initCtx++
					}
					if leftCtx[0] != 0 {
						initCtx++
					}
				case common.Tx8x8:
					if aboveCtx[0]|aboveCtx[1] != 0 {
						initCtx++
					}
					if leftCtx[0]|leftCtx[1] != 0 {
						initCtx++
					}
				case common.Tx16x16:
					if aboveCtx[0]|aboveCtx[1]|aboveCtx[2]|aboveCtx[3] != 0 {
						initCtx++
					}
					if leftCtx[0]|leftCtx[1]|leftCtx[2]|leftCtx[3] != 0 {
						initCtx++
					}
				default:
					if aboveCtx[0]|aboveCtx[1]|aboveCtx[2]|aboveCtx[3]|
						aboveCtx[4]|aboveCtx[5]|aboveCtx[6]|aboveCtx[7] != 0 {
						initCtx++
					}
					if leftCtx[0]|leftCtx[1]|leftCtx[2]|leftCtx[3]|
						leftCtx[4]|leftCtx[5]|leftCtx[6]|leftCtx[7] != 0 {
						initCtx++
					}
				}
				so := planeScan
				if so == nil {
					so = common.GetScanPtr(txSize, planeType, isInter,
						hdr.Quant.Lossless, mode)
				}
				var eob int
				if coefCounts == nil {
					first := consumeVP9FirstEOB(&rs, uint32(d.fc.CoefProbs[txSize][planeType][isInter][0][initCtx][0]))
					if first == 0 {
						eob = 0
					} else if first == 1 {
						planeCtx := &d.fastCoefCtx
						planeCtx.TxSize = txSize
						planeCtx.PlaneType = planeType
						planeCtx.IsInter = isInter
						planeCtx.Dequant = dequant
						planeCtx.Scan = so.Scan
						planeCtx.Neighbors = so.Neighbors
						planeCtx.ScanArr = so.ScanArr
						planeCtx.ScanNeighborsArr = so.ScanNeighborsArr
						planeCtx.ScanMetaArr = so.ScanMetaArr
						planeCtx.FC = &d.fc.CoefProbs
						planeCtx.PackedModel = &d.coefProbsPacked[txSize][planeType][isInter]
						planeCtx.DQCoeff = &d.dqcoeff
						planeCtx.TokenCache = &d.coefTokenCache
						buf, _, _, pos := rs.BitView()
						var newPos int
						eob, newPos, rs.Value, rs.Range, rs.Count = vp9dec.DecodeCoefsFastPlaneAfterEOB(
							&rs, planeCtx, buf, pos, rs.Value, rs.Range, rs.Count, initCtx)
						rs.CommitPos(newPos)
					} else {
						eob = vp9dec.DecodeCoefsState(&rs, txSize, planeType, isInter, dequant,
							initCtx, so, &d.fc.CoefProbs,
							nil, &d.dqcoeff, &d.coefTokenCache)
					}
				} else {
					eob = vp9dec.DecodeCoefsState(&rs, txSize, planeType, isInter, dequant,
						initCtx, so, &d.fc.CoefProbs,
						coefCounts, &d.dqcoeff, &d.coefTokenCache)
				}
				eobTotal += eob
				if isInter == 0 && !d.unsupportedReconstruct {
					dst, stride, ok := d.reconstructVP9IntraPredictTx(hdr, pd, plane,
						mode, txSize, tile, miRow, miCol, bsize, rr, cc)
					if !ok {
						d.markVP9Unsupported()
					} else if eob > 0 && dst != nil {
						vp9dec.InverseTransformBlock(coeffs, dst, stride, txSize,
							txType, eob, hdr.Quant.Lossless)
					}
				} else if isInter != 0 && !d.unsupportedReconstruct {
					x0 := interBaseX + cc*4
					y0 := interBaseY + rr*4
					if !interPlaneOK || x0+interBS > interStride ||
						y0+interBS > interRows {
						d.markVP9Unsupported()
					} else if eob > 0 {
						vp9dec.InverseTransformBlock(coeffs,
							interPlane[y0*interStride+x0:], interStride, txSize,
							common.DctDct, eob, hdr.Quant.Lossless)
					}
				}
				if eob == 1 {
					coeffs[0] = 0
				} else if eob > 1 && eob <= 8 {
					scan := so.Scan
					for k := range eob {
						coeffs[scan[k]] = 0
					}
				} else if eob > 8 {
					clearVP9DecodedDQCoeffs(coeffs, txSize, txType, eob)
				}
				hasResidue := uint8(0)
				if eob > 0 {
					hasResidue = 1
				}
				switch txSize {
				case common.Tx4x4:
					aboveCtx[0] = hasResidue
					leftCtx[0] = hasResidue
				case common.Tx8x8:
					aboveCtx[0] = hasResidue
					aboveCtx[1] = hasResidue
					leftCtx[0] = hasResidue
					leftCtx[1] = hasResidue
				case common.Tx16x16:
					aboveCtx[0] = hasResidue
					aboveCtx[1] = hasResidue
					aboveCtx[2] = hasResidue
					aboveCtx[3] = hasResidue
					leftCtx[0] = hasResidue
					leftCtx[1] = hasResidue
					leftCtx[2] = hasResidue
					leftCtx[3] = hasResidue
				default:
					aboveCtx[0] = hasResidue
					aboveCtx[1] = hasResidue
					aboveCtx[2] = hasResidue
					aboveCtx[3] = hasResidue
					aboveCtx[4] = hasResidue
					aboveCtx[5] = hasResidue
					aboveCtx[6] = hasResidue
					aboveCtx[7] = hasResidue
					leftCtx[0] = hasResidue
					leftCtx[1] = hasResidue
					leftCtx[2] = hasResidue
					leftCtx[3] = hasResidue
					leftCtx[4] = hasResidue
					leftCtx[5] = hasResidue
					leftCtx[6] = hasResidue
					leftCtx[7] = hasResidue
				}
				if hasResidue != 0 {
					if cc+step > num4x4W {
						clear(aboveCtx[num4x4W-cc:])
					}
					if rr+step > num4x4H {
						clear(leftCtx[num4x4H-rr:])
					}
				}
				blockIdx += blockStep
			}
			blockIdx += extraStep
		}
	}
	rs.Commit()
	if isInter != 0 && mi.SbType >= common.Block8x8 && eobTotal == 0 {
		mi.Skip = 1
	}
	return true
}

// readVP9InterResiduePlane is readVP9ResidueBlock's transform-block loop
// specialized for one plane of an inter block: the scan order is the
// plane-constant default (DCT_DCT) order, no per-block prediction-mode
// or tx-type lookups are needed, and the residue destination window has
// been bounds-checked by the caller for the whole plane. Returns the
// plane's summed EOB.
// tryConsumeVP9ZeroEOB checks whether the next inter tx block's DC EOB bit is 0
// (all-zero block) without entering DecodeCoefsState. When bit==1 or a refill
// is needed, rs is left untouched so DecodeCoefsState runs identically.
// consumeVP9FirstEOB consumes the initial c==0 EOB bit directly from rs.
// Returns 0 if EOB=0 (skip block), 1 if EOB=1 (caller should invoke
// DecodeCoefsStateAfterEOB), or -1 if near end-of-buffer (caller falls back to
// DecodeCoefsState).
func consumeVP9FirstEOB(rs *bitstream.ReaderState, prob uint32) int {
	if rs.Count < 0 {
		buf, _, _, pos := rs.BitView()
		if len(buf)-pos < 8 {
			return -1
		}
		var newPos int
		rs.Value, rs.Count, newPos = bitstream.FillFast(buf, pos, rs.Value, rs.Count)
		rs.CommitPos(newPos)
	}
	split := (rs.Range*prob + (256 - prob)) >> 8
	bigsplit := uint64(split) << 56
	if rs.Value >= bigsplit {
		rng := rs.Range - split
		val := rs.Value - bigsplit
		shift := uint32(bits.LeadingZeros8(uint8(rng))) & 7
		rs.Range = rng << shift
		rs.Value = val << shift
		rs.Count -= int32(shift)
		return 1
	}
	shift := uint32(bits.LeadingZeros8(uint8(split))) & 7
	rs.Range = split << shift
	rs.Value <<= shift
	rs.Count -= int32(shift)
	return 0
}

func (d *VP9Decoder) readVP9InterResiduePlane(
	rs *bitstream.ReaderState,
	pd *vp9dec.MacroblockdPlane,
	planeType int,
	txSize common.TxSize,
	dequant [2]int16,
	so *common.ScanOrder,
	coefCounts *vp9dec.CoefCounts,
	num4x4W, num4x4H, step int,
	aboveBase, leftBase int,
	dst []byte, dstStride int,
	baseX, baseY int,
	lossless bool,
	coeffs []int16,
) int {
	eobTotal := 0
	aCtx := pd.AboveContext[aboveBase:]
	lCtx := pd.LeftContext[leftBase:]
	dcProbs := &d.fc.CoefProbs[txSize][planeType][1][0]
	// Hoist txSize switch out of the inner (rr, cc) loop so each size runs a
	// tight branch-free context read/update without repeated switching.
	switch txSize {
	case common.Tx4x4:
		if coefCounts == nil {
			buf, _, _, pos := rs.BitView()
			fastLimit := len(buf) - 8
			value := rs.Value
			rng := rs.Range
			count := rs.Count
			ctxInit := false
			planeCtx := &d.fastCoefCtx
			dcP := [3]uint32{uint32(dcProbs[0][0]), uint32(dcProbs[1][0]), uint32(dcProbs[2][0])}
			if num4x4H > 0 && num4x4W > 0 {
				aCtx = aCtx[:num4x4W:num4x4W]
				lCtx = lCtx[:num4x4H:num4x4H]
			}
			dstOff := baseY*dstStride + baseX
			rowStep := 4 * dstStride
			for rr := range num4x4H {
				lv := lCtx[rr]
				for cc := range num4x4W {
					initCtx := int(aCtx[cc]&1) + int(lv&1)
					if count < 0 && pos <= fastLimit {
						value, count, pos = bitstream.FillFast(buf, pos, value, count)
					}
					var eob int
					if count >= 0 {
						prob := dcP[initCtx]
						split := (rng*prob + (256 - prob)) >> 8
						bigsplit := uint64(split) << 56
						if value < bigsplit {
							sh := uint32(bits.LeadingZeros8(uint8(split)))
							rng = split << sh
							value <<= sh
							count -= int32(sh)
							aCtx[cc] = 0
							lv = 0
							continue
						}
						nr := rng - split
						nv := value - bigsplit
						sh := uint32(bits.LeadingZeros8(uint8(nr)))
						value = nv << sh
						rng = nr << sh
						count -= int32(sh)
						if !ctxInit {
							planeCtx.TxSize = common.Tx4x4
							planeCtx.PlaneType = planeType
							planeCtx.IsInter = 1
							planeCtx.Dequant = dequant
							planeCtx.Scan = so.Scan
							planeCtx.Neighbors = so.Neighbors
							planeCtx.ScanArr = so.ScanArr
							planeCtx.ScanNeighborsArr = so.ScanNeighborsArr
							planeCtx.ScanMetaArr = so.ScanMetaArr
							planeCtx.FC = &d.fc.CoefProbs
							planeCtx.PackedModel = &d.coefProbsPacked[common.Tx4x4][planeType][1]
							planeCtx.DQCoeff = &d.dqcoeff
							planeCtx.TokenCache = &d.coefTokenCache
							ctxInit = true
						}
						eob, pos, value, rng, count = vp9dec.DecodeCoefsFastPlaneAfterEOB(
							rs, planeCtx, buf, pos, value, rng, count, initCtx)
					} else {
						rs.Value = value
						rs.Range = rng
						rs.Count = count
						rs.CommitPos(pos)
						eob = vp9dec.DecodeCoefsState(rs, common.Tx4x4, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
						value = rs.Value
						rng = rs.Range
						count = rs.Count
						_, _, _, pos = rs.BitView()
					}
					eobTotal += eob
					hasResidue := uint8(0)
					if eob > 0 {
						if lossless {
							vp9dec.Iwht4x4Add(coeffs, dst[dstOff+cc*4:], dstStride, eob)
						} else {
							vp9dec.Idct4x4Add(coeffs, dst[dstOff+cc*4:], dstStride, eob)
						}
						if eob == 1 {
							coeffs[0] = 0
						} else if eob <= 8 {
							scan := so.Scan
							for k := range eob {
								coeffs[scan[k]] = 0
							}
						} else {
							clearVP9DecodedDQCoeffs(coeffs, common.Tx4x4, common.DctDct, eob)
						}
						hasResidue = 1
					}
					aCtx[cc] = hasResidue
					lv = hasResidue
				}
				lCtx[rr] = lv
				dstOff += rowStep
			}
			rs.Value = value
			rs.Range = rng
			rs.Count = count
			rs.CommitPos(pos)
			return eobTotal
		}
		for rr := range num4x4H {
			rowDst := dst[(baseY+rr*4)*dstStride+baseX:]
			lv := lCtx[rr]
			for cc := range num4x4W {
				initCtx := 0
				if aCtx[cc] != 0 {
					initCtx++
				}
				if lv != 0 {
					initCtx++
				}
				var eob int
				if coefCounts == nil {
					first := consumeVP9FirstEOB(rs, uint32(dcProbs[initCtx][0]))
					if first == 0 {
						aCtx[cc] = 0
						lv = 0
						continue
					}
					if first == 1 {
						eob = vp9dec.DecodeCoefsStateAfterEOB(rs, common.Tx4x4, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, &d.dqcoeff, &d.coefTokenCache)
					} else {
						eob = vp9dec.DecodeCoefsState(rs, common.Tx4x4, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
					}
				} else {
					eob = vp9dec.DecodeCoefsState(rs, common.Tx4x4, planeType, 1, dequant,
						initCtx, so, &d.fc.CoefProbs, coefCounts,
						&d.dqcoeff, &d.coefTokenCache)
				}
				eobTotal += eob
				hasResidue := uint8(0)
				if eob > 0 {
					if lossless {
						vp9dec.Iwht4x4Add(coeffs, rowDst[cc*4:], dstStride, eob)
					} else {
						vp9dec.Idct4x4Add(coeffs, rowDst[cc*4:], dstStride, eob)
					}
					if eob == 1 {
						coeffs[0] = 0
					} else if eob <= 8 {
						scan := so.Scan
						for k := range eob {
							coeffs[scan[k]] = 0
						}
					} else {
						clearVP9DecodedDQCoeffs(coeffs, common.Tx4x4, common.DctDct, eob)
					}
					hasResidue = 1
				}
				aCtx[cc] = hasResidue
				lv = hasResidue
			}
			lCtx[rr] = lv
		}
	case common.Tx8x8:
		if coefCounts == nil {
			buf, _, _, pos := rs.BitView()
			fastLimit := len(buf) - 8
			value := rs.Value
			rng := rs.Range
			count := rs.Count
			ctxInit := false
			planeCtx := &d.fastCoefCtx
			dcP := [3]uint32{uint32(dcProbs[0][0]), uint32(dcProbs[1][0]), uint32(dcProbs[2][0])}
			if num4x4H > 0 && num4x4W > 0 {
				aLim := (num4x4W + 1) &^ 1
				lLim := (num4x4H + 1) &^ 1
				aCtx = aCtx[:aLim:aLim]
				lCtx = lCtx[:lLim:lLim]
			}
			dstOff := baseY*dstStride + baseX
			rowStep := 8 * dstStride
			for rr := 0; rr < num4x4H; rr += 2 {
				lv := lCtx[rr] | lCtx[rr+1]
				for cc := 0; cc < num4x4W; cc += 2 {
					initCtx := int((aCtx[cc]|aCtx[cc+1])&1) + int(lv&1)
					if count < 0 && pos <= fastLimit {
						value, count, pos = bitstream.FillFast(buf, pos, value, count)
					}
					var eob int
					if count >= 0 {
						prob := dcP[initCtx]
						split := (rng*prob + (256 - prob)) >> 8
						bigsplit := uint64(split) << 56
						if value < bigsplit {
							sh := uint32(bits.LeadingZeros8(uint8(split)))
							rng = split << sh
							value <<= sh
							count -= int32(sh)
							aCtx[cc] = 0
							aCtx[cc+1] = 0
							lv = 0
							continue
						}
						nr := rng - split
						nv := value - bigsplit
						sh := uint32(bits.LeadingZeros8(uint8(nr)))
						value = nv << sh
						rng = nr << sh
						count -= int32(sh)
						if !ctxInit {
							planeCtx.TxSize = common.Tx8x8
							planeCtx.PlaneType = planeType
							planeCtx.IsInter = 1
							planeCtx.Dequant = dequant
							planeCtx.Scan = so.Scan
							planeCtx.Neighbors = so.Neighbors
							planeCtx.ScanArr = so.ScanArr
							planeCtx.ScanNeighborsArr = so.ScanNeighborsArr
							planeCtx.ScanMetaArr = so.ScanMetaArr
							planeCtx.FC = &d.fc.CoefProbs
							planeCtx.PackedModel = &d.coefProbsPacked[common.Tx8x8][planeType][1]
							planeCtx.DQCoeff = &d.dqcoeff
							planeCtx.TokenCache = &d.coefTokenCache
							ctxInit = true
						}
						eob, pos, value, rng, count = vp9dec.DecodeCoefsFastPlaneAfterEOB(
							rs, planeCtx, buf, pos, value, rng, count, initCtx)
					} else {
						rs.Value = value
						rs.Range = rng
						rs.Count = count
						rs.CommitPos(pos)
						eob = vp9dec.DecodeCoefsState(rs, common.Tx8x8, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
						value = rs.Value
						rng = rs.Range
						count = rs.Count
						_, _, _, pos = rs.BitView()
					}
					eobTotal += eob
					hasResidue := uint8(0)
					if eob > 0 {
						vp9dec.Idct8x8Add(coeffs, dst[dstOff+cc*4:], dstStride, eob)
						if eob == 1 {
							coeffs[0] = 0
						} else if eob <= 8 {
							scan := so.ScanArr
							for k := range eob {
								d.dqcoeff[int(scan[k&1023])&1023] = 0
							}
						} else {
							clearVP9DecodedDQCoeffs(coeffs, common.Tx8x8, common.DctDct, eob)
						}
						hasResidue = 1
					}
					aCtx[cc] = hasResidue
					aCtx[cc+1] = hasResidue
					if hasResidue != 0 && cc+2 > num4x4W {
						clear(aCtx[num4x4W : cc+2])
					}
					lv = hasResidue
				}
				lCtx[rr] = lv
				lCtx[rr+1] = lv
				if lv != 0 && rr+2 > num4x4H {
					clear(lCtx[num4x4H : rr+2])
				}
				dstOff += rowStep
			}
			rs.Value = value
			rs.Range = rng
			rs.Count = count
			rs.CommitPos(pos)
			return eobTotal
		}
		for rr := 0; rr < num4x4H; rr += 2 {
			rowDst := dst[(baseY+rr*4)*dstStride+baseX:]
			lv := lCtx[rr] | lCtx[rr+1]
			for cc := 0; cc < num4x4W; cc += 2 {
				initCtx := 0
				if aCtx[cc]|aCtx[cc+1] != 0 {
					initCtx++
				}
				if lv != 0 {
					initCtx++
				}
				var eob int
				if coefCounts == nil {
					first := consumeVP9FirstEOB(rs, uint32(dcProbs[initCtx][0]))
					if first == 0 {
						aCtx[cc] = 0
						aCtx[cc+1] = 0
						lv = 0
						continue
					}
					if first == 1 {
						eob = vp9dec.DecodeCoefsStateAfterEOB(rs, common.Tx8x8, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, &d.dqcoeff, &d.coefTokenCache)
					} else {
						eob = vp9dec.DecodeCoefsState(rs, common.Tx8x8, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
					}
				} else {
					eob = vp9dec.DecodeCoefsState(rs, common.Tx8x8, planeType, 1, dequant,
						initCtx, so, &d.fc.CoefProbs, coefCounts,
						&d.dqcoeff, &d.coefTokenCache)
				}
				eobTotal += eob
				hasResidue := uint8(0)
				if eob > 0 {
					vp9dec.Idct8x8Add(coeffs, rowDst[cc*4:], dstStride, eob)
					if eob == 1 {
						coeffs[0] = 0
					} else if eob <= 8 {
						scan := so.Scan
						for k := range eob {
							coeffs[scan[k]] = 0
						}
					} else {
						clearVP9DecodedDQCoeffs(coeffs, common.Tx8x8, common.DctDct, eob)
					}
					hasResidue = 1
				}
				aCtx[cc] = hasResidue
				aCtx[cc+1] = hasResidue
				if hasResidue != 0 && cc+2 > num4x4W {
					clear(aCtx[num4x4W : cc+2])
				}
				lv = hasResidue
			}
			lCtx[rr] = lv
			lCtx[rr+1] = lv
			if lv != 0 && rr+2 > num4x4H {
				clear(lCtx[num4x4H : rr+2])
			}
		}
	case common.Tx16x16:
		if coefCounts == nil {
			buf, _, _, pos := rs.BitView()
			fastLimit := len(buf) - 8
			value := rs.Value
			rng := rs.Range
			count := rs.Count
			ctxInit := false
			planeCtx := &d.fastCoefCtx
			dcP := [3]uint32{uint32(dcProbs[0][0]), uint32(dcProbs[1][0]), uint32(dcProbs[2][0])}
			dstOff := baseY*dstStride + baseX
			rowStep := 16 * dstStride
			for rr := 0; rr < num4x4H; rr += 4 {
				lv := lCtx[rr] | lCtx[rr+1] | lCtx[rr+2] | lCtx[rr+3]
				for cc := 0; cc < num4x4W; cc += 4 {
					initCtx := int((aCtx[cc]|aCtx[cc+1]|aCtx[cc+2]|aCtx[cc+3])&1) + int(lv&1)
					if count < 0 && pos <= fastLimit {
						value, count, pos = bitstream.FillFast(buf, pos, value, count)
					}
					var eob int
					if count >= 0 {
						prob := dcP[initCtx]
						split := (rng*prob + (256 - prob)) >> 8
						bigsplit := uint64(split) << 56
						if value < bigsplit {
							sh := uint32(bits.LeadingZeros8(uint8(split)))
							rng = split << sh
							value <<= sh
							count -= int32(sh)
							aCtx[cc] = 0
							aCtx[cc+1] = 0
							aCtx[cc+2] = 0
							aCtx[cc+3] = 0
							lv = 0
							continue
						}
						nr := rng - split
						nv := value - bigsplit
						sh := uint32(bits.LeadingZeros8(uint8(nr)))
						value = nv << sh
						rng = nr << sh
						count -= int32(sh)
						if !ctxInit {
							planeCtx.TxSize = common.Tx16x16
							planeCtx.PlaneType = planeType
							planeCtx.IsInter = 1
							planeCtx.Dequant = dequant
							planeCtx.Scan = so.Scan
							planeCtx.Neighbors = so.Neighbors
							planeCtx.ScanArr = so.ScanArr
							planeCtx.ScanNeighborsArr = so.ScanNeighborsArr
							planeCtx.ScanMetaArr = so.ScanMetaArr
							planeCtx.FC = &d.fc.CoefProbs
							planeCtx.PackedModel = &d.coefProbsPacked[common.Tx16x16][planeType][1]
							planeCtx.DQCoeff = &d.dqcoeff
							planeCtx.TokenCache = &d.coefTokenCache
							ctxInit = true
						}
						eob, pos, value, rng, count = vp9dec.DecodeCoefsFastPlaneAfterEOB(
							rs, planeCtx, buf, pos, value, rng, count, initCtx)
					} else {
						rs.Value = value
						rs.Range = rng
						rs.Count = count
						rs.CommitPos(pos)
						eob = vp9dec.DecodeCoefsState(rs, common.Tx16x16, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
						value = rs.Value
						rng = rs.Range
						count = rs.Count
						_, _, _, pos = rs.BitView()
					}
					eobTotal += eob
					hasResidue := uint8(0)
					if eob > 0 {
						vp9dec.Idct16x16Add(coeffs, dst[dstOff+cc*4:], dstStride, eob)
						if eob == 1 {
							coeffs[0] = 0
						} else if eob <= 8 {
							scan := so.Scan
							for k := range eob {
								coeffs[scan[k]] = 0
							}
						} else {
							clearVP9DecodedDQCoeffs(coeffs, common.Tx16x16, common.DctDct, eob)
						}
						hasResidue = 1
					}
					aCtx[cc] = hasResidue
					aCtx[cc+1] = hasResidue
					aCtx[cc+2] = hasResidue
					aCtx[cc+3] = hasResidue
					if hasResidue != 0 && cc+4 > num4x4W {
						clear(aCtx[num4x4W : cc+4])
					}
					lv = hasResidue
				}
				lCtx[rr] = lv
				lCtx[rr+1] = lv
				lCtx[rr+2] = lv
				lCtx[rr+3] = lv
				if lv != 0 && rr+4 > num4x4H {
					clear(lCtx[num4x4H : rr+4])
				}
				dstOff += rowStep
			}
			rs.Value = value
			rs.Range = rng
			rs.Count = count
			rs.CommitPos(pos)
			return eobTotal
		}
		for rr := 0; rr < num4x4H; rr += 4 {
			rowDst := dst[(baseY+rr*4)*dstStride+baseX:]
			lv := lCtx[rr] | lCtx[rr+1] | lCtx[rr+2] | lCtx[rr+3]
			for cc := 0; cc < num4x4W; cc += 4 {
				initCtx := 0
				if aCtx[cc]|aCtx[cc+1]|aCtx[cc+2]|aCtx[cc+3] != 0 {
					initCtx++
				}
				if lv != 0 {
					initCtx++
				}
				var eob int
				if coefCounts == nil {
					first := consumeVP9FirstEOB(rs, uint32(dcProbs[initCtx][0]))
					if first == 0 {
						aCtx[cc] = 0
						aCtx[cc+1] = 0
						aCtx[cc+2] = 0
						aCtx[cc+3] = 0
						lv = 0
						continue
					}
					if first == 1 {
						eob = vp9dec.DecodeCoefsStateAfterEOB(rs, common.Tx16x16, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, &d.dqcoeff, &d.coefTokenCache)
					} else {
						eob = vp9dec.DecodeCoefsState(rs, common.Tx16x16, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
					}
				} else {
					eob = vp9dec.DecodeCoefsState(rs, common.Tx16x16, planeType, 1, dequant,
						initCtx, so, &d.fc.CoefProbs, coefCounts,
						&d.dqcoeff, &d.coefTokenCache)
				}
				eobTotal += eob
				hasResidue := uint8(0)
				if eob > 0 {
					vp9dec.Idct16x16Add(coeffs, rowDst[cc*4:], dstStride, eob)
					if eob == 1 {
						coeffs[0] = 0
					} else if eob <= 8 {
						scan := so.Scan
						for k := range eob {
							coeffs[scan[k]] = 0
						}
					} else {
						clearVP9DecodedDQCoeffs(coeffs, common.Tx16x16, common.DctDct, eob)
					}
					hasResidue = 1
				}
				aCtx[cc] = hasResidue
				aCtx[cc+1] = hasResidue
				aCtx[cc+2] = hasResidue
				aCtx[cc+3] = hasResidue
				if hasResidue != 0 && cc+4 > num4x4W {
					clear(aCtx[num4x4W : cc+4])
				}
				lv = hasResidue
			}
			lCtx[rr] = lv
			lCtx[rr+1] = lv
			lCtx[rr+2] = lv
			lCtx[rr+3] = lv
			if lv != 0 && rr+4 > num4x4H {
				clear(lCtx[num4x4H : rr+4])
			}
		}
	default:
		for rr := 0; rr < num4x4H; rr += step {
			rowDst := dst[(baseY+rr*4)*dstStride+baseX:]
			lv := lCtx[rr] | lCtx[rr+1] | lCtx[rr+2] | lCtx[rr+3] |
				lCtx[rr+4] | lCtx[rr+5] | lCtx[rr+6] | lCtx[rr+7]
			for cc := 0; cc < num4x4W; cc += step {
				initCtx := 0
				if aCtx[cc]|aCtx[cc+1]|aCtx[cc+2]|aCtx[cc+3]|
					aCtx[cc+4]|aCtx[cc+5]|aCtx[cc+6]|aCtx[cc+7] != 0 {
					initCtx++
				}
				if lv != 0 {
					initCtx++
				}
				var eob int
				if coefCounts == nil {
					first := consumeVP9FirstEOB(rs, uint32(dcProbs[initCtx][0]))
					if first == 0 {
						for i := range 8 {
							aCtx[cc+i] = 0
						}
						lv = 0
						continue
					}
					if first == 1 {
						eob = vp9dec.DecodeCoefsStateAfterEOB(rs, txSize, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, &d.dqcoeff, &d.coefTokenCache)
					} else {
						eob = vp9dec.DecodeCoefsState(rs, txSize, planeType, 1, dequant,
							initCtx, so, &d.fc.CoefProbs, nil, &d.dqcoeff, &d.coefTokenCache)
					}
				} else {
					eob = vp9dec.DecodeCoefsState(rs, txSize, planeType, 1, dequant,
						initCtx, so, &d.fc.CoefProbs, coefCounts,
						&d.dqcoeff, &d.coefTokenCache)
				}
				eobTotal += eob
				hasResidue := uint8(0)
				if eob > 0 {
					vp9dec.Idct32x32Add(coeffs, rowDst[cc*4:], dstStride, eob)
					if eob == 1 {
						coeffs[0] = 0
					} else if eob <= 8 {
						scan := so.Scan
						for k := range eob {
							coeffs[scan[k]] = 0
						}
					} else {
						clearVP9DecodedDQCoeffs(coeffs, txSize, common.DctDct, eob)
					}
					hasResidue = 1
				}
				for i := range 8 {
					aCtx[cc+i] = hasResidue
				}
				if hasResidue != 0 && cc+8 > num4x4W {
					clear(aCtx[num4x4W : cc+8])
				}
				lv = hasResidue
			}
			for i := range 8 {
				lCtx[rr+i] = lv
			}
			if lv != 0 && rr+8 > num4x4H {
				clear(lCtx[num4x4H : rr+8])
			}
		}
	}
	return eobTotal
}

func (d *VP9Decoder) vp9InterTxDst(
	hdr *vp9dec.UncompressedHeader,
	pd *vp9dec.MacroblockdPlane,
	plane int,
	txSize common.TxSize,
	miRow, miCol int,
	blockRow4x4, blockCol4x4 int,
) (dst []byte, stride int, ok bool) {
	planeData, stride := d.vp9OutputPlane(plane)
	if stride <= 0 || len(planeData) == 0 {
		return nil, 0, false
	}
	rows := len(planeData) / stride
	baseX := (miCol * common.MiSize) >> pd.SubsamplingX
	baseY := (miRow * common.MiSize) >> pd.SubsamplingY
	x0 := baseX + blockCol4x4*4
	y0 := baseY + blockRow4x4*4

	bs := 4 << uint(txSize)
	if x0+bs > stride || y0+bs > rows {
		return nil, 0, false
	}
	return planeData[y0*stride+x0:], stride, true
}

func (d *VP9Decoder) reconstructVP9IntraPredictBlock(
	hdr *vp9dec.UncompressedHeader,
	mi *vp9dec.NeighborMi,
	uvMode common.PredictionMode,
	tile vp9dec.TileBounds,
	miRow, miCol int,
	bsize common.BlockSize,
) {
	if hdr.BitDepthColor.BitDepth > vp9dec.Bits8 {
		d.reconstructVP9IntraPredictBlockHighBD(hdr, mi, uvMode, tile, miRow, miCol, bsize)
		return
	}
	for plane := range vp9dec.MaxMbPlane {
		pd := &d.planes[plane]
		planeBsize := vp9dec.GetPlaneBlockSize(bsize, pd)
		if planeBsize >= common.BlockSizes {
			d.markVP9Unsupported()
			return
		}

		txSize := mi.TxSize
		if plane > 0 {
			txSize = vp9dec.GetUvTxSize(bsize, mi.TxSize, pd)
		}
		num4x4W := int(common.Num4x4BlocksWideLookup[planeBsize])
		miRows := int((hdr.Height + 7) >> 3)
		miCols := int((hdr.Width + 7) >> 3)
		max4x4W, max4x4H := vp9dec.PlaneMaxBlocks4x4(miRows, miCols,
			miRow, miCol, bsize, pd, planeBsize)
		step := 1 << uint(txSize)
		blockStep := 1 << uint(txSize<<1)
		extraStep := ((num4x4W - max4x4W) >> txSize) * blockStep
		blockIdx := 0
		for rr := 0; rr < max4x4H; rr += step {
			for cc := 0; cc < max4x4W; cc += step {
				mode := uvMode
				if plane == 0 {
					mode = vp9dec.GetYMode(mi, blockIdx)
				}
				if _, _, ok := d.reconstructVP9IntraPredictTx(hdr, pd, plane, mode, txSize,
					tile, miRow, miCol, bsize, rr, cc); !ok {
					d.markVP9Unsupported()
					return
				}
				blockIdx += blockStep
			}
			blockIdx += extraStep
		}
	}
}

func (d *VP9Decoder) reconstructVP9IntraPredictTx(
	hdr *vp9dec.UncompressedHeader,
	pd *vp9dec.MacroblockdPlane,
	plane int,
	mode common.PredictionMode,
	txSize common.TxSize,
	tile vp9dec.TileBounds,
	miRow, miCol int,
	bsize common.BlockSize,
	blockRow4x4, blockCol4x4 int,
) (dst []byte, stride int, ok bool) {
	planeData, stride := d.vp9OutputPlane(plane)
	if stride <= 0 || len(planeData) == 0 || int(mode) >= common.IntraModes {
		return nil, 0, false
	}
	planeBsize := vp9dec.GetPlaneBlockSize(bsize, pd)
	if planeBsize >= common.BlockSizes {
		return nil, 0, false
	}
	alignedWidth := buffers.Align(int(hdr.Width), 8)
	alignedHeight := buffers.Align(int(hdr.Height), 8)
	planeWidth := alignedWidth >> pd.SubsamplingX
	planeHeight := alignedHeight >> pd.SubsamplingY
	baseX := (miCol * common.MiSize) >> pd.SubsamplingX
	baseY := (miRow * common.MiSize) >> pd.SubsamplingY
	x0 := baseX + blockCol4x4*4
	y0 := baseY + blockRow4x4*4

	bs := 4 << uint(txSize)
	if x0+bs > stride || (y0+bs)*stride > len(planeData) {
		return nil, 0, false
	}

	miRows := int((hdr.Height + 7) >> 3)
	miCols := int((hdr.Width + 7) >> 3)
	bounds := vp9dec.BlockBoundsEdgesForMI(miRows, miCols, miRow, miCol, bsize)
	leftAvailable := blockCol4x4 != 0 || miCol > tile.MiColStart
	left := d.intraScratch.Left[:bs]
	if leftAvailable {
		for i := range bs {
			sy := y0 + i
			if bounds.MbToBottomEdge < 0 && sy >= planeHeight {
				sy = planeHeight - 1
			}
			left[i] = planeData[sy*stride+x0-1]
		}
	}

	edges := vp9dec.IntraEdgeRefs{
		AboveLeft: 127,
		Left:      left,
	}
	upAvailable := blockRow4x4 != 0 || miRow > 0
	if upAvailable {
		edges.Above = planeData[(y0-1)*stride+x0:]
		if leftAvailable {
			edges.AboveLeft = planeData[(y0-1)*stride+x0-1]
		}
	}
	planeBlock4x4W := vp9IntraPredictWidth4x4(bsize, planeBsize, pd)
	txw := 1 << uint(txSize)
	rightAvailable := blockCol4x4+txw < planeBlock4x4W
	dst = planeData[y0*stride+x0:]
	vp9dec.BuildIntraPredictorsWithScratch(vp9dec.BuildIntraPredictorsArgs{
		Dst:            dst,
		DstStride:      stride,
		Mode:           mode,
		TxSize:         txSize,
		Edges:          edges,
		UpAvailable:    upAvailable,
		LeftAvailable:  leftAvailable,
		RightAvailable: rightAvailable,
		FrameWidth:     planeWidth,
		FrameHeight:    planeHeight,
		X0:             x0,
		Y0:             y0,
		MbToRightEdge:  bounds.MbToRightEdge,
		MbToBottomEdge: bounds.MbToBottomEdge,
	}, &d.intraScratch)
	return dst, stride, true
}

func (d *VP9Decoder) vp9OutputPlane(plane int) ([]byte, int) {
	switch plane {
	case 0:
		return d.frameY, d.lastFrame.YStride
	case 1:
		return d.frameU, d.lastFrame.UStride
	case 2:
		return d.frameV, d.lastFrame.VStride
	default:
		return nil, 0
	}
}

func (d *VP9Decoder) ensureVP9DecoderModeBuffers(miRows, miCols int) {
	miColsAligned := common.AlignToSB(miCols)
	d.aboveSegCtx = buffers.EnsureLen(d.aboveSegCtx, miColsAligned)
	d.leftSegCtx = buffers.EnsureLen(d.leftSegCtx, common.MiBlockSize)

	miGridLen := miRows * miCols
	resetLastSegMap := d.segMapMiRows != miRows || d.segMapMiCols != miCols
	d.miGrid = buffers.EnsureLen(d.miGrid, miGridLen)
	d.miIdx = buffers.EnsureLen(d.miIdx, miGridLen)
	d.segMap = buffers.EnsureLen(d.segMap, miGridLen)
	d.lastSegMap = buffers.EnsureLen(d.lastSegMap, miGridLen)
	if resetLastSegMap {
		for i := range d.lastSegMap {
			d.lastSegMap[i] = 0
		}
	}
	d.segMapMiRows = miRows
	d.segMapMiCols = miCols

	for plane := range vp9dec.MaxMbPlane {
		pd := &d.planes[plane]
		aboveLen := vp9dec.PlaneEntropyLen(miColsAligned, pd.SubsamplingX)
		leftLen := vp9dec.PlaneEntropyLen(common.MiBlockSize, pd.SubsamplingY)
		pd.AboveContext = buffers.EnsureLen(pd.AboveContext, aboveLen)
		pd.LeftContext = buffers.EnsureLen(pd.LeftContext, leftLen)
	}
}

func (d *VP9Decoder) resetVP9AboveEntropyContexts() {
	for plane := range vp9dec.MaxMbPlane {
		ctx := d.planes[plane].AboveContext
		for i := range ctx {
			ctx[i] = 0
		}
	}
}

func (d *VP9Decoder) resetVP9LeftEntropyContexts() {
	for plane := range vp9dec.MaxMbPlane {
		ctx := d.planes[plane].LeftContext
		for i := range ctx {
			ctx[i] = 0
		}
	}
}

func (d *VP9Decoder) vp9PlaneContextOffsets(miRow, miCol int) (
	above [vp9dec.MaxMbPlane]int, left [vp9dec.MaxMbPlane]int,
) {
	for plane := range vp9dec.MaxMbPlane {
		pd := &d.planes[plane]
		above[plane] = (miCol * 2) >> pd.SubsamplingX
		n := len(pd.LeftContext)
		if n&(n-1) == 0 {
			left[plane] = ((miRow * 2) >> pd.SubsamplingY) & (n - 1)
		} else {
			left[plane] = ((miRow * 2) >> pd.SubsamplingY) % n
		}
	}
	return above, left
}

func (d *VP9Decoder) vp9DecoderMiAt(miRows, miCols, r, c int) *vp9dec.NeighborMi {
	if r < 0 || c < 0 || r >= miRows || c >= miCols {
		return nil
	}
	idx := r*miCols + c
	if len(d.miIdx) > 0 {
		idx = int(d.miIdx[idx])
	}
	return &d.miGrid[idx]
}

func (d *VP9Decoder) fillVP9DecoderMiGrid(miRows, miCols, r, c int,
	bsize common.BlockSize, mi *vp9dec.NeighborMi,
) {
	rows := int(common.Num8x8BlocksHighLookup[bsize])
	cols := int(common.Num8x8BlocksWideLookup[bsize])
	rowBase := r*miCols + c
	srcIdx := int32(rowBase)
	if rows == 1 && cols == 1 {
		d.miIdx[rowBase] = srcIdx
		return
	}
	rEnd := min(r+rows, miRows)
	cEnd := min(c+cols, miCols)
	if r >= rEnd || c >= cEnd {
		return
	}
	w := cEnd - c
	switch w {
	case 1:
		for rr := r; rr < rEnd; rr++ {
			d.miIdx[rr*miCols+c] = srcIdx
		}
	case 2:
		for rr := r; rr < rEnd; rr++ {
			off := rr*miCols + c
			d.miIdx[off] = srcIdx
			d.miIdx[off+1] = srcIdx
		}
	case 4:
		for rr := r; rr < rEnd; rr++ {
			row := d.miIdx[rr*miCols+c : rr*miCols+c+4]
			row[0] = srcIdx
			row[1] = srcIdx
			row[2] = srcIdx
			row[3] = srcIdx
		}
	case 8:
		for rr := r; rr < rEnd; rr++ {
			row := d.miIdx[rr*miCols+c : rr*miCols+c+8]
			row[0] = srcIdx
			row[1] = srcIdx
			row[2] = srcIdx
			row[3] = srcIdx
			row[4] = srcIdx
			row[5] = srcIdx
			row[6] = srcIdx
			row[7] = srcIdx
		}
	default:
		for rr := r; rr < rEnd; rr++ {
			row := d.miIdx[rr*miCols+c : rr*miCols+cEnd]
			for cc := range row {
				row[cc] = srcIdx
			}
		}
	}
}

func prepareVP9DecoderTileDescs(dst []vp9DecoderTileDesc, tileData []byte,
	hdr vp9dec.UncompressedHeader, miRows, miCols int,
) ([]vp9DecoderTileDesc, error) {
	tileRows := 1 << uint(hdr.Tile.Log2TileRows)
	tileCols := 1 << uint(hdr.Tile.Log2TileCols)
	nTiles := tileRows * tileCols
	dst = buffers.EnsureLen(dst, nTiles)

	offset := 0
	for tileRow := range tileRows {
		for tileCol := range tileCols {
			idx := tileRow*tileCols + tileCol
			isLast := idx == nTiles-1
			tileSize := len(tileData) - offset
			if !isLast {
				if len(tileData)-offset < 4 {
					return nil, ErrInvalidVP9Data
				}
				size := binary.BigEndian.Uint32(tileData[offset : offset+4])
				offset += 4
				if size > uint32(len(tileData)-offset) {
					return nil, ErrInvalidVP9Data
				}
				tileSize = int(size)
			}
			if tileSize < 0 || offset+tileSize > len(tileData) {
				return nil, ErrInvalidVP9Data
			}
			dst[idx] = vp9DecoderTileDesc{
				data: tileData[offset : offset+tileSize],
				tile: vp9dec.TileBounds{
					MiRowStart: vp9dec.TileOffset(tileRow, miRows,
						hdr.Tile.Log2TileRows),
					MiRowEnd: vp9dec.TileOffset(tileRow+1, miRows,
						hdr.Tile.Log2TileRows),
					MiColStart: vp9dec.TileOffset(tileCol, miCols,
						hdr.Tile.Log2TileCols),
					MiColEnd: vp9dec.TileOffset(tileCol+1, miCols,
						hdr.Tile.Log2TileCols),
				},
			}
			offset += tileSize
		}
	}
	if offset != len(tileData) {
		return nil, ErrInvalidVP9Data
	}
	return dst, nil
}

func (d *VP9Decoder) vp9DecodeTileCol(tileCol, tileCols int) int {
	if d != nil && d.opts.InvertTileDecodeOrder {
		return tileCols - tileCol - 1
	}
	return tileCol
}
