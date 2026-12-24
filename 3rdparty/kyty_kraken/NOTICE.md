# kyty_kraken

Small C ABI wrapper around the MIT-licensed `oozextract` Kraken/Oodle decoder
(https://github.com/lvlvllvlvllvlvl/oozextract, version 0.5.7).

Local changes in `oozextract`:
- Kraken newLZ "excess" framing support (trailing length-escape substream, control byte 0x80),
  needed by PS5 PFSv3/NAPS blocks.
- `unpack_offsets` accepts an excess substream range (other codecs pass the same bounds).

The wrapper rebuilds the Oodle block/quantum frame for a headerless PFS/NAPS span and calls
`oozextract::Extractor`.
