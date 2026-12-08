"""V3 and V4 entry/continuation headers and file payload alignment shared by reader and writer."""

import struct

MAGIC = b"NINFER\x00\x03"
PART_MAGIC = b"NINPRT\x00\x03"
HEADER = struct.Struct("<8sQ16s")
PAYLOAD_ALIGNMENT = 4096

MAGIC_V4 = b"NINFER\x00\x04"
PART_MAGIC_V4 = b"NINPRT\x00\x04"
# magic(8), flags(u32), header_bytes(u32=80), artifact_id(16),
# dir_stored(u64), dir_uncompressed(u64), payload_offset(u64),
# payload_alignment(u64), dir_xxh3(u64), reserved(u64=0)
HEADER_V4 = struct.Struct("<8sII16sQQQQQQ")
HUGEPAGE_ALIGNMENT = 2 * 1024 * 1024

V4_FLAG_DIRECTORY_ZSTD = 1 << 0
V4_FLAG_PAYLOAD_ALIGN_2M = 1 << 1
V4_FLAG_HAS_CHECKSUMS = 1 << 2
V4_KNOWN_FLAGS = V4_FLAG_DIRECTORY_ZSTD | V4_FLAG_PAYLOAD_ALIGN_2M | V4_FLAG_HAS_CHECKSUMS
