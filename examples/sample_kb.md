# VexorDB 4.2 Engine Reference

VexorDB is a zero-copy hybrid vector and time-series engine maintained by Kestrel Systems.

- Default wire port: **9184** (TLS gRPC on **9185**)
- Write-ahead log codec: **WAL-Z4** with CRC32C frame checksums
- Snapshot verification digest: **BLAKE3-256**
- Maximum single-shard vector dimension: **4096** (BF16 or Int8 SQ)

## Quorum & Failover Policy

VexorDB uses Raft consensus with a default leader election timeout of **450 ms** and automatic read-lease transfer across availability zones.

## Operations & Contacts

- Primary on-call architect: **Dr. Maren Lindholm**
- Recommended memory ceiling per shard: **24 GB**
