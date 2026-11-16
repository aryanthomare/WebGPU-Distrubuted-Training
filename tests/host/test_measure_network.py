from scripts.measure_network import measure


def test_float16_weights_and_upload_are_smaller_than_float32():
    f32 = measure("spiral", 16, 3)
    f16 = measure("spiral", 16, 3, weights="float16")
    assert f16["steps"] == f32["steps"] == 3
    assert f16["weights_raw"] < f32["weights_raw"]
    assert f16["weights_after"] < f32["weights_after"]
    # the tensor bytes halve; on a 99-value model the header and 256-byte padding are most of a set (the change set's
    # longer header costs one more alignment step), so whole sets are compared on the real models (docs/benchmarks.md)
    assert f16["upload_payload"] * 2 == f32["upload_payload"]
    assert 0 < f16["upload_zstd"]
    assert f16["chunk_after"] == f32["chunk_after"]  # the data chunk is not touched


def test_reports_the_host_time_to_encode_a_rounds_weights():  # final review, Important 1
    f32 = measure("spiral", 16, 3)
    f16 = measure("spiral", 16, 3, weights="float16")
    assert f32["encode_seconds"] > 0 and f16["encode_seconds"] > 0
    assert f16["decode_seconds"] > 0  # the host decodes each uploaded change


def test_float16_reports_the_gzip_upload():  # lossless float16 plan, Task 5
    import gzip
    from host.encoding import decode_tensor_set
    f16 = measure("spiral", 16, 3, weights="float16")
    assert 0 < f16["upload_gzip"] < f16["upload"]  # CompressionStream's level (zlib's default, 6)
    # the upload is measured as devices send it: 2 byte planes (a tiny model's sizes don't show the planes' gain;
    # Baby GPT's and nanogpt-char's are in docs/benchmarks.md)
    assert f16["upload_gzip"] == len(gzip.compress(f16["upload_bytes"], 6, mtime=0))
    assert '"shuffle":2' in f16["upload_bytes"][:2000].decode("latin-1")
    assert set(decode_tensor_set(f16["upload_bytes"]))
