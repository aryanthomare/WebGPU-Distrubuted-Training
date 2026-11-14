from scripts.measure_network import measure


def test_float16_weights_and_upload_are_smaller_than_float32():
    f32 = measure("spiral", 16, 3)
    f16 = measure("spiral", 16, 3, weights="float16")
    assert f16["steps"] == f32["steps"] == 3
    assert f16["weights_raw"] < f32["weights_raw"]
    assert f16["weights_after"] < f32["weights_after"]
    assert f16["upload"] < f32["upload"]  # raw bytes: uploads are not compressed today
    assert 0 < f16["upload_zstd"]
    assert f16["chunk_after"] == f32["chunk_after"]  # the data chunk is not touched
