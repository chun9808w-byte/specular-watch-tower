"""One native ORT call, isolated image slots, and defensive batch contracts."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chokepoint import batch_models, body_models, models
from scripts import prepare_batch_models as prepare


@pytest.mark.parametrize("limit", [1, 2, 3, 4])
def test_tensor_batch_profiles_cover_partial_batches_once_without_mutating_provider_options(
    monkeypatch, limit,
):
    import onnxruntime as ort

    inspections = []

    def metadata(path, **kwargs):
        inspections.append(kwargs["providers"])
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="actual-input")])

    monkeypatch.setattr(ort, "InferenceSession", metadata)
    original_options = {"trt_engine_cache_enable": True}
    kwargs = {
        "providers": [("TensorrtExecutionProvider", original_options), "CUDAExecutionProvider"],
        "input_size": (640, 384),
    }
    prepared = batch_models._bounded_tensor_profiles("fixture.onnx", kwargs, limit)
    options = prepared["providers"][0][1]
    assert options["trt_profile_min_shapes"] == "actual-input:1x3x384x640"
    assert options["trt_profile_opt_shapes"] == f"actual-input:{limit}x3x384x640"
    assert options["trt_profile_max_shapes"] == f"actual-input:{limit}x3x384x640"
    assert inspections == [["CPUExecutionProvider"]]
    assert original_options == {"trt_engine_cache_enable": True}


def test_cpu_batch_setup_does_not_create_extra_metadata_sessions(monkeypatch):
    import onnxruntime as ort

    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("No TensorRT metadata probe")
        ),
    )
    options = {"providers": ["CPUExecutionProvider"], "input_size": (640, 640)}
    assert batch_models._bounded_tensor_profiles("fixture.onnx", options) is options


class FaceSession:
    def __init__(self, *, batch="batch", malformed=None):
        self.batch, self.malformed, self.calls = batch, malformed, []

    def get_inputs(self):
        return [SimpleNamespace(name="input", type="tensor(float)", shape=[self.batch, 3, 32, 32])]

    def get_outputs(self):
        return [
            SimpleNamespace(
                name=f"output-{i}", shape=["batch", (32, 8, 2)[i % 3], (1, 4, 10)[i // 3]]
            )
            for i in range(9)
        ]

    def run(self, names, feeds):
        blob = feeds["input"]
        self.calls.append(blob.copy())
        result = [
            np.zeros((len(blob), (32, 8, 2)[i % 3], (1, 4, 10)[i // 3]), np.float32)
            for i in range(9)
        ]
        for index, image in enumerate(blob):
            value = float(image[0, 0, 0] * 128 + 127.5)
            result[0][index, 10, 0] = 0.8 + value / 1000
            result[3][index, 10] = 0.5
        if self.malformed == "flattened":
            result[0] = result[0].reshape(-1, 1)
        elif self.malformed == "wrong_batch":
            result[0] = result[0][:1]
        elif self.malformed == "wrong_count":
            result.pop()
        elif self.malformed == "non_float":
            result[0] = result[0].astype(np.int32)
        return result


class PersonSession:
    def __init__(self, *, batch="batch", malformed=None):
        self.batch, self.malformed, self.calls = batch, malformed, []

    def get_inputs(self):
        return [SimpleNamespace(name="input", type="tensor(float)", shape=[self.batch, 3, 32, 32])]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=["batch", 84, 6])]

    def run(self, names, feeds):
        blob = feeds["input"]
        self.calls.append(blob.copy())
        result = np.zeros((len(blob), 84, 6), np.float32)
        for index, image in enumerate(blob):
            value = float(image[0, 16, 16] * 255)
            # Two duplicate person boxes must be suppressed only in their own image.
            result[index, :4, :2] = [[16, 16], [16, 16], [16, 16], [16, 16]]
            result[index, 4, :2] = [0.8 + value / 1000, 0.7]
            # A car head must never become a person despite its weak person score.
            result[index, :4, 2] = [16, 16, 8, 8]
            result[index, 4, 2] = 0.4
            result[index, 6, 2] = 0.95
        if self.malformed == "wrong_batch":
            result = result[:1]
        elif self.malformed == "logits":
            result[:, 4, 0] = 2
        elif self.malformed == "end_to_end":
            result = np.zeros((len(blob), 6, 6), np.float32)
        elif self.malformed == "non_float":
            result = result.astype(np.int32)
        return [result]


def face_detector(monkeypatch, *, max_batch_size=4, **kwargs):
    session = FaceSession(**kwargs)
    monkeypatch.setattr(models, "_create_session", lambda *_args, **_kwargs: session)
    return batch_models.BatchSCRFD(
        Path("unused.onnx"), input_size=(32, 32), max_batch_size=max_batch_size
    ), session


def body_detector(monkeypatch, *, max_batch_size=4, **kwargs):
    session = PersonSession(**kwargs)
    monkeypatch.setattr(body_models, "_create_session", lambda *_args, **_kwargs: session)
    return batch_models.BatchPersonDetector(
        Path("unused.onnx"), input_size=(32, 32), max_batch_size=max_batch_size
    ), session


@pytest.mark.parametrize("factory", [face_detector, body_detector])
@pytest.mark.parametrize("limit", [1, 2, 3])
def test_configured_batch_limit_rejects_oversized_work_before_native_inference(
    monkeypatch, factory, limit
):
    detector, session = factory(monkeypatch, max_batch_size=limit)
    frame = np.zeros((32, 32, 3), np.uint8)
    detector.detect_batch([frame] * limit)
    session.calls.clear()
    with pytest.raises(ValueError):
        detector.detect_batch([frame] * (limit + 1))
    prepared = detector.prepare(frame)
    with pytest.raises(ValueError):
        detector.infer_prepared_batch([prepared] * (limit + 1))
    assert not session.calls


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_four_distinct_images_use_one_ort_call_and_independent_coordinates(monkeypatch, factory):
    detector, session = factory(monkeypatch)
    frames = [
        np.full((h, w, 3), value, np.uint8)
        for (h, w), value in zip(((30, 60), (60, 30), (40, 40), (32, 128)), (10, 20, 30, 40))
    ]
    detections = detector.detect_batch(frames)
    assert len(session.calls) == 1
    assert session.calls[0].shape == (4, 3, 32, 32)
    assert len(detections) == 4 and all(len(items) == 1 for items in detections)
    assert [round(items[0].score, 3) for items in detections] == [0.81, 0.82, 0.83, 0.84]
    for frame, detected in zip(frames, detections):
        height, width = frame.shape[:2]
        box = detected[0].bbox
        assert 0 <= box[0] < box[2] <= width
        assert 0 <= box[1] < box[3] <= height
    assert not np.array_equal(detections[0][0].bbox, detections[2][0].bbox)


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_empty_batch_skips_ort_and_single_detect_still_uses_native_graph(monkeypatch, factory):
    detector, session = factory(monkeypatch)
    assert detector.detect_batch([]) == []
    assert session.calls == []
    assert len(detector.detect(np.full((32, 32, 3), 10, np.uint8))) == 1
    assert len(session.calls) == 1 and session.calls[0].shape[0] == 1


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_fixed_batch_one_graph_is_rejected_even_if_the_original_adapter_accepts_it(
    monkeypatch, factory
):
    with pytest.raises(ValueError, match="dynamic-batch"):
        factory(monkeypatch, batch=1)


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_oversized_or_invalid_image_batch_never_reaches_ort(monkeypatch, factory):
    detector, session = factory(monkeypatch)
    image = np.zeros((32, 32, 3), np.uint8)
    for invalid in ([image] * 5, np.zeros((4, 32, 32, 3), np.uint8), [image.astype(float)]):
        with pytest.raises(ValueError):
            detector.detect_batch(invalid)
    assert session.calls == []


@pytest.mark.parametrize("malformed", ["flattened", "wrong_batch", "wrong_count", "non_float"])
def test_scrfd_cannot_mix_flattened_or_malformed_batch_heads(monkeypatch, malformed):
    detector, _ = face_detector(monkeypatch, malformed=malformed)
    with pytest.raises(ValueError):
        detector.detect_batch([np.zeros((32, 32, 3), np.uint8)] * 4)


@pytest.mark.parametrize("malformed", ["wrong_batch", "logits", "end_to_end", "non_float"])
def test_yolo_rejects_malformed_native_batches(monkeypatch, malformed):
    detector, _ = body_detector(monkeypatch, malformed=malformed)
    with pytest.raises(ValueError):
        detector.detect_batch([np.zeros((32, 32, 3), np.uint8)] * 4)


def test_preprocessing_preserves_each_images_rgb_order(monkeypatch):
    detector, session = face_detector(monkeypatch)
    first = np.full((32, 32, 3), [10, 20, 30], np.uint8)
    second = np.full((32, 32, 3), [40, 50, 60], np.uint8)
    detector.detect_batch([first, second])
    feed = session.calls[0]
    np.testing.assert_allclose(feed[0, :, 0, 0], (np.array([30, 20, 10]) - 127.5) / 128)
    np.testing.assert_allclose(feed[1, :, 0, 0], (np.array([60, 50, 40]) - 127.5) / 128)


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_split_preparation_inference_and_finish_match_compound_detection(monkeypatch, factory):
    detector, session = factory(monkeypatch)
    frames = [
        np.full((height, width, 3), value, np.uint8)
        for height, width, value in ((30, 60, 10), (60, 30, 20), (40, 40, 30), (32, 128, 40))
    ]
    expected = detector.detect_batch(frames)
    session.calls.clear()
    prepared = [detector.prepare(frame) for frame in frames]
    assert all(not item.blob.flags.writeable for item in prepared)
    # The GPU worker may only concatenate ready tensors and run the graph.
    with monkeypatch.context() as scope:
        scope.setattr(
            batch_models.cv2.dnn,
            "blobFromImage",
            lambda *_a, **_k: pytest.fail("CPU prep in GPU worker"),
        )
        scope.setattr(batch_models, "_nms", lambda *_a, **_k: pytest.fail("NMS in GPU worker"))
        payloads = batch_models.TensorBatchModel(detector).detect_batch(prepared)
    assert len(session.calls) == 1 and session.calls[0].shape == (4, 3, 32, 32)
    # Callers may finish in any order without touching another slot's output.
    for index in (3, 0, 2, 1):
        actual = detector.finish(payloads[index])
        assert len(actual) == len(expected[index])
        for left, right in zip(expected[index], actual):
            np.testing.assert_array_equal(left.bbox, right.bbox)
            assert left.score == right.score
            if hasattr(left, "keypoints"):
                np.testing.assert_array_equal(left.keypoints, right.keypoints)
        assert all(not raw.flags.writeable for raw in payloads[index].raw)


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_split_finish_runs_on_caller_threads_and_results_stay_isolated(monkeypatch, factory):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    detector, session = factory(monkeypatch)
    prepared = [
        detector.prepare(np.full((32, 32, 3), value, np.uint8)) for value in (10, 20, 30, 40)
    ]
    inference_threads, finish_threads = [], []
    actual_run, actual_nms = session.run, batch_models._nms

    def recorded_run(*args, **kwargs):
        inference_threads.append(threading.get_ident())
        return actual_run(*args, **kwargs)

    def recorded_nms(*args, **kwargs):
        finish_threads.append(threading.get_ident())
        return actual_nms(*args, **kwargs)

    monkeypatch.setattr(session, "run", recorded_run)
    monkeypatch.setattr(batch_models, "_nms", recorded_nms)
    caller = threading.get_ident()
    with ThreadPoolExecutor(max_workers=1) as gpu_worker:
        payloads = gpu_worker.submit(detector.infer_prepared_batch, prepared).result(timeout=2)
        result = [detector.finish(payload) for payload in payloads]
    assert len(inference_threads) == 1 and inference_threads[0] != caller
    assert finish_threads == [caller] * 4
    assert [round(items[0].score, 3) for items in result] == [0.81, 0.82, 0.83, 0.84]


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_raw_payloads_do_not_retain_large_input_tensors_or_mutable_source_frames(
    monkeypatch, factory
):
    import gc
    import weakref

    detector, _ = factory(monkeypatch)
    frame = np.full((32, 32, 3), 10, np.uint8)
    prepared = detector.prepare(frame)
    blob_ref = weakref.ref(prepared.blob)
    frame.fill(220)
    payload = detector.infer_prepared_batch([prepared])[0]
    del prepared
    gc.collect()
    assert blob_ref() is None
    assert round(detector.finish(payload)[0].score, 3) == 0.81


@pytest.mark.parametrize("factory", [face_detector, body_detector])
def test_split_paths_reject_another_models_tensors_or_payloads(monkeypatch, factory):
    detector, session = factory(monkeypatch)
    other, _ = factory(monkeypatch)
    image = np.full((32, 32, 3), 10, np.uint8)
    foreign_prepared = other.prepare(image)
    with pytest.raises(ValueError, match="different detector"):
        detector.infer_prepared_batch([foreign_prepared])
    assert session.calls == []
    foreign_payload = other.infer_prepared_batch([foreign_prepared])[0]
    with pytest.raises(ValueError, match="different detector"):
        detector.finish(foreign_payload)
    assert detector.infer_prepared_batch([]) == []
    assert session.calls == []


def graph_fixture():
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    columns = (1, 4, 10)
    initializers = [
        onnx.numpy_helper.from_array(np.array([-1, c], np.int64), f"shape-{c}") for c in columns
    ]
    nodes, outputs = [], []
    for index in range(9):
        c = columns[index // 3]
        nodes.extend(
            [
                helper.make_node(
                    "Transpose",
                    ["input"],
                    [f"trans-{index}"],
                    name=f"transpose-{index}",
                    perm=[2, 3, 0, 1],
                ),
                helper.make_node(
                    "Reshape",
                    [f"trans-{index}", f"shape-{c}"],
                    [f"reshape-{index}"],
                    name=f"reshape-{index}",
                ),
            ]
        )
        output_name = f"reshape-{index}"
        if index < 3:
            nodes.append(
                helper.make_node(
                    "Sigmoid", [output_name], [f"sig-{index}"], name=f"sigmoid-{index}"
                )
            )
            output_name = f"sig-{index}"
        outputs.append(
            helper.make_tensor_value_info(output_name, onnx.TensorProto.FLOAT, [None, c])
        )
    graph = helper.make_graph(
        nodes,
        "synthetic-shape-only",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, None, None])],
        outputs,
        initializer=initializers,
    )
    return onnx, helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])


def test_conversion_preserves_batch_axis_in_every_head_and_does_not_modify_source():
    onnx, original = graph_fixture()
    serialized = original.SerializeToString()
    converted = prepare.convert_graph(original)
    assert original.SerializeToString() == serialized
    assert converted.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"
    assert [
        dimension.dim_param for dimension in converted.graph.input[0].type.tensor_type.shape.dim[2:]
    ] == ["image_height", "image_width"]
    for node in converted.graph.node:
        if node.op_type == "Transpose":
            assert list(node.attribute[0].ints) == [0, 2, 3, 1]
    for tensor in converted.graph.initializer:
        assert onnx.numpy_helper.to_array(tensor).tolist()[:2] == [0, -1]
    assert all(len(output.type.tensor_type.shape.dim) == 3 for output in converted.graph.output)


def test_conversion_rejects_unknown_transpose_instead_of_relabeling_batch():
    _, original = graph_fixture()
    original.graph.node[0].attribute[0].ints[:] = [0, 2, 3, 1]
    with pytest.raises(ValueError, match="H,W,B,C"):
        prepare.convert_graph(original)


def test_conversion_rejects_a_missing_head():
    _, original = graph_fixture()
    del original.graph.output[-1]
    with pytest.raises(ValueError, match="nine-output"):
        prepare.convert_graph(original)
