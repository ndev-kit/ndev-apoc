import os
import pathlib
import tempfile
from unittest.mock import Mock

import numpy as np
import pytest
from bioio.writers import OmeTiffWriter
from bioio_base.types import PhysicalPixelSizes
from ndevio import (
    nImage,
    write_layers_to_ome_tiff,
    write_layers_to_ome_zarr,
)

from ndev_apoc._apoc_container import (
    ApocContainer,
    _get_image_files,
    _read_labels,
    predict_on_file,
    train_on_file,
)


def test_update_channel_order(make_napari_viewer):
    viewer = make_napari_viewer()

    wdg = ApocContainer(viewer)
    wdg._image_channels.choices = ['C0', 'C1', 'C2', 'C3']
    wdg._image_channels.value = ['C1', 'C3']
    wdg._update_channel_order()
    assert (
        wdg._channel_order_label.value
        == "Selected Channel Order: ['C1', 'C3']"
    )


@pytest.fixture
def dummy_classifier_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        classifier_file_path = os.path.join(tmpdir, 'dummy_classifier.cl')
        with open(classifier_file_path, 'w') as f:
            f.write(
                'OpenCL RandomForestClassifier\n'
                'classifier_class_name = PixelClassifier\n'
                'num_ground_truth_dimensions = 2\n'
                'num_classes = 3\n'
                'max_depth = 5\n'
                'num_trees = 100\n'
                # "positive_class_identifier = 2\n"
            )
        yield classifier_file_path


def test_update_classifier_metadata(make_napari_viewer, dummy_classifier_file):
    viewer = make_napari_viewer()
    wdg = ApocContainer(viewer)

    num_widgets = len(viewer.window._dock_widgets)
    # This automatically calls wdg._update_classifier_metadata() because of
    # wdg ._classifier_file.changed.connect
    wdg._classifier_file.value = dummy_classifier_file

    # additional widget because of calling wdg._classifier_statistics_table()
    assert len(viewer.window._dock_widgets) == 1 + num_widgets
    assert wdg._classifier_type.value == 'PixelClassifier'
    # assert wdg._classifier_channels.value == "Trained on 3 Channels"
    assert wdg._max_depth.value == 5
    assert wdg._num_trees.value == 100
    assert wdg._positive_class_id.value == 2


image_2d = np.asarray([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 1, 1], [2, 2, 1, 1]])
shapes_2d = np.array([[0.25, 0.25], [0.25, 2.75], [2.75, 2.75], [2.75, 0.25]])
labels_2d = np.asarray(
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 2, 1, 0], [2, 2, 0, 0]]
)

image_4d = np.random.random((1, 1, 10, 10))
shapes_4d = [
    np.array([[0, 0, 1, 1], [0, 0, 1, 3], [0, 0, 5, 3], [0, 0, 5, 1]]),
    np.array([[0, 0, 5, 5], [0, 0, 5, 9], [0, 0, 9, 9], [0, 0, 9, 5]]),
]
labels_4d = np.array(
    [
        [
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
            ]
        ]
    ]
)


@pytest.fixture(
    params=[
        (image_2d, shapes_2d, labels_2d, 'YX'),
        (image_4d, shapes_4d, labels_4d, 'TZYX'),
    ]
)
def test_data(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def empty_classifier_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        classifier_file_path = os.path.join(tmpdir, 'empty_classifier.cl')
        with open(classifier_file_path, 'w') as f:
            f.write('')
        yield classifier_file_path


@pytest.mark.skip_ci
def test_image_train(
    make_napari_viewer, test_data, empty_classifier_file, qtbot
):
    viewer = make_napari_viewer()
    test_image, _, test_labels, _ = test_data
    viewer.add_image(test_image)
    viewer.add_labels(test_labels)

    wdg = ApocContainer(viewer)

    wdg._image_layers.value = [viewer.layers['test_image']]
    wdg._label_layer.value = viewer.layers['test_labels']
    wdg._classifier_type.value = 'ObjectSegmenter'
    wdg._continue_training.value = False
    wdg._classifier_file.value = empty_classifier_file
    wdg._positive_class_id.value = 2
    wdg._max_depth.value = 2
    wdg._num_trees.value = 50

    PDFS = wdg._PDFS
    wdg._predefined_features.value = PDFS.small_quick

    # image_train is now threaded, need to wait for completion
    wdg.image_train()
    with qtbot.waitSignal(wdg._train_worker.finished, timeout=30000):
        pass

    with open(empty_classifier_file) as f:
        result_classifier = f.read()

    assert (
        wdg._single_result_label.value
        == "Trained on ['test_image'] using test_labels"
    )
    # check classifier contents after wdg.image_train()
    assert 'ObjectSegmenter' in result_classifier
    assert 'num_trees = 50' in result_classifier


@pytest.fixture
def trained_classifier_file(
    make_napari_viewer,
    test_data,
    empty_classifier_file,
    qtbot,
):
    """Create a trained classifier file for use in predict tests."""
    viewer = make_napari_viewer()
    test_image, _, test_labels, _ = test_data
    viewer.add_image(test_image)
    viewer.add_labels(test_labels)

    wdg = ApocContainer(viewer)

    wdg._image_layers.value = [viewer.layers['test_image']]
    wdg._label_layer.value = viewer.layers['test_labels']
    wdg._classifier_type.value = 'ObjectSegmenter'
    wdg._continue_training.value = False
    wdg._classifier_file.value = empty_classifier_file
    wdg._positive_class_id.value = 2
    wdg._max_depth.value = 2
    wdg._num_trees.value = 50

    PDFS = wdg._PDFS
    wdg._predefined_features.value = PDFS.small_quick

    # image_train is now threaded, need to wait for completion
    wdg.image_train()
    with qtbot.waitSignal(wdg._train_worker.finished, timeout=30000):
        pass

    return empty_classifier_file


@pytest.mark.skip_ci
def test_image_predict(
    make_napari_viewer, test_data, trained_classifier_file, qtbot
):
    viewer = make_napari_viewer()
    test_image, _, _, _ = test_data
    viewer.add_image(test_image)

    wdg = ApocContainer(viewer)

    wdg._image_layers.value = [viewer.layers['test_image']]
    wdg._classifier_file.value = trained_classifier_file

    # image_predict is now threaded, need to wait for completion
    wdg.image_predict()
    with qtbot.waitSignal(wdg._predict_worker.finished, timeout=30000):
        pass

    expected_layer_name = "empty_classifier :: ['test_image']"

    assert wdg._single_result_label.value == "Predicted ['test_image']"
    assert wdg._viewer.layers[expected_layer_name].visible
    # Result is now added directly to viewer layers (no return value)
    assert np.asarray(wdg._viewer.layers[expected_layer_name].data).any()


@pytest.mark.skip_ci
# def test_batch_predict_normal_operation(make_napari_viewer, tmp_path):
def test_batch_predict_normal_operation(tmp_path, qtbot):
    image_directory = pathlib.Path('tests/resources/Apoc/Images')
    num_files = len(list(image_directory.glob('*.tiff')))
    output_directory = tmp_path / 'output'
    output_directory.mkdir()

    classifier = pathlib.Path(
        'tests/resources/Apoc/Classifiers/newlabels_pixel_classifier.cl'
    )

    # Create an instance of ApocContainer
    # container = ApocContainer(make_napari_viewer())
    container = ApocContainer()
    container._image_directory.value = image_directory
    container._output_directory.value = output_directory
    # container._image_channels.value = ["IBA1"] # images need fixed
    container._image_channels.value = ['Labels']
    container._classifier_file.value = classifier

    container.batch_predict()

    # Wait for threaded batch to complete
    qtbot.waitUntil(
        lambda: not container._batch_runner.is_running, timeout=60000
    )

    # Check if the loop completes without exceptions
    assert container._progress_bar.value == num_files
    assert container._progress_bar.label == f'Predicted {num_files} Images'


def test_update_metadata_from_file(tmp_path):
    OmeTiffWriter.save(
        np.zeros((3, 4, 5), dtype=np.uint16),
        tmp_path / 'image.tiff',
        dim_order='CYX',
        channel_names=['C0', 'C1', 'C2'],
    )
    (tmp_path / 'a_note.txt').write_text('not an image')

    wdg = ApocContainer()
    # This calls wdg._update_metadata_from_file()
    wdg._image_directory.value = tmp_path

    assert list(wdg._image_channels.choices) == ['C0', 'C1', 'C2']


def test_get_image_files(tmp_path):
    for name in ('image10.tif', 'image2.png', 'notes.txt', 'run.log.txt'):
        (tmp_path / name).touch()

    files = _get_image_files(tmp_path)

    assert [file.name for file in files] == ['image2.png', 'image10.tif']


def test_get_image_files_without_images(tmp_path):
    (tmp_path / 'notes.txt').touch()

    assert _get_image_files(tmp_path) == []
    assert _get_image_files(tmp_path / 'notes.txt') == []
    assert _get_image_files(None) == []
    with pytest.raises(FileNotFoundError):
        _get_image_files(tmp_path / 'missing')


def test_batch_train_missing_label_directory_keeps_classifier(
    tmp_path, dummy_classifier_file
):
    wdg = ApocContainer()
    wdg._classifier_file.value = dummy_classifier_file
    wdg._continue_training.value = False
    wdg._label_directory.value = tmp_path / 'missing'
    before = pathlib.Path(dummy_classifier_file).read_text()

    with pytest.raises(FileNotFoundError, match='missing'):
        wdg.batch_train()

    assert pathlib.Path(dummy_classifier_file).read_text() == before


@pytest.mark.skip_ci
def test_batch_predict_exception_logging(tmp_path, qtbot):
    image_directory = pathlib.Path('tests/resources/Apoc/Images')

    num_files = len(list(image_directory.glob('*.tiff')))
    output_directory = tmp_path / 'output'
    output_directory.mkdir()

    # Create an instance of ApocContainer
    container = ApocContainer()
    container._image_directory.value = image_directory
    container._output_directory.value = output_directory
    # container._image_channels.value = ["IBA1"] # fix these images
    container._image_channels.value = ['Labels']

    # Create a custom exception class
    class CustomException(Exception):
        pass

    # Mock the custom_classifier.predict() method to raise the custom exception
    class MockClassifier:
        def predict(self, image):
            raise CustomException('Test exception')

    container._get_prediction_classifier_instance = lambda: MockClassifier()

    # Call the batch_predict() method
    container.batch_predict()

    # Wait for threaded batch to complete
    qtbot.waitUntil(
        lambda: not container._batch_runner.is_running, timeout=60000
    )

    # Check if error count is reflected in progress bar (2 files, both failed)
    assert 'Errors' in container._progress_bar.label
    assert f'{num_files} Errors' in container._progress_bar.label


def test_batch_train_button_toggle(qtbot):
    """Test that train button toggles between Train and Cancel states."""
    container = ApocContainer()

    # Initial state should be 'Train'
    assert container._batch_train_button.text == 'Train'

    # Set to running state
    container._set_train_button_state(running=True)
    assert container._batch_train_button.text == 'Cancel'

    # Set back to not running
    container._set_train_button_state(running=False)
    assert container._batch_train_button.text == 'Train'


def test_batch_predict_button_toggle(qtbot):
    """Test that predict button toggles between Predict and Cancel states."""
    container = ApocContainer()

    # Initial state should be 'Predict'
    assert container._batch_predict_button.text == 'Predict'

    # Set to running state
    container._set_predict_button_state(running=True)
    assert container._batch_predict_button.text == 'Cancel'

    # Set back to not running
    container._set_predict_button_state(running=False)
    assert container._batch_predict_button.text == 'Predict'


def test_batch_error_callback(qtbot):
    """Test that error callback updates progress bar label."""
    from unittest.mock import MagicMock

    from nbatch import BatchContext

    container = ApocContainer()

    # Create a mock context with a file item
    mock_item = MagicMock()
    mock_item.name = 'bad_file.tiff'
    ctx = MagicMock(spec=BatchContext)
    ctx.item = mock_item

    test_exception = ValueError('Test error message')

    container._on_batch_error(ctx, test_exception)

    # Verify progress bar label was updated with error info
    assert 'Error on bad_file.tiff' in container._progress_bar.label
    assert 'Test error message' in container._progress_bar.label


@pytest.mark.parametrize(
    ('max_id', 'expected'),
    [
        (255, np.uint16),
        (2**15, np.uint16),
        (2**16 - 1, np.uint16),
        (2**16, np.int32),
        (2**31, np.uint32),
    ],
)
def test_predict_on_file_keeps_large_label_ids(tmp_path, max_id, expected):
    image = np.zeros((1, 1, 1, 4, 5), dtype=np.uint16)
    image_file = tmp_path / 'image.tiff'
    OmeTiffWriter.save(image, image_file, dim_order='TCZYX')
    labels = np.zeros((4, 5), dtype=np.uint32)
    labels[1, 1] = 1
    labels[2, 3] = max_id
    classifier = Mock()
    classifier.predict.return_value = labels
    output_directory = tmp_path / 'output'
    output_directory.mkdir()

    predict_on_file(image_file, output_directory, [0], classifier)

    saved = nImage(output_directory / 'image.tiff').data
    assert saved.dtype == expected
    np.testing.assert_array_equal(np.squeeze(saved), labels)


def test_predict_on_file_opens_as_labels(tmp_path):
    image_file = tmp_path / 'image.tiff'
    OmeTiffWriter.save(
        np.zeros((3, 2, 4, 5), dtype=np.uint16),
        image_file,
        dim_order='ZCYX',
        physical_pixel_sizes=PhysicalPixelSizes(2.0, 0.5, 0.25),
    )
    classifier = Mock()
    classifier.predict.return_value = np.ones((3, 4, 5), dtype=np.uint32)
    output_directory = tmp_path / 'output'
    output_directory.mkdir()

    # the second run replaces the first one's file
    for _ in range(2):
        predict_on_file(image_file, output_directory, [0], classifier)

    saved = nImage(output_directory / 'image.tiff')
    assert saved.channel_names == ['Labels']
    (((data,), attrs, layer_type),) = saved.get_layer_data_tuples()
    assert layer_type == 'labels'
    assert data.shape == (3, 4, 5)
    assert attrs['scale'] == (2.0, 0.5, 0.25)
    assert attrs['units'] == ('micrometer',) * 3


@pytest.fixture
def zarr_image(tmp_path):
    path = tmp_path / 'images' / 'cells.ome.zarr'
    attrs = {
        'name': 'dna',
        'axis_labels': ('Y', 'X'),
        'scale': (0.5, 0.25),
        'units': ('micrometer', 'micrometer'),
    }
    data = np.arange(20, dtype=np.uint16).reshape(4, 5)
    write_layers_to_ome_zarr(path, [(data, attrs, 'image')])
    return path


def test_predict_on_ome_zarr(tmp_path, zarr_image):
    assert _get_image_files(zarr_image.parent) == [zarr_image]
    classifier = Mock()
    classifier.predict.return_value = np.ones((4, 5), dtype=np.uint32)
    output_directory = tmp_path / 'output'
    output_directory.mkdir()

    for _ in range(2):
        predict_on_file(zarr_image, output_directory, [0], classifier, True)

    saved = nImage(output_directory / 'cells.ome.zarr')
    ((_, attrs, layer_type),) = saved.get_layer_data_tuples()
    assert layer_type == 'labels'
    assert attrs['scale'] == (0.5, 0.25)


def test_predict_never_replaces_the_image(zarr_image):
    classifier = Mock()
    classifier.predict.return_value = np.ones((4, 5), dtype=np.uint32)

    with pytest.raises(FileExistsError, match='another folder'):
        predict_on_file(zarr_image, zarr_image.parent, [0], classifier, True)
    classifier.predict.assert_not_called()

    ((_, _, layer_type),) = nImage(zarr_image).get_layer_data_tuples()
    assert layer_type == 'image'


def test_save_as_zarr_follows_the_images(tmp_path, zarr_image):
    wdg = ApocContainer()
    wdg._image_directory.value = zarr_image.parent
    assert wdg._save_as_zarr.value
    other = tmp_path / 'tiff'
    other.mkdir()
    OmeTiffWriter.save(np.zeros((4, 5), np.uint16), other / 'a.tiff')
    wdg._image_directory.value = other
    assert not wdg._save_as_zarr.value


def test_warns_about_other_scenes(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(
        'ndev_apoc._apoc_container.batch_warning', messages.append
    )
    image_file = tmp_path / 'scenes.ome.tiff'
    scene = np.zeros((1, 1, 1, 4, 5), dtype=np.uint16)
    OmeTiffWriter.save([scene, scene], image_file)
    classifier = Mock()
    classifier.predict.return_value = np.ones((4, 5), dtype=np.uint32)
    output_directory = tmp_path / 'output'
    output_directory.mkdir()

    predict_on_file(image_file, output_directory, [0], classifier)

    assert messages == ['only the first of 2 scenes was processed.']


@pytest.fixture(params=[write_layers_to_ome_tiff, write_layers_to_ome_zarr])
def results(request, tmp_path):
    """A folder with an image, and a result with a blur and two labels."""
    attrs = {
        'axis_labels': ('Y', 'X'),
        'scale': (1.0, 1.0),
        'units': ('micrometer', 'micrometer'),
    }
    image = np.ones((4, 5), np.uint16)
    OmeTiffWriter.save(image, tmp_path / 'cells.tif', dim_order='YX')
    is_zarr = request.param is write_layers_to_ome_zarr
    folder = tmp_path / 'results'
    folder.mkdir()
    request.param(
        folder / ('cells.ome.zarr' if is_zarr else 'cells.tiff'),
        [
            (image * 9, {'name': 'blur', **attrs}, 'image'),
            (
                np.full((4, 5), 1, np.int32),
                {'name': 'soma', **attrs},
                'labels',
            ),
            (
                np.full((4, 5), 2, np.int32),
                {'name': 'nuclei', **attrs},
                'labels',
            ),
        ],
    )
    return folder


def test_train_on_the_chosen_labels(results):
    classifier = Mock()
    image_file = results.parent / 'cells.tif'

    train_on_file(
        image_file, image_file.parent, results, [0], 'nuclei', classifier, ''
    )

    truth = classifier.train.call_args.kwargs['ground_truth']
    np.testing.assert_array_equal(truth, np.full((4, 5), 2))
    with pytest.raises(ValueError, match='No labels axons, only soma, nuclei'):
        train_on_file(
            image_file,
            image_file.parent,
            results,
            [0],
            'axons',
            classifier,
            '',
        )


def test_label_choices(results, dummy_classifier_file):
    wdg = ApocContainer()
    wdg._classifier_file.value = dummy_classifier_file
    wdg._continue_training.value = False
    before = pathlib.Path(dummy_classifier_file).read_text()
    wdg._label_directory.value = results
    assert [c for c in wdg._label_name.choices if c] == ['soma', 'nuclei']
    assert wdg._label_name.value is None
    wdg._image_directory.value = results.parent
    with pytest.raises(ValueError, match='Choose the labels'):
        wdg.batch_train()
    assert pathlib.Path(dummy_classifier_file).read_text() == before


def test_labels_without_a_type(tmp_path):
    """Labels saved by other software: one channel, without a name."""
    labels = np.full((4, 5), 3, np.uint16)
    for folder in ('images', 'labels'):
        (tmp_path / folder).mkdir()
        OmeTiffWriter.save(labels, tmp_path / folder / 'a.tiff')
    wdg = ApocContainer()
    wdg._label_directory.value = tmp_path / 'labels'
    assert wdg._label_name.value is not None
    classifier = Mock()
    train_on_file(
        tmp_path / 'images' / 'a.tiff',
        tmp_path / 'images',
        tmp_path / 'labels',
        [0],
        wdg._label_name.value,
        classifier,
        '',
    )
    truth = classifier.train.call_args.kwargs['ground_truth']
    np.testing.assert_array_equal(truth, labels)


def test_directory_without_images(tmp_path, zarr_image, monkeypatch):
    messages = []
    monkeypatch.setattr(
        'napari.utils.notifications.show_warning', messages.append
    )
    empty = tmp_path / 'empty'
    empty.mkdir()
    wdg = ApocContainer()
    wdg._image_directory.value = zarr_image.parent
    assert messages == []

    wdg._image_directory.value = empty
    assert list(wdg._image_channels.choices) == []
    wdg._label_directory.value = empty
    assert wdg._label_name.value is None
    assert messages == [f'No images found in {empty}.'] * 2


def test_train_on_the_chosen_channel(tmp_path):
    """Labels saved by other software, as one of several channels."""
    data = np.stack([np.full((4, 5), i, np.uint16) for i in (1, 2)])
    image_file = tmp_path / 'a.ome.tiff'
    OmeTiffWriter.save(
        [data, data],  # two scenes
        image_file,
        dim_order='CYX',
        channel_names=[['dna', 'mask']] * 2,
    )
    classifier = Mock()
    with pytest.MonkeyPatch.context() as patch:
        messages = []
        patch.setattr(
            'ndev_apoc._apoc_container.batch_warning', messages.append
        )
        train_on_file(
            image_file, tmp_path, tmp_path, [0], 'mask', classifier, ''
        )
    truth = classifier.train.call_args.kwargs['ground_truth']
    np.testing.assert_array_equal(truth, data[1])
    assert messages == ['only the first of 2 scenes was processed.']


@pytest.mark.parametrize('operation', ['train', 'predict'])
def test_completion_mentions_warnings(operation):
    wdg = ApocContainer()
    wdg._progress_bar.max = 2
    for count, ending in ((0, '2 Images'), (1, 'with warnings, see the log')):
        wdg._batch_runner = Mock(error_count=0, warning_count=count)
        wdg._current_batch_operation = operation
        wdg._on_batch_complete()
        assert wdg._progress_bar.label.endswith(ending)


def test_batch_operations_pass_the_choices(
    results, dummy_classifier_file, monkeypatch
):
    """The widget's choices reach the batch functions, without a GPU."""
    monkeypatch.setattr(
        'pyclesperanto.wait_for_kernel_to_finish', Mock(), raising=False
    )
    wdg = ApocContainer()
    wdg._batch_runner = Mock()
    wdg._classifier_file.value = dummy_classifier_file
    wdg._image_directory.value = results.parent
    wdg._label_directory.value = results
    wdg._output_directory.value = results.parent
    wdg._label_name.value = 'nuclei'
    wdg._save_as_zarr.value = True

    wdg.batch_train()
    call = wdg._batch_runner.run.call_args.kwargs
    assert call['func'] is train_on_file
    assert call['label_name'] == 'nuclei'

    wdg.batch_predict()
    call = wdg._batch_runner.run.call_args.kwargs
    assert call['func'] is predict_on_file
    assert call['save_as_zarr'] is True


def test_read_labels_of_unnamed_channels():
    """Such a channel can be called after its file, so names differ."""
    img = Mock(channel_names=['Channel:b:0'])
    img.get_layer_data_tuples.return_value = []
    img.get_image_data.return_value = np.ones((1, 1, 1, 4, 5))
    assert _read_labels(img, 'Channel:a:0').shape == (4, 5)

    with pytest.raises(ValueError, match='No labels soma'):
        _read_labels(img, 'soma')
