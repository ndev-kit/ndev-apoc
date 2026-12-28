from npe2 import PluginManifest

import ndev_apoc


def test_widget_is_public():
    """napari-ndev builds its app from this name."""
    from ndev_apoc import ApocContainer

    assert ApocContainer.__name__ == 'ApocContainer'


def test_manifest_points_at_the_public_widget():
    manifest = PluginManifest.from_distribution('ndev-apoc')
    (command,) = manifest.contributions.commands

    assert command.python_name == 'ndev_apoc:ApocContainer'
    assert ndev_apoc.ApocContainer is not None
