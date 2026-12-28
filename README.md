# ndev-apoc

Train pixel and object classifiers from a few painted labels in [napari](https://napari.org), then apply them to a folder of images. It wraps [APOC](https://github.com/haesleinhuepf/apoc) (accelerated pixel and object classification) by Robert Haase.

It adds one widget, **APOC Widget**, and is part of the [ndev-kit](https://ndev-kit.github.io). Installing [napari-ndev](https://github.com/ndev-kit/napari-ndev) gives you this together with the rest of the kit.

## Installation

```bash
pip install "ndev-apoc[all]"
```

`[all]` includes napari with its default Qt backend; leave it out if you already have one. You also need a device that supports OpenCL.

## History

This was the APOC widget of napari-ndev up to version 0.12.

## License

BSD-3-Clause
