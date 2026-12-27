import inspect
import os
import warnings
from pathlib import Path

from hls4ml.backends.supported_features import SupportedFeatures
from hls4ml.backends.template import Template
from hls4ml.model.flow import get_backend_flows, update_flow
from hls4ml.model.optimizer import (
    LayerOptimizerPass,
    extract_optimizers_from_object,
    extract_optimizers_from_path,
    get_backend_passes,
    get_optimizer,
    register_pass,
)


class Backend:
    def __init__(self, name):
        self.name = name
        self.custom_source = {}
        self.supported_features = self._load_supported_features()
        self._init_optimizers()

    def _load_supported_features(self, cls=None):
        """Load the features the backend supports from ``supported_features.yaml`` in the directory of the backend's
        own class. A backend class that supports the same cases as another, or fewer, can instead set
        ``supported_features_from`` to that class, to use its features. A file of its own is then added to them, and
        can only add limitations and layers. The setting is not inherited, and a backend does not use the file of the
        backend class it extends.

        Args:
            cls (type, optional): The backend class whose features to load. Defaults to the class of the backend.

        Raises:
            ValueError: If the file of a backend that sets ``supported_features_from`` repeats the name of a
                limitation it adds to.

        Returns:
            SupportedFeatures: The supported features, or ``None`` for a backend with neither the file nor the setting,
                which is not checked.
        """

        cls = cls or type(self)
        path = os.path.join(os.path.dirname(inspect.getfile(cls)), 'supported_features.yaml')
        if 'supported_features_from' in vars(cls):
            features = self._load_supported_features(cls.supported_features_from)
            if features is not None and os.path.isfile(path):
                features.add_limitations(SupportedFeatures.from_file(path), path)
            return features
        if not os.path.isfile(path):
            warnings.warn(
                f'The {self.name} backend has no supported features file, expected {path}, so models are not checked '
                f'against it. Add the file, or set supported_features_from in {cls.__name__} to the backend class whose '
                'features it should use. A backend with neither will not load in a future version',
                FutureWarning,
                stacklevel=2,
            )
            return None
        return SupportedFeatures.from_file(path)

    def _init_optimizers(self):
        optimizers = {}
        optimizers.update(self._init_class_optimizers())
        optimizers.update(self._init_file_optimizers())
        for opt_name, opt in optimizers.items():
            self.register_pass(opt_name, opt)

    def _init_class_optimizers(self):
        class_optimizers = extract_optimizers_from_object(self)
        return class_optimizers

    def _init_file_optimizers(self):
        file_optimizers = {}
        for cls in [*self.__class__.__bases__, self.__class__]:
            opt_path = os.path.dirname(inspect.getfile(cls)) + '/passes'
            module_path = cls.__module__[: cls.__module__.rfind('.')] + '.passes'
            cls_optimizers = extract_optimizers_from_path(opt_path, module_path, self)
            file_optimizers.update(cls_optimizers)
        return file_optimizers

    def _get_layer_initializers(self):
        all_initializers = {
            name: get_optimizer(name)
            for name in get_backend_passes(self.name)
            if isinstance(get_optimizer(name), LayerOptimizerPass)
        }

        # Sort through the initializers based on the base class (e.g., to apply 'Layer' optimizers before 'Dense')
        sorted_initializers = sorted(all_initializers.items(), key=lambda x: len(x[1].layer_class.mro()))

        # Return only the names of the initializers
        return [opt[0] for opt in sorted_initializers]

    def _get_layer_templates(self):
        return [name for name in get_backend_passes(self.name) if isinstance(get_optimizer(name), Template)]

    def create_initial_config(self, **kwargs):
        """Create the minimal conversion config for the backend.

        Subclasses should implement this method to provide the initial configuration for the conversion.
        """
        raise NotImplementedError

    def create_layer_class(self, layer_class):
        """Wrap the original layer class into the backend-specific layer class.

        Backends should extend base layer classes with new attributes and variables as needed. These new classes are then
        used within the model.

        Args:
            layer_class (class): Base class to extend
        """
        raise NotImplementedError

    def get_available_flows(self):
        """Returns the list of flows registered for this backend.

        Returns:
            list: The list of registered flows.
        """
        return get_backend_flows(self.name)

    def get_default_flow(self):
        """The name of the default flow of the backend.

        Default flow is used as the conversion target if the target flow has not been specified.
        """
        raise NotImplementedError

    def get_custom_source(self):
        """Returns the registered custom source files.

        Returns:
            dict: Custom source files. Keys represent destination paths, values are absolute paths to registered source
                files.
        """
        return self.custom_source

    def register_source(self, source_file, destination_dir='nnet_utils'):
        """Register custom source that is not part of the backend's templates.

        Args:
            source_file (str or Path): Absolute path to the source file.
            destination_dir (str, optional): The sub-directory of the output project to write the source file to.
                Defaults to 'nnet_utils'.

        Raises:
            Exception: If the source file is not a str or Path, or if the path is not absolute
        """
        if isinstance(source_file, str):
            if not os.path.isabs(source_file):
                raise Exception(f'Expected absolute path to custom source file, got: "{source_file}"')
            source_path = Path(source_file)
        elif isinstance(source_file, Path):
            source_path = source_file
        else:
            raise Exception(f'Expected string or Path, got: "{type(source_file)}"')

        self.custom_source[destination_dir + os.path.sep + source_path.name] = source_path

    def register_pass(self, name, opt_cls, flow=None):
        """Register an optimizer path for the backend.

        Note that user-provided optimizers registered without specifying any flow will not be invoked.

        Args:
            name (str): Name of the optimizer
            opt_cls (class): Optimizer class
            flow (str, list or tuple, optional): Existing flow(s) to add the optimizer to. Defaults to None.
        """
        opt_name = register_pass(name, opt_cls, backend=self.name)
        if flow is not None:
            if not isinstance(flow, (list, tuple)):
                flow = [flow]

            for f in flow:
                update_flow(f, add_optimizers=[opt_name])

    def register_feature(self, layer_class, templates=(), limitations=None):
        """Declare that the backend supports a layer, and register the templates that write the layer's code. For a
        layer the backend already supports, such as when adding another implementation of it, the templates are
        registered and the limitations are added to those the layer has.

        Example::

            backend.register_feature(
                HReverse,
                templates=[HReverseConfigTemplate, HReverseFunctionTemplate],
                limitations={
                    'io_stream': {
                        'description': 'streaming input and output (io_stream)',
                        'when': {'io_type': {'in': ['io_stream']}},
                    },
                },
            )

        Args:
            layer_class (class): The layer class.
            templates (list, optional): The template classes of the layer, such as its configuration template and its
                function call template. Defaults to no templates.
            limitations (dict, optional): The cases of the layer the backend does not support, in the form of a layer
                entry of a supported features file: each key names a limitation and holds its ``description`` and
                ``when``. Defaults to ``None``, meaning the layer is fully supported, or keeps the limitations it has.

        Raises:
            ValueError: If the layer already has a limitation of the same name, or a limitation does not follow the
                format.
        """

        if self.supported_features is not None:
            self.supported_features.add_layer(layer_class, limitations, f'register_feature on the {self.name} backend')
        for template_cls in templates:
            self._add_template(template_cls)

    def register_template(self, template_cls):
        """Register a template "optimizer", such as a function call template or a configuration template.

        Deprecated: use ``register_feature``, which also declares the layer as supported. The layers of the template
        that have no entry in the supported features of the backend are marked as fully supported.

        Args:
            template_cls (class): Template to register.
        """

        warnings.warn(
            'register_template is deprecated and will be removed in a future version, use register_feature instead',
            DeprecationWarning,
            stacklevel=2,
        )
        template = self._add_template(template_cls)
        for layer_class in template.layer_class:
            if self.supported_features is not None and layer_class not in self.supported_features:
                self.supported_features.add_layer(layer_class)

    def _add_template(self, template_cls):
        template = template_cls()
        register_pass(template.get_name(), template, backend=self.name)
        return template


backend_map = {}


def register_backend(name, backend_cls):
    """Create the backend instance and add it to the registry.

    Args:
        name (str): Name of the backend.
        backend_cls (class): Backend class to instantiate. Class must implement a constructor without parameters.

    Raises:
        Exception: If the backend has already been registered.
    """
    if name.lower() in backend_map:
        raise Exception(f'Backend {name} already registered')

    backend_map[name.lower()] = backend_cls()


def get_backend(name):
    if name.lower() == 'oneapi':
        raise Exception(
            'The oneAPI backend has been replaced by the Altera backend. '
            'Please switch to using the Altera HLS IP Gen compiler or use hls4ml version 1.3.0 or older.'
        )
    if name.lower() == 'vivado':
        raise Exception(
            "The Vivado backend has been removed. Use the Vitis backend instead (backend='Vitis'), "
            'or hls4ml version 1.4.0 or older.'
        )
    if name.lower() == 'vivadoaccelerator':
        raise Exception(
            'The VivadoAccelerator backend has been removed. Use the VitisUnified backend instead '
            "(backend='VitisUnified'), or hls4ml version 1.4.0 or older."
        )
    return backend_map[name.lower()]


def get_available_backends():
    return list(backend_map.keys())
