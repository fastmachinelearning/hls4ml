import yaml

_LIST_OPERATORS = ('in', 'not_in')
_ATTRIBUTE_OPERATORS = ('equal_to', 'not_equal_to')


def _same(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return a == b


class _UniqueKeyLoader(getattr(yaml, 'CSafeLoader', yaml.SafeLoader)):
    """YAML loader that rejects a key repeated in the same mapping, which the default loader silently overwrites."""

    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in keys:
                raise ValueError(f'line {key_node.start_mark.line + 1}: "{key}" is repeated')
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


class Condition:
    """One condition of a limitation: the value named ``value_name`` compared with ``operand``.

    ``in`` and ``not_in`` compare the value with a list of values, ``equal_to`` and ``not_equal_to`` with the value of
    another attribute of the same layer. Text values are compared without regard to case. A condition on a value that
    is not set does not hold.

    Args:
        value_name (str): Name of the value the condition reads.
        operator (str): One of ``in``, ``not_in``, ``equal_to`` and ``not_equal_to``.
        operand (list or str): The list of values, or the name of the other attribute.
    """

    def __init__(self, value_name, operator, operand):
        self.value_name = value_name
        self.operator = operator
        self.operand = operand

    def holds(self, lookup):
        """Whether the condition holds.

        Args:
            lookup (callable): Returns the value of a name, or ``None`` if the value is not set.

        Returns:
            bool: ``True`` if the condition holds.
        """

        value = lookup(self.value_name)
        if value is None:
            return False
        if self.operator in _LIST_OPERATORS:
            found = any(_same(value, item) for item in self.operand)
            return found if self.operator == 'in' else not found
        other = lookup(self.operand)
        if other is None:
            return False
        equal = _same(value, other)
        return equal if self.operator == 'equal_to' else not equal

    @property
    def value_names(self):
        """The names of the values the condition reads."""
        if self.operator in _LIST_OPERATORS:
            return [self.value_name]
        return [self.value_name, self.operand]

    def __str__(self):
        return f'{self.value_name} {self.operator.replace("_", " ")} {self.operand}'


class Limitation:
    """A case a backend does not support. It applies when all of its conditions hold.

    Args:
        name (str): Name of the limitation, unique within its layer or within the model section.
        description (str): What is not supported, for the error message.
        conditions (list): The ``Condition`` instances that must all hold.
    """

    def __init__(self, name, description, conditions):
        self.name = name
        self.description = description
        self.conditions = conditions

    @classmethod
    def from_dict(cls, name, data, where):
        """Create a limitation from its entry in a supported features file.

        Args:
            name (str): Name of the limitation.
            data (dict): The entry, with ``description`` and ``when``.
            where (str): Location of the entry, for error messages.

        Raises:
            ValueError: If the entry does not follow the format.

        Returns:
            Limitation: The limitation.
        """

        if not isinstance(data, dict):
            raise ValueError(f'{where}: expected "description" and "when"')
        unknown = set(data) - {'description', 'when'}
        if unknown:
            raise ValueError(f'{where}: unknown key(s) {", ".join(sorted(unknown))}; use "description" and "when"')
        if not isinstance(data.get('description'), str):
            raise ValueError(f'{where}: "description" must be text')
        when = data.get('when')
        if not isinstance(when, dict) or len(when) == 0:
            raise ValueError(f'{where}: "when" must list at least one condition')

        conditions = []
        for value_name, tests in when.items():
            if not isinstance(tests, dict) or len(tests) == 0:
                raise ValueError(f'{where}: the condition on "{value_name}" must name an operator')
            for operator, operand in tests.items():
                if operator in _LIST_OPERATORS:
                    if not isinstance(operand, list):
                        raise ValueError(f'{where}: "{operator}" of "{value_name}" must be a list')
                elif operator in _ATTRIBUTE_OPERATORS:
                    if not isinstance(operand, str):
                        raise ValueError(f'{where}: "{operator}" of "{value_name}" must name an attribute')
                else:
                    raise ValueError(
                        f'{where}: unknown operator "{operator}" on "{value_name}"; use one of '
                        + ', '.join(_LIST_OPERATORS + _ATTRIBUTE_OPERATORS)
                    )
                conditions.append(Condition(value_name, operator, operand))

        return cls(name, data['description'], conditions)

    def applies(self, lookup):
        """Whether the limitation applies, that is, whether all of its conditions hold.

        Args:
            lookup (callable): Returns the value of a name, or ``None`` if the value is not set.

        Returns:
            bool: ``True`` if the limitation applies.
        """

        return all(condition.holds(lookup) for condition in self.conditions)

    def explain(self, lookup):
        """Describe the conditions of the limitation and the values they read.

        Args:
            lookup (callable): Returns the value of a name, or ``None`` if the value is not set.

        Returns:
            str: The conditions joined with "and", followed by the values.
        """

        names = list(dict.fromkeys(name for condition in self.conditions for name in condition.value_names))
        values = ', '.join(f'{name}={lookup(name)!r}' for name in names)
        return ' and '.join(str(condition) for condition in self.conditions) + f' (got {values})'


class SupportedFeatures:
    """The layers a backend supports and the limitations of each, with the limitations that apply to the whole model.

    A layer without an entry is not supported at all. A layer with an entry but no limitations is fully supported.
    Layers are identified by the name of their class, so a subclass needs its own entry.
    """

    def __init__(self):
        self.model = {}
        self.layers = {}

    @classmethod
    def from_file(cls, path):
        """Load the supported features from a YAML file with a ``layers`` section, a ``model`` section, or both.

        Args:
            path (str or Path): Path to the file.

        Raises:
            ValueError: If the file does not follow the format.

        Returns:
            SupportedFeatures: The supported features.
        """

        with open(path) as f:
            try:
                data = yaml.load(f, Loader=_UniqueKeyLoader)
            except ValueError as e:
                raise ValueError(f'{path}: {e}') from e
        return cls.from_dict(data, str(path))

    @classmethod
    def from_dict(cls, data, source='supported features'):
        """Create the supported features from the content of a supported features file.

        Args:
            data (dict): The content, with a ``layers`` section, a ``model`` section, or both.
            source (str, optional): Where the content comes from, for error messages.

        Raises:
            ValueError: If the content does not follow the format.

        Returns:
            SupportedFeatures: The supported features.
        """

        if not isinstance(data, dict) or not data:
            raise ValueError(f'{source}: expected a "layers" section, a "model" section, or both')
        unknown = set(data) - {'model', 'layers'}
        if unknown:
            raise ValueError(f'{source}: unknown section(s) {", ".join(sorted(unknown))}; use "model" and "layers"')

        features = cls()
        for name, entry in (data.get('model') or {}).items():
            features.model[name] = Limitation.from_dict(name, entry, f'{source}: model.{name}')
        for layer, entries in (data.get('layers') or {}).items():
            features.add_layer(layer, entries, source)
        return features

    def add_limitations(self, other, source='supported features'):
        """Add the limitations and layers of other supported features. The limitations of a layer that already has an
        entry are added to the entry, so this can narrow what is supported but not widen it, except by adding layers.

        Args:
            other (SupportedFeatures): The supported features to add.
            source (str, optional): Where they come from, for error messages.

        Raises:
            ValueError: If a limitation has the name of one that is already there.
        """

        self._add_to_entry(self.model, other.model, f'{source}: model')
        for layer, limitations in other.layers.items():
            self._add_to_entry(self.layers.setdefault(layer, {}), limitations, f'{source}: layers.{layer}')

    def add_layer(self, layer, limitations=None, source='supported features'):
        """Mark a layer as supported. If the layer already has an entry, add the limitations to it.

        Args:
            layer (str or type): The layer class, or its name.
            limitations (dict, optional): The limitations of the layer, in the form of a layer entry of a supported
                features file: each key names a limitation and holds its ``description`` and ``when``. Defaults to
                ``None``, meaning the layer is fully supported, or keeps the limitations it has.
            source (str, optional): Where the entry comes from, for error messages.

        Raises:
            ValueError: If the layer already has a limitation of the same name, or a limitation does not follow the
                format.
        """

        layer = self._layer_name(layer)
        where = f'{source}: layers.{layer}'
        limitations = {
            name: Limitation.from_dict(name, entry, f'{where}.{name}') for name, entry in (limitations or {}).items()
        }
        self._add_to_entry(self.layers.setdefault(layer, {}), limitations, where)

    def _add_to_entry(self, entry, limitations, where):
        repeated = [name for name in limitations if name in entry]
        if repeated:
            raise ValueError(f'{where}.{repeated[0]} is already a limitation')
        entry.update(limitations)

    def get_limitations(self, layer):
        """Return the limitations of a supported layer.

        Args:
            layer (str or type): The layer class, or its name.

        Returns:
            list: The ``Limitation`` instances, empty if the layer is fully supported.
        """

        return list(self.layers[self._layer_name(layer)].values())

    def _layer_name(self, layer):
        return layer if isinstance(layer, str) else layer.__name__

    def __contains__(self, layer):
        return self._layer_name(layer) in self.layers

    def __iter__(self):
        yield from self.layers
