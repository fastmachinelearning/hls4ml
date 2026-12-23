import ast
import itertools
import os
from pathlib import Path

import yaml

"""
Create a Gitlab CI yml file with a separate entry for each test_* file
in the pytests directory to parallelise the CI jobs.
"""

template = """
pytest.{}:
  extends: {}
  variables:
    PYTESTFILE: {}
    EXAMPLEMODEL: {}
    COYOTE: {}
    VIVADO_VERSION: "2020.1"
    VITIS_VERSION: "2024.1"
    RUN_SYNTHESIS: "true"
"""

template_keras3_backend = (
    template
    + """
    KERAS_BACKEND: {}
"""
)

n_test_files_per_yml = int(os.environ.get('N_TESTS_PER_YAML', 4))

# Blacklisted tests will be skipped
BLACKLIST = {'test_reduction'}

# Long-running tests will not be bundled with other tests
LONGLIST = {'test_hgq_layers', 'test_hgq_players', 'test_qkeras', 'test_pytorch_api', 'test_altera_external_parameters'}
KERAS3_LIST = {
    'test_keras_v3_api',
    'test_hgq2_1bit',
    'test_hgq2_mha',
    'test_hgq2_softmax',
    'test_hgq2_unary_lut',
    'test_da_custom_layer',
    'test_einsum_dense',
    'test_qeinsum',
    'test_multiout_onnx',
    'test_keras_v3_profiling',
    'test_sparsepixels',
    'test_conv_transpose',
    'test_garnet',
    'test_keras_nested_model',
    'test_time_distributed',
}
QKERAS3_LIST = {'test_qkerasV3'}
KERAS3_BACKEND_SPECIFIC_LIST = {
    'test_pquant_keras': 'tensorflow',
    'test_pquant_pytorch': 'torch',
}

# Test files to split by individual test cases
# Value = chunk size per CI job
SPLIT_BY_TEST_CASE = {
    'test_keras_api': 1,
    'test_qkerasV3': 10,
}


def collect_test_functions_from_ast(test_file):
    """Collect all test function names using AST parsing (no imports)."""
    with open(test_file, encoding='utf-8') as f:
        tree = ast.parse(f.read(), filename=str(test_file))

    test_funcs = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith('test'):
            test_funcs.append(f'{test_file}::{node.name}')
    return test_funcs


def batched(iterable, batch_size):
    it = iter(iterable)
    while batch := list(itertools.islice(it, batch_size)):
        yield batch


def path_to_name(test_path):
    path = Path(test_path)
    name = path.stem.replace('test_', '')
    return name


def uses_example_model(test_filename):
    with open(test_filename) as f:
        content = f.read()
        return 'example-models' in content


def uses_coyote(test_filename):
    with open(test_filename) as f:
        content = f.read()
        return 'Coyote' in content


def generate_test_yaml(test_root='.'):
    test_root = Path(test_root)
    test_paths = [
        path
        for path in test_root.glob('**/test_*.py')
        if path.stem
        not in (
            BLACKLIST
            | LONGLIST
            | set(SPLIT_BY_TEST_CASE.keys())
            | KERAS3_LIST
            | set(KERAS3_BACKEND_SPECIFIC_LIST.keys() | QKERAS3_LIST)
        )
    ]
    need_example_models = [uses_example_model(path) for path in test_paths]
    need_coyote = [uses_coyote(path) for path in test_paths]

    idxs = list(range(len(need_example_models)))
    idxs = sorted(idxs, key=lambda i: f'{need_example_models[i]}_{path_to_name(test_paths[i])}')

    yml = None
    for batch_idxs in batched(idxs, n_test_files_per_yml):
        batch_paths: list[Path] = [test_paths[i] for i in batch_idxs]
        names = [path_to_name(path) for path in batch_paths]
        name = '+'.join(names)
        test_files = ' '.join([str(path.relative_to(test_root)) for path in batch_paths])
        batch_need_example_model = int(any([need_example_models[i] for i in batch_idxs]))
        batch_need_coyote = int(any([need_coyote[i] for i in batch_idxs]))
        diff_yml = yaml.safe_load(template.format(name, '.pytest', test_files, batch_need_example_model, batch_need_coyote))
        if yml is None:
            yml = diff_yml
        else:
            yml.update(diff_yml)

    test_paths = [path for path in test_root.glob('**/test_*.py') if path.stem in LONGLIST]
    for path in test_paths:
        name = path.stem.replace('test_', '')
        test_file = str(path.relative_to(test_root))
        needs_examples = uses_example_model(path)
        needs_coyote = uses_coyote(path)
        diff_yml = yaml.safe_load(template.format(name, '.pytest', test_file, int(needs_examples), int(needs_coyote)))
        yml.update(diff_yml)

    test_paths = [path for path in test_root.glob('**/test_*.py') if path.stem in SPLIT_BY_TEST_CASE]
    for path in test_paths:
        stem = path.stem
        name_base = stem.replace('test_', '')
        test_file = str(path.relative_to(test_root))
        test_ids = collect_test_functions_from_ast(test_file)
        chunk_size = SPLIT_BY_TEST_CASE[stem]
        needs_examples = uses_example_model(path)
        needs_coyote = uses_coyote(path)
        extends = '.pytest-qkeras-v3-only' if stem in QKERAS3_LIST else '.pytest'

        for i, batch in enumerate(batched(test_ids, chunk_size)):
            job_name = f'{name_base}_part{i}'
            test_file_args = ' '.join(batch).strip().replace('\n', ' ')
            diff_yml = yaml.safe_load(
                template.format(job_name, extends, test_file_args, int(needs_examples), int(needs_coyote))
            )
            if yml is None:
                yml = diff_yml
            else:
                yml.update(diff_yml)

    keras3_paths = [path for path in test_root.glob('**/test_*.py') if path.stem in KERAS3_LIST]
    keras3_need_examples = [uses_example_model(path) for path in keras3_paths]
    keras3_need_coyote = [uses_coyote(path) for path in keras3_paths]

    k3_idxs = list(range(len(keras3_need_examples)))
    k3_idxs = sorted(k3_idxs, key=lambda i: f'{keras3_need_examples[i]}_{path_to_name(keras3_paths[i])}')

    for batch_idxs in batched(k3_idxs, n_test_files_per_yml):
        batch_paths: list[Path] = [keras3_paths[i] for i in batch_idxs]
        names = [path_to_name(path) for path in batch_paths]
        name = 'keras3-' + '+'.join(names)
        test_files = ' '.join([str(path.relative_to(test_root)) for path in batch_paths])
        batch_need_example_model = int(any([keras3_need_examples[i] for i in batch_idxs]))
        batch_need_coyote = int(any([keras3_need_coyote[i] for i in batch_idxs]))
        diff_yml = yaml.safe_load(
            template.format(name, '.pytest-keras3-only', test_files, batch_need_example_model, batch_need_coyote)
        )
        yml.update(diff_yml)

    qkeras3_paths = [
        path for path in test_root.glob('**/test_*.py') if path.stem in QKERAS3_LIST - SPLIT_BY_TEST_CASE.keys()
    ]
    qkeras3_need_examples = [uses_example_model(path) for path in qkeras3_paths]
    qkeras3_need_coyote = [uses_coyote(path) for path in qkeras3_paths]

    qk3_idxs = list(range(len(qkeras3_need_examples)))
    qk3_idxs = sorted(qk3_idxs, key=lambda i: f'{qkeras3_need_examples[i]}_{path_to_name(qkeras3_paths[i])}')

    for batch_idxs in batched(qk3_idxs, n_test_files_per_yml):
        batch_paths: list[Path] = [qkeras3_paths[i] for i in batch_idxs]
        names = [path_to_name(path) for path in batch_paths]
        name = 'qkerasV3'
        test_files = ' '.join([str(path.relative_to(test_root)) for path in batch_paths])
        batch_need_example_model = int(any([qkeras3_need_examples[i] for i in batch_idxs]))
        batch_need_coyote = int(any([qkeras3_need_coyote[i] for i in batch_idxs]))
        diff_yml = yaml.safe_load(
            template.format(name, '.pytest-qkeras-v3-only', test_files, batch_need_example_model, batch_need_coyote)
        )
        yml.update(diff_yml)

    backend_specific_paths = [path for path in test_root.glob('**/test_*.py') if path.stem in KERAS3_BACKEND_SPECIFIC_LIST]
    for path in backend_specific_paths:
        name = path.stem.replace('test_', '')
        test_file = str(path.relative_to(test_root))
        needs_examples = uses_example_model(path)
        needs_coyote = uses_coyote(path)
        backend = KERAS3_BACKEND_SPECIFIC_LIST[path.stem]
        diff_yml = yaml.safe_load(
            template_keras3_backend.format(
                name, '.pytest-keras3-only', test_file, int(needs_examples), int(needs_coyote), backend
            )
        )
        yml.update(diff_yml)

    return yml


if __name__ == '__main__':
    yml = generate_test_yaml(Path(__file__).parent)
    with open('pytests.yml', 'w') as yamlfile:
        yaml.safe_dump(yml, yamlfile)
