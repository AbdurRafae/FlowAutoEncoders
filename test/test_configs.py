
import pytest
from lightning_trainable.launcher.utils import parse_config_dict


config_files_collection = [
    # full-dim models
    ['./configs/full_dim/dw4.yaml'],
    ['./configs/full_dim/lj13.yaml'],
    ['./configs/full_dim/lj55.yaml'],
    ['./configs/full_dim/qm9.yaml'],

    # bottleneck models
    ## tabular
    ['./configs/bottle_neck/tabular/tabular.yaml', './configs/bottle_neck/tabular/tabular-gas.yaml'],
    ['./configs/bottle_neck/tabular/tabular.yaml', './configs/bottle_neck/tabular/tabular-hepmass.yaml'],
    ['./configs/bottle_neck/tabular/tabular.yaml', './configs/bottle_neck/tabular/tabular-miniboone.yaml'],
    ['./configs/bottle_neck/tabular/tabular.yaml', './configs/bottle_neck/tabular/tabular-power.yaml'],

    ## pythae
    ['./configs/bottle_neck/pythae/celeba_convnet.yaml'],
    ['./configs/bottle_neck/pythae/celeba_resnet.yaml'],
    ['./configs/bottle_neck/pythae/cifar_convnet.yaml'],
    ['./configs/bottle_neck/pythae/cifar_resnet.yaml'],
    ['./configs/bottle_neck/pythae/mnist_convnet.yaml'],
    ['./configs/bottle_neck/pythae/mnist_resnet.yaml'],

    ## injective
    ['./configs/bottle_neck/injective/celeba_fif_convnet.yaml']

]


@pytest.mark.parametrize("config_files", config_files_collection)
def test_configs(config_files):
    config = parse_config_dict(config_files)
    if "model" not in config:
        return

    model = config.pop("model")
    module_name, class_name = model.rsplit(".", 1)

    # Smallest memory footprint
    config["batch_size"] = 2
    config["exact_chunk_size"] = 1
    try:
        module = __import__(module_name, fromlist=[class_name])
        model = getattr(module, class_name)(config)
        #model = getattr(__import__(module_name, fromlist=[class_name]), class_name)(config)
    except FileNotFoundError:
        pytest.skip(f"Data not found: {config_files}")

    model.hparams.max_steps = 1
    model.fit()

if __name__ == '__main__':
    pass
