from .utils import TrainValTest


def load_dataset(name: str, **kwargs) -> TrainValTest:
    if name in ["miniboone", "gas", "hepmass", "power"]:
        # note that the given train/val/test split is ignored and a fixed split is performed
        from .tabular import get_tabular_datasets
        return get_tabular_datasets(name=name, **kwargs)
    elif name in ["mnist", "cifar10", "celeba"]:
        from .image import (get_celeba_datasets, get_cifar10_datasets,
                            get_mnist_datasets)
        if name == "mnist":
            return get_mnist_datasets(**kwargs)
        elif name == "cifar10":
            return get_cifar10_datasets(**kwargs)
        elif name == "celeba":
            return get_celeba_datasets(**kwargs)
    elif name in ["qm9", "dw4", "lj13", "lj55"]:
        from .molecular import (load_dw4_dataset, load_lj13_dataset,
                                load_lj55_dataset, load_qm9_dataset)
        if name == "qm9":
            return load_qm9_dataset(**kwargs)
        elif name == "dw4":
            return load_dw4_dataset(**kwargs)
        elif name == "lj13":
            return load_lj13_dataset(**kwargs)
        elif name == "lj55":
            return load_lj55_dataset(**kwargs)
    else:
        from .toy import make_toy_data
        return make_toy_data(name, **kwargs)

    raise ValueError(f"Unknown dataset {name} (unreachable code!)")
