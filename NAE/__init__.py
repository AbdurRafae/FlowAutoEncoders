import NAE.loss as loss
try:
    import NAE.data as data
except ImportError:
    pass
try:
    import NAE.model as model
except ImportError:
    pass
try:
    from .base import NAE_HParams, NAE
    from .special.fff_mol import MoleculeNAE_HParams, MoleculeNAE
except ImportError as e:
    print("INFO found import error when adding models to NAE :", e)
    pass
