import importlib
mods = [
    'torch',
    'transformers',
    'sentence_transformers',
    'faiss',
    'requests',
    'numpy',
    'sklearn',
    'trafilatura',
]
for mod in mods:
    try:
        importlib.import_module(mod)
        print(mod, 'OK')
    except Exception as e:
        print(mod, 'MISSING', e)
