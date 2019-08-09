# Ion Trap Voltage Generation (ITVG)

## Installation

To install VoltageGeneration (in whatever conda environment
you're in) run the following command
from the folder with setup.py and VoltageGeneration.py in it

```bash
pip install -e .
```

This will install the module from the local directory,
so if you need to edit the source you just edit the local files.

## Development

To develop ITVG, it's most ideal to work in a separate environment,
which can be set up by running

```bash
conda env create -f environment.yml
```

Of course, one should still run `pip install -e .` in this environment.

There is a file for tests, written in Python's unittest framework.
To execute, just run it with Python:

```bash
python VoltageGenerationTest.py
```
