To install VoltageGeneration, run the following command
from the folder with setup.py and VoltageGeneration.py in it

pip install -e .

This will install the module from the local directory,
so if you need to edit the source you just edit the local files.

To develop ITVG, it's most ideal to work in a separate environment,
which can be set up by running

conda env create -f environment.yml