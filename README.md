# Crease Vertices and Folding in a 2 × 2 Origami Grid

This repository contains the code and results for studying how four crease vertices control the folding of a rigid origami sheet. The experiments compare the vertical spans of compatible folded shapes at the same input crease angle.

## Running the simulation

From the project folder, install the Python dependencies and run the main experiment:

```sh
python3 -m pip install -r requirements.txt
python3 main.py
```

The experiment saves its tables and figures in `results/`. The following commands compare the reference folding modes, generate the five-reversal example, and build the branch certificates:

```sh
python3 main.py height-order
python3 -m src.height_crossings square
python3 main.py branch-results
```
