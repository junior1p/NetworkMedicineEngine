# NetworkMedicineEngine

Pure Python network medicine pipeline.

## Features
- Scale-free PPI (Barabasi-Albert)
- Disease module LCC significance (permutation)
- DIAMOnD module expansion (Barabasi 2015)
- Drug-target proximity d_ss (Cheng 2018)
- Disease-disease similarity

## Usage
```bash
pip install numpy scipy pandas matplotlib networkx
python network_medicine_engine.py
```

## Results (5000 proteins, 50000 interactions)
- 5 disease modules (all p<0.001)
- Alzheimer's LCC=30 (z=31.1)
- DIAMOnD: 30 new candidate genes
- Donepezil→AD proximity z=-11.8
