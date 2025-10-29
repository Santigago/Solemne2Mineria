# Proyecto 2 de Minería de Datos – Congestión Santiago
Script Python autónomo (sin Jupyter).

## Requisitos
```
pip install -r requirements.txt
```

## Uso (real, con dataset)
```
python proyecto_congestion_santiago.py --csv Congestion_Santiago_05_2025-1.csv --outdir salidas
```
Salidas:
- `salidas/figs/*.png`
- `salidas/tablas/*.csv`
- `salidas/Presentacion_Congestion_Santiago_Python.pptx`
- `salidas/Informe_Congestion_Santiago.pdf`

## Uso (simulado, rápido)
```
python proyecto_congestion_santiago.py --simulado --outdir salidas
```
