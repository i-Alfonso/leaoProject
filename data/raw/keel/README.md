# Datasets de KEEL

Esta carpeta debe contener los archivos `.dat` **completos** (no las particiones de 5 folds) de los 6 datasets del estudio:

| Archivo esperado | Grupo en KEEL |
|---|---|
| `new-thyroid2.dat` | Imbalance ratio entre 1.5 y 9 |
| `pima.dat` | Imbalance ratio entre 1.5 y 9 |
| `ecoli3.dat` | Imbalance ratio entre 1.5 y 9 |
| `haberman.dat` | Imbalance ratio entre 1.5 y 9 |
| `ecoli4.dat` | Imbalance ratio mayor que 9 |
| `yeast4.dat` | Imbalance ratio mayor que 9 |

## Cómo descargarlos

1. Entrar a https://sci2s.ugr.es/keel/imbalanced.php.
2. Buscar cada dataset en la tabla correspondiente a su grupo.
3. Descargar el archivo `.zip` del dataset completo (no el de "5-fold").
4. Descomprimirlo y copiar aquí el archivo `<nombre>.dat`.

> Nota (2026-11-28): el certificado SSL del sitio de KEEL estaba vencido, por lo que la descarga automática falló. El navegador mostrará una advertencia de seguridad; los archivos son datos públicos en texto plano.

## Verificación

Con los archivos en su lugar, este comando debe mostrar el tamaño y el número de minoritarios de cada dataset:

```bash
.venv/bin/python -c "
from leao_replica.datasets import DATASETS, load_keel_dataset
for name in DATASETS:
    X, y = load_keel_dataset(name)
    print(f'{name:15s} {X.shape}  minoritarios={y.sum()}')
"
```

Los valores deben coincidir con la Tabla 1 del artículo original (ver `src/leao_replica/datasets.py`).
