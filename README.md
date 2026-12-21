# Proyecto final · Clasificación del color de una carta

¿Puede una tienda deducir el color de juego de una carta de *Magic: The Gathering* a partir de su ilustración? Compara una regresión logística con las medias RGB, una CNN y una ResNet18 preentrenada. Usa los resultados para recomendar en qué casos conviene revisar la predicción a mano.

**[Descargar el proyecto completo en ZIP](https://github.com/andgosds/clasificacion-color-cartas/archive/refs/heads/main.zip)** · [Enunciado y criterios](enunciado.pdf) · [Ficha editable](ficha-resumen.docx)

## Primeros pasos

1. Descomprime **todo el ZIP** en una carpeta nueva. Si ya escribiste respuestas en otra copia, consérvala y traslada tus respuestas. Mantén juntos los seis cuadernos, `soporte.py`, `requirements.txt` y la carpeta `datos/` con `catalogo.csv.gz`, `origen.json` y `huellas.json`. Deja el catálogo comprimido.
2. Abre JupyterLab desde la carpeta que contiene `soporte.py`. Puedes usar el entorno de las prácticas de imágenes. Para crear uno nuevo con [uv](https://docs.astral.sh/uv/), ejecuta en esa carpeta:

   ```sh
   uv venv --python 3.14
   uv pip install --python .venv --torch-backend=cpu -r requirements.txt
   ```

   Para iniciar JupyterLab, usa `.\.venv\Scripts\jupyter.exe lab .` en Windows o `.venv/bin/jupyter lab .` en Linux y macOS.
3. Abre [00 · Instrucciones e hipótesis](00_instrucciones_proyecto.ipynb) en JupyterLab. Escribe tus hipótesis antes de mirar las imágenes. Sigue el orden de los cuadernos, con un kernel nuevo en cada uno. Guarda las respuestas y las salidas que generes.

Si aparece un error al importar `soporte`, comprueba que has extraído el ZIP completo y que el cuaderno y `soporte.py` están en la misma carpeta. El proyecto es autónomo y se puede realizar en CPU.

## Cuadernos

| Paso | Trabajo |
|---|---|
| [00 · Instrucciones](00_instrucciones_proyecto.ipynb) | Define el problema y registra dos hipótesis. |
| [01 · Datos](01_preparacion_imagenes.ipynb) | Comprueba los filtros, el reparto y la descarga de las 1.201 ilustraciones. |
| [02 · Referencia RGB](02_exploracion_y_baseline_rgb.ipynb) | Explora las imágenes de entrenamiento y mide qué aportan las medias de color. |
| [03 · CNN](03_entrenamiento_cnn.ipynb) | Elige el optimizador y compara dos tasas de aprendizaje. |
| [04 · ResNet18](04_transfer_learning_resnet18.ipynb) | Comprueba qué parámetros cambian y registra tu elección por F1 macro de validación antes de abrir 05. |
| [05 · Evaluación y conclusiones](05_evaluacion_y_conclusiones.ipynb) | Evalúa los tres modelos, analiza los errores y redacta tu recomendación. |

Necesitas conexión para descargar las imágenes en 01 y los pesos de ResNet18 en 04 la primera vez. Si se interrumpe la descarga, repite la celda. Las imágenes se guardan en `.cache/arte/` y se comprueban con SHA-256. Conserva `resultados/alumno/` entre cuadernos.

## Entrega privada

Sigue la lista de 00 para preparar `Magic_color_entrega.zip`. Incluye los cuadernos ejecutados, la [ficha editable](ficha-resumen.docx) cumplimentada, este README, `requirements.txt`, `soporte.py`, `datos/` y `resultados/alumno/`. Excluye la caché, las imágenes originales y el entorno virtual. La [ficha en PDF](ficha-resumen.pdf) es de consulta.

Envía el ZIP por el canal privado de tutoría. Evita publicar tus datos, respuestas o resultados en GitHub.

### Nota de entorno para completar

- Sistema operativo y versión:
- Versiones de Python y PyTorch:
- Dispositivo y tiempo aproximado del cuaderno 03:
- Cambios realizados e incidencias:

## Datos y créditos

El catálogo seleccionado procede de [Scryfall · Default Cards](https://scryfall.com/docs/api/bulk-data) (10/12/2026). Los cuadernos conservan los créditos de los ilustradores. Consulta las [condiciones de Scryfall](https://scryfall.com/docs/terms), las [normas de uso de datos e imágenes](https://scryfall.com/docs/api) y la [política de contenido para fans](https://company.wizards.com/en/legal/fancontentpolicy). Modelo preentrenado: [ResNet18 de torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

Clasificación del color de una carta is unofficial Fan Content permitted under the Fan Content Policy. Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. © Wizards of the Coast LLC.
