"""Utilidades comunes del proyecto de color. Las decisiones se toman en los cuadernos."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn
from torchvision.transforms import functional as TF

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / 'datos'
CACHE = Path(os.environ.get('MAGIC_COLOR_CACHE', RAIZ / '.cache' / 'arte')).expanduser().resolve()
COLORES = ['Blanco', 'Azul', 'Negro', 'Rojo', 'Verde']
SEMILLA = 42
DEVICE = torch.device(os.environ.get('MAGIC_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def salida(version):
    """Carpeta resultados/<version>/ (por defecto resultados/alumno/)."""
    carpeta = RAIZ / 'resultados' / version
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def guardar(ruta, datos):
    """Escribe un JSON legible."""
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def leer(ruta):
    """Lee un JSON escrito con guardar."""
    return json.loads(ruta.read_text(encoding='utf8'))


def sha(ruta):
    """Huella SHA-256 de un archivo."""
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def descargar(tabla):
    """Descarga los recortes que falten y comprueba su huella SHA-256."""
    CACHE.mkdir(parents=True, exist_ok=True)
    huellas = leer(DATOS / 'huellas.json')
    assert set(tabla.arte_id) == set(huellas), 'Revisa filtros, orden y cupos.'

    def traer(fila):
        clave = fila.arte_id
        ruta = CACHE / f'{clave}.jpg'
        if ruta.is_file() and sha(ruta) == huellas[clave]:
            return  # ya está y coincide: no se vuelve a descargar
        if not fila.arte_url.startswith('https://cards.scryfall.io/art_crop/'):
            raise ValueError(f'URL inesperada: {fila.nombre}')
        cab = {'User-Agent': 'ClasificacionColorCartas/1.0', 'Accept': 'image/jpeg,*/*'}
        for intento in range(3):
            tmp = ruta.with_suffix('.part')
            try:
                with urlopen(Request(fila.arte_url, headers=cab), timeout=30) as resp:
                    tmp.write_bytes(resp.read())
                if sha(tmp) != huellas[clave]:
                    raise ValueError(f'Ha cambiado la imagen de {fila.nombre}. Consulta al tutor antes de seguir.')
                with Image.open(tmp) as img:
                    img.verify()
                tmp.replace(ruta)
                return
            except OSError as exc:
                if intento == 2:
                    raise OSError(f'Fallo de descarga: {fila.nombre}. Repite esta celda.') from exc
                time.sleep(2 ** intento)
            finally:
                tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(traer, tabla.itertuples()), 1):
            if n % 200 == 0 or n == len(tabla):
                print(f'{n}/{len(tabla)} archivos verificados')
    return tabla.arte_id.map(huellas)


def abrir(fila):
    """Devuelve la imagen RGB de una fila comprobando antes su SHA-256."""
    ruta = CACHE / f'{fila.arte_id}.jpg'
    if sha(ruta) != fila.sha256:
        raise ValueError('Imagen alterada. Repite 01 antes de continuar.')
    with Image.open(ruta) as im:
        return im.convert('RGB')


def mostrar(tabla, columnas=5, pie=None):
    """Muestra una cuadrícula de ilustraciones con su título y su pie."""
    if tabla.empty:
        print('Sin casos en este grupo.')
        return
    filas = (len(tabla) + columnas - 1) // columnas
    fig, ejes = plt.subplots(filas, columnas, figsize=(3.1 * columnas, 3 * filas), squeeze=False)
    for ax in ejes.flat:
        ax.axis('off')
    for ax, r in zip(ejes.flat, tabla.itertuples()):
        ax.imshow(abrir(r))
        ax.set_title(pie(r) if pie else COLORES[r.clase], fontsize=10)
        ax.text(.5, -.05, f'{r.nombre}\nIl.: {r.artista}', ha='center', va='top',
                transform=ax.transAxes, fontsize=8)
    fig.supxlabel('© Wizards of the Coast · Scryfall', fontsize=8)
    fig.tight_layout()
    plt.show()


def entrada(img):
    """Prepara una imagen para las redes: lienzo 128 × 128 sin deformar y normalización ImageNet."""
    cuadrada = ImageOps.pad(img, (128, 128), color='black')
    return TF.normalize(TF.to_tensor(cuadrada), [.485, .456, .406], [.229, .224, .225])


def tensores(tabla):
    """Devuelve las imágenes apiladas (N × 3 × 128 × 128) y sus etiquetas enteras."""
    return torch.stack([entrada(abrir(r)) for r in tabla.itertuples()]), torch.tensor(tabla.clase.tolist())


def parte(out, nombre):
    """Filas de una partición (train, val, test o demo) de muestra.csv."""
    if not (out / 'muestra.csv').exists():
        raise FileNotFoundError('Falta muestra.csv. Ejecuta 01 hasta guardar la muestra antes de continuar.')
    df = pd.read_csv(out / 'muestra.csv', keep_default_na=False)
    return df.loc[df.split == nombre].reset_index(drop=True)


def metricas(y, pred):
    """Exactitud y F1 macro de las predicciones frente a las etiquetas reales."""
    return {'accuracy': float(accuracy_score(y, pred)),
            'f1': float(f1_score(y, pred, labels=range(5), average='macro', zero_division=0))}


def registrar(out, nombre, y, pred, segundos, **extra):
    """Guarda métricas y predicciones de validación en <nombre>.json; devuelve accuracy y F1."""
    pred = np.asarray(pred, dtype=int)
    info = dict(modelo=nombre, firma=sha(out / 'muestra.csv'), segundos=segundos,
                predicciones=pred.tolist(), **metricas(y, pred), **extra)
    guardar(out / f'{nombre}.json', info)
    return metricas(y, pred)


def registros(out):
    """Tabla de validación de los tres modelos guardados (RGB, CNN y ResNet18)."""
    for paso, nombre in [('02', 'RGB'), ('03', 'CNN'), ('04', 'ResNet18')]:
        if not (out / f'{nombre}.json').exists():
            raise FileNotFoundError(f'Falta {nombre}.json. Ejecuta el cuaderno {paso} y guarda los resultados.')
    modelos = [leer(out / f'{k}.json') for k in ['RGB', 'CNN', 'ResNet18']]
    assert all(m['firma'] == sha(out / 'muestra.csv') for m in modelos), 'Resultados de muestras distintas.'
    return pd.DataFrame(modelos).set_index('modelo')[['accuracy', 'f1', 'segundos']]


@torch.inference_mode()
def aplicar(red, x):
    """Predicciones (logits) de una red para un tensor de imágenes, en lotes de 32 y sin gradientes."""
    red.eval()
    return torch.cat([red(lote.to(DEVICE)).cpu() for lote in x.split(32)])


def ajustar(red, opt, perdida, paso, train, val, epocas=12, lote=32):
    """Entrena con el mismo orden de lotes y recupera la época de menor pérdida de validación.

    En cada época muestra la pérdida y el F1 macro de train y de validación.
    """
    x, y = train
    xv, yv = val
    gen = torch.Generator().manual_seed(SEMILLA)
    mejor = float('inf')
    filas = []
    inicio = time.perf_counter()
    for epoca in range(1, epocas + 1):
        red.train()
        for idx in torch.randperm(len(x), generator=gen).split(lote):
            paso(red, x[idx].to(DEVICE), y[idx].to(DEVICE), perdida, opt)
        # Medimos ambos conjuntos con los pesos del final de la misma época.
        logits = aplicar(red, xv)
        logits_train = aplicar(red, x)
        coste = float(perdida(logits, yv))
        val_metricas = metricas(yv, logits.argmax(1))
        train_metricas = metricas(y, logits_train.argmax(1))
        perdida_entreno = float(perdida(logits_train, y))
        filas.append(dict(epoca=epoca, train=perdida_entreno, val=coste,
                          accuracy=val_metricas['accuracy'], f1=val_metricas['f1'],
                          train_accuracy=train_metricas['accuracy'], train_f1=train_metricas['f1']))
        print(f'Época {epoca:2d} · pérdida train {perdida_entreno:.3f} · val {coste:.3f}'
              f' · F1 macro val {val_metricas["f1"]:.3f}')
        if coste < mejor:
            mejor = coste
            estado = {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}
    historial = pd.DataFrame(filas).set_index('epoca')
    if not np.isfinite(historial.values).all():
        raise ValueError('Hay pérdidas no finitas. Comprueba el paso y la tasa.')
    red.load_state_dict(estado)
    return historial, time.perf_counter() - inicio


def curvas(historiales):
    """Pérdida y F1 macro de entrenamiento frente a validación por época."""
    fig, ejes = plt.subplots(2, len(historiales), squeeze=False, figsize=(5 * len(historiales), 6.4))
    for col, (nombre, h) in enumerate(historiales.items()):
        ax = ejes[0, col]
        h[['train', 'val']].plot(ax=ax, title=nombre, xlabel='Época', ylabel='Entropía cruzada')
        ax.axvline(h.val.idxmin(), color='gray', ls=':')
        ax2 = ejes[1, col]
        h[['train_f1', 'f1']].plot(ax=ax2, title=f'{nombre} · F1 macro', xlabel='Época', ylabel='F1 macro', ylim=(0, 1))
        ax2.axvline(h.val.idxmin(), color='gray', ls=':')
    fig.tight_layout()
    plt.show()


CAPAS: dict[type[nn.Module], tuple[str, ...]] = {
    nn.Conv2d: ('in_channels', 'out_channels', 'kernel_size', 'stride', 'padding'),
    nn.MaxPool2d: ('kernel_size', 'stride'), nn.ReLU: (),
    nn.AdaptiveAvgPool2d: ('output_size',), nn.Flatten: ('start_dim', 'end_dim'),
    nn.Linear: ('in_features', 'out_features'),
}


def cargar_cnn(ruta):
    """Reconstruye la CNN guardada (descripción de capas + pesos) en modo evaluación."""
    datos = torch.load(ruta, map_location='cpu', weights_only=True)
    tipos = {c.__name__: c for c in CAPAS}
    capas = [tipos[tipo](**opciones) for tipo, opciones in datos['capas']]
    red = nn.Sequential(*capas)
    red.load_state_dict(datos['pesos'])
    return red.eval()


@torch.no_grad()
def exportar_cnn(red, x, ruta):
    """Guarda la CNN como descripción de capas y pesos (sin objetos ejecutables)."""
    red = red.cpu().eval()
    secuencia = nn.Sequential(*red.rasgos, red.salida)
    capas = [(type(c).__name__, {k: getattr(c, k) for k in CAPAS[type(c)]}) for c in secuencia]
    torch.save({'capas': capas, 'pesos': secuencia.state_dict()}, ruta)
    torch.testing.assert_close(cargar_cnn(ruta)(x[:7]), red(x[:7]))


def congelado(extractor, antes):
    """True si todos los pesos y estadísticas de BatchNorm del extractor siguen iguales."""
    return all(torch.equal(t.cpu(), antes[nombre]) for nombre, t in extractor.state_dict().items())


def decidir(out, propuesta):
    """Guarda la elección en decision.json si coincide con el mayor F1 macro de validación."""
    tabla = registros(out)
    ruta = out / 'decision.json'
    ruta.unlink(missing_ok=True)  # se sustituye por la elección actual
    if propuesta not in tabla.index:
        print('Escribe una de estas opciones exactas:', ', '.join(tabla.index))
        return
    mejor = tabla['f1'].idxmax()   # en empate conserva la primera fila de la tabla
    if propuesta != mejor:
        print('Todavía no coincide con el mayor F1 macro de validación. Revisa la tabla y repite.')
        return
    orden = tabla['f1'].sort_values(ascending=False)
    ventaja = float(orden.iloc[0] - orden.iloc[1])
    guardar(ruta, {'modelo': propuesta, 'fecha': datetime.now().astimezone().isoformat(timespec='seconds'),
                   'f1_val': float(orden.iloc[0]), 'accuracy_val': float(tabla.loc[propuesta, 'accuracy']),
                   'ventaja_segundo': ventaja, 'criterio': 'mayor F1 macro de validación'})
    print(f'Elección guardada: {propuesta} · F1 macro val {orden.iloc[0]:.3f}'
          f' · ventaja frente al segundo: {ventaja:+.3f}')


def recuperar_decision(out):
    """Devuelve el modelo elegido en 04 o explica por qué no se puede continuar."""
    ruta = out / 'decision.json'
    if not ruta.is_file() or not leer(ruta).get('modelo'):
        raise RuntimeError('Falta tu decisión. Vuelve a 04, elige el modelo con mayor F1 macro'
                           ' de validación y ejecuta la celda de decisión.')
    modelo = leer(ruta)['modelo']
    if modelo != registros(out)['f1'].idxmax():
        raise RuntimeError('La tabla de validación ha cambiado desde tu decisión.'
                           ' Repite la celda de decisión en 04.')
    return modelo
