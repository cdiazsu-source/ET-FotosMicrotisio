# ET-FotosMicrositio

Preparación de las fotografías del equipo de la Unidad de Informática (UIFCE) para el micrositio, con un mapeo persona ↔ archivo para el ingeniero web.

Referencia de nombres: [MejoraTuPerfilUIFCE](https://github.com/cdiazsu-source/MejoraTuPerfilUIFCE).

## Uso

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# copia las fotos originales en input/ (no se versionan)
.venv\Scripts\python scripts\procesar_fotos.py --input input --output output\fotos_web --preview
```

Salida: `output/fotos_web/*.jpg` (900×1200, relación 3:4, ≤ 4.5 MB), `output/mapeo_fotos.csv`, `output/ENTREGA_INGENIERO.md` y, con `--preview`, `output/revision/` con la caja de recorte.

- Los originales nunca se modifican. Acepta JPG/PNG/WEBP y RAW de cámara (NEF, CR2, ARW, DNG...): de los RAW se extrae el JPEG de alta resolución incrustado. La salida siempre es `.jpg`.
- Archivos nombrados con el nombre de la persona se emparejan con `data/equipo.csv`; el resto queda como `sin-asignar-*` y `REVISAR`.
- Rostro no detectado, varios rostros o baja resolución → estado `REVISAR` con recorte de respaldo. Para corregir a mano, agrega una fila a `data/ajustes.csv` (`archivo_original,cx,cy,ancho` como fracciones 0–1 de la imagen original) y vuelve a ejecutar.

## Pendientes de confirmar

`data/equipo.csv` sale del directorio del repo de referencia (25 personas). Ese repo **no asigna área por persona** (solo a Juan David Delgado Moreno → coordinación); la columna `area` queda `POR CONFIRMAR`. Joan Nicolás Hernández Ortegón está en el directorio pero no en la lista `TEAM` (sin enlace de LinkedIn).

## Visor local

`python -m http.server 8765 --directory output` y abrir http://localhost:8765 para revisar los encuadres (`output/index.html`).
