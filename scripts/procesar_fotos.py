#!/usr/bin/env python3
"""Prepara las fotos del equipo UIFCE para el micrositio.

- Corrige orientación EXIF, aplana transparencia sobre blanco.
- Detecta el rostro (OpenCV Haar) y recorta rostro + hombros con encuadre homogéneo.
- Exporta JPG de tamaño fijo (por defecto 900x1200, relación 3:4) con peso <= 4.5 MB.
- Relaciona cada archivo con data/equipo.csv por nombre (sin tildes, tolerante al orden).
- Si el rostro no se detecta, hay varios rostros o el nombre no coincide: usa un recorte
  de respaldo y marca la foto como REVISAR (no rompe el lote).
- Ajustes manuales: data/ajustes.csv (archivo_original,cx,cy,ancho) en fracciones 0-1
  de la imagen original; se aplican en la siguiente ejecución.

Uso:
  python scripts/procesar_fotos.py --input input --output output/fotos_web
"""
import argparse, csv, io, re, shutil, sys, tempfile, unicodedata, zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

RAW_EXTS = {".nef", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".rw2", ".orf"}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"} | RAW_EXTS
MAX_BYTES = int(4.5 * 1024 * 1024)
# Geometría del encuadre (proporciones respecto al ancho del rostro detectado)
CROP_W_FACTOR = 2.6      # ancho del recorte = 2.6 x ancho del rostro
FACE_CENTER_Y = 0.38     # el centro del rostro queda al 38 % de la altura del recorte


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def load_roster(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def match_person(stem, roster):
    """Devuelve (persona|None, nota). Coincidencia por tokens del nombre."""
    toks = set(norm(stem).split())
    best, best_score, tie = None, 0, False
    for p in roster:
        ptoks = set(norm(p["nombre"]).split())
        score = len(toks & ptoks)
        if score > best_score:
            best, best_score, tie = p, score, False
        elif score == best_score and score > 0:
            tie = True
    if best is None or best_score < 2 or tie:
        return None, "nombre de archivo sin coincidencia clara"
    return best, ""


def raw_embedded_jpeg(path):
    """RAW (NEF, CR2, ARW...): extrae el JPEG de mayor resolución que la cámara incrusta.
    Pure Python (sin rawpy, que algunas políticas de Windows bloquean)."""
    data = Path(path).read_bytes()
    orient = None
    try:
        orient = Image.open(io.BytesIO(data)).getexif().get(274)
    except Exception:
        pass
    best = None
    for m in re.finditer(rb"\xff\xd8\xff", data):
        try:
            im = Image.open(io.BytesIO(data[m.start():]))
            im.load()
        except Exception:
            continue
        if best is None or im.width * im.height > best.width * best.height:
            best = im
    if best is None:
        raise ValueError("RAW sin JPEG incrustado")
    if not best.getexif().get(274) and orient and orient != 1:
        ex = best.getexif()
        ex[274] = orient
        best.info["exif"] = ex.tobytes()
    return best


def open_image(path):
    img = raw_embedded_jpeg(path) if Path(path).suffix.lower() in RAW_EXTS else Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def load_cascade(name):
    """OpenCV no abre rutas con tildes (Windows): copia el XML a una ruta ASCII temporal."""
    tmp = Path(tempfile.gettempdir()) / "uifce_cascades"
    tmp.mkdir(exist_ok=True)
    dst = tmp / name
    if not dst.exists():
        shutil.copy(Path(cv2.data.haarcascades) / name, dst)
    casc = cv2.CascadeClassifier(str(dst))
    if casc.empty():
        sys.exit(f"No se pudo cargar el clasificador {name}")
    return casc


def detect_faces(img):
    scale = 1000 / max(img.size) if max(img.size) > 1000 else 1.0
    small = img.resize((int(img.width * scale), int(img.height * scale))) if scale < 1 else img
    gray = cv2.cvtColor(np.array(small), cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = []
    for name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        casc = load_cascade(name)
        found = casc.detectMultiScale(gray, 1.1, 5, minSize=(max(40, small.width // 12),) * 2)
        if len(found):
            faces = [tuple(int(v / scale) for v in f) for f in found]
            break
    return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)


def compute_crop(img, face, ratio):
    """Devuelve (x0, y0, w, h) del recorte con relación ratio=ancho/alto."""
    W, H = img.size
    x, y, fw, fh = face
    cx, cy = x + fw / 2, y + fh / 2
    cw = fw * CROP_W_FACTOR
    ch = cw / ratio
    # Si no cabe, reducir manteniendo la proporción
    k = min(1.0, W / cw, H / ch)
    cw, ch = cw * k, ch * k
    x0 = min(max(cx - cw / 2, 0), W - cw)
    y0 = min(max(cy - FACE_CENTER_Y * ch, 0), H - ch)
    return x0, y0, cw, ch


def fallback_crop(img, ratio):
    W, H = img.size
    cw = min(W, H * ratio)
    ch = cw / ratio
    return (W - cw) / 2, 0.0, cw, ch  # centrado, pegado arriba


def save_jpg(img, dest):
    for q in (95, 92, 90, 88, 85, 80, 75, 70):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q, optimize=True, subsampling=0 if q >= 90 else 2)
        if buf.tell() <= MAX_BYTES:
            break
    dest.write_bytes(buf.getvalue())
    return q, buf.tell()


def load_adjust(path):
    adj = {}
    if path.exists():
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                adj[r["archivo_original"]] = (float(r["cx"]), float(r["cy"]), float(r["ancho"]))
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", default=Path("output/fotos_web"), type=Path)
    ap.add_argument("--roster", default=Path("data/equipo.csv"), type=Path)
    ap.add_argument("--adjust", default=Path("data/ajustes.csv"), type=Path)
    ap.add_argument("--ratio", default="3:4", help="relación ancho:alto del recorte (por defecto 3:4)")
    ap.add_argument("--width", default=900, type=int, help="ancho final en px (alto = ancho/ratio)")
    ap.add_argument("--preview", action="store_true", help="guarda también output/revision/ con la caja de recorte")
    a = ap.parse_args()

    rw, rh = (float(v) for v in a.ratio.split(":"))
    ratio = rw / rh
    out_w, out_h = a.width, round(a.width / ratio)
    a.output.mkdir(parents=True, exist_ok=True)
    roster = load_roster(a.roster)
    adj = load_adjust(a.adjust)
    files = sorted(p for p in a.input.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No hay imágenes en {a.input}")

    rows, seen = [], set()
    for f in files:
        notes, status = [], "OK"
        person, why = match_person(f.stem, roster)
        if not person:
            notes.append(why)
            status = "REVISAR"
        try:
            img = open_image(f)
        except Exception as e:  # imagen corrupta o formato no soportado
            rows.append(dict(nombre=person["nombre"] if person else "", area="", original=f.name, final="",
                             dimensiones="", peso_mb="", estado="ERROR", notas=str(e)))
            continue

        if f.name in adj:
            fx, fy, fwid = adj[f.name]
            W, H = img.size
            face = ((fx - fwid / 2) * W, (fy - fwid / 2) * W, fwid * W, fwid * W)
            box = compute_crop(img, tuple(int(v) for v in face), ratio)
            notes.append("recorte manual (ajustes.csv)")
        else:
            faces = detect_faces(img)
            if not faces:
                box, status = fallback_crop(img, ratio), "REVISAR"
                notes.append("rostro no detectado; recorte de respaldo centrado")
            else:
                if len(faces) > 1 and faces[1][2] * faces[1][3] > 0.35 * faces[0][2] * faces[0][3]:
                    status = "REVISAR"
                    notes.append(f"{len(faces)} rostros detectados; se usó el más grande")
                box = compute_crop(img, faces[0], ratio)

        x0, y0, cw, ch = box
        crop = img.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))
        if crop.width < out_w * 0.8:
            notes.append(f"resolución baja ({crop.width}px de ancho útil)")
            if status == "OK":
                status = "REVISAR"
        if crop.width < out_w:
            # Origen de baja resolución: escalado por pasos de 2x (Lanczos) + enfoque suave.
            # No crea detalle real; lo ideal es pedir una foto de mayor resolución.
            while crop.width * 2 < out_w:
                crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
            crop = crop.resize((out_w, out_h), Image.LANCZOS)
            crop = crop.filter(ImageFilter.UnsharpMask(radius=2.2, percent=90, threshold=2))
        else:
            crop = crop.resize((out_w, out_h), Image.LANCZOS)

        base = person["slug"] if person else "sin-asignar-" + re.sub(r"[^a-z0-9]+", "-", norm(f.stem)).strip("-")
        name = base
        n = 2
        while name in seen:
            name, n = f"{base}-{n}", n + 1
        seen.add(name)
        dest = a.output / f"{name}.jpg"
        q, size = save_jpg(crop, dest)
        if q < 85:
            notes.append(f"calidad reducida a {q} para ≤ 4.5 MB")

        if a.preview:
            prev = a.output.parent / "revision"
            prev.mkdir(parents=True, exist_ok=True)
            p = img.copy()
            cv2img = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
            cv2.rectangle(cv2img, (round(x0), round(y0)), (round(x0 + cw), round(y0 + ch)), (0, 0, 255), max(3, img.width // 200))
            im = Image.fromarray(cv2.cvtColor(cv2img, cv2.COLOR_BGR2RGB))
            im.thumbnail((1000, 1000))
            im.save(prev / f"{name}.jpg", quality=80)

        rows.append(dict(nombre=person["nombre"] if person else "", area=person["area"] if person else "",
                         cargo=person.get("cargo", "") if person else "", original=f.name, final=dest.name, dimensiones=f"{out_w}x{out_h}",
                         peso_mb=f"{size / 1048576:.2f}", estado=status, notas="; ".join(notes),
                         linkedin=person.get("linkedin", "") if person else ""))
        print(f"[{status:7}] {f.name} -> {dest.name} ({size / 1048576:.2f} MB) {'; '.join(notes)}")

    # Reporte de cobertura
    matched = {r["nombre"] for r in rows if r["nombre"]}
    missing = [p["nombre"] for p in roster if p["nombre"] not in matched]

    csv_path = a.output.parent / "mapeo_fotos.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = a.output.parent / "ENTREGA_INGENIERO.md"
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("# Entrega de fotos para el micrositio UIFCE\n\n")
        fh.write(f"- Formato: JPG · {out_w}×{out_h} px · relación {a.ratio} (retrato) · ≤ 4.5 MB por archivo.\n")
        fh.write("- Encuadre: rostro + hombros; centro del rostro al 38 % de la altura.\n")
        fh.write("- Nombre de archivo = `slug` de `data/equipo.csv` (sin tildes ni espacios).\n")
        fh.write("- **Área**: el repositorio de referencia no la lista por persona (solo para coordinación); "
                 "`POR CONFIRMAR` requiere validación humana.\n- `REVISAR` = verificar el encuadre/identidad a ojo.\n\n")
        fh.write("| Nombre | Área | Original | Final | Dimensiones | MB | Estado | Notas |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            fh.write("| " + " | ".join(str(r[k]).replace("|", "/") for k in
                     ("nombre", "area", "original", "final", "dimensiones", "peso_mb", "estado", "notas")) + " |\n")
        fh.write("\n## Personas del directorio sin foto\n\n")
        fh.write("\n".join(f"- {m}" for m in missing) if missing else "Ninguna.")
        fh.write("\n")
    # ZIP de descarga: uno con todo y uno por área (para quien administra el micrositio)
    dl = a.output.parent / "descargas"
    dl.mkdir(exist_ok=True)
    for old in dl.glob("*.zip"):
        old.unlink()

    def make_zip(name, items, extras=()):
        with zipfile.ZipFile(dl / name, "w", zipfile.ZIP_STORED) as z:
            for r in items:
                z.write(a.output / r["final"], r["final"])
            for ex in extras:
                z.write(ex, ex.name)

    ok = [r for r in rows if r["final"]]
    make_zip("fotos-equipo-uifce-todas.zip", ok, (csv_path, md))
    for area in sorted({r["area"] for r in ok if r["area"]}):
        slug = re.sub(r"[^a-z0-9]+", "-", norm(area)).strip("-")
        make_zip(f"fotos-{slug}.zip", [r for r in ok if r["area"] == area])

    print(f"\nListo: {len(rows)} fotos. Sin foto: {len(missing)}. Reportes: {csv_path.name}, {md.name}")


if __name__ == "__main__":
    main()
