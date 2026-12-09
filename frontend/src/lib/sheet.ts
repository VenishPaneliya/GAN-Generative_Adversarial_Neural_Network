export const SEED_MAX = 2 ** 32 - 1;

export function randomSeed(): number {
  const buf = new Uint32Array(1);
  crypto.getRandomValues(buf);
  return buf[0]!;
}

/** Parse a seed typed by the user. Empty = random (null); anything invalid = undefined. */
export function parseSeed(text: string): number | null | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return null;
  if (!/^\d+$/.test(trimmed)) return undefined;
  const n = Number(trimmed);
  return Number.isSafeInteger(n) && n <= SEED_MAX ? n : undefined;
}

/** Most-square grid for n tiles, wider than tall. */
export function gridDims(n: number): { cols: number; rows: number } {
  if (n <= 0) return { cols: 0, rows: 0 };
  const cols = Math.ceil(Math.sqrt(n));
  return { cols, rows: Math.ceil(n / cols) };
}

/** Bounding box of every tile on the exported contact sheet. */
export function sheetLayout(n: number, tile: number, gap: number) {
  const { cols, rows } = gridDims(n);
  return {
    width: cols * tile + (cols + 1) * gap,
    height: rows * tile + (rows + 1) * gap,
    cells: Array.from({ length: n }, (_, i) => ({
      x: gap + (i % cols) * (tile + gap),
      y: gap + Math.floor(i / cols) * (tile + gap),
    })),
  };
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode image"));
    img.src = src;
  });
}

/** Render images (data URIs) onto one PNG with crisp, nearest-neighbour upscaling. */
export async function downloadSheet(sources: string[], filename: string, tile = 224, gap = 12) {
  const imgs = await Promise.all(sources.map(loadImage));
  const layout = sheetLayout(imgs.length, tile, gap);
  const canvas = document.createElement("canvas");
  canvas.width = layout.width;
  canvas.height = layout.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas is not supported");
  ctx.fillStyle = "#1a1714";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = false;
  imgs.forEach((img, i) => {
    const cell = layout.cells[i]!;
    ctx.drawImage(img, cell.x, cell.y, tile, tile);
  });
  const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/png"));
  if (!blob) throw new Error("Could not export PNG");
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
