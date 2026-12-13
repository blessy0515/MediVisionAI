// Client for the MediVision FastAPI backend (backend/api/main.py).
// Set VITE_API_URL in .env.local to point somewhere other than localhost:8000.
export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');

async function dataUrlToBlob(dataUrl) {
  const res = await fetch(dataUrl);
  return res.blob();
}

async function readError(res) {
  try {
    const body = await res.json();
    return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

/**
 * Send one image (data URL or File/Blob) to /predict.
 * Resolves to { diagnosis, confidence, probabilities, gradcam, lung_focus, model, ... }.
 */
export async function predictImage(image, { gradcam = true, filename = 'xray.png' } = {}) {
  const blob = typeof image === 'string' ? await dataUrlToBlob(image) : image;
  const form = new FormData();
  form.append('file', blob, filename);

  let res;
  try {
    res = await fetch(`${API_URL}/predict?gradcam=${gradcam}`, { method: 'POST', body: form });
  } catch {
    throw new Error(`Cannot reach the analysis server at ${API_URL}. Is the FastAPI backend running?`);
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

export async function getModelInfo() {
  const res = await fetch(`${API_URL}/model`);
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}
