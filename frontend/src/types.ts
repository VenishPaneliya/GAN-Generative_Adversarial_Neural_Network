// Mirrors backend/src/fashiongan/api/schemas.py.

export interface ClassInfo {
  id: number;
  name: string;
}

export interface HistoryPoint {
  epoch: number;
  d_loss: number;
  g_loss: number;
  d_acc_real?: number | null;
  d_acc_fake?: number | null;
  seconds?: number | null;
  diversity?: number | null;
}

export interface ModelInfo {
  trained: boolean;
  epochs_trained: number;
  latent_dim: number;
  image_size: number;
  classes: ClassInfo[];
  history: HistoryPoint[];
  updated_at: string | null;
  real_diversity?: number | null;
  max_images: number;
  max_frames: number;
}

export interface GenerateRequest {
  count: number;
  class_id: number | null;
  seed: number | null;
  truncation: number | null;
}

export interface GeneratedImage {
  index: number;
  seed: number;
  class_id: number;
  label: string;
  image: string;
}

export interface GenerateResponse {
  seed: number;
  model_trained: boolean;
  images: GeneratedImage[];
}

export interface InterpolateRequest {
  seed_start: number;
  seed_end: number;
  class_start: number;
  class_end: number;
  steps: number;
  truncation: number | null;
}

export interface Frame {
  index: number;
  t: number;
  image: string;
}

export interface InterpolateResponse {
  model_trained: boolean;
  frames: Frame[];
}

/** One end of a morph: a seed plus a class. */
export interface Endpoint {
  seed: number;
  class_id: number;
}
