import type { Tensor } from "onnxruntime-web";

export const DETECTORS = [
  {
    id: "swin",
    name: "Praman",
    file: "swin-ai-image-detector.onnx",
    imageSize: 224,
    aiClassIndex: 0,
    mean: [0.485, 0.456, 0.406],
    standardDeviation: [0.229, 0.224, 0.225],
    interpolation: "high",
  },
] as const;

export const AI_PROBABILITY_THRESHOLD = 63;

export type Detector = (typeof DETECTORS)[number];
export type Detection = {
  prediction: "AI-Generated" | "Real";
  aiProbability: number;
};

export async function analyzeImage(
  file: File,
  detector: Detector,
): Promise<Detection> {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;

  const session = await ort.InferenceSession.create(
    `/models/${detector.file}`,
    {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    },
  );

  try {
    const pixelValues = await imageTensor(file, detector, ort.Tensor);
    const outputs = await session.run({ pixel_values: pixelValues });
    const logits = outputs[session.outputNames[0]]?.data;

    if (!logits || logits.length !== 2) {
      throw new Error("The model returned an unexpected output.");
    }

    const firstLogit = Number(logits[0]);
    const secondLogit = Number(logits[1]);
    if (!Number.isFinite(firstLogit) || !Number.isFinite(secondLogit)) {
      throw new Error("The model returned invalid prediction scores.");
    }

    const maximum = Math.max(firstLogit, secondLogit);
    const firstScore = Math.exp(firstLogit - maximum);
    const secondScore = Math.exp(secondLogit - maximum);
    const scores = [firstScore, secondScore];
    const aiProbability = scores[detector.aiClassIndex] / (firstScore + secondScore);

    return {
      prediction:
        aiProbability * 100 < AI_PROBABILITY_THRESHOLD
          ? "AI-Generated"
          : "Real",
      aiProbability: aiProbability * 100,
    };
  } finally {
    await session.release();
  }
}

async function imageTensor(
  file: File,
  detector: Detector,
  TensorConstructor: typeof Tensor,
): Promise<Tensor> {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  canvas.width = detector.imageSize;
  canvas.height = detector.imageSize;

  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    bitmap.close();
    throw new Error("This browser could not prepare the image for analysis.");
  }

  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = detector.interpolation;
  context.drawImage(bitmap, 0, 0, detector.imageSize, detector.imageSize);
  bitmap.close();

  const { data } = context.getImageData(
    0,
    0,
    detector.imageSize,
    detector.imageSize,
  );
  const pixelsPerChannel = detector.imageSize * detector.imageSize;
  const values = new Float32Array(3 * pixelsPerChannel);

  for (let pixel = 0; pixel < pixelsPerChannel; pixel += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const value = data[pixel * 4 + channel] / 255;
      values[channel * pixelsPerChannel + pixel] =
        (value - detector.mean[channel]) / detector.standardDeviation[channel];
    }
  }

  return new TensorConstructor(
    "float32",
    values,
    [1, 3, detector.imageSize, detector.imageSize],
  );
}
