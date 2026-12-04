"use client";

import { useEffect, useRef, useState } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import {
  AI_PROBABILITY_THRESHOLD,
  analyzeImage,
  DETECTORS,
  type Detection,
} from "@/lib/browser-inference";

type ModelResult =
  | { status: "success"; modelName: string; detection: Detection }
  | { status: "error"; modelName: string; error: string };

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

export default function DetectPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [activeModel, setActiveModel] = useState<string | null>(null);
  const [results, setResults] = useState<ModelResult[]>([]);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  };

  const handleFileSelection = (selectedFile: File) => {
    setError(null);
    setResults([]);

    // Filter file type
    if (!selectedFile.type.startsWith("image/")) {
      setError("Please upload a valid image file (JPG, PNG, WEBP).");
      return;
    }

    // Filter file size (10 MB limit)
    if (selectedFile.size > 10 * 1024 * 1024) {
      setError("File size exceeds 10MB limit.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setIsLoading(true);
    setError(null);
    setResults([]);

    try {
      for (const detector of DETECTORS) {
        setActiveModel(detector.name);
        try {
          const detection = await analyzeImage(file, detector);
          setResults((previous) => [
            ...previous,
            { status: "success", modelName: detector.name, detection },
          ]);
        } catch (modelError: unknown) {
          setResults((previous) => [
            ...previous,
            {
              status: "error",
              modelName: detector.name,
              error: getErrorMessage(modelError),
            },
          ]);
        }
      }
    } finally {
      setActiveModel(null);
      setIsLoading(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <div className="text-center space-y-2">
        <h1 className="text-3xl font-bold">Praman Image Detection</h1>
        <p className="text-slate-400">
          Powered by the Swin AI Image Detector. AI probability below{" "}
          {AI_PROBABILITY_THRESHOLD}% is labeled AI-generated; {AI_PROBABILITY_THRESHOLD}%
          or higher is labeled Real.
        </p>
      </div>

      <Card className="bg-slate-900 border-slate-800 text-white">
        <CardContent className="p-6">
          {!preview ? (
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleFileDrop}
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-slate-700 rounded-lg p-12 text-center hover:bg-slate-800/50 hover:border-slate-500 transition cursor-pointer"
            >
              <div className="text-slate-400 mb-2">Drag and drop an image here, or click to select</div>
              <div className="text-xs text-slate-500">Supported formats: JPG, PNG, WEBP (Max 10MB)</div>
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileSelect}
                accept="image/*"
                className="hidden"
              />
            </div>
          ) : (
            <div className="space-y-6">
              <div className="relative rounded-lg overflow-hidden border border-slate-700 max-h-[400px] flex justify-center bg-black">
                <img src={preview} alt="Preview" className="object-contain max-h-[400px]" />
                <button
                  onClick={() => {
                    setFile(null);
                    setPreview(null);
                    setResults([]);
                    setError(null);
                  }}
                  className="absolute top-2 right-2 bg-slate-900/80 p-2 rounded-full hover:bg-red-500 transition text-sm"
                >
                  ✕
                </button>
              </div>

              <div className="flex justify-center">
                <button
                  onClick={handleAnalyze}
                  disabled={isLoading}
                  className="px-8 py-3 w-full sm:w-auto rounded-md bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed font-semibold transition"
                >
                  {isLoading ? "Analyzing..." : "Analyze with Praman"}
                </button>
              </div>
              <p className="text-center text-xs text-slate-400">
                Analysis runs in your browser. The image stays on your device; local model files may take time to load the first time.
              </p>
              {activeModel && (
                <p className="text-center text-sm text-blue-300" role="status">
                  Loading and analyzing with {activeModel}...
                </p>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Error Message */}
      {error && (
        <div className="bg-red-950/50 border border-red-900 text-red-200 p-4 rounded-md">
          {error}
        </div>
      )}

      {results.length > 0 && (
        <div className="space-y-4">
          <h2 className="text-xl font-semibold">Praman result</h2>
          <div className="grid gap-4">
            {results.map((result) => (
              <Card
                key={result.modelName}
                className="bg-slate-900 border-slate-800 text-white animate-in zoom-in-95"
              >
                <CardContent className="p-6 space-y-4">
                  <h3 className="font-semibold">{result.modelName}</h3>
                  {result.status === "error" ? (
                    <p className="text-sm text-red-300" role="alert">
                      Could not run this model: {result.error}
                    </p>
                  ) : (
                    <>
                      <div className="flex justify-between items-center">
                        <span className="text-slate-400">Prediction</span>
                        <span
                          className={`text-lg font-bold ${
                            result.detection.prediction === "AI-Generated"
                              ? "text-orange-400"
                              : "text-green-400"
                          }`}
                        >
                          {result.detection.prediction}
                        </span>
                      </div>
                      <div className="space-y-2">
                        <div className="flex justify-between text-sm">
                          <span>AI probability</span>
                          <span>{result.detection.aiProbability.toFixed(1)}%</span>
                        </div>
                        <Progress
                          value={result.detection.aiProbability}
                          className="h-2 bg-slate-800"
                        />
                      </div>
                    </>
                  )}
                </CardContent>
              </Card>
            ))}
          </div>
          <p className="text-sm text-slate-400">
            The 63% cutoff is the configured decision rule; it has not been calibrated against a labeled evaluation set.
          </p>
        </div>
      )}
    </div>
  );
}
