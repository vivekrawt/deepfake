"use client";

import { useState, useRef } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";

export default function DetectPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<{
    prediction: string;
    confidence: number;
    risk_level: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  
  const fileInputRef = useRef<HTMLInputElement>(null);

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
    setResult(null);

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
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      // Connect to FastAPI backend
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || "Failed to analyze the image.");
      }

      const data = await response.json();
      setResult(data);
    } catch (err: any) {
      setError(err.message || "An unexpected error occurred.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <div className="text-center space-y-2">
        <h1 className="text-3xl font-bold">Image Authenticity Detection</h1>
        <p className="text-slate-400">Upload an image to check if it's AI-generated or Real.</p>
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
                    setResult(null);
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
                  {isLoading ? "Analyzing..." : "Analyze Image"}
                </button>
              </div>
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

      {/* Result Card */}
      {result && (
        <Card className="bg-slate-900 border-slate-800 text-white animate-in zoom-in-95">
          <CardContent className="p-6 space-y-6">
            <h2 className="text-xl font-semibold border-b border-slate-800 pb-2">Analysis Result</h2>
            
            <div className="grid sm:grid-cols-3 gap-4 text-center">
              <div className="bg-slate-950 p-4 rounded-md border border-slate-800">
                <div className="text-sm text-slate-400 mb-1">Prediction</div>
                <div className={`text-xl font-bold ${result.prediction === "AI-Generated" ? "text-orange-400" : "text-green-400"}`}>
                  {result.prediction}
                </div>
              </div>
              <div className="bg-slate-950 p-4 rounded-md border border-slate-800">
                <div className="text-sm text-slate-400 mb-1">Confidence</div>
                <div className="text-xl font-bold text-blue-400">{result.confidence}%</div>
              </div>
              <div className="bg-slate-950 p-4 rounded-md border border-slate-800">
                <div className="text-sm text-slate-400 mb-1">Risk Level</div>
                <div className={`text-xl font-bold ${
                  result.risk_level === "High" ? "text-red-500" : 
                  result.risk_level === "Medium" ? "text-orange-500" : "text-green-500"
                }`}>
                  {result.risk_level}
                </div>
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span>Confidence Meter</span>
                <span>{result.confidence}%</span>
              </div>
              <Progress value={result.confidence} className="h-2 bg-slate-800" />
            </div>

            <div className="bg-blue-950/20 border border-blue-900/50 p-4 rounded-md text-sm text-blue-200/80">
              <p>
                <strong>Privacy Notice:</strong> Your uploaded image was processed only for this prediction and is not stored permanently.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
