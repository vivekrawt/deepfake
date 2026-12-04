Praman AI is a [Next.js](https://nextjs.org) image authenticity demo. The local Swin AI Image Detector runs in the browser; no external inference API or FastAPI server is used.

## Prepare the local browser models

Run these commands from the repository root. The repository stores model weights with Git LFS. After cloning, hydrate the Swin weights and export the browser model to ONNX:

```powershell
git lfs pull
python -m pip install -r backend\requirements.txt
python -m pip install --no-deps -r backend\requirements-export.txt
python backend\export_browser_models.py
```

The exporter loads the Swin config from the local Hugging Face cache and reads weights from `pytorch_model.bin`; it does not download model weights. The Swin detector's AI class is class 0. Generated ONNX files are kept in `frontend/public/models/` and are intentionally excluded from Git because they are large.

## Run the website

```powershell
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Upload an image for a local Swin prediction. The image is processed in the browser and is not sent to an inference API. A model AI probability below 63% is labeled AI-generated; 63% or above is labeled Real. This threshold is a configured rule and has not been calibrated against an evaluation set.

The confidence values are model-specific and are not an accuracy comparison. Use a labeled evaluation set to decide which detector performs better.

This project uses [`next/font`](https://nextjs.org/docs/app/building-your-application/optimizing/fonts) to automatically optimize and load [Geist](https://vercel.com/font), a new font family for Vercel.

## Learn More

To learn more about Next.js, take a look at the following resources:

- [Next.js Documentation](https://nextjs.org/docs) - learn about Next.js features and API.
- [Learn Next.js](https://nextjs.org/learn) - an interactive Next.js tutorial.

You can check out [the Next.js GitHub repository](https://github.com/vercel/next.js) - your feedback and contributions are welcome!

## Deploy on Vercel

The easiest way to deploy your Next.js app is to use the [Vercel Platform](https://vercel.com/new?utm_medium=default-template&filter=next.js&utm_source=create-next-app&utm_campaign=create-next-app-readme) from the creators of Next.js.

Check out our [Next.js deployment documentation](https://nextjs.org/docs/app/building-your-application/deploying) for more details.
